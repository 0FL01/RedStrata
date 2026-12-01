// Real Inkling down weights, seeded synthetic activations. Probe weight reuse and mapped reads.
// K is 1152, N is 2304. One wave owns 16 output values x TG groups of 16 routed rows.
// mv_ms uses one launch per expert/chunk; this is not the engine's slot-batched verifier.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "mmq.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unistd.h>
#include <vector>

using strata::poly::Mmq;
namespace sk = strata::kernels;

constexpr int K = 1152, N = 2304, E = 16, Q = K / 32;
struct Q81 { __half d, s; uint32_t qs[8]; };
struct W18 { __half d; uint16_t qs[8]; };
static_assert(sizeof(Q81) == 36 && sizeof(W18) == 18);
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
using F8 = float __attribute__((ext_vector_type(8)));

__device__ uint32_t q2(uint16_t x) {
    const uint32_t q = (x & 3) | ((x & 12) << 6) | ((x & 48) << 12) | ((x & 192) << 18);
    return __builtin_amdgcn_perm(0x020100ffu, 0x020100ffu, q);
}

__device__ uint32_t iq4(uint32_t x) {
    const uint32_t sel = x & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel);
    const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel);
    const uint32_t mask = ((x & 0x08080808u) >> 3) * 255;
    return (hi & mask) | (lo & ~mask);
}

template <bool Q2, int TG, int WARPS=4>
__global__ void __launch_bounds__(32 * WARPS) group_down(const W18* const* w, const Q81* x,
                                                        const int* offsets, float* out) {
    const int e = blockIdx.z, beg = offsets[e], n = offsets[e + 1] - beg, tc = blockIdx.y * 16 * TG;
    const int row = 16 * (blockIdx.x * WARPS + threadIdx.x / 32);
    if (tc >= n || row >= N) return;
    const int l = threadIdx.x % 16, hi = threadIdx.x % 32 / 16;
    const W18* weight = w[e] + (row + l) * (Q2 ? Q / 2 : Q);
    F8 accum[TG] = {};
    for (int k = 0; k < Q; ++k) {
        const W18& b = weight[Q2 ? k / 2 : k];
        I4 a0, a1;
        if constexpr (Q2) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t f = b.qs[(k % 2) * 4 + i / 2];
                const uint16_t g = b.qs[(k % 2) * 4 + 2 + i / 2];
                a0[i] = q2(f >> (8 * (i % 2)));
                a1[i] = q2(g >> (8 * (i % 2)));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t z = uint32_t(b.qs[2 * i]) | (uint32_t(b.qs[2 * i + 1]) << 16);
                a0[i] = iq4(z);
                a1[i] = iq4(z >> 4);
            }
        }
        const float s = __half2float(b.d);
        F8 ws;
#pragma unroll
        for (int i = 0; i < 8; ++i) ws[i] = __shfl(s, 2 * i + hi, 16);
#pragma unroll
        for (int t = 0; t < TG; ++t) {
            if (tc + 16 * t >= n) break;
            const int j = tc + 16 * t + l;
            const Q81& q = x[(beg + min(j, n - 1)) * Q + k];
            const I4 b0{(int) q.qs[0], (int) q.qs[1], (int) q.qs[2], (int) q.qs[3]};
            const I4 b1{(int) q.qs[4], (int) q.qs[5], (int) q.qs[6], (int) q.qs[7]};
            const I8 d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1,
                __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, I8{}, false), false);
            const float dx = __half2float(q.d);
#pragma unroll
            for (int i = 0; i < 8; ++i) accum[t][i] = fmaf(dx * ws[i], (float) d[i], accum[t][i]);
        }
    }
#pragma unroll
    for (int t = 0; t < TG; ++t) {
        const int j = tc + 16 * t + l;
        if (j < n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) out[(beg + j) * N + row + 2 * i + hi] = accum[t][i];
        }
    }
}

void ck(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

template <class T> T* device(size_t n, const T* in=nullptr, size_t tail=0) {
    T* p = nullptr;
    ck(hipMalloc(&p, sizeof(T) * n + tail));
    if (in) ck(hipMemcpy(p, in, sizeof(T) * n, hipMemcpyHostToDevice));
    if (tail) ck(hipMemset(reinterpret_cast<uint8_t*>(p) + sizeof(T) * n, 0, tail));
    return p;
}

template <class FN> float ms(hipStream_t stream, FN fn, int reps=12) {
    hipEvent_t a, b;
    ck(hipEventCreate(&a)); ck(hipEventCreate(&b));
    fn(); fn();
    ck(hipEventRecord(a, stream));
    for (int i = 0; i < reps; ++i) fn();
    ck(hipEventRecord(b, stream)); ck(hipEventSynchronize(b));
    float time = 0;
    ck(hipEventElapsedTime(&time, a, b));
    ck(hipEventDestroy(a)); ck(hipEventDestroy(b));
    return time / reps;
}

template <bool Q2, int TG, int WARPS> void launch(int most, const W18* const* w, const Q81* q, const int* offsets,
                                                float* out, hipStream_t stream) {
    const dim3 grid((N + 16*WARPS - 1) / (16*WARPS), (most + 16*TG - 1) / (16*TG), E);
    group_down<Q2,TG,WARPS><<<grid, 32*WARPS, 0, stream>>>(w, q, offsets, out);
    ck(hipGetLastError());
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: pilot-p2-wmma MODEL.gguf");
    ck(hipFree(nullptr));
    strata::GgufFile g(argv[1]);
    Mmq mmq;
    for (const int type : {42, 20}) {
        const auto iter = std::find_if(g.tensors().begin(), g.tensors().end(), [=](const auto& t) {
            return t.type == uint32_t(type) && t.name.ends_with(".ffn_down_exps.weight") && t.shape.size() == 3 &&
                   t.shape[0] == K && t.shape[1] == N && t.shape[2] >= E;
        });
        if (iter == g.tensors().end()) throw std::runtime_error("missing expected Inkling weight");
        const size_t stride = sizeof(W18) * N * (type == 42 ? Q/2 : Q);
        const uint8_t* src = g.tensor_data(*iter);
        uint8_t* gd = device(stride * E, src, 256);
        const auto page = uintptr_t(sysconf(_SC_PAGESIZE));
        const auto start = reinterpret_cast<uintptr_t>(src) & ~(page - 1);
        const auto span = (reinterpret_cast<uintptr_t>(src + stride * E) + page - 1 - start) & ~(page - 1);
        void* const backing = reinterpret_cast<void*>(start);
        void* host_device = nullptr;
        ck(hipHostRegister(backing, span, hipHostRegisterReadOnly | hipHostRegisterMapped));
        ck(hipHostGetDevicePointer(&host_device, backing, 0));
        const auto pointers = [&](const uint8_t* base) {
            std::vector<const W18*> v(E);
            for (int i = 0; i < E; ++i) v[i] = reinterpret_cast<const W18*>(base + stride * i);
            return device(v.size(), v.data());
        };
        auto* gptr = pointers(gd);
        auto* hptr = pointers(static_cast<const uint8_t*>(host_device) + (reinterpret_cast<uintptr_t>(src) - start));
        std::cout << iter->name << " type=" << type << ' ' << E << " experts\n";
        std::mt19937 rng(17);
        for (int workload : {1, 2, 4, 8, 16, 32, 64, 128, -1}) {
            std::vector<int> b(E + 1);
            int most = 0;
            for (int i = 0; i < E; ++i) {
                const int n = workload == -1 ? (i < 3 ? 250 - i*40 : 6 + (i*23) % 70) : workload;
                b[i + 1] = b[i] + n;
                most = std::max(most, n);
            }
            const int rows = b.back();
            std::vector<int> iota(rows); std::iota(iota.begin(), iota.end(), 0);
            std::vector<float> x(size_t(rows) * K);
            std::normal_distribution<float> norm(0.f, 0.1f);
            for (float& f : x) f = norm(rng);
            auto* in = device(x.size(), x.data()); auto* db = device(b.size(), b.data());
            auto* ids = device(iota.size(), iota.data()); auto* q = device<Q81>(size_t(rows) * Q);
            auto* xq = device<uint8_t>(Mmq::q8_bytes(rows, K));
            auto* out = device<float>(size_t(rows) * N);
            std::vector<float> base(size_t(rows) * N), got(base.size());
            hipStream_t stream = nullptr; ck(hipStreamCreate(&stream));
            const auto native_quant = [&] { sk::native_quantize_q8_1(in, q, rows * K, 1, stream); };
            const auto mmq_quant = [&] { Mmq::quantize(in, nullptr, xq, type, K, K, rows, stream); };
            const auto grouped = [&] { mmq.mul(gd, type, N, K, stride, E, xq, db, ids, rows, most, out, N, stream); };
            native_quant(); mmq_quant(); grouped(); ck(hipStreamSynchronize(stream));
            ck(hipMemcpy(base.data(), out, base.size() * sizeof(float), hipMemcpyDeviceToHost));
            std::cout << "n=" << workload << " total=" << rows << " max=" << most << " mmq_ms=" << ms(stream, grouped);
            if (most <= 16) {
                const auto mv = [&] {
                    for (int i = 0; i < E; ++i)
                        for (int j = b[i]; j < b[i+1]; j += 8)
                            sk::native_mmvq(type, gd + stride*i, q + Q*j, out + N*j, K, N, std::min(8,b[i+1]-j), stream);
                };
                std::cout << " mv_ms=" << ms(stream, mv);
            }
            const auto probe = [&]<int TG, int W>(const char* label, const W18* const* p) {
                const auto run = [&] {
                    if (type == 42) launch<true,TG,W>(most,p,q,db,out,stream);
                    else launch<false,TG,W>(most,p,q,db,out,stream);
                };
                const float t = ms(stream,run);
                ck(hipMemcpy(got.data(), out, got.size() * sizeof(float), hipMemcpyDeviceToHost));
                double sq = 0, norm = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const double d = double(got[i]) - base[i]; sq += d*d; norm += double(base[i])*base[i];
                }
                std::cout << ' ' << label << '=' << t << '(' << std::sqrt(sq/norm) << ')';
            };
            probe.template operator()<1,4>("tg1",gptr);
            probe.template operator()<2,4>("tg2",gptr);
            probe.template operator()<4,4>("tg4",gptr);
            probe.template operator()<2,2>("tg2_wg64",gptr);
            probe.template operator()<2,4>("tg2_uma",hptr);
            std::cout << " quant_mmq=" << ms(stream,mmq_quant) << " quant_native=" << ms(stream,native_quant) << '\n';
            ck(hipStreamDestroy(stream));
            for (void* p : {(void*) in, (void*) db, (void*) ids, (void*) q, (void*) xq, (void*) out}) ck(hipFree(p));
        }
        ck(hipFree(gptr)); ck(hipFree(hptr)); ck(hipHostUnregister(backing)); ck(hipFree(gd));
    }
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
