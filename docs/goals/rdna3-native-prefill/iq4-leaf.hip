// Phoenix experiment: exact K32 WMMA with register-fed fragments and compact routing.
// Build with run-iq4-leaf.sh. This is not a production kernel.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "mmq.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define H(call) do { auto status = (call); if (status != hipSuccess) { \
    std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(status)); \
    std::exit(1); } } while (0)
using i4 = int __attribute__((ext_vector_type(4)));
using i8 = int __attribute__((ext_vector_type(8)));
struct Iq { uint16_t scale, q[8]; };
struct alignas(16) Q8 { float d[4]; i4 q[8]; };
struct alignas(16) Pack { i4 lo, hi; float scale; };
static_assert(sizeof(Iq) == 18 && sizeof(Q8) == 144 && sizeof(Pack) == 48);

__device__ uint32_t perm(uint32_t a, uint32_t b, uint32_t s) {
    return __builtin_amdgcn_perm(a, b, s);
}
__device__ uint32_t lookup(uint32_t u) {
    const uint32_t lo = perm(0xf6eaddcf, 0xbfad9881, u & 0x07070707);
    const uint32_t hi = perm(0x71594535, 0x26190d01, u & 0x07070707);
    return perm(hi, lo, 0x03020100 | ((u & 0x08080808) >> 1));
}
__device__ Pack unpack(Iq raw) {
    Pack p;
    p.scale = __half2float(__ushort_as_half(raw.scale));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = uint32_t(raw.q[2*j]) | (uint32_t(raw.q[2*j+1]) << 16);
        p.lo[j] = lookup(u & 0x0f0f0f0f);
        p.hi[j] = lookup((u >> 4) & 0x0f0f0f0f);
    }
    return p;
}
__global__ void prepack(const Iq* w, Pack* p, int blocks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < blocks) p[i] = unpack(w[i]);
}
__device__ i8 dot32(i4 a0, i4 a1, i4 b0, i4 b1) {
    i8 v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, i8{}, true);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, v, true);
}

// One CTA takes up to four adjacent N wave tiles for one compact token tile.
// A is activations, B is weights: each lane owns one output feature and eight tokens.
template<int MT, int NT, bool Packed>
__global__ void register_iq4(const void* weights, const Q8* xq, const int2* tiles,
                            const int* bounds, const int* ids, float* out, int total, int N, int KB) {
    int lane = threadIdx.x & 31, l16 = lane & 15, hi = lane / 16;
    int feature = (blockIdx.x * 4 + threadIdx.x / 32) * (16 * NT);
    if (feature >= N) return;
    const int2 tile = tiles[blockIdx.y];
    int token0 = tile.y, end = bounds[tile.x + 1];
    size_t expert = size_t(tile.x) * N * KB;
    float acc[MT][NT][8] = {};
    for (int k = 0; k < KB; ++k) {
        Pack w[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            size_t i = expert + size_t(feature + 16 * n + l16) * KB + k;
            if constexpr (Packed) w[n] = static_cast<const Pack*>(weights)[i];
            else w[n] = unpack(static_cast<const Iq*>(weights)[i]);
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            int token = min(token0 + 16 * t + l16, end - 1);
            const Q8& q = xq[(k / 4) * total + token];
            const float dx = q.d[k % 4];
            const i4 a0 = q.q[2 * (k % 4)], a1 = q.q[2 * (k % 4) + 1];
            float scale[8];
#pragma unroll
            for (int v = 0; v < 8; ++v) scale[v] = __shfl(dx, 2 * v + hi);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const i8 dots = dot32(a0, a1, w[n].lo, w[n].hi);
#pragma unroll
                for (int v = 0; v < 8; ++v)
                    acc[t][n][v] = fmaf(float(dots[v]) * w[n].scale, scale[v], acc[t][n][v]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            int token = token0 + 16 * t + 2 * v + hi;
            if (token < end) {
                auto* y = out + size_t(ids[token]) * N + feature + l16;
#pragma unroll
                for (int n = 0; n < NT; ++n) y[16*n] = acc[t][n][v];
            }
        }
}

// Reuse a decoded weight fragment across token waves, and stage activation scales
// once. ST selects how many exact K32 steps are published at each barrier.
template<int MT, int NT, int ST>
__global__ void lds_iq4(const Iq* weights, const Q8* xq, const int2* tiles,
                       const int* bounds, const int* ids, float* out, int total, int N, int KB) {
    constexpr int M = 32 * MT, F = 32 * NT;
    __shared__ Pack weight[ST][F];
    struct alignas(16) Activation { i4 lo, hi; float scale; };
    __shared__ Activation activation[ST][M];
    int tid = threadIdx.x, wave = tid / 32, lane = tid & 31, l16 = lane & 15, hi = lane / 16;
    const int f0 = blockIdx.x * F, wf = (wave & 1) * 16 * NT, wt = (wave >> 1) * 16 * MT;
    const int2 tile = tiles[blockIdx.y];
    const int token0 = tile.y, end = bounds[tile.x + 1];
    const Iq* expert = weights + size_t(tile.x) * N * KB;
    float acc[MT][NT][8] = {};
    for (int k = 0; k < KB; k += ST) {
#pragma unroll
        for (int t = 0; t < (ST * (F + M) + 127) / 128; ++t) {
            int i = tid + 128 * t;
            if (i < ST * (F + M)) {
                int sk = i / (F + M), r = i % (F + M), bk = k + sk;
                if (r < F) weight[sk][r] = unpack(expert[size_t(f0 + r) * KB + bk]);
                else {
                    int row = r - F, token = min(token0 + row, end - 1);
                    const Q8& q = xq[(bk / 4) * total + token];
                    activation[sk][row] = {q.q[2 * (bk % 4)], q.q[2 * (bk % 4) + 1], q.d[bk % 4]};
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int sk = 0; sk < ST; ++sk) {
            Pack w[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) w[n] = weight[sk][wf + 16 * n + l16];
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int m = wt + 16 * t;
                const Activation a = activation[sk][m + l16];
                float scales[8];
#pragma unroll
                for (int v = 0; v < 8; ++v) scales[v] = activation[sk][m + 2 * v + hi].scale;
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    auto d = dot32(a.lo, a.hi, w[n].lo, w[n].hi);
#pragma unroll
                    for (int v = 0; v < 8; ++v)
                        acc[t][n][v] = fmaf(float(d[v]) * w[n].scale, scales[v], acc[t][n][v]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            int token = token0 + wt + 16 * t + 2 * v + hi;
            if (token < end) {
                auto* y = out + size_t(ids[token]) * N + f0 + wf + l16;
#pragma unroll
                for (int n = 0; n < NT; ++n) y[16*n] = acc[t][n][v];
            }
        }
}

template<class T> T* alloc(size_t n) { T* p; H(hipMalloc(&p, n*sizeof(T))); return p; }
template<class T> void upload(T* p, const std::vector<T>& src) {
    H(hipMemcpy(p, src.data(), src.size()*sizeof(T), hipMemcpyHostToDevice));
}

struct Shape { int capture, experts, K, N, total, most, hint; std::vector<int> counts; };
std::vector<Shape> shapes(const char* trace) {
    std::vector<Shape> out;
    std::ifstream in(trace);
    std::string line;
    int capture = 0;
    while (std::getline(in, line)) {
        if (line.rfind("RECON_MMQ ", 0) != 0) continue;
        std::istringstream row(line);
        std::string tag;
        int type, routed;
        Shape s{};
        s.capture = ++capture;
        if (!(row >> tag >> type >> s.N >> s.K >> s.experts >> s.total >> s.most >> s.hint >> routed)) std::exit(2);
        if (type != 20 || s.K != 1152 || s.N != 2304 || !routed) continue;
        int k;
        while (row >> k) s.counts.push_back(k);
        if (int(s.counts.size()) != s.experts) std::exit(2);
        out.push_back(s);
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    const int K = 1152, N = 2304, KB = K/32, type = 20;
    const size_t expert_bytes = size_t(N)*KB*sizeof(Iq);
    std::ifstream model(argv[1], std::ios::binary);
    model.seekg(std::stoull(argv[2]));
    const auto captured = shapes(argv[3]);
    if (captured.empty()) return 2;
    std::vector<Iq> raw(size_t(128)*N*KB);
    if (!model.read(reinterpret_cast<char*>(raw.data()), raw.size()*sizeof(Iq))) return 3;
    hipStream_t stream;
    hipEvent_t a, b;
    H(hipStreamCreate(&stream)); H(hipEventCreate(&a)); H(hipEventCreate(&b));
    strata::poly::Mmq stock;
    auto measure = [&](auto fn) {
        for (int i = 0; i < 2; ++i) fn();
        H(hipStreamSynchronize(stream));
        std::vector<float> ms(7);
        for (float& x : ms) {
            H(hipEventRecord(a, stream)); fn(); H(hipEventRecord(b, stream));
            H(hipEventSynchronize(b)); H(hipEventElapsedTime(&x, a, b));
        }
        std::sort(ms.begin(), ms.end());
        return ms[3];
    };
    for (const auto& s : captured) {
        const int from = std::atoi(argv[4]), to = std::atoi(argv[5]);
        if ((from && s.capture < from) || (to && s.capture > to)) continue;
        std::vector<int> bounds(1, 0), ids(s.total + 128, 0);
        for (int n : s.counts) bounds.push_back(bounds.back() + n);
        for (int i = 0; i < s.total; ++i) ids[i] = s.total - 1 - i;
        auto* db = alloc<int>(bounds.size()); upload(db, bounds);
        auto* di = alloc<int>(ids.size()); upload(di, ids);
        std::vector<float> x(size_t(s.total)*K);
        uint32_t rng = 1347;
        for (float& v : x) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; v = int(rng & 65535) / 32768.f - 1.f; }
        auto* dx = alloc<float>(x.size()); upload(dx, x);
        auto* q = alloc<char>(strata::poly::Mmq::q8_bytes(s.total, K));
        strata::poly::Mmq::quantize(dx, nullptr, q, type, K, K, s.total, stream);
        H(hipStreamSynchronize(stream)); H(hipFree(dx));
        auto* w = alloc<Iq>(size_t(s.experts)*N*KB + 256);
        H(hipMemset(w, 0, (size_t(s.experts)*N*KB+256)*sizeof(Iq)));
        H(hipMemcpy(w, raw.data(), s.experts * expert_bytes, hipMemcpyHostToDevice));
        // Keep decode-time memory inside the guard budget on full 112-expert captures.
        Pack* wp = s.experts <= 32 ? alloc<Pack>(size_t(s.experts)*N*KB) : nullptr;
        float prep = 0;
        if (wp) prep = measure([&] { int blocks = s.experts*N*KB;
            hipLaunchKernelGGL(prepack, dim3((blocks+255)/256), dim3(256), 0, stream, w, wp, blocks);
            H(hipGetLastError()); });
        size_t elements = size_t(s.total)*N;
        auto* y = alloc<float>(elements); auto* z = alloc<float>(elements);
        H(hipMemset(y, 0, elements*4));
        float ref = measure([&] { stock.mul(w, type, N, K, expert_bytes, s.experts, q, db, di, s.total, s.most,
                                           y, N, stream, s.hint); });
        std::vector<float> refy(elements), testy(elements);
        H(hipMemcpy(refy.data(), y, elements*4, hipMemcpyDeviceToHost));
        auto check = [&] {
            H(hipMemcpy(testy.data(), z, elements*4, hipMemcpyDeviceToHost));
            size_t mismatch = 0; double err = 0, norm = 0;
            for (size_t i = 0; i < elements; ++i) {
                mismatch += std::memcmp(&refy[i], &testy[i], 4) != 0;
                double d = double(refy[i]) - testy[i]; err += d*d; norm += double(refy[i])*refy[i];
            }
            return std::pair{mismatch, std::sqrt(err/norm)};
        };
        auto test = [&]<int MT, int NT, bool Packed>() {
            if (Packed && !wp) return;
            std::vector<int2> tiles;
            for (int e = 0; e < s.experts; ++e) for (int i = bounds[e]; i < bounds[e+1]; i += 16*MT) tiles.push_back({e, i});
            auto* dt = alloc<int2>(tiles.size()); upload(dt, tiles);
            H(hipMemset(z, 0, elements*4));
            float ms = measure([&] {
                hipLaunchKernelGGL((register_iq4<MT, NT, Packed>), dim3((N+64*NT-1)/(64*NT), tiles.size()), dim3(128), 0, stream,
                    Packed ? static_cast<const void*>(wp) : static_cast<const void*>(w), reinterpret_cast<const Q8*>(q),
                    dt, db, di, z, s.total, N, KB);
                H(hipGetLastError());
            });
            auto [mismatch, error] = check();
            std::printf("capture=%d I=%d J=%d E=%d rows=%d/%d most=%d hint=%d compact=%zu stock=%.4f kernel=%.4f unpack=%.4f "
                        "prepacked=%d speedup=%.3f mismatched=%zu relrms=%g\n", s.capture, 16*NT, 16*MT, s.experts,
                        bounds.back(), s.total, s.most, s.hint, tiles.size(), ref, ms, prep, Packed, ref/ms, mismatch, error);
            std::fflush(stdout);
            H(hipFree(dt));
        };
        test.template operator()<1, 2, false>(); test.template operator()<2, 2, false>();
        test.template operator()<1, 3, false>(); test.template operator()<2, 3, false>();
        test.template operator()<1, 2, true>(); test.template operator()<2, 2, true>();
        test.template operator()<1, 3, true>(); test.template operator()<2, 3, true>();
        auto shared = [&]<int MT, int NT, int ST>() {
            std::vector<int2> tiles;
            for (int e = 0; e < s.experts; ++e) for (int i = bounds[e]; i < bounds[e+1]; i += 32*MT) tiles.push_back({e, i});
            auto* dt = alloc<int2>(tiles.size()); upload(dt, tiles);
            H(hipMemset(z, 0, elements*4));
            float ms = measure([&] {
                hipLaunchKernelGGL((lds_iq4<MT, NT, ST>), dim3(N/(32*NT), tiles.size()), dim3(128), 0, stream,
                    w, reinterpret_cast<const Q8*>(q), dt, db, di, z, s.total, N, KB);
                H(hipGetLastError());
            });
            auto [mismatch, error] = check();
            std::printf("capture=%d LDS I=%d J=%d Kstage=%d compact=%zu stock=%.4f kernel=%.4f speedup=%.3f mismatched=%zu relrms=%g\n",
                        s.capture, 32*NT, 32*MT, 32*ST, tiles.size(), ref, ms, ref/ms, mismatch, error);
            std::fflush(stdout);
            H(hipFree(dt));
        };
        shared.template operator()<1, 2, 2>(); shared.template operator()<2, 2, 2>();
        shared.template operator()<2, 2, 4>(); shared.template operator()<2, 3, 4>();
        H(hipFree(y)); H(hipFree(z)); H(hipFree(q)); H(hipFree(db)); H(hipFree(di)); H(hipFree(w));
        if (wp) H(hipFree(wp));
    }
}
