// L2 leaf: persistent streaming IQ4_NL down slots (1152 -> 2304, 8 experts) vs stock iq4nl_ragged_slots<1,4>.
// Exact contract kept: wave w of a 16-row group owns rows 4w..4w+3, lane l walks blocks k = l>>2 (+8), iqs = l&3,
// acc = fmaf(dw * d, float(dp4a(hi, b, dp4a(lo, a, 0))), acc), then wsum32. Only the byte source changes:
// a persistent block streams contiguous groups through double-buffered LDS with 16-byte coalesced loads.
// usage: stream_iq4nl GGUF OFFSET MODE(dev|map) ITERS [P...]
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/dp4a.hpp"
using namespace strata::kernels;
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("err %s line %d\n",hipGetErrorString(e),__LINE__); exit(1);}}while(0)

#include <fstream>
#include <sstream>
#include <string>
// ROUTES=file LAYER=n: replay captured W1 picks of one physical layer; R picks read the device copy, U picks the
// registered GGUF mapping (as resident and UMA experts in the engine). Returns launches as (expert, mapped) x 8.
static std::vector<std::vector<std::pair<int, bool>>> load_routes() {
    std::vector<std::vector<std::pair<int, bool>>> out;
    const char* f = getenv("ROUTES"); const char* l = getenv("LAYER"); if (!f || !l) return out;
    std::ifstream in(f); std::string line; const int layer = atoi(l);
    while (std::getline(in, line)) {
        std::istringstream is(line); std::string tag; long long pos; int visit, il; if (!(is >> tag >> pos >> visit >> il) || tag != "RT" || il != layer) continue;
        std::vector<std::pair<int, bool>> v; std::string r; bool cpu = false;
        while (is >> r) { if (r[0] == 'C') cpu = true; v.push_back({atoi(r.c_str() + 1), r[0] == 'U'}); }
        if (!cpu && v.size() == 8) out.push_back(v);
    }
    return out;
}
namespace v {
// verbatim from src/kernels/cuda/native_mmvq.cu (Q81Block, IQ4NLBlock, load_int_b2, rdna3_iq4nl::wsum32/lut4)
struct Q81Block { half2 ds; int8_t qs[32]; };
struct IQ4NLBlock { half d; uint8_t qs[16]; };
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}
__device__ __forceinline__ float wsum32(float v) {
#define STRATA_IQ4_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_IQ4_DPP(v, 0x161);
    v += STRATA_IQ4_DPP(v, 0x162);
    v += STRATA_IQ4_DPP(v, 0x164);
    v += STRATA_IQ4_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_IQ4_DPP
    return v;
}
__device__ __forceinline__ uint32_t lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel);
    const uint32_t hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}
constexpr int kNb = 36, kRowB = kNb * 18, kGroupRows = 16, kGroupB = kGroupRows * kRowB, kGroup16 = kGroupB / 16;  // 648 uint4
constexpr int kGroupsPerExpert = 2304 / kGroupRows;  // 144
constexpr int kPer = (kGroup16 + 127) / 128;          // 6 uint4 per thread
struct Slots8 { const uint8_t* w[8]; const Q81Block* x[8]; float* y[8]; };
template <bool Compute>
__global__ void __launch_bounds__(128) stream_down(Slots8 s, int groups_total, unsigned* sink) {
    __shared__ uint4 buf[2][kPer * 128];
    const int t = threadIdx.x, wv = t >> 5, lane = t & 31, iqs = lane & 3;
    const int g0 = int((long long) blockIdx.x * groups_total / gridDim.x), g1 = int((long long) (blockIdx.x + 1) * groups_total / gridDim.x);
    if (g0 >= g1) return;
    uint4 reg[kPer];
    auto load = [&](int g) {
        const uint4* src = reinterpret_cast<const uint4*>(s.w[g / kGroupsPerExpert] + size_t(g % kGroupsPerExpert) * kGroupB);
#pragma unroll
        for (int i = 0; i < kPer; ++i) { const int j = t + 128 * i; if (j < kGroup16) reg[i] = src[j]; }
    };
    auto store = [&](int b) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) { const int j = t + 128 * i; if (j < kGroup16) buf[b][j] = reg[i]; }
    };
    unsigned keep = 0;
    load(g0); store(0); __syncthreads();
    for (int g = g0; g < g1; ++g) {
        const int b = (g - g0) & 1;
        if (g + 1 < g1) load(g + 1);
        if constexpr (Compute) {
            const int e = g / kGroupsPerExpert, row = (g % kGroupsPerExpert) * kGroupRows + wv * 4;
            const auto* w = reinterpret_cast<const IQ4NLBlock*>(reinterpret_cast<const uint8_t*>(buf[b]) + size_t(wv * 4) * kRowB);
            const Q81Block* xx = s.x[e];
            float acc[4]{};
            for (int k = lane >> 2; k < kNb; k += 8) {
                int lo[4], hi[4]; float dw[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const auto& bb = w[r * kNb + k];
                    const uint32_t vv = static_cast<uint32_t>(load_int_b2(bb.qs, iqs));
                    lo[r] = static_cast<int>(lut4(vv & 0x0F0F0F0Fu));
                    hi[r] = static_cast<int>(lut4((vv >> 4) & 0x0F0F0F0Fu));
                    dw[r] = __half2float(bb.d);
                }
                const auto& x = xx[k];
                const int* q = reinterpret_cast<const int*>(x.qs);
                const int a = q[iqs], bq = q[iqs + 4];
                const float d = __low2float(x.ds);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sm = STRATA_DP4A(hi[r], bq, STRATA_DP4A(lo[r], a, 0));
                    acc[r] = fmaf(dw[r] * d, float(sm), acc[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) { const float sm = wsum32(acc[r]); if (lane == 0) s.y[e][row + r] = sm; }
        } else {
            const unsigned* l4 = reinterpret_cast<const unsigned*>(buf[b]);
            for (int i = t; i < kGroupB / 4; i += 128) keep ^= l4[i];
        }
        if (g + 1 < g1) { __syncthreads(); store(b ^ 1); }
        __syncthreads();
    }
    if (keep == 0x9e3779b9u) sink[0] = keep;
}

// The stock R4 math with Rows rows a wave and Waves waves a block (every row's lane order and tree unchanged).
template<int Rows, int Waves>
__global__ void __launch_bounds__(32 * Waves) geo_down(Slots8 s) {
    const int e = blockIdx.y, row = (int(blockIdx.x) * Waves + (int(threadIdx.x) >> 5)) * Rows, lane = int(threadIdx.x) & 31;
    const int iqs = lane & 3;
    const auto* w = reinterpret_cast<const IQ4NLBlock*>(s.w[e]) + size_t(row) * kNb;
    float acc[Rows]{};
    for (int k = lane >> 2; k < kNb; k += 8) {
        int lo[Rows], hi[Rows]; float dw[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto& b = w[r * kNb + k];
            const uint32_t vv = static_cast<uint32_t>(load_int_b2(b.qs, iqs));
            lo[r] = static_cast<int>(lut4(vv & 0x0F0F0F0Fu)); hi[r] = static_cast<int>(lut4((vv >> 4) & 0x0F0F0F0Fu)); dw[r] = __half2float(b.d);
        }
        const auto& x = s.x[e][k];
        const int* q = reinterpret_cast<const int*>(x.qs);
        const int a = q[iqs], bq = q[iqs + 4];
        const float d = __low2float(x.ds);
#pragma unroll
        for (int r = 0; r < Rows; ++r) { const int sm = STRATA_DP4A(hi[r], bq, STRATA_DP4A(lo[r], a, 0)); acc[r] = fmaf(dw[r] * d, float(sm), acc[r]); }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) { const float sm = wsum32(acc[r]); if (lane == 0) s.y[e][row + r] = sm; }
}

// Wave-level persistent stream for IQ4_NL down: each wave owns a contiguous run of 4-row groups (2592 bytes, 8-byte
// aligned), keeps the next group's bytes in registers while computing the current one from its own LDS slice, with the
// R4 per-row math (lane l: blocks l>>2 (+8), iqs l&3, fmaf, wsum32). No block barrier.
template<int Waves>
__global__ void __launch_bounds__(32 * Waves) wstream_down(Slots8 s, int groups_total) {
    constexpr int GR = 4, GB = GR * kRowB, GU = GB / 8, PER = (GU + 31) / 32;   // 324 uint2, 11 per lane
    __shared__ uint2 slice[Waves][PER * 32];
    const int lane = int(threadIdx.x) & 31, wv = int(threadIdx.x) >> 5, iqs = lane & 3;
    const int wid = int(blockIdx.x) * Waves + wv, nw = int(gridDim.x) * Waves;
    const int g0 = int((long long) wid * groups_total / nw), g1 = int((long long) (wid + 1) * groups_total / nw);
    if (g0 >= g1) return;
    constexpr int gpe = 2304 / GR;   // 576 groups an expert
    uint2 reg[PER];
    auto load = [&](int g) {
        const uint2* src = reinterpret_cast<const uint2*>(s.w[g / gpe] + size_t(g % gpe) * GB);
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int j = lane + 32 * i; if (j < GU) reg[i] = src[j]; }
    };
    load(g0);
    for (int g = g0; g < g1; ++g) {
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int j = lane + 32 * i; if (j < GU) slice[wv][j] = reg[i]; }
        __builtin_amdgcn_s_waitcnt(0);
        __builtin_amdgcn_wave_barrier();
        if (g + 1 < g1) load(g + 1);
        const int e = g / gpe, row = (g % gpe) * GR;
        const auto* w = reinterpret_cast<const IQ4NLBlock*>(slice[wv]);
        const Q81Block* xx = s.x[e];
        float acc[GR]{};
        for (int k = lane >> 2; k < kNb; k += 8) {
            int lo[GR], hi[GR]; float dw[GR];
#pragma unroll
            for (int r = 0; r < GR; ++r) {
                const auto& bb = w[r * kNb + k];
                const uint32_t vv = static_cast<uint32_t>(load_int_b2(bb.qs, iqs));
                lo[r] = static_cast<int>(lut4(vv & 0x0F0F0F0Fu)); hi[r] = static_cast<int>(lut4((vv >> 4) & 0x0F0F0F0Fu)); dw[r] = __half2float(bb.d);
            }
            const auto& x = xx[k];
            const int* q = reinterpret_cast<const int*>(x.qs);
            const int a = q[iqs], bq = q[iqs + 4];
            const float d = __low2float(x.ds);
#pragma unroll
            for (int r = 0; r < GR; ++r) { const int sm = STRATA_DP4A(hi[r], bq, STRATA_DP4A(lo[r], a, 0)); acc[r] = fmaf(dw[r] * d, float(sm), acc[r]); }
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) { const float sm = wsum32(acc[r]); if (lane == 0) s.y[e][row + r] = sm; }
        __builtin_amdgcn_wave_barrier();
    }
}
__global__ void __launch_bounds__(256) load_flat8(Slots8 s, size_t bytes, unsigned* sink) {
    const uint4* w = (const uint4*) s.w[blockIdx.y]; size_t n = bytes / 16; unsigned acc = 0;
    for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) { uint4 q = w[i]; acc ^= q.x ^ q.y ^ q.z ^ q.w; }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}
}  // namespace v

int main(int argc, char** argv) {
    const char* path = argv[1]; size_t off = strtoull(argv[2], 0, 10); bool map = !strcmp(argv[3], "map"); int iters = atoi(argv[4]);
    std::vector<int> Ps; for (int i = 5; i < argc; ++i) Ps.push_back(atoi(argv[i])); if (Ps.empty()) Ps = {12, 24, 48, 96, 144, 288};
    const size_t rb = v::kRowB, eb = rb * 2304, tb = eb * 128;
    int fd = open(path, O_RDONLY); size_t moff = off & ~size_t(4095), mlen = tb + (off - moff);
    char* m = (char*) mmap(0, mlen, PROT_READ, MAP_SHARED, fd, moff);
    uint8_t* base; uint8_t* mbase = nullptr;
    const auto routes = load_routes();
    if (map || !routes.empty()) { CK(hipHostRegister(m, mlen, hipHostRegisterMapped | hipHostRegisterReadOnly)); char* d; CK(hipHostGetDevicePointer((void**) &d, m, 0)); mbase = (uint8_t*) d + (off - moff); }
    if (map) base = mbase;
    else { CK(hipMalloc(&base, tb)); CK(hipMemcpy(base, m + (off - moff), tb, hipMemcpyHostToDevice)); }
    hipStream_t st; CK(hipStreamCreate(&st));
    float* xf; CK(hipMalloc(&xf, 4 * 1152 * 8)); std::vector<float> hx(1152 * 8); std::mt19937 rng(9); std::normal_distribution<float> nd;
    for (auto& q : hx) q = nd(rng); CK(hipMemcpy(xf, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    void* xq; CK(hipMalloc(&xq, 1152 / 32 * 36 * 8)); quantize_q8_1_rows(xf, 8, 1152, xq, st);
    float *y0, *y1; CK(hipMalloc(&y0, 4 * 2304 * 8)); CK(hipMalloc(&y1, 4 * 2304 * 8)); unsigned* sink; CK(hipMalloc(&sink, 4));
    std::vector<std::vector<int>> picks(iters); std::vector<int> all(128); for (int i = 0; i < 128; ++i) all[i] = i;
    std::vector<std::vector<char>> mapped(iters, std::vector<char>(8, map ? 1 : 0)); int nmap = 0;
    for (int it = 0; it < iters; ++it) {
        auto& p = picks[it];
        if (!routes.empty()) { const auto& r = routes[it % routes.size()]; p.clear(); for (int c = 0; c < 8; ++c) { p.push_back(r[c].first); mapped[it][c] = r[c].second; nmap += r[c].second; } }
        else { std::shuffle(all.begin(), all.end(), rng); p.assign(all.begin(), all.begin() + 8); }
    }
    if (!routes.empty()) printf("replaying %zu captured launches, %.1f%% of picks mapped\n", routes.size(), 100.0 * nmap / (iters * 8));
    auto wptr = [&](int it, int c) { return (mapped[it][c] ? mbase : base) + picks[it][c] * eb; };
    auto ms = [&](int it, float* y) { MmvqSlots s{}; for (int c = 0; c < 8; ++c) { s.w[c] = wptr(it, c); s.x[c] = (char*) xq + c * 1152 / 32 * 36; s.y[c] = y + c * 2304; } return s; };
    auto s8 = [&](int it, float* y) { v::Slots8 s{}; for (int c = 0; c < 8; ++c) { s.w[c] = wptr(it, c); s.x[c] = (const v::Q81Block*) ((char*) xq + c * 1152 / 32 * 36); s.y[c] = y + c * 2304; } return s; };
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto timeit = [&](const char* name, int p, auto fn) {
        auto t0 = std::chrono::steady_clock::now(); while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1200)) { for (int it = 0; it < 50; ++it) fn(it, y0); CK(hipStreamSynchronize(st)); }
        CK(hipEventRecord(e0, st)); for (int it = 0; it < iters; ++it) fn(it, y0); CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        float t; CK(hipEventElapsedTime(&t, e0, e1)); const double us = t * 1000 / iters;
        printf("%-14s P=%4d %s %8.1f us/launch %6.2f GB/s\n", name, p, map ? "map" : "dev", us, eb * 8.0 / us / 1e3); };
    timeit("stock_r4", 0, [&](int it, float* y) { native_mmvq_slots(20, ms(it, y), 8, 1152, 2304, st); });
    timeit("load_flat", 96, [&](int it, float* y) { hipLaunchKernelGGL(v::load_flat8, dim3(12, 8), dim3(256), 0, st, s8(it, y), eb, sink); });
    auto geo = [&](const char* name, auto kern, int rows, int waves) {
        for (int it = 0; it < 2; ++it) {
            native_mmvq_slots(20, ms(it, y0), 8, 1152, 2304, st);
            hipLaunchKernelGGL(kern, dim3(2304 / (rows * waves), 8), dim3(32 * waves), 0, st, s8(it, y1));
            CK(hipStreamSynchronize(st)); std::vector<float> a(2304 * 8), b(2304 * 8);
            CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
            if (memcmp(a.data(), b.data(), a.size() * 4)) printf("PARITY FAIL %s\n", name);
        }
        timeit(name, rows * 100 + waves, [&](int it, float* y) { hipLaunchKernelGGL(kern, dim3(2304 / (rows * waves), 8), dim3(32 * waves), 0, st, s8(it, y)); });
    };
    if (getenv("WSTREAM")) {
        for (int P : Ps) {
            auto ws = [&](int it, float* y) { hipLaunchKernelGGL(HIP_KERNEL_NAME(v::wstream_down<8>), dim3(P), dim3(256), 0, st, s8(it, y), 8 * 576); };
            for (int it = 0; it < 2; ++it) {
                native_mmvq_slots(20, ms(it, y0), 8, 1152, 2304, st); ws(it, y1); CK(hipStreamSynchronize(st));
                std::vector<float> a(2304 * 8), b(2304 * 8);
                CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
                if (memcmp(a.data(), b.data(), a.size() * 4)) printf("PARITY FAIL wstream P=%d\n", P);
            }
            timeit("wstream_w8", P, ws);
        }
        return 0;
    }
    if (getenv("GEO")) {
        geo("geo_r1w4", v::geo_down<1, 4>, 1, 4); geo("geo_r2w4", v::geo_down<2, 4>, 2, 4); geo("geo_r4w4", v::geo_down<4, 4>, 4, 4);
        geo("geo_r8w4", v::geo_down<8, 4>, 8, 4); geo("geo_r2w8", v::geo_down<2, 8>, 2, 8); geo("geo_r4w8", v::geo_down<4, 8>, 4, 8);
        geo("geo_r1w8", v::geo_down<1, 8>, 1, 8); geo("geo_r4w2", v::geo_down<4, 2>, 4, 2); geo("geo_r4w1", v::geo_down<4, 1>, 4, 1);
        timeit("stock_r4_again", 0, [&](int it, float* y) { native_mmvq_slots(20, ms(it, y), 8, 1152, 2304, st); });
        geo("geo_r2w4_again", v::geo_down<2, 4>, 2, 4); geo("geo_r4w4_again", v::geo_down<4, 4>, 4, 4);
        return 0;
    }
    for (int P : Ps) {
        // parity on two launches before timing
        for (int it = 0; it < 2; ++it) {
            native_mmvq_slots(20, ms(it, y0), 8, 1152, 2304, st);
            hipLaunchKernelGGL(v::stream_down<true>, dim3(P), dim3(128), 0, st, s8(it, y1), 8 * v::kGroupsPerExpert, sink);
            CK(hipStreamSynchronize(st)); std::vector<float> a(2304 * 8), b(2304 * 8);
            CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
            if (memcmp(a.data(), b.data(), a.size() * 4)) { int bad = 0; for (size_t i = 0; i < a.size(); ++i) bad += memcmp(&a[i], &b[i], 4) != 0; printf("PARITY FAIL P=%d: %d differ\n", P, bad); }
        }
        timeit("stream_load", P, [&](int it, float* y) { hipLaunchKernelGGL(v::stream_down<false>, dim3(P), dim3(128), 0, st, s8(it, y), 8 * v::kGroupsPerExpert, sink); });
        timeit("stream_exact", P, [&](int it, float* y) { hipLaunchKernelGGL(v::stream_down<true>, dim3(P), dim3(128), 0, st, s8(it, y), 8 * v::kGroupsPerExpert, sink); });
    }
    return 0;
}
