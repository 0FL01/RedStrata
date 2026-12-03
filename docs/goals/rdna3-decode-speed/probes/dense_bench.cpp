// Dense MMVQ leaf (gfx1103): native_mmvq(type, W) on real GGUF bytes, one activation column.
// cold: rotate over K copies so nothing stays in L2; hot: the first R rows repeated (L2-resident).
// load-only references on the same bytes: rows (1 wave/row, 16B lanes) and flat streaming.
// usage: dense_bench GGUF OFFSET TYPE N_IN N_OUT [copies] [hot_rows]
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <type_traits>
#include <random>
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"
using namespace strata::kernels;
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("err %s line %d\n",hipGetErrorString(e),__LINE__); exit(1);}}while(0)
__global__ void __launch_bounds__(256) load_flat(const uint4* w, size_t n, unsigned* sink) {
  unsigned acc = 0; for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) { uint4 v = w[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}
__global__ void __launch_bounds__(256) load_rows16(const char* w, size_t rb, int n_out, unsigned* sink) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32; if (row >= n_out) return;
  const char* r = w + (size_t) row * rb; unsigned acc = 0;
  for (int i = lane; i < (int) (rb / 16); i += 32) { uint4 v; __builtin_memcpy(&v, r + 16 * i, 16); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}

#include "strata/kernels/dp4a.hpp"
struct Q81Block { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ float wsum32(float v) {
#define STRATA_RDNA3_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_RDNA3_DPP(v, 0x161); v += STRATA_RDNA3_DPP(v, 0x162); v += STRATA_RDNA3_DPP(v, 0x164); v += STRATA_RDNA3_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_RDNA3_DPP
    return v;
}
__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}
template<int FMT> struct KB; template<> struct KB<12> { static constexpr int B = 144; }; template<> struct KB<13> { static constexpr int B = 176; }; template<> struct KB<23> { static constexpr int B = 136; };
// kq_kernel<FMT,1,4,false> with the same per-lane math; loads: wave-uniform row (readfirstlane) so the shared
// scale/d words come through the scalar cache, and each lane's 8-byte quant pairs in one 64-bit load.
template<int FMT>
__launch_bounds__(256) __global__ void kq2(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    constexpr int BB = KB<FMT>::B;
    const int lane = int(threadIdx.x) & 31;
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5));
    if (row >= n_out) return;
    const int nsb = n_in / 256;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc = 0.0f;
    const uint8_t* wr = w + std::size_t(row) * nsb * BB;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + std::size_t(sb) * BB;
        int w0, w1; float f1, f2 = 0.0f;
        if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint2 q = *reinterpret_cast<const uint2*>(b + 8 + 16 * j + (l0 & 15));
            w0 = int(iq4_lut4((q.x >> hl) & 0x0f0f0f0fu)); w1 = int(iq4_lut4((q.y >> hl) & 0x0f0f0f0fu));
            const uint32_t hd = *reinterpret_cast<const uint32_t*>(b);        // d (low half) and scales_h (high half), uniform
            const uint32_t sl = *reinterpret_cast<const uint32_t*>(b + 4);    // scales_l bytes 0..3, uniform
            const uint32_t sh = hd >> 16;
            const int ls = ((int((sl >> (8 * (j / 2))) & 0xffu) >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(&hd)) * float(ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            const uint2 q = *reinterpret_cast<const uint2*>(b + qo);
            uint32_t v0 = (q.x >> ns) & 0x0f0f0f0fu, v1 = (q.y >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                const uint2 h = *reinterpret_cast<const uint2*>(b + 16 + l0);
                v0 |= ((h.x >> j) & 0x01010101u) << 4; v1 |= ((h.y >> j) & 0x01010101u) << 4;
            }
            w0 = int(v0); w1 = int(v1);
            const uint4 hs = *reinterpret_cast<const uint4*>(b);   // dm, s0, s1, s2: uniform
            const uint32_t s0 = hs.y, s1 = hs.z, s2 = hs.w;
            auto sb8 = [&](int k) -> int { const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2); return int((wd >> (8 * (k & 3))) & 0xffu); };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&hs.x));
            f1 = dm.x * float(sc); f2 = dm.y * float(m);
        }
        const Q81Block* xb8 = x + sb * 8 + j;
        const int* qq = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
        const int a = qq[0], bb = qq[1]; const float d8 = __low2float(xb8->ds);
        const int s1 = STRATA_DP4A(w1, bb, STRATA_DP4A(w0, a, 0));
        if constexpr (FMT == 23) acc = fmaf(d8 * f1, float(s1), acc);
        else { const int sum8 = STRATA_DP4A(0x01010101, bb, STRATA_DP4A(0x01010101, a, 0)); acc = fmaf(d8, f1 * float(s1) - f2 * float(sum8), acc); }
    }
    const float v = wsum32(acc);
    if (lane == 0) y[row] = v;
}

__global__ void prep_head_x(const Q81Block* x, int4* packed, int count) {
    const int i = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (i >= count) return;
    const auto& b = x[i / 4];
    const int* q = reinterpret_cast<const int*>(b.qs) + 2 * (i & 3);
    const int a = q[0], c = q[1];
    const int sum = STRATA_DP4A(0x01010101, c, STRATA_DP4A(0x01010101, a, 0));
    packed[i] = make_int4(a, c, __float_as_int(__low2float(b.ds)), sum);
}
// Q5_K head: Uniform weight loads + the packed activation (a, b, d8, sum8) of prepare_q5_head_x: one 16-byte load.
__launch_bounds__(256) __global__ void kq2head(const uint8_t* __restrict__ w, const int4* __restrict__ xp, float* __restrict__ y, int n_in, int n_out) {
    constexpr int BB = 176;
    const int lane = int(threadIdx.x) & 31;
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5));
    if (row >= n_out) return;
    const int nsb = n_in / 256, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc = 0.0f;
    const uint8_t* wr = w + std::size_t(row) * nsb * BB;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + std::size_t(sb) * BB;
        const int qo = 48 + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
        const uint2 q = *reinterpret_cast<const uint2*>(b + qo);
        const uint2 h = *reinterpret_cast<const uint2*>(b + 16 + l0);
        const uint32_t v0 = ((q.x >> ns) & 0x0f0f0f0fu) | (((h.x >> j) & 0x01010101u) << 4);
        const uint32_t v1 = ((q.y >> ns) & 0x0f0f0f0fu) | (((h.y >> j) & 0x01010101u) << 4);
        const uint4 hs = *reinterpret_cast<const uint4*>(b);
        auto sb8 = [&](int k) -> int { const uint32_t wd = k < 4 ? hs.y : (k < 8 ? hs.z : hs.w); return int((wd >> (8 * (k & 3))) & 0xffu); };
        int sc, m;
        if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
        else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&hs.x));
        const float f1 = dm.x * float(sc), f2 = dm.y * float(m);
        const int4 xq = xp[(std::size_t(sb) * 8 + j) * 4 + (lane & 3)];
        (void) xs;
        const int s1 = STRATA_DP4A(int(v1), xq.y, STRATA_DP4A(int(v0), xq.x, 0));
        acc = fmaf(__int_as_float(xq.z), f1 * float(s1) - f2 * float(xq.w), acc);
    }
    const float v = wsum32(acc);
    if (lane == 0) y[row] = v;
}

// Q5_K: each wave reads its whole row (nsb*176 bytes) with 16-byte coalesced loads into a wave-private LDS slice,
// then the Uniform per-lane math reads the same bytes from LDS. No block barrier: a wave's LDS ops are in order.
template<int FMT, int NSB>
__launch_bounds__(256) __global__ void kq3(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_out) {
    constexpr int BB = KB<FMT>::B, RB = NSB * BB;
    using U = std::conditional_t<RB % 16 == 0, uint4, uint2>;   // IQ4_XS rows (1224 B) are only 8-byte aligned
    constexpr int RU = RB / int(sizeof(U));
    static_assert(RB % sizeof(U) == 0);
    __shared__ uint4 lds[8][(RB + 63) / 64 * 4];
    const int lane = int(threadIdx.x) & 31, wv = int(threadIdx.x) >> 5;
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x) * 8 + wv);
    if (row >= n_out) return;
    const U* src = reinterpret_cast<const U*>(w + std::size_t(row) * RB);
    U* dst = reinterpret_cast<U*>(lds[wv]);
#pragma unroll
    for (int i = lane; i < RU; i += 32) dst[i] = src[i];
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_amdgcn_wave_barrier();
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(lds[wv]);
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc = 0.0f;
#pragma unroll
    for (int sb = 0; sb < NSB; ++sb) {
        const uint8_t* b = wr + sb * BB;
        int w0, w1; float f1, f2 = 0.0f;
        if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint2 q = *reinterpret_cast<const uint2*>(b + 8 + 16 * j + (l0 & 15));
            w0 = int(iq4_lut4((q.x >> hl) & 0x0f0f0f0fu)); w1 = int(iq4_lut4((q.y >> hl) & 0x0f0f0f0fu));
            const uint32_t hd = *reinterpret_cast<const uint32_t*>(b), sl = *reinterpret_cast<const uint32_t*>(b + 4);
            const uint32_t sh = hd >> 16;
            const int ls = ((int((sl >> (8 * (j / 2))) & 0xffu) >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(&hd)) * float(ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            const uint2 q = *reinterpret_cast<const uint2*>(b + qo);
            uint32_t v0 = (q.x >> ns) & 0x0f0f0f0fu, v1 = (q.y >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) { const uint2 h = *reinterpret_cast<const uint2*>(b + 16 + l0); v0 |= ((h.x >> j) & 0x01010101u) << 4; v1 |= ((h.y >> j) & 0x01010101u) << 4; }
            w0 = int(v0); w1 = int(v1);
            const uint4 hs = *reinterpret_cast<const uint4*>(b);
            auto sb8 = [&](int k) -> int { const uint32_t wd = k < 4 ? hs.y : (k < 8 ? hs.z : hs.w); return int((wd >> (8 * (k & 3))) & 0xffu); };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&hs.x));
            f1 = dm.x * float(sc); f2 = dm.y * float(m);
        }
        const Q81Block* xb8 = x + sb * 8 + j;
        const int* qq = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
        const int a = qq[0], bb = qq[1]; const float d8 = __low2float(xb8->ds);
        const int s1 = STRATA_DP4A(w1, bb, STRATA_DP4A(w0, a, 0));
        if constexpr (FMT == 23) acc = fmaf(d8 * f1, float(s1), acc);
        else { const int sum8 = STRATA_DP4A(0x01010101, bb, STRATA_DP4A(0x01010101, a, 0)); acc = fmaf(d8, f1 * float(s1) - f2 * float(sum8), acc); }
    }
    const float v = wsum32(acc);
    if (lane == 0) y[row] = v;
}

// Q6_K (q6k_kernel<1> math): each wave stages the 16-byte-aligned window that covers its 1890-byte row (rows are
// only 2-byte aligned) into its LDS slice, then reads the row at the window offset. Same bytes, same math.
__launch_bounds__(256) __global__ void q6k_staged(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_out) {
    constexpr int NSB = 9, RB = NSB * 210, WIN16 = (RB + 30) / 16 + 1;   // 120 uint4 covers any 2-aligned start
    __shared__ uint4 slices[8][WIN16];
    const int lane = int(threadIdx.x) & 31, wv = int(threadIdx.x) >> 5;
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x) * 8 + wv);
    if (row >= n_out) return;
    const uint8_t* rs = w + std::size_t(row) * RB;
    const uint8_t* a0 = reinterpret_cast<const uint8_t*>(reinterpret_cast<std::uintptr_t>(rs) & ~std::uintptr_t(15));
    const int off = int(rs - a0), n16 = (off + RB + 15) / 16;
    const uint4* src = reinterpret_cast<const uint4*>(a0);
    for (int i = lane; i < n16; i += 32) slices[wv][i] = src[i];
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_amdgcn_wave_barrier();
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(slices[wv]) + off;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l, qh_off = 128 + n * 32 + l, sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2, hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc = 0.0f;
#pragma unroll
    for (int sb = 0; sb < NSB; ++sb) {
        const uint8_t* b = wr + sb * 210;
        auto ld = [](const uint8_t* p) { uint32_t v; __builtin_memcpy(&v, p, 4); return v; };
        const uint32_t l0 = ld(b + ql_off), l1 = ld(b + ql_off + 4), h0 = ld(b + qh_off), h1 = ld(b + qh_off + 4);
        const int sc = int(static_cast<int8_t>(b[sc_off]));
        uint16_t dbits; __builtin_memcpy(&dbits, b + 208, 2);
        const float d = __half2float(*reinterpret_cast<const __half*>(&dbits));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = int((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = int((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * float(sc);
        const Q81Block* xb8 = x + sb * 8 + xb;
        const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
        int sm = STRATA_DP4A(w0, q[0], 0);
        sm = STRATA_DP4A(w1, q[1], sm);
        acc = fmaf(ds * __low2float(xb8->ds), float(sm), acc);
    }
    const float v = wsum32(acc);
    if (lane == 0) y[row] = v;
}
int main(int argc, char** argv) {
  const char* G = argv[1]; size_t off = strtoull(argv[2], 0, 10); int type = atoi(argv[3]), n_in = atoi(argv[4]), n_out = atoi(argv[5]);
  int copies = argc > 6 ? atoi(argv[6]) : 1; int hot_rows = argc > 7 ? atoi(argv[7]) : 512;
  const size_t bytes = native_mmvq_weight_bytes(type, n_in, n_out), rb = bytes / n_out;
  int fd = open(G, O_RDONLY); size_t mo = off & ~size_t(4095); char* m = (char*) mmap(0, bytes + off - mo, PROT_READ, MAP_SHARED, fd, mo);
  std::vector<char*> W(copies); for (auto& w : W) { CK(hipMalloc(&w, bytes + 4096)); CK(hipMemcpy(w, m + off - mo, bytes, hipMemcpyHostToDevice)); }
  hipStream_t st; CK(hipStreamCreate(&st));
  float* xf; CK(hipMalloc(&xf, 4 * n_in)); std::vector<float> hx(n_in); std::mt19937 rng(5); std::normal_distribution<float> nd; for (auto& v : hx) v = nd(rng);
  CK(hipMemcpy(xf, hx.data(), 4 * n_in, hipMemcpyHostToDevice)); void* xq; CK(hipMalloc(&xq, n_in / 32 * 36)); quantize_q8_1_rows(xf, 1, n_in, xq, st);
  float* y; CK(hipMalloc(&y, 4 * (size_t) n_out)); unsigned* sink; CK(hipMalloc(&sink, 4));
  hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
  auto timeit = [&](const char* name, double nbytes, int iters, auto fn) {
    auto t0 = std::chrono::steady_clock::now(); while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1200)) { for (int i = 0; i < 20; ++i) fn(i); CK(hipStreamSynchronize(st)); }
    CK(hipEventRecord(a, st)); for (int i = 0; i < iters; ++i) fn(i); CK(hipEventRecord(b, st)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b)); const double us = ms * 1000 / iters; printf("%-12s type=%2d %5dx%-6d %9.1f us %7.2f GB/s\n", name, type, n_in, n_out, us, nbytes / us / 1e3); };
  const int it = bytes > (64u << 20) ? 20 : 400;
  timeit("stock_cold", bytes, it, [&](int i) { native_mmvq(type, W[i % copies], xq, y, n_in, n_out, 1, st); });
  timeit("stock_hot", rb * hot_rows, 2000, [&](int i) { native_mmvq(type, W[0], xq, y, n_in, hot_rows, 1, st); });
  if (type == 12 || type == 13 || type == 23) {
    float* y2; CK(hipMalloc(&y2, 4 * (size_t) n_out));
    auto k2 = [&](int i) { const dim3 g((n_out + 7) / 8);
      if (type == 12) hipLaunchKernelGGL(kq2<12>, g, dim3(256), 0, st, (const uint8_t*) W[i % copies], (const Q81Block*) xq, y2, n_in, n_out);
      else if (type == 13) hipLaunchKernelGGL(kq2<13>, g, dim3(256), 0, st, (const uint8_t*) W[i % copies], (const Q81Block*) xq, y2, n_in, n_out);
      else hipLaunchKernelGGL(kq2<23>, g, dim3(256), 0, st, (const uint8_t*) W[i % copies], (const Q81Block*) xq, y2, n_in, n_out); };
    native_mmvq(type, W[0], xq, y, n_in, n_out, 1, st); k2(0); CK(hipStreamSynchronize(st));
    std::vector<float> A(n_out), B(n_out); CK(hipMemcpy(A.data(), y, 4 * n_out, hipMemcpyDeviceToHost)); CK(hipMemcpy(B.data(), y2, 4 * n_out, hipMemcpyDeviceToHost));
    int bad = 0; for (int i = 0; i < n_out; ++i) bad += memcmp(&A[i], &B[i], 4) != 0; printf("kq2 parity: %d of %d differ\n", bad, n_out);
    timeit("kq2_cold", bytes, it, k2);
    timeit("stock_cold", bytes, it, [&](int i) { native_mmvq(type, W[i % copies], xq, y, n_in, n_out, 1, st); });
    timeit("kq2_cold", bytes, it, k2);
    if (n_in == 2304) {
      auto k3 = [&](int i) { if (type == 13) hipLaunchKernelGGL(HIP_KERNEL_NAME(kq3<13, 9>), dim3((n_out + 7) / 8), dim3(256), 0, st, (const uint8_t*) W[i % copies], (const Q81Block*) xq, y2, n_out); else if (type == 12) hipLaunchKernelGGL(HIP_KERNEL_NAME(kq3<12, 9>), dim3((n_out + 7) / 8), dim3(256), 0, st, (const uint8_t*) W[i % copies], (const Q81Block*) xq, y2, n_out); else hipLaunchKernelGGL(HIP_KERNEL_NAME(kq3<23, 9>), dim3((n_out + 7) / 8), dim3(256), 0, st, (const uint8_t*) W[i % copies], (const Q81Block*) xq, y2, n_out); };
      native_mmvq(type, W[0], xq, y, n_in, n_out, 1, st); k3(0); CK(hipStreamSynchronize(st));
      std::vector<float> A3(n_out), B3(n_out); CK(hipMemcpy(A3.data(), y, 4 * n_out, hipMemcpyDeviceToHost)); CK(hipMemcpy(B3.data(), y2, 4 * n_out, hipMemcpyDeviceToHost));
      int bad = 0; for (int i = 0; i < n_out; ++i) bad += memcmp(&A3[i], &B3[i], 4) != 0; printf("kq3 parity: %d of %d differ\n", bad, n_out);
      timeit("kq3_cold", bytes, it, k3); timeit("kq2_cold", bytes, it, k2); timeit("kq3_cold", bytes, it, k3);
    }
    if (type == 13 && n_out > 100000) {
      int4* xp; CK(hipMalloc(&xp, sizeof(int4) * (n_in / 32) * 4));
      auto kh = [&](int i) { hipLaunchKernelGGL(prep_head_x, dim3((n_in / 32 * 4 + 127) / 128), dim3(128), 0, st, (const Q81Block*) xq, xp, n_in / 32 * 4);
                             hipLaunchKernelGGL(kq2head, dim3((n_out + 7) / 8), dim3(256), 0, st, (const uint8_t*) W[i % copies], xp, y2, n_in, n_out); };
      native_mmvq(type, W[0], xq, y, n_in, n_out, 1, st); kh(0); CK(hipStreamSynchronize(st));
      std::vector<float> A2(n_out), B2(n_out); CK(hipMemcpy(A2.data(), y, 4 * n_out, hipMemcpyDeviceToHost)); CK(hipMemcpy(B2.data(), y2, 4 * n_out, hipMemcpyDeviceToHost));
      int bad = 0; for (int i = 0; i < n_out; ++i) bad += memcmp(&A2[i], &B2[i], 4) != 0; printf("kq2head parity: %d of %d differ\n", bad, n_out);
      timeit("kq2head_cold", bytes, it, kh); timeit("kq2_cold", bytes, it, k2);
    }
  }
  if (type == 14 && n_in == 2304) {
    float* y6; CK(hipMalloc(&y6, 4 * (size_t) n_out));
    auto k6 = [&](int i) { hipLaunchKernelGGL(q6k_staged, dim3((n_out + 7) / 8), dim3(256), 0, st, (const uint8_t*) W[i % copies], (const Q81Block*) xq, y6, n_out); };
    native_mmvq(type, W[0], xq, y, n_in, n_out, 1, st); k6(0); CK(hipStreamSynchronize(st));
    std::vector<float> A6(n_out), B6(n_out); CK(hipMemcpy(A6.data(), y, 4 * n_out, hipMemcpyDeviceToHost)); CK(hipMemcpy(B6.data(), y6, 4 * n_out, hipMemcpyDeviceToHost));
    int bad = 0; for (int i = 0; i < n_out; ++i) bad += memcmp(&A6[i], &B6[i], 4) != 0; printf("q6k_staged parity: %d of %d differ\n", bad, n_out);
    timeit("q6k_staged", bytes, it, k6); timeit("stock_cold", bytes, it, [&](int i) { native_mmvq(type, W[i % copies], xq, y, n_in, n_out, 1, st); }); timeit("q6k_staged", bytes, it, k6);
  }
  timeit("load_rows16", bytes, it, [&](int i) { hipLaunchKernelGGL(load_rows16, dim3((n_out + 7) / 8), dim3(256), 0, st, W[i % copies], rb, n_out, sink); });
  timeit("load_flat", bytes, it, [&](int i) { hipLaunchKernelGGL(load_flat, dim3(96), dim3(256), 0, st, (const uint4*) W[i % copies], bytes / 16, sink); });
  return 0;
}
