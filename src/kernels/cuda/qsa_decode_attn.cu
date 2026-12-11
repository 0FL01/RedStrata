// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/phoenix_exact.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/gfx_arch.hpp"
#if defined(STRATA_RDNA2_EXACT_PREFILL)
#include "ggml-rdna2.h"
#include "qsa_q8_pair_policy.hpp"
#include "strata/prefill/rdna2_exact.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


#if !defined(__HIPCC__)
// CUDA q8-v3 score reduce-scatter: the same butterfly pairs as twelve warp_sum calls
// with 16 shuffle exchanges instead of 60.
__device__ __forceinline__ float reduce12_scores(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}
#endif

#if defined(STRATA_PHOENIX_QSA_EXACT)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v);

// The qualified gfx1103 Q4_0 score path picks the high/low nibble by lane. The block is only 2-byte aligned.
__device__ __forceinline__ void q4_exact_load8(const QsaAttnPools& pools, long long row, int d0, float* out) {
    constexpr int row_bytes = (HD / QK4_0) * sizeof(block_q4_0);
    const auto* blk = reinterpret_cast<const block_q4_0*>(pools.k_q4 + row * row_bytes) + d0 / QK4_0;
    // Keep the stock half-to-FP32 conversion and FP32 products, including half subnormals.
    // The qualified optimizer otherwise folds the conversion into eight mixed-precision FMAs.
    float d;
    const uint32_t half_bits = blk->d;
    asm("v_cvt_f32_f16 %0, %1" : "=v"(d) : "v"(half_bits));
    uint32_t packed[2];
    __builtin_memcpy(packed, blk->qs + (d0 & 8), sizeof(packed));
    const int shift = (d0 & 16) >> 2;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t nibbles = (packed[w] >> shift) & 0x0f0f0f0fu;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float code = (float) ((nibbles >> (8 * j)) & 255u) - 8.f;
            out[4 * w + j] = __fmul_rn(code, d);
        }
    }
}

__device__ __forceinline__ float q4_exact_dot(const float (&k)[8], float4 qa, float4 qb) {
    // The qualified LLVM 24 stock chunk rounds product 1 first on all eight heads.
    float sum = __fmaf_rn(k[0], qa.x, __fmul_rn(k[1], qa.y));
    sum = __fmaf_rn(k[2], qa.z, sum);
    sum = __fmaf_rn(k[3], qa.w, sum);
    sum = __fmaf_rn(k[4], qb.x, sum);
    sum = __fmaf_rn(k[5], qb.y, sum);
    sum = __fmaf_rn(k[6], qb.z, sum);
    return __fmaf_rn(k[7], qb.w, sum);
}
#endif

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)
template <int KV_MODE, bool LANE_CELL, bool Q4_EXACT = false, bool NOMASK = false>
__device__ __forceinline__ void attn_chunk_body(const float* __restrict__ q, QsaAttnPools p,
                                                const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* __restrict__ part_acc, float* __restrict__ part_m,
                                                float* __restrict__ part_l, int n_chunks, int cap,
                                                long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    static_assert(!Q4_EXACT || (KV_MODE == 2 && G == 8 && !LANE_CELL));
    for (int i = t; i < G * HD; i += THREADS) {
        sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            float a[HPT][32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    a[j][l] = s;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; ++l) a[j][l] = a[j][l] + a[j][l + o];
                sp[h0 + j][c] = a[j][0] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float k8[8];
#if defined(STRATA_PHOENIX_QSA_EXACT)
        if constexpr (Q4_EXACT) q4_exact_load8(p, srow[c], lane * 8, k8);
        else
#endif
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float s;
#if defined(STRATA_PHOENIX_QSA_EXACT)
            if constexpr (Q4_EXACT) s = warp_sum_x<true>(q4_exact_dot(k8, qa, qb));
            else
#endif
            {
                s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                    k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                s = warp_sum(s);
            }
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // NOMASK (gfx1103, STRATA_PHOENIX_ATTN_NOMASK): no branch in the loop, so the cells' V loads can overlap. A
    // masked cell (page -1) has weight +0 from the exp-sum pass, reads row 0 and then uses v = 0 (whatever row 0 holds):
    // fmaf(+0, 0, acc) == acc, since acc never holds -0 (it starts at +0, and an exact zero sum rounds to +0).
    for (int c = 0; c < n_here; ++c) {
        if constexpr (!NOMASK) {
            if (srow[c] < 0) continue;   // masked above, weight 0
        }
        const long long vrow = NOMASK ? (srow[c] < 0 ? 0 : srow[c]) : srow[c];
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[vrow * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[vrow * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = (float) p.v_q[vrow * HD + t] * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + vrow * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
        if constexpr (NOMASK) v = srow[c] < 0 ? 0.0f : v;
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, bool LANE_CELL = false, bool NOMASK = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, NOMASK>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                 part_acc, part_m, part_l, n_chunks, cap,
                                                                 scratch_stride);
}

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* __restrict__ q, QsaAttnSlotPools ps,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* __restrict__ q, QsaAttnPoolsRows rows,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* __restrict__ part_acc,
                                                                  float* __restrict__ part_m,
                                                                  float* __restrict__ part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<KV_MODE, false>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                  part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

#if !defined(__HIPCC__)
// Turing (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_scores (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  STRATA_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
__global__ void __launch_bounds__(THREADS) attn_chunk_q8_v3_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale, float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m, float* __restrict__ part_l,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with a query swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_scores(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        const float v = (float) p.v_q[srow[c] * HD + t] * sc;
        fold_cell_v3<G>(acc, &spt[c][0], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
bool attn_v3_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_ATTN_V3"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}
#endif

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#define STRATA_ATTN_PRE75_BUILT 1
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return (float) p.v_q[row * HD + d] * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false, bool Q8_PAIR = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
#if defined(STRATA_RDNA2_EXACT_PREFILL) && defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA2)
    if constexpr (Q8_PAIR) return;   // never selected on a non-RDNA2 device in a mixed build
#endif
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    if constexpr (!Q8_PAIR)
        for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = Q8_PAIR ? *reinterpret_cast<const float4*>(q + (kvh * G + h) * HD + lane * 8)
                                          : *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = Q8_PAIR ? *reinterpret_cast<const float4*>(q + (kvh * G + h) * HD + lane * 8 + 4)
                                          : *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = Q8_PAIR ? *reinterpret_cast<const float4*>(q + (kvh * G + h) * HD + lane * 8)
                                              : *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = Q8_PAIR ? *reinterpret_cast<const float4*>(q + (kvh * G + h) * HD + lane * 8 + 4)
                                              : *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
#if defined(STRATA_RDNA2_EXACT_PREFILL)
    if constexpr (Q8_PAIR) {
        static_assert(KV_MODE == 1 && HD % 2 == 0 && KV_Q8_GROUP % 2 == 0);
        // Two adjacent V dimensions share a 16-bit payload read and a scale. Each dimension still
        // folds the same unmasked cells in order, through the same FP32 FMA as the scalar path.
        if (t < HD / 2) {
            float acc0[G] = {}, acc1[G] = {};
            const int d = 2 * t;
            const auto fold = [&](int c, long long row) {
                uint16_t bits;
                __builtin_memcpy(&bits, __builtin_assume_aligned(p.v_q + row * HD + d, 2), sizeof(bits));
                const float f = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
                const float v0 = float(static_cast<int8_t>(bits)) * f, v1 = float(static_cast<int8_t>(bits >> 8)) * f;
                fold_cell<G>(acc0, spt[c], v0);
                fold_cell<G>(acc1, spt[c], v1);
            };
            int c = 0;
            for (; c + 4 <= n_here; c += 4) {
                const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                if ((r0 | r1 | r2 | r3) < 0) break;
                fold(c, r0);
                fold(c + 1, r1);
                fold(c + 2, r2);
                fold(c + 3, r3);
            }
            for (; c < n_here; ++c)
                if (srow[c] >= 0) fold(c, srow[c]);
#pragma unroll
            for (int h = 0; h < G; ++h)
                *reinterpret_cast<float2*>(part_acc + ((size_t) slot * G + h) * HD + d) = make_float2(acc0[h], acc1[h]);
        }
        return;
    }
#endif
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
#endif  // STRATA_ATTN_PRE75_BUILT

#if defined(STRATA_PHOENIX_QSA_EXACT)
__global__ void __launch_bounds__(THREADS) attn_chunk_q4_exact(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ steps, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap, long long stride) {
    attn_chunk_body<2, false, true>(q, p, ids, steps, n_kv_heads, page_size, scale,
                                                 part_acc, part_m, part_l, n_chunks, cap, stride);
}
#endif

__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
constexpr int kMergeU = 16;

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* __restrict__ pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* __restrict__ pm, const float* __restrict__ pl,
                                                const float* __restrict__ pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);   // attn_merge_kernel: `if (m == -FLT_MAX) continue;`
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int U>
__global__ void __launch_bounds__(HD) attn_merge_v2_kernel(const float* __restrict__ part_acc,
                                                           const float* __restrict__ part_m,
                                                           const float* __restrict__ part_l, int n_chunks,
                                                           const int32_t* __restrict__ steps,
                                                           float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}


// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
[[maybe_unused]] bool daily_attn() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
#endif
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless STRATA_ATTN_DAILY=1
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2;
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M, 8, true> : attn_chunk_kernel<M>)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M> : attn_chunk_kernel<M>)
#endif
#define STRATA_ATTN_CHUNK(M) STRATA_ATTN_CHUNK_SEL(M, pre75_attn())
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>
#endif

// gfx1103: STRATA_PHOENIX_ATTN_NOMASK=1 - the value loop of the Q4_0 chunk kernel without its per-cell branch
bool attn_nomask_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PHOENIX_ATTN_NOMASK"); return v && v[0] == '1'; }();
    return on;
}
// a forced PR #540 chunk kernel (STRATA_ATTN_PRE75) keeps priority over NOMASK, as in the batch launcher
bool nomask_blocked_by_pre75() {
#if defined(STRATA_ATTN_PRE75_BUILT)
    return pre75_attn();
#else
    return false;
#endif
}
// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V
int attn_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int on = [] {
        int r = daily_attn() ? 1 : 0;
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        if (v != nullptr && *v != '\0') r = std::atoi(v) != 0 ? 1 : 0;
        return r;
    }();
    return on;
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st) {
    if (v2)
        attn_merge_v2_kernel<kMergeU><<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, steps,
                                                                         attn, stride);
    else
        attn_merge_kernel<<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn, stride);
}

#if defined(STRATA_WMMA_GFX11) && defined(__HIPCC__)
bool q4_wmma_requested() {
    const auto& policy = strata::core::phoenix_prefill_policy();
    if (!policy.q4_wmma) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return policy.mixed == qsa_prefill_phoenix_exact_policy(device);
}
#endif

#if defined(STRATA_RDNA2_EXACT_PREFILL)
bool qsa_q8_pair_current_device() {
    static thread_local int cached_device = -1;
    static thread_local bool supported = false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        (void) hipGetLastError();
        return false;
    }
    if (device != cached_device) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        supported = detail::qsa_q8_pair_device(prop.gcnArchName, prop.warpSize);
        cached_device = device;
    }
    return supported;
}
#endif

#if defined(__HIPCC__) && defined(STRATA_PHOENIX_QSA_EXACT)
// gfx1103 prompt attention (opt-in STRATA_PHOENIX_ATTN_X8; the qualified q4_lite compiler/flags only - the reference
// contraction it writes out is that build's): the Q4_0 chunk kernels' partials bit for bit, eight chunks a
// block.  Scores: one thread per cell for all G heads - the K row in 16-byte loads, the queries through scalar loads,
// every 8-dimension partial the lane-cell expression's contraction written out (product 1 rounded, seven fused steps),
// and the 32 partials summed in bit-reversed order, which pairs them exactly as the butterfly does (a[l] + a[l + o]).
// (code - 8) * d is exact in FP32, so the dequantization only has to be exact.  Maxima, exponentials and sums: the same
// warp helpers over the same lanes.  Values: 32 threads a chunk, 8 dimensions x G heads each, the same fmaf chain over
// the chunk's cells in order.
namespace x8 {
constexpr int NP = 2, CPB = 4 * NP, CELLS = CPB * CHUNK, DV = 4 * NP, TPC = THREADS / CPB, ROWB = (HD / QK4_0) * 18;
template <int B> struct Brev { static constexpr int v = ((B & 1) << 4) | ((B & 2) << 2) | (B & 4) | ((B & 8) >> 2) | ((B & 16) >> 4); };
template <int O> __device__ __forceinline__ uint32_t row4(const uint32_t (&row)[36]) {
    if constexpr ((O & 3) == 0) return row[O >> 2];
    else return __builtin_amdgcn_alignbyte(row[(O >> 2) + 1], row[O >> 2], O & 3);
}
// dimensions [8L, 8L + 8): block L / 4, nibbles of qs[j .. j + 8), j = 0 or 8, low below 16 within the block, else high
template <int L> __device__ __forceinline__ void dq8(const uint32_t (&row)[36], float* out) {
    constexpr int b = L >> 2, rem = (L & 3) * 8, j = (rem == 0 || rem == 16) ? 0 : 8, boff = b * 18;
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const _Float16 dh = __builtin_bit_cast(_Float16, (uint16_t) (row4<boff>(row) & 0xFFFFu));
    const h2 bias = {(_Float16) -1032.0f, (_Float16) -1032.0f};
    const uint32_t raw[2] = {row4<boff + 2 + j>(row), row4<boff + 6 + j>(row)};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint32_t x = raw[w];
        x = rem < 16 ? (x & 0x0F0F0F0Fu) : ((x >> 4) & 0x0F0F0F0Fu);
        // f16 1024 + code, minus 1032: code - 8 exactly; then the exact product with d (-0 keeps the sign of 0 * d)
        const h2 a = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, x, 0x07010700u)) + bias;
        const h2 c = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, x, 0x07030702u)) + bias;
        out[4 * w + 0] = __fmaf_rn((float) a.x, (float) dh, -0.0f);
        out[4 * w + 1] = __fmaf_rn((float) a.y, (float) dh, -0.0f);
        out[4 * w + 2] = __fmaf_rn((float) c.x, (float) dh, -0.0f);
        out[4 * w + 3] = __fmaf_rn((float) c.y, (float) dh, -0.0f);
    }
}
typedef const __attribute__((address_space(4))) float cfloat;
template <int I> __device__ __forceinline__ void score_step(const uint32_t (&row)[36], const float* qg, float (&st)[5][G], float (&fin)[G]) {
    constexpr int l = Brev<I>::v;
    float k[8];
    dq8<l>(row, k);
    float v[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        cfloat* qc = (cfloat*) qg + h * HD + l * 8;
        float a = __fmaf_rn(k[0], qc[0], __fmul_rn(k[1], qc[1]));
        a = __fmaf_rn(k[2], qc[2], a);
        a = __fmaf_rn(k[3], qc[3], a);
        a = __fmaf_rn(k[4], qc[4], a);
        a = __fmaf_rn(k[5], qc[5], a);
        a = __fmaf_rn(k[6], qc[6], a);
        v[h] = __fmaf_rn(k[7], qc[7], a);
    }
    // leaf I joins its stored left siblings: one level for each trailing 1 bit of I
    constexpr int ones = (I & 1) ? ((I & 2) ? ((I & 4) ? ((I & 8) ? ((I & 16) ? 5 : 4) : 3) : 2) : 1) : 0;
#pragma unroll
    for (int k2 = 0; k2 < ones; ++k2)
#pragma unroll
        for (int h = 0; h < G; ++h) v[h] = st[k2][h] + v[h];
    if constexpr (ones < 5) {
#pragma unroll
        for (int h = 0; h < G; ++h) st[ones][h] = v[h];
    } else {
#pragma unroll
        for (int h = 0; h < G; ++h) fin[h] = v[h];
    }
}
template <int I> __device__ __forceinline__ void score_all(const uint32_t (&row)[36], const float* qg, float (&st)[5][G], float (&fin)[G]) {
    if constexpr (I < 32) {
        score_step<I>(row, qg, st, fin);
        score_all<I + 1>(row, qg, st, fin);
    }
}
}  // namespace x8

// The merge of one (query, KV head) by the last of its chunk blocks to finish (a caller-owned ticket per pair, reset
// to 0 by that winning block): attn_merge_v2_kernel's exact arithmetic (merge_max_block / merge_sum_block over the
// query's active chunks, acc / L) for the pair's G heads, thread t on dimension t.
__device__ __forceinline__ void x8_merge_tail(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                                              const float* __restrict__ part_l, int n_chunks,
                                              const int32_t* __restrict__ step, float* __restrict__ attn,
                                              int32_t* __restrict__ tickets, int kvh, int t, int& last_block) {
    // Producer release: fence this thread's partial stores, barrier across the workgroup, then leader publishes via
    // an agent-scope acq_rel RMW so the winning block's leader acquires every prior block's release in modification order.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    int32_t* ticket = tickets + (size_t) blockIdx.z * gridDim.y + kvh;
    if (t == 0) {
        const int prev = __hip_atomic_fetch_add(ticket, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last_block = prev == (int) gridDim.x - 1;
        if (last_block) __hip_atomic_store(ticket, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!last_block) return;
    // Consumer acquire: every thread in the winning workgroup invalidates GL0/GL1 before loading other blocks' partials.
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    constexpr int U = kMergeU;
    const int width = __ldg(step + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int n_full = n_act - n_act % U;
    for (int hl = 0; hl < G; ++hl) {
        const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
        const float* pm = part_m + base;
        const float* pl = part_l + base;
        const float* pa = part_acc + base * HD + (size_t) t;
        float M = -FLT_MAX;
        for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
        if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
        float L = 0.0f, acc = 0.0f;
        for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
        if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
        attn[((size_t) blockIdx.z * gridDim.y * G + (size_t) kvh * G + hl) * HD + t] = L > 0.0f ? acc / L : 0.0f;
    }
}

template <bool MERGE>
__global__ void __launch_bounds__(THREADS) attn_chunk_x8_kernel(const float* __restrict__ q, QsaAttnPools p,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap,
        long long scratch_stride, float* __restrict__ attn, int32_t* __restrict__ tickets) {
    using namespace x8;
    static_assert(G == 8 && HD == 256 && THREADS == 256 && CHUNK == 64);
    __shared__ int last_block;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sp[CELLS][G];   // scores, then probabilities, cell-major
    __shared__ int srow[CELLS];
    const int n_ids = __ldg(step + kStepWidth);
    const int kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int cb = blockIdx.x * CPB, c0 = cb * CHUNK;
    if (c0 >= n_ids) {
        for (int i = t; i < G * CPB; i += THREADS) {
            const int ch = cb + i / G;
            if (ch < n_chunks) { const int slot = kvh * n_chunks + ch; part_m[slot * G + i % G] = -FLT_MAX; part_l[slot * G + i % G] = 0.0f; }
        }
        if constexpr (MERGE) x8_merge_tail(part_acc, part_m, part_l, n_chunks, step, attn, tickets, kvh, t, last_block);
        return;
    }
#pragma unroll
    for (int n = 0; n < NP; ++n) {
        const int x = t + n * THREADS;
        int r = -1;
        if (c0 + x < n_ids) {
            const int cell = ids[c0 + x];
            const int page = p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[x] = r;
    }
    __syncthreads();
    const float* qg = q + (size_t) (kvh * G) * HD;
#pragma unroll 1
    for (int n = 0; n < NP; ++n) {
        const int x = t + n * THREADS;
        const int r = srow[x];
        float fin[G];
        if (r >= 0) {
            uint32_t row[36];
            const uint4* src = reinterpret_cast<const uint4*>(p.k_q4 + (size_t) r * ROWB);
#pragma unroll
            for (int i = 0; i < 9; ++i) { const uint4 w = src[i]; row[4 * i] = w.x; row[4 * i + 1] = w.y; row[4 * i + 2] = w.z; row[4 * i + 3] = w.w; }
            float st[5][G];
            score_all<0>(row, qg, st, fin);
#pragma unroll
            for (int h = 0; h < G; ++h) fin[h] = fin[h] * scale;
        } else {
#pragma unroll
            for (int h = 0; h < G; ++h) fin[h] = -FLT_MAX;
        }
        float4* d4 = reinterpret_cast<float4*>(&sp[x][0]);
        d4[0] = make_float4(fin[0], fin[1], fin[2], fin[3]);
        d4[1] = make_float4(fin[4], fin[5], fin[6], fin[7]);
    }
    __syncthreads();
    // per (chunk, head): warp w, head w of each chunk - the chunk kernels' warp h, head h
    for (int k = 0; k < CPB; ++k) {
        const int ch = cb + k;
        if (ch >= n_chunks) break;
        const int n_here = min(CHUNK, n_ids - ch * CHUNK);
        const int slot = kvh * n_chunks + ch;
        if (n_here <= 0) {
            if (lane == 0) { part_m[slot * G + warp] = -FLT_MAX; part_l[slot * G + warp] = 0.0f; }
            continue;
        }
        const int h = warp, base = k * CHUNK;
        const float a = sp[base + lane][h], b = sp[base + lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[base + lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[base + lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[base + lane][h] = ea;
        sp[base + lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    const int k = t / TPC, d0 = DV * (t % TPC), ch = cb + k;
    const int n_here = ch < n_chunks ? min(CHUNK, n_ids - ch * CHUNK) : 0;
    if (n_here > 0) {
    const int slot = kvh * n_chunks + ch, base = k * CHUNK;
    const int b = d0 / QK4_0, rr = d0 % QK4_0, qoff = 18 * b + 2 + (rr & 15), shift = rr < 16 ? 0 : 4;
    float acc[DV][G];
#pragma unroll
    for (int e = 0; e < DV; ++e)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[e][h] = 0.0f;
#pragma unroll 8
    for (int c = 0; c < n_here; ++c) {
        // a masked cell (page -1) reads row 0 with v = 0 and weight +0: fmaf(+0, 0, acc) == acc (NOMASK)
        const int sr = srow[base + c];
        const uint8_t* rowp = p.v_q4 + (size_t) (sr < 0 ? 0 : sr) * ROWB;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(rowp + 18 * b)));
        uint32_t wv[DV / 4];
#pragma unroll
        for (int i = 0; i < DV / 4; ++i)
            wv[i] = (uint32_t) *reinterpret_cast<const uint16_t*>(rowp + qoff + 4 * i) |
                    ((uint32_t) *reinterpret_cast<const uint16_t*>(rowp + qoff + 4 * i + 2) << 16);
        float v[DV];
#pragma unroll
        for (int e = 0; e < DV; ++e) {
            const int nibble = (int) ((wv[e / 4] >> (8 * (e % 4) + shift)) & 0x0F) - 8;
            v[e] = sr < 0 ? 0.0f : (float) nibble * d;
        }
        const float4 p0 = *reinterpret_cast<const float4*>(&sp[base + c][0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&sp[base + c][4]);
        const float pr[G] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
        for (int e = 0; e < DV; ++e)
#pragma unroll
            for (int h = 0; h < G; ++h) acc[e][h] = fmaf(pr[h], v[e], acc[e][h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int e = 0; e < DV; e += 4)
            *reinterpret_cast<float4*>(&part_acc[((size_t) slot * G + h) * HD + d0 + e]) =
                make_float4(acc[e][h], acc[e + 1][h], acc[e + 2][h], acc[e + 3][h]);
    }
    if constexpr (MERGE) x8_merge_tail(part_acc, part_m, part_l, n_chunks, step, attn, tickets, kvh, t, last_block);
}

// gfx1103 decode attention (opt-in STRATA_PHOENIX_ATTN_DECODE=1; same qualified q4_lite exact contraction as
// attn_chunk_x8_kernel, 1 chunk of 64 cells per 64-thread block with z-fastest grid ordering so W2 sibling queries
// share L2 KV lines, and exact FP16-perm + fmaf(-0.0f) V dequantization).  Bit-identical to attn_chunk_kernel<2, *, true> (NOMASK).
__global__ void __launch_bounds__(64) attn_chunk_decode_x1_kernel(
        const float* __restrict__ q, QsaAttnPools p,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
        int n_kv_heads, int page_size, float scale,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
        int n_chunks, int cap, long long scratch_stride) {
    using namespace x8;
    constexpr int TH = 64;
    constexpr int DWARPS = TH / 32;
    static_assert(G == 8 && HD == 256 && CHUNK == 64 && TH == CHUNK && HD / TH == 4);
    const int z = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int ch = (int) blockIdx.z;
    q += (size_t) z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) z * (size_t) cap;
    step += (size_t) z * kStepCount;
    part_acc += (size_t) z * (size_t) scratch_stride;
    part_m += (size_t) z * (size_t) scratch_stride;
    part_l += (size_t) z * (size_t) scratch_stride;
    __shared__ __align__(16) float sp[CHUNK][G];
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = ch * CHUNK;
    const size_t slot = (size_t) kvh * (size_t) n_chunks + (size_t) ch;
    if (c0 >= n_ids) {
        if (t < G) {
            part_m[slot * G + t] = -FLT_MAX;
            part_l[slot * G + t] = 0.0f;
        }
        return;
    }
    const int n_here = min(CHUNK, n_ids - c0);
    {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = p.page_table[cell / page_size];
            if (page >= 0) r = (page * (long long) n_kv_heads + kvh) * (long long) page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    const float* qg = q + (size_t) (kvh * G) * HD;
    {
        const long long r = srow[t];
        float fin[G];
        if (r >= 0) {
            uint32_t row[36];
            const uint4* src = reinterpret_cast<const uint4*>(p.k_q4 + (size_t) r * ROWB);
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const uint4 w = src[i];
                row[4 * i] = w.x;
                row[4 * i + 1] = w.y;
                row[4 * i + 2] = w.z;
                row[4 * i + 3] = w.w;
            }
            float st[5][G];
            score_all<0>(row, qg, st, fin);
#pragma unroll
            for (int h = 0; h < G; ++h) fin[h] = fin[h] * scale;
        } else {
#pragma unroll
            for (int h = 0; h < G; ++h) fin[h] = -FLT_MAX;
        }
        float4* d4 = reinterpret_cast<float4*>(&sp[t][0]);
        d4[0] = make_float4(fin[0], fin[1], fin[2], fin[3]);
        d4[1] = make_float4(fin[4], fin[5], fin[6], fin[7]);
    }
    __syncthreads();
    for (int h = warp; h < G; h += DWARPS) {
        const float a = sp[lane][h], b = sp[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[lane][h] = ea;
        sp[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    const int d0 = 4 * t;
    const int b = d0 / QK4_0, rr = d0 % QK4_0, qoff = 18 * b + 2 + (rr & 15), shift = rr < 16 ? 0 : 4;
    float acc[4][G];
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[e][h] = 0.0f;
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const h2 bias = {(_Float16) -1032.0f, (_Float16) -1032.0f};
#pragma unroll 8
    for (int c = 0; c < n_here; ++c) {
        // a masked cell (page -1) reads row 0 with v = 0 and weight +0: same FMA chain as attn_chunk_kernel NOMASK
        const long long sr = srow[c];
        const uint8_t* rowp = p.v_q4 + (size_t) (sr < 0 ? 0 : sr) * ROWB;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(rowp + 18 * b)));
        const uint32_t wv = (uint32_t) *reinterpret_cast<const uint16_t*>(rowp + qoff) |
                            ((uint32_t) *reinterpret_cast<const uint16_t*>(rowp + qoff + 2) << 16);
        const uint32_t x = shift ? ((wv >> 4) & 0x0F0F0F0Fu) : (wv & 0x0F0F0F0Fu);
        const h2 a = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, x, 0x07010700u)) + bias;
        const h2 c2 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, x, 0x07030702u)) + bias;
        float v[4];
        v[0] = sr < 0 ? 0.0f : __fmaf_rn((float) a.x, d, -0.0f);
        v[1] = sr < 0 ? 0.0f : __fmaf_rn((float) a.y, d, -0.0f);
        v[2] = sr < 0 ? 0.0f : __fmaf_rn((float) c2.x, d, -0.0f);
        v[3] = sr < 0 ? 0.0f : __fmaf_rn((float) c2.y, d, -0.0f);
        const float4 p0 = *reinterpret_cast<const float4*>(&sp[c][0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&sp[c][4]);
        const float pr[G] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int h = 0; h < G; ++h) acc[e][h] = fmaf(pr[h], v[e], acc[e][h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
        *reinterpret_cast<float4*>(&part_acc[(slot * G + h) * HD + d0]) =
            make_float4(acc[0][h], acc[1][h], acc[2][h], acc[3][h]);
}

bool attn_phoenix_gfx1103() {
    static thread_local int cached = -1;
    static thread_local bool ok = false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (device != cached) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        ok = std::strncmp(prop.gcnArchName, "gfx1103", 7) == 0 && prop.warpSize == 32;
        cached = device;
    }
    return ok;
}

// STRATA_PHOENIX_ATTN_X8=1 on a wave32 gfx1103 (measured there only)
bool attn_x8_on() {
    static const bool env = [] { const char* v = std::getenv("STRATA_PHOENIX_ATTN_X8"); return v && v[0] == '1'; }();
    return env && attn_phoenix_gfx1103();
}

// STRATA_PHOENIX_ATTN_DECODE=1 on a wave32 gfx1103 (measured there only)
bool attn_decode_x1_on() {
    static const bool env = [] { const char* v = std::getenv("STRATA_PHOENIX_ATTN_DECODE"); return v && v[0] == '1'; }();
    return env && attn_phoenix_gfx1103();
}
#endif

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
// Returns true when the chunk kernel also merged into `attn_fused` (x8 with caller-owned tickets): no merge pass then.
bool launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel,
                         bool prefill = false, float* attn_fused = nullptr, int32_t* tickets = nullptr,
                         int64_t tickets_cap = 0) {
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    const bool lane_cell = kernel < 0 && lane_cell_attn();
#if defined(STRATA_RDNA2_EXACT_PREFILL)
    if (prefill) {
        if (detail::qsa_q8_pair_admitted(strata::prefill::rdna2_exact::enabled(), kernel, pre, lane_cell, q, pools, cap, s, part_acc, n_q) &&
            qsa_q8_pair_current_device()) {
            attn_chunk_kernel_pre75<1, 8, true, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            return false;
        }
    }
#endif
#if defined(__HIPCC__) && defined(STRATA_PHOENIX_QSA_EXACT)
    if (prefill && kernel < 0 && kv_mode == 2 && pools.v_q4 && G == 8 && HD == 256 &&
        ((uintptr_t) pools.k_q4 & 15) == 0 && attn_x8_on()) {
        const dim3 grid8((unsigned) ((n_chunks + x8::CPB - 1) / x8::CPB), (unsigned) s.n_head_kv, (unsigned) n_q);
        static const bool merge_on = [] {
            const char* xv = std::getenv("STRATA_PHOENIX_ATTN_X8");
            return xv && xv[0] == '1' && std::strchr(xv, 'm') != nullptr;
        }();
        const bool fuse_merge = merge_on && attn_fused != nullptr && tickets != nullptr &&
                                tickets_cap >= n_q * s.n_head_kv;
        if (fuse_merge) {
            attn_chunk_x8_kernel<true><<<grid8, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, attn_fused, tickets);
        } else {
            attn_chunk_x8_kernel<false><<<grid8, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, nullptr, nullptr);
        }
        return fuse_merge;
    }
    if (!prefill && kernel < 0 && kv_mode == 2 && pools.v_q4 && G == 8 && HD == 256 &&
        s.page_size > 0 && s.n_head_kv > 0 && s.n_head_kv <= 65535 && n_chunks > 0 && n_chunks <= 65535 &&
        ((uintptr_t) pools.k_q4 & 15) == 0 && ((uintptr_t) pools.v_q4 & 1) == 0 &&
        ((uintptr_t) part_acc & 15) == 0 && (stride & 3) == 0 && attn_decode_x1_on()) {
        const dim3 gx((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) n_chunks);
        attn_chunk_decode_x1_kernel<<<gx, 64, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
            (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        return false;
    }
#else
    (void) attn_fused; (void) tickets; (void) tickets_cap;
#endif
#if defined(STRATA_PHOENIX_QSA_EXACT)
    // The Phoenix leaf and prompt checks covered the integrated wave32 GPU, both packed Q4_0 pools,
    // and q4_lite's 32-query batches (including tails) and standard 2051-cell selection.
    const auto shape = qsa_real_shapes();
    if (prefill && kernel < 0 && !pre && !lane_cell && kv_mode == 2 && pools.v_q4 &&
        n_q <= 32 && s.n_head_kv == shape.n_head_kv && s.page_size == shape.page_size &&
        cap == qsa_selection_width(kTopkMaxCells, shape)) {
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess) (void) cudaGetLastError();
        else if (qsa_prefill_phoenix_exact_policy(device)) {
            attn_chunk_q4_exact<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            return false;
        }
    }
#else
    (void) prefill;
#endif
#define STRATA_ATTN_LC(M) attn_chunk_kernel<M, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell && kv_mode == 2 && attn_nomask_on())
        attn_chunk_kernel<2, true, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                                  scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
#if !defined(__HIPCC__)
    if (kernel < 0 && kv_mode == 1 && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#endif
    if (kernel < 0 && kv_mode == 2 && !pre && attn_nomask_on())   // (never the parity harness's named kernels)
        attn_chunk_kernel<2, false, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                                   scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
    if (kv_mode == 3)
        STRATA_ATTN_CHUNK_SEL(3, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK_SEL(2, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK_SEL(1, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else
        STRATA_ATTN_CHUNK_SEL(0, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    return false;
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st);
}

}  // namespace

#if defined(STRATA_WMMA_GFX11) && defined(__HIPCC__)
typedef _Float16 qsa_h16 __attribute__((ext_vector_type(16)));
typedef float qsa_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ qsa_f8 qsa_wmma_f16(qsa_h16 a, qsa_h16 b, qsa_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();
#endif
}

// Single-pass (no split-K, no global scratch, no merge) Q4_0 sparse prefill attention using gfx11 FP16 WMMA.
// Grid: (n_kv_heads, n_q), Block: 128 threads (4 Wave32 waves).
// v2: 4 waves independently process 4x16 = 64 cells per loop (NO cross-wave K-split s_part reduction!),
// vectorized 16-byte Q4_0 loads, padded LDS (zero bank conflicts), 2 barriers per 64 cells (vs 5 per 16).
__global__ void __launch_bounds__(128) attn_prefill_q4_wmma_kernel(
        const float* __restrict__ q, QsaAttnPools p,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
        int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int kvh = blockIdx.x;
    const int z = blockIdx.y;
    const int t = threadIdx.x;        // 0..127
    const int wave = t >> 5;          // 0..3
    const int lane = t & 31;          // 0..31
    const int lane_lo = lane & 15;    // 0..15
    const int lane_hi = lane >> 4;    // 0..1

    const size_t q_off = ((size_t) z * n_kv_heads + kvh) * G * HD;
    const float* q_ptr = q + q_off;
    float* out_ptr = attn + q_off;
    ids += (size_t) z * (size_t) cap;
    step += (size_t) z * kStepCount;
    const int n_ids = min(cap, __ldg(step + kStepWidth));
    const int n_kv = __ldg(step + kStepNKv);

    // LDS (padded strides to eliminate 16-way bank conflicts; sk_w aliases sv_w):
    //   sq_h[16][HD + 8]       = 8,448 B (stride 528B = 132 banks == 4 mod 32)
    //   sv_w[4][64][20]        = 10,240 B (stride 40B = 10 banks; aliases sk_w[4][16][72] = 9,216 B and s_scores = 4,096 B)
    //   sp_all[16][64 + 8]     = 2,304 B (stride 144B = 36 banks == 4 mod 32)
    // Total LDS: ~21.6 KiB -> higher occupancy + zero 16-way bank conflicts!
    alignas(16) __shared__ _Float16 sq_h[16][HD + 8];
    alignas(16) __shared__ _Float16 sv_w[4][64][20];
    alignas(16) __shared__ _Float16 sp_all[16][64 + 8];
    __shared__ long long srow[64];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    _Float16 (*sk_w)[16][72] = reinterpret_cast<_Float16 (*)[16][72]>(&sv_w[0][0][0]);
    float (*s_scores)[16][16] = reinterpret_cast<float (*)[16][16]>(&sv_w[0][0][0]);

    // Load Q * scale into sq_h[0..G-1][0..HD-1] (vectorized float4 loads)
    for (int i = t; i < 16 * (HD / 4); i += 128) {
        const int h = i / (HD / 4);
        const int d4 = (i % (HD / 4)) * 4;
        if (h < G) {
            const float4 qv = *reinterpret_cast<const float4*>(q_ptr + h * HD + d4);
            sq_h[h][d4 + 0] = (_Float16) (qv.x * scale);
            sq_h[h][d4 + 1] = (_Float16) (qv.y * scale);
            sq_h[h][d4 + 2] = (_Float16) (qv.z * scale);
            sq_h[h][d4 + 3] = (_Float16) (qv.w * scale);
        } else {
            *reinterpret_cast<uint2*>(&sq_h[h][d4]) = make_uint2(0u, 0u);
        }
    }
    if (t < 16) {
        s_m[t] = -FLT_MAX;
        s_l[t] = 0.0f;
        s_alpha[t] = 1.0f;
    }
    __syncthreads();

    qsa_f8 o_acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o_acc[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int c_tid = t >> 3;  // 0..15 for V load
    const int b_tid = t & 7;   // 0..7 for V load

    for (int c0 = 0; c0 < n_ids; c0 += 64) {
        const int n_here = min(64, n_ids - c0);
        if (t < 64) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                if ((unsigned) cell < (unsigned) n_kv) {
                    const long long page = (long long) p.page_table[cell / page_size];
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            srow[t] = r;
        }
        __syncthreads();

        // Step A+B: Each wave independently computes S[16, 16] for its own 16 cells (wave*16 .. wave*16+15)!
        // 2 Q4_0 blocks (64 dims) per iter: lane_hi=0 decodes block b (all 32 elems), lane_hi=1 decodes block b+1.
        // Halves K global loads (zero duplicate block reads!), halves lgkmcnt stalls, cuts VGPRs via nounroll!
        qsa_f8 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int wc0 = wave * 16;
        const int wc_valid = n_here - wc0;
        if (wc_valid > 0) {
            const long long r_my = srow[wc0 + lane_lo];
            const uint8_t* k_base = (r_my >= 0) ? (p.k_q4 + r_my * bytes_per_head) : nullptr;
#pragma nounroll
            for (int b = 0; b < 8; b += 2) {
                _Float16* dst = &sk_w[wave][lane_lo][lane_hi * 32];
                uint4* dst4 = reinterpret_cast<uint4*>(dst);
                if (k_base) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(k_base) + (b + lane_hi);
                    const float d = __half2float(__ushort_as_half(blk->d));
                    const __half2 d2 = __floats2half2_rn(d, d);
                    const __half2 magic = __floats2half2_rn(-1032.0f, -1032.0f);
                    constexpr uint32_t HALF_MAGIC = 0x64646464u;
                    uint32_t qw[4];
                    __builtin_memcpy(qw, blk->qs, 16);
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t lo0 = qw[2 * w] & 0x0F0F0F0Fu;
                        const uint32_t lo1 = qw[2 * w + 1] & 0x0F0F0F0Fu;
                        const __half2 l0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(lo0, HALF_MAGIC, 0x01050004u)), magic), d2);
                        const __half2 l1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(lo0, HALF_MAGIC, 0x03070206u)), magic), d2);
                        const __half2 l2 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(lo1, HALF_MAGIC, 0x01050004u)), magic), d2);
                        const __half2 l3 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(lo1, HALF_MAGIC, 0x03070206u)), magic), d2);
                        dst4[w] = make_uint4(__builtin_bit_cast(uint32_t, l0), __builtin_bit_cast(uint32_t, l1),
                                             __builtin_bit_cast(uint32_t, l2), __builtin_bit_cast(uint32_t, l3));
                        const uint32_t hi0 = (qw[2 * w] >> 4) & 0x0F0F0F0Fu;
                        const uint32_t hi1 = (qw[2 * w + 1] >> 4) & 0x0F0F0F0Fu;
                        const __half2 h0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(hi0, HALF_MAGIC, 0x01050004u)), magic), d2);
                        const __half2 h1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(hi0, HALF_MAGIC, 0x03070206u)), magic), d2);
                        const __half2 h2 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(hi1, HALF_MAGIC, 0x01050004u)), magic), d2);
                        const __half2 h3 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(hi1, HALF_MAGIC, 0x03070206u)), magic), d2);
                        dst4[2 + w] = make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                                                 __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
                    }
                } else {
                    dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[2] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[3] = make_uint4(0u, 0u, 0u, 0u);
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    qsa_h16 af, bf;
                    __builtin_memcpy(&af, &sq_h[lane_lo][b * 32 + ks * 16], sizeof(af));
                    __builtin_memcpy(&bf, &sk_w[wave][lane_lo][ks * 16], sizeof(bf));
                    s_acc = qsa_wmma_f16(af, bf, s_acc);
                }
            }
        }
        // Barrier before aliasing s_scores onto sv_w (same storage as sk_w!)
        __syncthreads();
        // Write wave's S[16, 16] to s_scores[wave]
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_scores[wave][2 * i + lane_hi][lane_lo] = s_acc[i];
        }
        __syncthreads();

        // Step C: Online softmax across ALL 64 cells at once!
        // 4 waves x 3 heads/wave (G=12 -> wave 0..3 handles heads 3*wave + 0..2); 32 lanes handle 2 cells/lane (lane, lane+32)
        {
            const int c_a = lane;
            const int c_b = lane + 32;
            const bool ok_a = (c_a < n_here) && (srow[c_a] >= 0);
            const bool ok_b = (c_b < n_here) && (srow[c_b] >= 0);
            const int h_start = wave * 4;
#pragma unroll
            for (int dh = 0; dh < 4; ++dh) {
                const int h = h_start + dh;
                if (h < G) {
                    const float sa = ok_a ? s_scores[c_a >> 4][h][c_a & 15] : -FLT_MAX;
                    const float sb = ok_b ? s_scores[c_b >> 4][h][c_b & 15] : -FLT_MAX;
                    float mt = fmaxf(sa, sb);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
                    const float m_old = s_m[h];
                    if (mt == -FLT_MAX) {
                        sp_all[h][c_a] = (_Float16) 0.0f;
                        sp_all[h][c_b] = (_Float16) 0.0f;
                        if (lane == 0) s_alpha[h] = 1.0f;
                    } else {
                        const float m_new = fmaxf(m_old, mt);
                        const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
                        const float pa = ok_a ? expf(sa - m_new) : 0.0f;
                        const float pb = ok_b ? expf(sb - m_new) : 0.0f;
                        float ls = pa + pb;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            ls += __shfl_xor_sync(0xffffffffu, ls, off);
                        sp_all[h][c_a] = (_Float16) pa;
                        sp_all[h][c_b] = (_Float16) pb;
                        if (lane == 0) {
                            s_m[h] = m_new;
                            s_l[h] = s_l[h] * alpha + ls;
                            s_alpha[h] = alpha;
                        }
                    }
                } else {
                    sp_all[h][c_a] = (_Float16) 0.0f;
                    sp_all[h][c_b] = (_Float16) 0.0f;
                }
            }
        }
        __syncthreads();

        // Rescale O ONCE per 64 cells!
        {
            float a_row[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a_row[i] = s_alpha[2 * i + lane_hi];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[j][i] *= a_row[i];
            }
        }

        // Step D+E: Wave-independent P @ V across 4 sub-steps of 16 cells (ZERO __syncthreads()!)
        // Wave `wave` owns dims [wave*64 .. wave*64 + 63] (2 Q4_0 blocks per cell).
        // 32 lanes of wave = 16 cells (lane_lo) x 2 Q4_0 blocks (lane_hi) -> 1 Q4_0 block per lane!
        const int n_sub = (n_here + 15) >> 4;
        const int b_my = wave * 2 + lane_hi;
        const int d_local = lane_hi * 32;
#pragma nounroll
        for (int s = 0; s < n_sub; ++s) {
            const long long r = srow[s * 16 + lane_lo];
            if (r >= 0) {
                const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * bytes_per_head) + b_my;
                const float d = __half2float(__ushort_as_half(blk->d));
                const __half2 d2 = __floats2half2_rn(d, d);
                const __half2 magic = __floats2half2_rn(-1032.0f, -1032.0f);
                constexpr uint32_t HALF_MAGIC = 0x64646464u;
                uint32_t qw[4];
                __builtin_memcpy(qw, blk->qs, 16);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t nlo = qw[w] & 0x0F0F0F0Fu;
                    const uint32_t nhi = (qw[w] >> 4) & 0x0F0F0F0Fu;
                    const __half2 l0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nlo, HALF_MAGIC, 0x01050004u)), magic), d2);
                    const __half2 l1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nlo, HALF_MAGIC, 0x03070206u)), magic), d2);
                    const __half2 h0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nhi, HALF_MAGIC, 0x01050004u)), magic), d2);
                    const __half2 h1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nhi, HALF_MAGIC, 0x03070206u)), magic), d2);
                    sv_w[wave][d_local + w * 4 + 0][lane_lo]      = (_Float16) l0.x;
                    sv_w[wave][d_local + w * 4 + 1][lane_lo]      = (_Float16) l0.y;
                    sv_w[wave][d_local + w * 4 + 2][lane_lo]      = (_Float16) l1.x;
                    sv_w[wave][d_local + w * 4 + 3][lane_lo]      = (_Float16) l1.y;
                    sv_w[wave][d_local + 16 + w * 4 + 0][lane_lo] = (_Float16) h0.x;
                    sv_w[wave][d_local + 16 + w * 4 + 1][lane_lo] = (_Float16) h0.y;
                    sv_w[wave][d_local + 16 + w * 4 + 2][lane_lo] = (_Float16) h1.x;
                    sv_w[wave][d_local + 16 + w * 4 + 3][lane_lo] = (_Float16) h1.y;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) sv_w[wave][d_local + j][lane_lo] = (_Float16) 0.0f;
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            qsa_h16 p_frag;
            __builtin_memcpy(&p_frag, &sp_all[lane_lo][s * 16], sizeof(p_frag));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qsa_h16 v_frag;
                __builtin_memcpy(&v_frag, &sv_w[wave][j * 16 + lane_lo][0], sizeof(v_frag));
                o_acc[j] = qsa_wmma_f16(p_frag, v_frag, o_acc[j]);
            }
        }
        __syncthreads();
    }

    // Final epilogue: normalize by s_l and write out_ptr[h * HD + d]
    float inv_l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = 2 * i + lane_hi;
        const float lv = (h < G) ? s_l[h] : 0.0f;
        inv_l[i] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    }
    const int d_wave = wave * 64;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = d_wave + j * 16 + lane_lo;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = 2 * i + lane_hi;
            if (h < G) out_ptr[h * HD + d] = o_acc[j][i] * inv_l[i];
        }
    }
}
#endif

bool try_qsa_prefill_q4_wmma(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                             int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
#if defined(STRATA_WMMA_GFX11) && defined(__HIPCC__)
    if (!q4_wmma_requested() || n_q < 16 || n_q > 65535 || cap <= 0 || !q || !ids || !steps || !attn ||
        !pools.page_table || !pools.k_q4 || !pools.v_q4 ||
        s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv) {
        return false;
    }
    static thread_local int cached_dev = -1;
    static thread_local bool cached_ok = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    if (dev != cached_dev) {
        cudaDeviceProp prop{};
        cached_ok = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                     gfx_arch_is_gfx11_wmma(prop.gcnArchName));
        cached_dev = dev;
        cudaGetLastError();
    }
    if (!cached_ok) return false;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) n_q);
    attn_prefill_q4_wmma_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, attn, (int) cap);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "try_qsa_prefill_q4_wmma: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

static void run_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                           bool prefill, int32_t* tickets = nullptr, int64_t tickets_cap = 0) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head_kv <= 0 || s.page_size <= 0 || s.n_head != (int64_t) G * s.n_head_kv ||
        cap <= 0 || cap > INT_MAX || !scratch || !ids || !steps || !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    const bool merged = launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1, prefill, attn,
                                            tickets, tickets_cap);
    int merge_v2 = attn_merge_v2();
#if defined(STRATA_RDNA2_EXACT_PREFILL)
    if (prefill && strata::prefill::rdna2_exact::enabled() &&
        detail::qsa_q8_pair_admitted(true, -1, pre75_attn(), lane_cell_attn(), q, pools, cap, s, scratch, n_q) &&
        qsa_q8_pair_current_device()) merge_v2 = 1;
#endif
    if (!merged) launch_merge_batch(steps, cap, s, scratch, attn, n_q, merge_v2, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    run_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, false);
}

void qsa_prefill_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                            int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                            int32_t* tickets, int64_t tickets_cap) {
    run_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, true, tickets, tickets_cap);
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kv_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn();
    // only where qsa_decode_attn_batch runs attn_chunk_kernel; its other variants keep the per-query calls
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (!lane_cell && pre75_attn()) return false;
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#define STRATA_ATTN_SLOTS(M, LC) attn_chunk_slots_kernel<M, LC><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true);
        else STRATA_ATTN_SLOTS(0, true);
    } else {
        if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false);
        else STRATA_ATTN_SLOTS(0, false);
    }
#undef STRATA_ATTN_SLOTS
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = lane_cell_rows;
#if defined(STRATA_ATTN_PRE75_BUILT)
    per_row = per_row || pre75_attn();
#endif
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
#define STRATA_ATTN_ROWS(M) attn_chunk_rows_kernel<M><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (kv_mode == 3) STRATA_ATTN_ROWS(3);
    else if (kv_mode == 2) STRATA_ATTN_ROWS(2);
    else if (kv_mode == 1) STRATA_ATTN_ROWS(1);
    else STRATA_ATTN_ROWS(0);
#undef STRATA_ATTN_ROWS
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (kv_mode == 1 && attn_v3_on())
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
#endif
#if defined(__HIPCC__) && defined(STRATA_PHOENIX_QSA_EXACT)
    if (kv_mode == 2 && pools.v_q4 && G == 8 && HD == 256 &&
        s.page_size > 0 && s.n_head_kv > 0 && s.n_head_kv <= 65535 && n_chunks > 0 && n_chunks <= 65535 &&
        ((uintptr_t) pools.k_q4 & 15) == 0 && ((uintptr_t) pools.v_q4 & 1) == 0 &&
        ((uintptr_t) part_acc & 15) == 0 && attn_decode_x1_on()) {
        const dim3 gx(1u, (unsigned) s.n_head_kv, (unsigned) n_chunks);
        attn_chunk_decode_x1_kernel<<<gx, 64, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv,
            (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    } else
#endif
    if (kv_mode == 3)
        STRATA_ATTN_CHUNK(3)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2 && attn_nomask_on() && !nomask_blocked_by_pre75())
        attn_chunk_kernel<2, false, true><<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                                   scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK(2)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK(1)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
        STRATA_ATTN_CHUNK(0)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || (daily_chunk != 0 && daily_chunk != 1)) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
