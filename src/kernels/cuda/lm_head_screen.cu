// Certified Q3_LM64 greedy / Q4_LM64 sampled W2 target LM head screening for Q6_K (K = 2048) on RDNA3 (gfx1103).
//
// For sampled top-k <= 20, use a tighter 4-bit proxy and a separate graph. Each wave
// nominates a distinct witness per column. Exact subset rank 20 bounds full rank 20
// from below. The same filter keeps ties; exact logits scatter to their global IDs.
// This changes neither the sampler's tie order nor its position-based draws.
//
// Greedy pipeline (100% HIP-graph capturable, zero host sync):
//   1. q3lm_x_prep_w2_kernel: validates finiteness + analytical no-overflow bound on both Q8_1 activation columns,
//      computes outward-rounded FP64->FP32 group L2 norms xg8[2][8], resets state.
//   2. lm_scan_w2_kernel: streams Q3_LM64 (848 B/row = 50.5% of Q6_K's 1680 B/row, uint2 coalesced, LDS-cached x,
//      v_perm_b32 LUT + STRATA_DP4A), computes proxy dot products and certified outward-rounded FP16 upper bounds
//      ub16_pair[r] (993 KB total, L2-resident), tracks per-CTA proxy argmax.
//   3. q3lm_seed_w2_kernel: reduces 256 CTA proxy argmaxes, evaluates exact q6k_kernel<2,2,4> math on the 2 proxy
//      argmax rows plus the W2 draft token d_tokens[1], yielding tautologically valid exact lower bounds L[0], L[1]
//      (exact logits of existing rows, requiring zero lower-bound error assumption).
//   4. q3lm_filter_w2_kernel: compacts every row r with !(ub0[r] < L0) || !(ub1[r] < L1) (NaN-safe) into cand_idx[],
//      setting fallback=1 if count exceeds kCandCap.
//   5. q6k_indexed_argmax_w2_kernel: evaluates bit-identical q6k_kernel<2,2,4> math over cand_idx[] (or over all
//      [0, n_out) when fallback != 0 or count == 0), breaks ties by smallest global ID, writes out_ids[0..1] and
//      nf_flags[0..2*kNonfiniteBlocks-1].

#include "strata/kernels/lm_head_screen.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes");

// 848 B/row, 16-byte aligned, coalesced across Wave32:
//   p[0..2][lane]: 6 x uint32_t packed as 3 x uint2 -> 64 3-bit indices for lane's 2 Q81Blocks (2*lane, 2*lane+1)
//   sc[lane]:      FP16 block scale for lane's 64 weights
//   res8[0..7]:    outward-rounded FP16 group residual + FP32 rounding slack norm for each 256-dim group
struct alignas(16) Q3Lm64Row {
    uint2 p[3][32];
    uint16_t sc[32];
    uint16_t res8[8];
};
static_assert(sizeof(Q3Lm64Row) == 848, "Q3Lm64Row must be 848 bytes");

// Two blocks of 32 odd levels per lane. Low nibbles store weights 0..15,
// high nibbles store weights 16..31. Same scale and bound groups as Q3.
struct alignas(16) Q4Lm64Row {
    uint4 p[2][32];
    uint16_t sc[32];
    uint16_t res8[8];
};
static_assert(sizeof(Q4Lm64Row) == 1104, "Q4Lm64Row must be 1104 bytes");

constexpr int kInDim = 2048;
constexpr int kScanCTAs = 256;
constexpr int kScanWaves = 4;
constexpr int kWitness = kScanCTAs * kScanWaves;
constexpr int kTop = 20;
constexpr int kCandCap = 131072;

// Symmetric heavy-1 8-level INT8 Lloyd-Max LUT: {-74, -44, -24, -8, +8, +24, +44, +74}.
// Max per-32-block |dot| = 32 * 74 * 127 = 300,736 << 2^24 (exact in FP32).
constexpr uint32_t kLutLo = 0xf8e8d4b6u;  // -74, -44, -24, -8
constexpr uint32_t kLutHi = 0x4a2c1808u;  //  +8, +24, +44, +74

struct alignas(16) LmScreenState {
    float xg8[2][8];
    int32_t prep_fallback;  // written only by x_prep/seed; read-only in scan/filter
    int32_t overflow;       // written atomically by filter; read only in indexed_argmax
    uint32_t n_cand;
    float L[2];
    float cta_pmax[2][kScanCTAs];
    int32_t cta_pid[2][kScanCTAs];
    float arg_val[2][kScanCTAs];
    int32_t arg_id[2][kScanCTAs];
    uint32_t arg_nf[2][kScanCTAs];
    uint32_t arg_done;
    int32_t witness[2][kWitness];
    float witness_val[2][kWitness];
};

struct BuildDiag {
    uint32_t bad;
    uint32_t max_l1_bits;  // positive float bits updated via atomicMax
};

static inline void check_cuda(const char* op) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("lm_head_screen: ") + op + ": " + cudaGetErrorString(err));
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ bool is_f32_nonfinite_bits(float v) {
    return (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u;
}

// Bit-identical to rdna3_mmvq::wsum32 in src/kernels/cuda/native_mmvq.cu:2710-2723 (DPP order 1,2,4,8 + permlanex16).
__device__ __forceinline__ float wsum32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
#define STRATA_RDNA3_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_RDNA3_DPP(v, 0x161);
    v += STRATA_RDNA3_DPP(v, 0x162);
    v += STRATA_RDNA3_DPP(v, 0x164);
    v += STRATA_RDNA3_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_RDNA3_DPP
    return v;
#elif defined(__HIPCC__)
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
#else
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
#endif
}

__device__ __forceinline__ float shfl_xor_f32(float v, int mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, mask);
#endif
}

__device__ __forceinline__ uint32_t shfl_u32(uint32_t v, int src) {
#if defined(__HIPCC__)
    return __shfl(v, src, 32);
#else
    return __shfl_sync(0xffffffffu, v, src);
#endif
}

__device__ __forceinline__ uint32_t ballot32(bool pred) {
#if defined(__HIPCC__)
    return uint32_t(__ballot(pred));
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

__device__ __forceinline__ int lut8_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIPCC__)
    return int(__builtin_amdgcn_perm(hi, lo, sel));
#else
    uint32_t out = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t idx = (sel >> (8 * k)) & 7u;
        const uint32_t src = (idx < 4u) ? lo : hi;
        const uint32_t b = (src >> (8u * (idx & 3u))) & 0xffu;
        out |= (b << (8 * k));
    }
    return int(out);
#endif
}

// Round finite double >= 0 upward to FP16 bits (guaranteeing __half2float(out) >= x; NaN / >65504 -> +inf 0x7c00).
__device__ __forceinline__ uint16_t f64_nonneg_to_fp16_up(double x) {
    if (!(x == x) || x > 65504.0) return 0x7c00u;
    if (x <= 0.0) return 0x0000u;
    __half h = __float2half(float(x));
    uint16_t u;
    memcpy(&u, &h, 2);
    if ((u & 0x8000u) != 0u) u = 0x0000u;
    while ((u & 0x7fffu) < 0x7c00u) {
        __half hu;
        memcpy(&hu, &u, 2);
        if (double(__half2float(hu)) >= x) break;
        ++u;
    }
    return u;
}

// Round FP32 upward to FP16 bits (guaranteeing __half2float(out) >= v; NaN/Inf/>65504 -> +inf 0x7c00).
__device__ __forceinline__ uint16_t f32_to_fp16_up_dev(float v) {
    if (is_f32_nonfinite_bits(v) || v > 65504.0f) return 0x7c00u;
    if (v < -65504.0f) return 0xfbffu;  // -65504.0f >= v
    __half h = __float2half(v);
    uint16_t u;
    memcpy(&u, &h, 2);
    const float f = __half2float(h);
    if (f < v) {
        if ((u & 0x8000u) == 0u) {
            u = uint16_t(u + 1u);
        } else if ((u & 0x7fffu) == 0u) {
            u = 0x0001u;
        } else {
            u = uint16_t(u - 1u);
        }
    }
    return u;
}

__device__ __forceinline__ int quant_lm3_dev(float v, float s) {
    const float a = fabsf(v);
    const int mag = (a < 16.0f * s) ? 0 : (a < 34.0f * s ? 1 : (a < 59.0f * s ? 2 : 3));
    return v >= 0.0f ? (4 + mag) : (3 - mag);
}

__device__ __forceinline__ void pack_32_3bit_dev(const uint8_t q[32], uint32_t& p0, uint32_t& p1, uint32_t& p2) {
    p0 = p1 = p2 = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t b[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = uint32_t(q[4 * i + k]) & 7u;
        const uint32_t byte0 = b[0] | (b[1] << 3) | ((b[2] & 3u) << 6);
        const uint32_t byte1 = (b[2] >> 2) | (b[3] << 1) | (b[4] << 4) | ((b[5] & 1u) << 7);
        const uint32_t byte2 = (b[5] >> 1) | (b[6] << 2) | (b[7] << 5);
        p0 |= (byte0 << (8 * k));
        p1 |= (byte1 << (8 * k));
        p2 |= (byte2 << (8 * k));
    }
}

// Bit-identical to q6k_kernel<2, 2, 4> in src/kernels/cuda/native_mmvq.cu:2742 for n_in == 2048.
__device__ __forceinline__ void eval_q6k_row_w2_exact(
    const uint8_t* __restrict__ w, const Q81Block* __restrict__ x0, const Q81Block* __restrict__ x1,
    int row, int lane, float& out0, float& out1) {
    constexpr int nsb = kInDim / 256;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc0 = 0.0f, acc1 = 0.0f;
    const uint8_t* wr = w + std::size_t(row) * (nsb * 210);
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + std::size_t(sb) * 210;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = int(static_cast<int8_t>(b[sc_off]));
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = int((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = int((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * float(sc);
        {
            const Q81Block* xb8 = x0 + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = STRATA_DP4A(w0, q[0], 0);
            s = STRATA_DP4A(w1, q[1], s);
            acc0 = fmaf(ds * __low2float(xb8->ds), float(s), acc0);
        }
        {
            const Q81Block* xb8 = x1 + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = STRATA_DP4A(w0, q[0], 0);
            s = STRATA_DP4A(w1, q[1], s);
            acc1 = fmaf(ds * __low2float(xb8->ds), float(s), acc1);
        }
    }
    out0 = wsum32(acc0);
    out1 = wsum32(acc1);
}

template <bool Q4>
__device__ __forceinline__ int proxy_code(float w, float scale) {
    if constexpr (Q4) {
        if (!(scale > 0.0f)) return 8;
        return int(fminf(15.0f, fmaxf(0.0f, floorf(w * (0.5f / scale) + 8.0f))));
    }
    return quant_lm3_dev(w, scale);
}

template <bool Q4>
__device__ __forceinline__ int proxy_level(int code) {
    if constexpr (Q4) return 2 * code - 15;
    constexpr int8_t lut[8] = {-74, -44, -24, -8, 8, 24, 44, 74};
    return lut[code];
}

// One Wave32 per row, 4 waves/CTA (128 threads). Runs once at NativeHead::load().
template <class Row>
__global__ void lm_head_build_kernel(
    const uint8_t* __restrict__ w_q6k, Row* __restrict__ proxy,
    int n_out, BuildDiag* __restrict__ diag) {
    constexpr bool Q4 = std::is_same_v<Row, Q4Lm64Row>;
    const int wid = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * 4 + wid;
    const bool active = row < n_out;

    const int sb = lane >> 2;        // 0..7 (group index == Q6_K superblock)
    const int n = (lane >> 1) & 1;   // 0..1
    const int half_n = lane & 1;     // 0..1 (qd in {0,1} or {2,3})

    double r2_l = 0.0, w2_l = 0.0, p2_l = 0.0, wl1_l = 0.0, pl1_l = 0.0;
    if (active) {
        const uint8_t* b = w_q6k + std::size_t(row) * (8 * 210) + std::size_t(sb) * 210;
        uint16_t dh;
        memcpy(&dh, b + 208, 2);
        if ((dh & 0x7c00u) == 0x7c00u) {
            atomicOr(&diag->bad, 1u);
        }
        const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        const uint8_t* ql_n = b + n * 64;
        const uint8_t* qh_n = b + 128 + n * 32;
        const int8_t* sc_n = reinterpret_cast<const int8_t*>(b + 192 + n * 8);

        float w[64];
        float s2 = 0.0f;
        for (int sub = 0; sub < 2; ++sub) {
            const int qd = 2 * half_n + sub;
            const int hs = 2 * qd;
            const uint8_t* ql_q = ql_n + (qd & 1) * 32;
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const float ds = d * float(sc_n[is + 2 * qd]);  // exact FP32 ds matching q6k_kernel:2769
                const uint8_t qlv = ql_q[l];
                const int lo4 = (qd >= 2) ? int(qlv >> 4) : int(qlv & 0x0fu);
                const int hi2 = int((qh_n[l] >> hs) & 3u);
                const int q6 = (lo4 | (hi2 << 4)) - 32;
                const float wf = ds * float(q6);
                w[sub * 32 + l] = wf;
                s2 += wf * wf;
            }
        }

        const float sig = sqrtf(s2 * (1.0f / 64.0f));
        float s = (sig > 0.0f) ? (sig / (Q4 ? 5.85f : 33.5f)) : 0.0f;
        if (s > 0.0f && !is_f32_nonfinite_bits(s)) {
            for (int it = 0; it < (Q4 ? 6 : 3); ++it) {
                float num = 0.0f, den = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    const float qf = float(proxy_level<Q4>(proxy_code<Q4>(w[i], s)));
                    num += w[i] * qf;
                    den += qf * qf;
                }
                s = (den > 0.0f) ? fmaxf(0.0f, num / den) : 0.0f;
            }
        } else {
            s = 0.0f;
        }
        if (is_f32_nonfinite_bits(s) || s > 65504.0f) s = 65504.0f;
        const __half sh_h = __float2half(s);
        uint16_t sh = 0u;
        memcpy(&sh, &sh_h, 2);
        if ((sh & 0x7c00u) == 0x7c00u || (sh & 0x8000u) != 0u) sh = 0u;
        __half sh_clean;
        memcpy(&sh_clean, &sh, 2);
        const float sf = __half2float(sh_clean);

        uint8_t q[64];
        for (int i = 0; i < 64; ++i) {
            const int idx = proxy_code<Q4>(w[i], sf);
            q[i] = uint8_t(idx);
            const double we = double(w[i]);
            const double wp = double(sf) * double(proxy_level<Q4>(idx));
            const double e = we - wp;
            r2_l += e * e;
            w2_l += we * we;
            p2_l += wp * wp;
            wl1_l += fabs(we);
            pl1_l += fabs(wp);
        }

        Row* pr = proxy + row;
        if constexpr (Q4) {
            for (int j = 0; j < 2; ++j) {
                uint4 v;
                for (int i = 0; i < 16; ++i)
                    reinterpret_cast<unsigned char*>(&v)[i] = q[j * 32 + i] | (q[j * 32 + i + 16] << 4);
                pr->p[j][lane] = v;
            }
        } else {
            uint32_t p0, p1, p2, p3, p4, p5;
            pack_32_3bit_dev(q, p0, p1, p2);
            pack_32_3bit_dev(q + 32, p3, p4, p5);

            pr->p[0][lane] = make_uint2(p0, p1);
            pr->p[1][lane] = make_uint2(p2, p3);
            pr->p[2][lane] = make_uint2(p4, p5);
        }
        pr->sc[lane] = sh;
    }

    // Reduce 4 lanes per group (256 dims) in FP64 via LDS (4 waves x 32 lanes).
    __shared__ double s_r2[4][32];
    __shared__ double s_w2[4][32];
    __shared__ double s_p2[4][32];
    __shared__ double s_l1[4][32];
    s_r2[wid][lane] = r2_l;
    s_w2[wid][lane] = w2_l;
    s_p2[wid][lane] = p2_l;
    s_l1[wid][lane] = (wl1_l > pl1_l) ? wl1_l : pl1_l;
    __syncthreads();

    if (active && (lane & 3) == 0) {
        const int base = lane;
        const double r2_g = s_r2[wid][base] + s_r2[wid][base + 1] + s_r2[wid][base + 2] + s_r2[wid][base + 3];
        const double w2_g = s_w2[wid][base] + s_w2[wid][base + 1] + s_w2[wid][base + 2] + s_w2[wid][base + 3];
        const double p2_g = s_p2[wid][base] + s_p2[wid][base + 1] + s_p2[wid][base + 2] + s_p2[wid][base + 3];
        // Fold conservative FP32 rounding slack (1e-4 > 60x gamma_14) into outward-rounded FP16 res8[sb].
        const double rg = sqrt(r2_g) + 1.0e-4 * (sqrt(w2_g) + sqrt(p2_g));
        proxy[row].res8[sb] = f64_nonneg_to_fp16_up(rg);
    }
    if (active && lane == 0) {
        double row_l1 = 0.0;
        for (int i = 0; i < 32; ++i) row_l1 += s_l1[wid][i];
        float l1_up = float(row_l1 * 1.001);
        if (is_f32_nonfinite_bits(l1_up)) {
            atomicOr(&diag->bad, 1u);
        } else {
            atomicMax(&diag->max_l1_bits, __float_as_uint(l1_up));
        }
    }
}

// 1 CTA, 64 threads (wave 0 -> col 0, wave 1 -> col 1).
__global__ void q3lm_x_prep_w2_kernel(
    const Q81Block* __restrict__ x, float max_row_l1, LmScreenState* __restrict__ st) {
    const int c = int(threadIdx.x) >> 5;
    const int l = int(threadIdx.x) & 31;
    const int grp = l >> 2;

    const Q81Block* b0 = x + c * 64 + 2 * l;
    const Q81Block* b1 = b0 + 1;
    uint16_t d0h, d1h;
    memcpy(&d0h, &b0->ds, 2);
    memcpy(&d1h, &b1->ds, 2);
    int bad = ((d0h & 0x7c00u) == 0x7c00u) || ((d1h & 0x7c00u) == 0x7c00u);
    const float d0 = __half2float(*reinterpret_cast<const __half*>(&d0h));
    const float d1 = __half2float(*reinterpret_cast<const __half*>(&d1h));
    float amax_d = fmaxf(fabsf(d0), fabsf(d1));

    int sq0 = 0, sq1 = 0;
    const int* q0 = reinterpret_cast<const int*>(b0->qs);
    const int* q1 = reinterpret_cast<const int*>(b1->qs);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sq0 = STRATA_DP4A(q0[i], q0[i], sq0);
        sq1 = STRATA_DP4A(q1[i], q1[i], sq1);
    }

    // Group norm-squared in FP64 (1.0002 outward margin covers FP64 accumulation and FP64->FP32 rounding).
    __shared__ double s_s2[2][32];
    s_s2[c][l] = (double(d0) * double(d0)) * double(sq0) + (double(d1) * double(d1)) * double(sq1);
    __syncthreads();

    float gn = 0.0f;
    if ((l & 3) == 0) {
        const double s2_g = s_s2[c][l] + s_s2[c][l + 1] + s_s2[c][l + 2] + s_s2[c][l + 3];
        gn = float(sqrt(s2_g) * 1.0002);
        st->xg8[c][grp] = gn;
        if (is_f32_nonfinite_bits(gn)) bad = 1;
    }

    for (int off = 16; off > 0; off >>= 1) amax_d = fmaxf(amax_d, shfl_xor_f32(amax_d, off));
    // With finite FP16 scales on both weights and activations (|q8| <= 128), every q6k_kernel intermediate is
    // bounded by < 2^62 (proxy < 2^57) << FLT_MAX (2^128). Keep a defensive L1 cap as well.
    if (is_f32_nonfinite_bits(amax_d) || is_f32_nonfinite_bits(max_row_l1) ||
        amax_d * max_row_l1 > 1.0e28f) {
        bad = 1;
    }

    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) {
        st->prep_fallback = bad ? 1 : 0;
        st->overflow = 0;
        st->n_cand = 0u;
        st->arg_done = 0u;
    }
}

__device__ __forceinline__ void proxy_dots(
    const Q3Lm64Row* rr, int lane, const int* q0a, const int* q1a, const int* q0b, const int* q1b,
    int& d0a, int& d1a, int& d0b, int& d1b) {
    constexpr uint32_t M7 = 0x07070707u;
    const uint2 u0 = rr->p[0][lane];
    const uint2 u1 = rr->p[1][lane];
    const uint2 u2 = rr->p[2][lane];
    const uint32_t p0 = u0.x, p1 = u0.y, p2 = u1.x;
    const uint32_t p3 = u1.y, p4 = u2.x, p5 = u2.y;
    {
        const uint32_t s0 = p0 & M7;
        const uint32_t s1 = (p0 >> 3) & M7;
        const uint32_t s2 = ((p0 >> 6) & 0x03030303u) | ((p1 & 0x01010101u) << 2);
        const uint32_t s3 = (p1 >> 1) & M7;
        const uint32_t s4 = (p1 >> 4) & M7;
        const uint32_t s5 = ((p1 >> 7) & 0x01010101u) | ((p2 & 0x03030303u) << 1);
        const uint32_t s6 = (p2 >> 2) & M7;
        const uint32_t s7 = (p2 >> 5) & M7;
        int w;
        w = lut8_perm(kLutHi, kLutLo, s0); d0a = STRATA_DP4A(w, q0a[0], d0a); d1a = STRATA_DP4A(w, q1a[0], d1a);
        w = lut8_perm(kLutHi, kLutLo, s1); d0a = STRATA_DP4A(w, q0a[1], d0a); d1a = STRATA_DP4A(w, q1a[1], d1a);
        w = lut8_perm(kLutHi, kLutLo, s2); d0a = STRATA_DP4A(w, q0a[2], d0a); d1a = STRATA_DP4A(w, q1a[2], d1a);
        w = lut8_perm(kLutHi, kLutLo, s3); d0a = STRATA_DP4A(w, q0a[3], d0a); d1a = STRATA_DP4A(w, q1a[3], d1a);
        w = lut8_perm(kLutHi, kLutLo, s4); d0a = STRATA_DP4A(w, q0a[4], d0a); d1a = STRATA_DP4A(w, q1a[4], d1a);
        w = lut8_perm(kLutHi, kLutLo, s5); d0a = STRATA_DP4A(w, q0a[5], d0a); d1a = STRATA_DP4A(w, q1a[5], d1a);
        w = lut8_perm(kLutHi, kLutLo, s6); d0a = STRATA_DP4A(w, q0a[6], d0a); d1a = STRATA_DP4A(w, q1a[6], d1a);
        w = lut8_perm(kLutHi, kLutLo, s7); d0a = STRATA_DP4A(w, q0a[7], d0a); d1a = STRATA_DP4A(w, q1a[7], d1a);
    }
    {
        const uint32_t s0 = p3 & M7;
        const uint32_t s1 = (p3 >> 3) & M7;
        const uint32_t s2 = ((p3 >> 6) & 0x03030303u) | ((p4 & 0x01010101u) << 2);
        const uint32_t s3 = (p4 >> 1) & M7;
        const uint32_t s4 = (p4 >> 4) & M7;
        const uint32_t s5 = ((p4 >> 7) & 0x01010101u) | ((p5 & 0x03030303u) << 1);
        const uint32_t s6 = (p5 >> 2) & M7;
        const uint32_t s7 = (p5 >> 5) & M7;
        int w;
        w = lut8_perm(kLutHi, kLutLo, s0); d0b = STRATA_DP4A(w, q0b[0], d0b); d1b = STRATA_DP4A(w, q1b[0], d1b);
        w = lut8_perm(kLutHi, kLutLo, s1); d0b = STRATA_DP4A(w, q0b[1], d0b); d1b = STRATA_DP4A(w, q1b[1], d1b);
        w = lut8_perm(kLutHi, kLutLo, s2); d0b = STRATA_DP4A(w, q0b[2], d0b); d1b = STRATA_DP4A(w, q1b[2], d1b);
        w = lut8_perm(kLutHi, kLutLo, s3); d0b = STRATA_DP4A(w, q0b[3], d0b); d1b = STRATA_DP4A(w, q1b[3], d1b);
        w = lut8_perm(kLutHi, kLutLo, s4); d0b = STRATA_DP4A(w, q0b[4], d0b); d1b = STRATA_DP4A(w, q1b[4], d1b);
        w = lut8_perm(kLutHi, kLutLo, s5); d0b = STRATA_DP4A(w, q0b[5], d0b); d1b = STRATA_DP4A(w, q1b[5], d1b);
        w = lut8_perm(kLutHi, kLutLo, s6); d0b = STRATA_DP4A(w, q0b[6], d0b); d1b = STRATA_DP4A(w, q1b[6], d1b);
        w = lut8_perm(kLutHi, kLutLo, s7); d0b = STRATA_DP4A(w, q0b[7], d0b); d1b = STRATA_DP4A(w, q1b[7], d1b);
    }
}

__device__ __forceinline__ int odd_levels(uint32_t packed, int shift) {
    // Per-byte 2*code-15 without borrowing across bytes; range [-15,15].
    return int((2 * ((packed >> shift) & 0x0f0f0f0fu) + 0x71717171u) ^ 0x80808080u);
}

__device__ __forceinline__ void proxy_dots(
    const Q4Lm64Row* rr, int lane, const int* q0a, const int* q1a, const int* q0b, const int* q1b,
    int& d0a, int& d1a, int& d0b, int& d1b) {
    const uint4 a = rr->p[0][lane], b = rr->p[1][lane];
    const uint32_t wa[] = {a.x, a.y, a.z, a.w}, wb[] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int u = odd_levels(wa[i % 4], (i / 4) * 4);
        const int v = odd_levels(wb[i % 4], (i / 4) * 4);
        d0a = STRATA_DP4A(u, q0a[i], d0a); d1a = STRATA_DP4A(u, q1a[i], d1a);
        d0b = STRATA_DP4A(v, q0b[i], d0b); d1b = STRATA_DP4A(v, q1b[i], d1b);
    }
}

template <class Row>
__launch_bounds__(32 * kScanWaves, 4)
__global__ void lm_scan_w2_kernel(
    const Row* __restrict__ rows, const Q81Block* __restrict__ x,
    uint32_t* __restrict__ ub16_pair, int n_out, LmScreenState* __restrict__ st) {
    if (st->prep_fallback != 0) return;

    __shared__ Q81Block sx[2][64];
    sx[threadIdx.x >> 6][threadIdx.x & 63] = x[threadIdx.x];
    __syncthreads();

    const int lane = int(threadIdx.x) & 31;
    const int wid = int(threadIdx.x) >> 5;
    const int chunk = (n_out + kScanCTAs - 1) / kScanCTAs;
    const int r_lo = int(blockIdx.x) * chunk;
    const int r_hi = min(n_out, r_lo + chunk);

    const float dx0a = __low2float(sx[0][2 * lane].ds), dx0b = __low2float(sx[0][2 * lane + 1].ds);
    const float dx1a = __low2float(sx[1][2 * lane].ds), dx1b = __low2float(sx[1][2 * lane + 1].ds);
    const int* q0a = reinterpret_cast<const int*>(sx[0][2 * lane].qs);
    const int* q0b = reinterpret_cast<const int*>(sx[0][2 * lane + 1].qs);
    const int* q1a = reinterpret_cast<const int*>(sx[1][2 * lane].qs);
    const int* q1b = reinterpret_cast<const int*>(sx[1][2 * lane + 1].qs);

    const float xg0 = (lane < 8) ? st->xg8[0][lane] : 0.0f;
    const float xg1 = (lane < 8) ? st->xg8[1][lane] : 0.0f;

    // A contiguous chunk can contain many high-scoring nearby vocabulary IDs.
    // Disperse the top-20 witnesses across 1024 disjoint residue classes instead.
    constexpr bool Q4 = std::is_same_v<Row, Q4Lm64Row>;
    const int residue = int(blockIdx.x) * kScanWaves + wid;
    float best_p0 = __int_as_float(0xff800000);
    float best_p1 = __int_as_float(0xff800000);
    int32_t best_id0 = 0;
    int32_t best_id1 = 0;

    for (int r = Q4 ? residue : r_lo + wid; r < (Q4 ? n_out : r_hi); r += Q4 ? kWitness : kScanWaves) {
        const Row* rr = rows + r;
        const float sw = __half2float(*reinterpret_cast<const __half*>(&rr->sc[lane]));
        const float r8 = (lane < 8) ? __half2float(*reinterpret_cast<const __half*>(&rr->res8[lane])) : 0.0f;

        int d0a = 0, d1a = 0, d0b = 0, d1b = 0;
        proxy_dots(rr, lane, q0a, q1a, q0b, q1b, d0a, d1a, d0b, d1b);
        const float pr0 = wsum32(sw * fmaf(dx0a, float(d0a), dx0b * float(d0b)));
        const float pr1 = wsum32(sw * fmaf(dx1a, float(d1a), dx1b * float(d1b)));

        float e0 = r8 * xg0;
        float e1 = r8 * xg1;
        e0 += shfl_xor_f32(e0, 4); e0 += shfl_xor_f32(e0, 2); e0 += shfl_xor_f32(e0, 1);
        e1 += shfl_xor_f32(e1, 4); e1 += shfl_xor_f32(e1, 2); e1 += shfl_xor_f32(e1, 1);

        if (lane == 0) {
            // Outward slack covering e sum rounding, pr+e rounding, and FTZ/subnormal floor (4096 * 2^-126 ~ 5e-35).
            const float u0_f = (pr0 + e0 * 1.0002f) + (fabsf(pr0) + e0) * 1.0e-5f + 1.0e-30f;
            const float u1_f = (pr1 + e1 * 1.0002f) + (fabsf(pr1) + e1) * 1.0e-5f + 1.0e-30f;
            const uint32_t pair = uint32_t(f32_to_fp16_up_dev(u0_f)) |
                                  (uint32_t(f32_to_fp16_up_dev(u1_f)) << 16);
            ub16_pair[r] = pair;
            if (pr0 > best_p0) { best_p0 = pr0; best_id0 = r; }
            if (pr1 > best_p1) { best_p1 = pr1; best_id1 = r; }
        }
    }

    if constexpr (Q4) {
        if (lane == 0) {
            st->witness[0][residue] = best_id0;
            st->witness[1][residue] = best_id1;
        }
        return;
    }
    __shared__ float sp0[kScanWaves], sp1[kScanWaves];
    __shared__ int32_t sid0[kScanWaves], sid1[kScanWaves];
    if (lane == 0) {
        sp0[wid] = best_p0; sid0[wid] = best_id0;
        sp1[wid] = best_p1; sid1[wid] = best_id1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bp0 = sp0[0], bp1 = sp1[0];
        int32_t bi0 = sid0[0], bi1 = sid1[0];
        for (int w = 1; w < kScanWaves; ++w) {
            if (sp0[w] > bp0) { bp0 = sp0[w]; bi0 = sid0[w]; }
            if (sp1[w] > bp1) { bp1 = sp1[w]; bi1 = sid1[w]; }
        }
        st->cta_pmax[0][blockIdx.x] = bp0; st->cta_pid[0][blockIdx.x] = bi0;
        st->cta_pmax[1][blockIdx.x] = bp1; st->cta_pid[1][blockIdx.x] = bi1;
    }
}

// 1 CTA, 96 threads (3 waves): reduces 256 CTA proxy argmaxes and evaluates exact q6k_kernel<2,2,4> math
// on pa0, pa1, and d_tokens[1] so L[0], L[1] are exact logits of valid vocabulary rows.
__global__ void q3lm_seed_w2_kernel(
    const uint8_t* __restrict__ w_q6k, const Q81Block* __restrict__ x,
    const int32_t* __restrict__ d_tokens, int n_out, LmScreenState* __restrict__ st) {
    if (st->prep_fallback != 0) return;

    __shared__ int32_t s_pa[3];
    if (threadIdx.x == 0) {
        float bp0 = __int_as_float(0xff800000);
        float bp1 = __int_as_float(0xff800000);
        int32_t bi0 = 0, bi1 = 0;
        for (int i = 0; i < kScanCTAs; ++i) {
            if (st->cta_pmax[0][i] > bp0) { bp0 = st->cta_pmax[0][i]; bi0 = st->cta_pid[0][i]; }
            if (st->cta_pmax[1][i] > bp1) { bp1 = st->cta_pmax[1][i]; bi1 = st->cta_pid[1][i]; }
        }
        const int32_t dt = (d_tokens != nullptr) ? d_tokens[1] : 0;
        s_pa[0] = (bi0 >= 0 && bi0 < n_out) ? bi0 : 0;
        s_pa[1] = (bi1 >= 0 && bi1 < n_out) ? bi1 : 0;
        s_pa[2] = (dt >= 0 && dt < n_out) ? dt : 0;
    }
    __syncthreads();

    const int wid = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    __shared__ float ex0[3], ex1[3];
    if (wid < 3) {
        float v0, v1;
        eval_q6k_row_w2_exact(w_q6k, x, x + 64, s_pa[wid], lane, v0, v1);
        if (lane == 0) {
            ex0[wid] = v0;
            ex1[wid] = v1;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (is_f32_nonfinite_bits(ex0[0]) || is_f32_nonfinite_bits(ex0[1]) || is_f32_nonfinite_bits(ex0[2]) ||
            is_f32_nonfinite_bits(ex1[0]) || is_f32_nonfinite_bits(ex1[1]) || is_f32_nonfinite_bits(ex1[2])) {
            st->prep_fallback = 1;
            return;
        }
        st->L[0] = fmaxf(ex0[0], fmaxf(ex0[1], ex0[2]));
        st->L[1] = fmaxf(ex1[0], fmaxf(ex1[1], ex1[2]));
    }
}

__global__ void lm_witness_kernel(const uint8_t* w, const Q81Block* x, int n, LmScreenState* st) {
    if (st->prep_fallback) return;
    const int i = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int c = int(blockIdx.y), lane = int(threadIdx.x) & 31;
    const int r = st->witness[c][i];
    const bool valid = r >= 0 && r < n && r % kWitness == i;
    float a, b;
    eval_q6k_row_w2_exact(w, x, x + 64, valid ? r : 0, lane, a, b);
    if (lane == 0) {
        const float v = c ? b : a;
        if (valid && is_f32_nonfinite_bits(v)) atomicExch(&st->overflow, 1);
        st->witness_val[c][i] = valid ? v : __int_as_float(0xff800000);
    }
}

// Bitonic descending rank within one column. Fewer than 20 distinct witnesses
// leaves a threshold of -inf, so that column cannot discard anything.
__global__ void lm_lower20_kernel(LmScreenState* st) {
    if (st->prep_fallback) return;
    const int i = int(threadIdx.x), c = int(blockIdx.x);
    __shared__ float scores[kWitness];
    scores[i] = st->witness_val[c][i];
    __syncthreads();
    for (int k = 2; k <= kWitness; k *= 2) {
        for (int j = k / 2; j; j /= 2) {
            const int b = i ^ j;
            if (b > i) {
                const float u = scores[i], v = scores[b];
                scores[i] = (i & k) ? fminf(u, v) : fmaxf(u, v);
                scores[b] = (i & k) ? fmaxf(u, v) : fminf(u, v);
            }
            __syncthreads();
        }
    }
    if (i == 0) st->L[c] = scores[kTop - 1];
}

__global__ void lm_clear_logits_kernel(float* logits, int n) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) logits[i] = __int_as_float(0xff800000);
}

__global__ void q3lm_filter_w2_kernel(
    const uint32_t* __restrict__ ub16_pair, int n_out,
    LmScreenState* __restrict__ st, int32_t* __restrict__ cand_idx) {
    // prep_fallback is immutable during filter; overflow is written via atomicExch and read only in the next kernel.
    if (st->prep_fallback != 0) return;

    const float L0 = st->L[0], L1 = st->L[1];
    const int chunk = (n_out + int(gridDim.x) - 1) / int(gridDim.x);
    const int r_lo = int(blockIdx.x) * chunk;
    const int r_hi = min(n_out, r_lo + chunk);
    const int lane = int(threadIdx.x) & 31;

    for (int base = r_lo + (int(threadIdx.x) - lane); base < r_hi; base += int(blockDim.x)) {
        const int r = base + lane;
        bool hit = false;
        if (r < r_hi) {
            const uint32_t pair = ub16_pair[r];
            __half2 h2;
            memcpy(&h2, &pair, 4);
            const float u0 = __low2float(h2);
            const float u1 = __high2float(h2);
            // NaN-safe: !(NaN < L) is true, so any NaN/+inf bound always survives.
            hit = !(u0 < L0) || !(u1 < L1);
        }
        const uint32_t mask = ballot32(hit);
        if (mask != 0u) {
            const uint32_t cnt = uint32_t(__popc(mask));
            uint32_t off = 0u;
            if (lane == 0) off = atomicAdd(&st->n_cand, cnt);
            off = shfl_u32(off, 0);
            if (off >= uint32_t(kCandCap) || cnt > uint32_t(kCandCap) - off) {
                if (lane == 0) atomicExch(&st->overflow, 1);
                return;
            }
            if (hit) {
                const uint32_t rank = uint32_t(__popc(mask & ((1u << lane) - 1u)));
                cand_idx[off + rank] = r;
            }
        }
    }
}

__launch_bounds__(32 * kScanWaves)
__global__ void q6k_indexed_argmax_w2_kernel(
    const uint8_t* __restrict__ w_q6k, const Q81Block* __restrict__ x,
    int n_out, LmScreenState* __restrict__ st, const int32_t* __restrict__ cand_idx,
    int32_t* __restrict__ out_ids, uint32_t* __restrict__ nf_flags, float* __restrict__ logits) {
    __shared__ Q81Block sx[2][64];
    sx[threadIdx.x >> 6][threadIdx.x & 63] = x[threadIdx.x];
    __syncthreads();

    const int lane = int(threadIdx.x) & 31;
    const int wid = int(threadIdx.x) >> 5;
    const uint32_t nc = st->n_cand;
    // Defensive fail-closed: fallback if flagged, overflowed, or too few candidates.
    const bool fb = (st->prep_fallback != 0) || (st->overflow != 0) || (nc < (logits ? kTop : 1u)) || (nc > uint32_t(kCandCap));
    const int count = fb ? n_out : int(nc);

    const int chunk = (count + kScanCTAs - 1) / kScanCTAs;
    const int i_lo = int(blockIdx.x) * chunk;
    const int i_hi = min(count, i_lo + chunk);

    const float neg_inf = __int_as_float(0xff800000);
    float bv0 = neg_inf;
    float bv1 = neg_inf;
    int32_t bi0 = n_out;
    int32_t bi1 = n_out;
    uint32_t nf0 = 0u, nf1 = 0u;

    for (int i = i_lo + wid; i < i_hi; i += kScanWaves) {
        const int r = fb ? i : cand_idx[i];
        float v0, v1;
        eval_q6k_row_w2_exact(w_q6k, sx[0], sx[1], r, lane, v0, v1);
        if (lane == 0) {
            if (logits) {
                logits[r] = v0;
                logits[n_out + r] = v1;
            }
            if (is_f32_nonfinite_bits(v0)) nf0 = 1u;
            if (is_f32_nonfinite_bits(v1)) nf1 = 1u;
            // Match argmax_rows_kernel: only values strictly > -inf win; ties go to smallest global ID.
            if (v0 > bv0 || (bi0 < n_out && v0 == bv0 && r < bi0)) { bv0 = v0; bi0 = r; }
            if (v1 > bv1 || (bi1 < n_out && v1 == bv1 && r < bi1)) { bv1 = v1; bi1 = r; }
        }
    }

    __shared__ float sv0[kScanWaves], sv1[kScanWaves];
    __shared__ int32_t si0[kScanWaves], si1[kScanWaves];
    __shared__ uint32_t snf0[kScanWaves], snf1[kScanWaves];
    if (lane == 0) {
        sv0[wid] = bv0; si0[wid] = bi0; snf0[wid] = nf0;
        sv1[wid] = bv1; si1[wid] = bi1; snf1[wid] = nf1;
    }
    __syncthreads();

    __shared__ bool last;
    if (threadIdx.x == 0) {
        float b0 = sv0[0], b1 = sv1[0];
        int32_t i0 = si0[0], i1 = si1[0];
        uint32_t f0 = snf0[0], f1 = snf1[0];
        for (int w = 1; w < kScanWaves; ++w) {
            if (sv0[w] > b0 || (i0 < n_out && sv0[w] == b0 && si0[w] < i0)) { b0 = sv0[w]; i0 = si0[w]; }
            if (sv1[w] > b1 || (i1 < n_out && sv1[w] == b1 && si1[w] < i1)) { b1 = sv1[w]; i1 = si1[w]; }
            f0 |= snf0[w];
            f1 |= snf1[w];
        }
        st->arg_val[0][blockIdx.x] = b0; st->arg_id[0][blockIdx.x] = i0; st->arg_nf[0][blockIdx.x] = f0;
        st->arg_val[1][blockIdx.x] = b1; st->arg_id[1][blockIdx.x] = i1; st->arg_nf[1][blockIdx.x] = f1;
        __threadfence();
        last = (atomicAdd(&st->arg_done, 1u) == uint32_t(kScanCTAs - 1));
    }
    __syncthreads();
    if (!last) return;

    __threadfence();
    if (threadIdx.x == 0) {
        float b0 = neg_inf;
        float b1 = neg_inf;
        int32_t i0 = n_out, i1 = n_out;
        uint32_t f0 = 0u, f1 = 0u;
        for (int k = 0; k < kScanCTAs; ++k) {
            const float v0 = ((volatile const float*)st->arg_val[0])[k];
            const int32_t r0 = ((volatile const int32_t*)st->arg_id[0])[k];
            if (v0 > b0 || (i0 < n_out && v0 == b0 && r0 < i0)) { b0 = v0; i0 = r0; }
            const float v1 = ((volatile const float*)st->arg_val[1])[k];
            const int32_t r1 = ((volatile const int32_t*)st->arg_id[1])[k];
            if (v1 > b1 || (i1 < n_out && v1 == b1 && r1 < i1)) { b1 = v1; i1 = r1; }
            f0 |= ((volatile const uint32_t*)st->arg_nf[0])[k];
            f1 |= ((volatile const uint32_t*)st->arg_nf[1])[k];
        }
        out_ids[0] = (i0 < n_out) ? i0 : 0;
        out_ids[1] = (i1 < n_out) ? i1 : 0;
        // Aggregate per-row nonfinite OR into slot 0 and clear remaining slots (matches Verifier::note_nonfinite).
        if (nf_flags != nullptr) {
            nf_flags[0] = f0;
            nf_flags[kNonfiniteBlocks] = f1;
            for (int b = 1; b < kNonfiniteBlocks; ++b) {
                nf_flags[b] = 0u;
                nf_flags[kNonfiniteBlocks + b] = 0u;
            }
        }
        st->arg_done = 0u;
    }
}

}  // namespace

bool lm_head_screen_wanted() {
#if defined(__HIPCC__)
    // Respect both our escape hatch and STRATA_RDNA3_MMVQ=0 (which disables stock RDNA3 q6k_kernel<2,2,4>).
    const char* rdna3_env = std::getenv("STRATA_RDNA3_MMVQ");
    if (rdna3_env != nullptr && std::strcmp(rdna3_env, "0") == 0) return false;
    const char* env = std::getenv("STRATA_LM_HEAD_SCREEN");
    if (env != nullptr && std::strcmp(env, "0") == 0) return false;
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (p.warpSize != 32) return false;
    // Qualified default-on on gfx1103 (Radeon 780M); opt-in on other RDNA3 parts via STRATA_LM_HEAD_SCREEN=1.
    if (gfx_arch_is(p.gcnArchName, "gfx1103")) return true;
    return env != nullptr && std::strcmp(env, "1") == 0 && gfx_arch_is_rdna3(p.gcnArchName);
#else
    return false;
#endif
}

bool lm_head_top20_wanted() {
#if defined(__HIPCC__) && defined(STRATA_PHOENIX_FRONTIER)
    const char* opt = std::getenv("STRATA_PHOENIX_LM_TOP20");
    if (!opt || std::strcmp(opt, "1") != 0 || !lm_head_screen_wanted()) return false;
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return gfx_arch_is(p.gcnArchName, "gfx1103");
#else
    return false;
#endif
}

uint64_t lm_head_screen_proxy_bytes(int n_out, bool top20) {
    if (n_out <= 0) return 0;
    return uint64_t(n_out) * (top20 ? sizeof(Q4Lm64Row) : sizeof(Q3Lm64Row));
}

uint64_t lm_head_screen_scratch_bytes() {
    const uint64_t state_b = (sizeof(LmScreenState) + 63u) & ~uint64_t(63u);
    return state_b + uint64_t(kCandCap) * sizeof(int32_t);
}

bool lm_head_screen_build(const void* q6k_weights, void* proxy_out, LmHeadScreenMeta& meta,
                          int n_in, int n_out, void* stream, bool top20) {
    meta = LmHeadScreenMeta{};
    if (!q6k_weights || !proxy_out || n_in != kInDim || n_out <= 0) return false;

    BuildDiag* d_diag = nullptr;
    if (cudaMalloc(&d_diag, sizeof(BuildDiag)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (cudaMemsetAsync(d_diag, 0, sizeof(BuildDiag), s) != cudaSuccess) {
        (void) cudaFree(d_diag);
        (void) cudaGetLastError();
        return false;
    }
    const int blocks = (n_out + 3) / 4;
    auto* w = static_cast<const uint8_t*>(q6k_weights);
    if (top20) lm_head_build_kernel<<<blocks, 128, 0, s>>>(w, static_cast<Q4Lm64Row*>(proxy_out), n_out, d_diag);
    else lm_head_build_kernel<<<blocks, 128, 0, s>>>(w, static_cast<Q3Lm64Row*>(proxy_out), n_out, d_diag);
    BuildDiag h_diag{};
    const cudaError_t e1 = cudaMemcpyAsync(&h_diag, d_diag, sizeof(BuildDiag), cudaMemcpyDeviceToHost, s);
    const cudaError_t e2 = cudaStreamSynchronize(s);
    (void) cudaFree(d_diag);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    float max_l1 = 0.0f;
    std::memcpy(&max_l1, &h_diag.max_l1_bits, sizeof(float));
    if (h_diag.bad != 0u || !std::isfinite(max_l1) || max_l1 < 0.0f) return false;
    meta.max_row_l1 = max_l1;
    meta.top20 = top20;
    meta.valid = true;
    return true;
}

void lm_head_screen_w2(const void* q6k_weights, const void* proxy, const LmHeadScreenMeta& meta,
                       const void* x_q8_1, void* ub_scratch, void* screen_scratch,
                       const int32_t* d_tokens, int n_in, int n_out,
                       int32_t* out_ids, uint32_t* nf_flags, void* stream) {
    if (!q6k_weights || !proxy || !meta.valid || !x_q8_1 || !ub_scratch || !screen_scratch ||
        !out_ids || n_in != kInDim || n_out <= 0) {
        throw std::invalid_argument("lm_head_screen_w2: invalid arguments");
    }
    const uint64_t state_b = (sizeof(LmScreenState) + 63u) & ~uint64_t(63u);
    auto* st = static_cast<LmScreenState*>(screen_scratch);
    auto* cand = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(screen_scratch) + state_b);
    auto* x = static_cast<const Q81Block*>(x_q8_1);
    auto* w = static_cast<const uint8_t*>(q6k_weights);
    auto* logits = meta.top20 ? static_cast<float*>(ub_scratch) : nullptr;
    auto* ub = static_cast<uint32_t*>(ub_scratch);
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    q3lm_x_prep_w2_kernel<<<1, 64, 0, s>>>(x, meta.max_row_l1, st);
    if (meta.top20) {
        auto* p = static_cast<const Q4Lm64Row*>(proxy);
        lm_scan_w2_kernel<<<kScanCTAs, 32 * kScanWaves, 0, s>>>(p, x, ub, n_out, st);
        lm_witness_kernel<<<dim3(kWitness / 4, 2), 128, 0, s>>>(w, x, n_out, st);
        lm_lower20_kernel<<<2, kWitness, 0, s>>>(st);
    } else {
        auto* p = static_cast<const Q3Lm64Row*>(proxy);
        lm_scan_w2_kernel<<<kScanCTAs, 32 * kScanWaves, 0, s>>>(p, x, ub, n_out, st);
        q3lm_seed_w2_kernel<<<1, 96, 0, s>>>(w, x, d_tokens, n_out, st);
    }
    q3lm_filter_w2_kernel<<<256, 256, 0, s>>>(ub, n_out, st, cand);
    // Only now is the upper-bound buffer free for the sparse sampler input.
    if (logits) lm_clear_logits_kernel<<<(2 * n_out + 255) / 256, 256, 0, s>>>(logits, 2 * n_out);
    q6k_indexed_argmax_w2_kernel<<<kScanCTAs, 32 * kScanWaves, 0, s>>>(w, x, n_out, st, cand, out_ids, nf_flags, logits);
    check_cuda("lm_head_screen_w2");
}

}  // namespace strata::kernels
