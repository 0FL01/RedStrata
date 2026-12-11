// Register-held quantized FP16 WMMA dense GEMM & fused Q6_K HC up-mix for RDNA3 (gfx11),
// adapted from Gufo's RoutedDownF16Kernel / DenseF16GEMMKernel register-weight dataflow with
// 780M 1 MiB X-in-L2 rastering and coalesced float4 epilogue.
//
// Active only under STRATA_PHOENIX_APPROX_PREFILL=1 (exact prefill path stays untouched).

#include "strata/prefill/dense_quant_wmma.hpp"
#include "strata/core/phoenix_exact.hpp"
#if defined(STRATA_PHOENIX_GDN_PROJ_L2)
#include "strata/core/geometry.hpp"
#endif
#include "strata/kernels/qsa_select.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::prefill {
namespace {

#if defined(STRATA_PHOENIX_Q5_RESIDENT) || defined(STRATA_PHOENIX_Q6_K128)
// Report each selected dense variant and token tile once per process.
void trace_dense_recipe(const char* variant, int T, int N, int K, unsigned& seen) {
    if (!std::getenv("STRATA_PHOENIX_STACK_TRACE")) return;
    unsigned bit = T == 2047 ? 1u : T == 2048 ? 2u : T == 4095 ? 4u : T == 4096 ? 8u : 16u;
    if (__atomic_fetch_or(&seen, bit, __ATOMIC_RELAXED) & bit) return;
    std::fprintf(stderr, "Phoenix stack dispatch %s T=%d N=%d K=%d\n", variant, T, N, K);
}
#endif

using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f  = float    __attribute__((ext_vector_type(8)));
using v8u  = uint32_t __attribute__((__vector_size__(32)));

enum QuantType : int {
    QT_Q8_0 = 8,
    QT_Q5_K = 13,
    QT_Q6_K = 14,
};

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_HAS_GFX11_WMMA 1
#else
#define STRATA_HAS_GFX11_WMMA 0
#endif

__device__ __forceinline__ v8f wmma_f16(v16h a, v16h b, v8f c) {
#if STRATA_HAS_GFX11_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();
#endif
}

__device__ __forceinline__ __attribute__((convergent)) void sync_lds() {
#if STRATA_HAS_GFX11_WMMA
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t swap_halves(uint32_t v) {
#if STRATA_HAS_GFX11_WMMA
    uint32_t old;
    asm("" : "=v"(old));
    return uint32_t(__builtin_amdgcn_permlanex16(int(old), int(v), 0x76543210, 0xfedcba98, false, false));
#else
    return uint32_t(__shfl_xor(int(v), 16, 32));
#endif
}

__device__ __forceinline__ uint32_t gather_bit(uint32_t word, int bit) {
    const uint32_t shifted = word >> unsigned(bit);
    return (shifted & 1u) | ((shifted >> 7u) & 2u) | ((shifted >> 14u) & 4u) | ((shifted >> 21u) & 8u);
}

__device__ __forceinline__ uint32_t spread_high_bits(uint32_t bits) {
    return ((bits & 1u) << 4u) | ((bits & 2u) << 11u) | ((bits & 4u) << 18u) | ((bits & 8u) << 25u);
}

constexpr uint32_t kHalfMagic = 0x64646464u;

__device__ __forceinline__ void codes_to_halves(uint32_t codes, __half2 magic, __half2 scale2, __half2 bias2,
                                                __half2& lo, __half2& hi) {
    const uint32_t p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004u);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206u);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

__device__ __forceinline__ void q6k_codes(const uint8_t* sb, int b, int part, uint32_t (&codes)[4]) {
    const int n = b >> 2;
    const int q = b & 3;
    uint32_t ql[4], qh[4];
    __builtin_memcpy(ql, sb + 64 * n + 32 * (q & 1) + 16 * part, 16);
    __builtin_memcpy(qh, sb + 128 + 32 * n + 16 * part, 16);
    const unsigned lo_shift = 4u * unsigned(q >> 1);
    const unsigned hi_shift = 2u * unsigned(q);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        codes[i] = ((ql[i] >> lo_shift) & 0x0f0f0f0fu) | (((qh[i] >> hi_shift) & 0x03030303u) << 4u);
    }
}

__device__ __forceinline__ float q6k_scale(const uint8_t* sb, int g) {
    const auto sc = static_cast<int8_t>(sb[192 + g]);
    uint16_t d;
    __builtin_memcpy(&d, sb + 208, 2);
    return __half2float(__ushort_as_half(d)) * float(sc);
}

__device__ __forceinline__ float sigm_fast(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint16_t to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ uint16_t to_bf16_lo(float f, uint16_t hi) {
    return to_bf16(f - __uint_as_float(uint32_t(hi) << 16));
}

struct RasterTile {
    unsigned token_tile;
    unsigned row_tile;
};

// L2-aware X-group rastering for 780M (2 MiB L2): keep active X token group <= 1 MiB so X stays
// L2-resident across all row tiles while weights stream through.
__device__ __forceinline__ RasterTile raster_x_l2(int BN, int T, int K) {
    const unsigned max_toks = max(unsigned(BN), (1u << 20) / max(1u, unsigned(K) * 2u));
    const unsigned group_tokens = min(unsigned(T), max_toks);
    const unsigned group_tiles = max(1u, group_tokens / unsigned(BN));
    const unsigned per_group = group_tiles * gridDim.y;
    const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned group = linear / per_group;
    const unsigned first = group * group_tiles;
    const unsigned width = min(group_tiles, gridDim.x - first);
    const unsigned rem = linear - group * per_group;
    return {first + (rem % width), rem / width};
}

#if defined(STRATA_PHOENIX_Q5_RESIDENT)
#include "dense_q5k_resident.inc"
#endif

#define STRATA_DENSE_GDN_EPILOGUE 0
#include "dense_quant_wmma_tile.inc"
#undef STRATA_DENSE_GDN_EPILOGUE
#if defined(STRATA_PHOENIX_FRONTIER) && defined(STRATA_PHOENIX_Q5_RESIDENT)
#define STRATA_DENSE_GDN_EPILOGUE 3
#include "dense_quant_wmma_tile.inc"
#undef STRATA_DENSE_GDN_EPILOGUE
#endif

#if defined(STRATA_PHOENIX_GDN_PROJ_L2)
constexpr int kK = 2048, kC = 8192, kBN = 64;
static_assert(core::kCompiledGeometry.n_embd == kK && core::kCompiledGeometry.ssm_conv_channels == kC &&
              core::kCompiledGeometry.ssm_state_size == 128 && core::kCompiledGeometry.ssm_k_heads == 16 &&
              core::kCompiledGeometry.ssm_v_heads == 32 && core::kCompiledGeometry.ssm_d_conv == 4);

#if defined(STRATA_PHOENIX_Q5_RESIDENT)
constexpr int kGdnZHeadWidth = core::kCompiledGeometry.ssm_state_size;
constexpr int kGdnZWidth = kGdnZHeadWidth * core::kCompiledGeometry.ssm_v_heads;

// Same wave reduction and rounding as the qualified B2 retire kernel.
template <int X> __device__ __forceinline__ float gdn_norm_xor(float x) {
    static_assert(X == 1 || X == 2 || X == 4 || X == 8);
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x160 + X, 15, 15, false));
}
__device__ __forceinline__ float gdn_norm_wave_partial(float x) {
    float p = __fmaf_rn(x, x, __shfl_xor(__fmul_rn(x, x), 16));
    p = __fadd_rn(p, gdn_norm_xor<8>(p));
    p = __fadd_rn(p, gdn_norm_xor<4>(p));
    p = __fadd_rn(p, gdn_norm_xor<2>(p));
    return __fadd_rn(p, gdn_norm_xor<1>(p));
}

#define STRATA_DENSE_GDN_EPILOGUE 2
#include "dense_quant_wmma_tile.inc"
#undef STRATA_DENSE_GDN_EPILOGUE
#endif

__device__ __forceinline__ float conv_silu(float a, float b, float c, float d, float4 w) {
    // Match the qualified ROCm 10.2 incumbent (round tap 1 before fusing tap 0).
    const float p01 = __fmaf_rn(a, w.x, __fmul_rn(b, w.y));
    const float p012 = __fmaf_rn(c, w.z, p01);
    const float s = __fmaf_rn(d, w.w, p012);
    // Keep the incumbent native fast exp and full-precision FP32 division.
    return s / (1.0f + __expf(-s));
}

// Four independent 32-lane reductions in a wave; exact incumbent order
// within each quarter, then left-associated quarter sum, same rsqrt and mul.
__device__ __forceinline__ void head_l2(float (&v)[4]) {
    float part[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = __shfl_xor(__fmul_rn(v[k], v[k]), 16, 32);
        a = __fmaf_rn(v[k], v[k], a);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) a = __fadd_rn(a, __shfl_xor(a, o, 32));
        part[k] = __shfl(a, 0, 32);
    }
    const float ss = __fadd_rn(__fadd_rn(__fadd_rn(part[0], part[1]), part[2]), part[3]);
    const float r = rsqrtf(__fadd_rn(ss, 1e-6f));
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = __fmul_rn(v[k], r);
}

#define STRATA_DENSE_GDN_EPILOGUE 1
#include "dense_quant_wmma_tile.inc"
#undef STRATA_DENSE_GDN_EPILOGUE

__global__ void gdn_proj_l2_seam_history(float* __restrict__ hist, const float* __restrict__ scratch,
                             const float* __restrict__ w, float* __restrict__ h, int T) {
    const int c0 = blockIdx.x * 128 + threadIdx.x;
    const int tile = blockIdx.y, t0 = tile * kBN;
    const float* edge = scratch + size_t(tile) * 6 * kC + c0;
    const bool first = tile == 0;
    const float* past = first ? nullptr : edge - 3 * kC;
    float a[4], b[4], d[4];
    float4 taps[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int j = c * 32, k = c0 + j;
        a[c] = first ? hist[3 * k] : past[j];
        b[c] = first ? hist[3 * k + 1] : past[kC+j];
        d[c] = first ? hist[3 * k + 2] : past[2*kC+j];
        taps[c] = reinterpret_cast<const float4*>(w)[k];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (t0 + i >= T) break;
        float v[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float x = edge[i*kC+c*32];
            v[c] = conv_silu(a[c], b[c], d[c], x, taps[c]);
            a[c] = b[c]; b[c] = d[c]; d[c] = x;
        }
        if (blockIdx.x < 32) head_l2(v);
#pragma unroll
        for (int c = 0; c < 4; ++c) h[size_t(t0+i)*kC+c0+c*32] = v[c];
    }
    // Only tile 0 reads/writes history, one owner per channel. All raw suffixes
    // (including the previous tile's suffix on a one-/two-row tail) are ready.
    if (first) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int j = c * 32, k = c0+j;
            if (T >= 3) {
                const float* last = scratch + (size_t((T-1)/kBN)*6+3)*kC+k;
                const int nlast = (T-1)%kBN+1;
                if (nlast < 3) {
                    const float* previous = last-6*kC;
                    a[c] = previous[nlast*kC];
                    b[c] = nlast == 1 ? previous[2*kC] : last[kC];
                } else { a[c] = last[0]; b[c] = last[kC]; }
                d[c] = last[2*kC];
            }
            hist[3*k] = a[c]; hist[3*k+1] = b[c]; hist[3*k+2] = d[c];
        }
    }
}

#endif

// Fused Q6_K Hyper-Connection read: Q6_K up projection (lo16 x W_q6k^T, K=256, N=4*N_embd) -> gr_mix_r.
// Block: UM_T=128 tokens (8 waves x 16 tokens) x UM_D=16 columns x HC=4 streams.
// Uses 17.4 KB LDS (2x K=128 stages of 64 rows), eliminates 67.1 MB/half m.gated DRAM round-trips,
// and achieves 100% coalesced R / mixed / mixed_bf / mixed_h accesses across sub_lane=0..15.
__launch_bounds__(256)
__global__ void q6k_hc_upmix_f16_kernel(
    const __half* __restrict__ lo16, const uint8_t* __restrict__ w_q6k,
    const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w_norm,
    float* __restrict__ mixed, uint16_t* __restrict__ mixed_bf,
    uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed_bf_lo,
    int T, int N_embd) {
    constexpr int HC = 4;
    constexpr int LR = 256;
    constexpr int UM_T = 128;
    constexpr int UM_D = 16;
    constexpr int kSBLd = 128 + 8;  // 17,408 B total -> >= 2 blocks/CU
    __shared__ __attribute__((aligned(16))) __half sB[HC * UM_D][kSBLd];

    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;

    const int d0 = int(blockIdx.x) * UM_D;
    const int t0 = int(blockIdx.y) * UM_T + 16 * wave;
    const int ta = min(t0 + sub_lane, T - 1);
    const __half* lo_row = lo16 + size_t(ta) * LR;

    // 256 threads decode 64 rows x 128 K per half_k: rr=0..63, q=0..3 (32 weights/thread).
    const int rr = tid >> 2;
    const int q = tid & 3;
    const int rr_c = rr >> 4;
    const int rr_d = rr & 15;
    const uint8_t* sb = w_q6k + size_t(rr_c * N_embd + d0 + rr_d) * 210u;

    const __half2 magic = __floats2half2_rn(-1056.0f, -1056.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);

    v8f acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) acc[c] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int half_k = 0; half_k < 2; ++half_k) {
        // Cooperatively decode 64 Q6_K rows x 128 weights into sB.
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            uint32_t codes[4];
            q6k_codes(sb, 4 * half_k + q, part, codes);
            const float sc = q6k_scale(sb, 8 * half_k + 2 * q + part);
            const __half2 scale2 = __floats2half2_rn(sc, sc);
            __half2 hh[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                codes_to_halves(codes[i], magic, scale2, zero2, hh[2 * i], hh[2 * i + 1]);
            }
            uint4 u0, u1;
            __builtin_memcpy(&u0, &hh[0], 16);
            __builtin_memcpy(&u1, &hh[4], 16);
            __half* dst = &sB[rr][32 * q + 16 * part];
            *reinterpret_cast<uint4*>(dst) = u0;
            *reinterpret_cast<uint4*>(dst + 8) = u1;
        }
        sync_lds();

        // Each wave streams its 16 tokens' lo16[ta, half_k*128 + ks .. +15] from L2 and
        // multiplies against all 4 streams' 16 columns.
#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const __half* ap = lo_row + half_k * 128 + ks;
            const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
            const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 8);
            uint32_t aw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const v16h a_frag = __builtin_bit_cast(v16h, aw);

#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const __half* bp = &sB[c * UM_D + sub_lane][ks];
                const uint4 b0 = *reinterpret_cast<const uint4*>(bp);
                const uint4 b1 = *reinterpret_cast<const uint4*>(bp + 8);
                uint32_t bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                const v16h b_frag = __builtin_bit_cast(v16h, bw);
                acc[c] = wmma_f16(a_frag, b_frag, acc[c]);
            }
        }
        if (half_k == 0) sync_lds();
    }

    const int d = d0 + sub_lane;
    const size_t D = size_t(HC) * size_t(N_embd);
    float wn[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) wn[c] = w_norm[size_t(c) * size_t(N_embd) + d];

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + 2 * i + half_id;
        if (t >= T) continue;
        float s = 0.0f;
        const float* R_t = R + size_t(t) * D + d;
        const float* rs_t = rs + size_t(t) * HC;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float x = R_t[size_t(c) * size_t(N_embd)] * rs_t[c] * wn[c];
            s = fmaf(x, sigm_fast(acc[c][i]), s);
        }
        s *= 0.25f;
        const size_t out_idx = size_t(t) * size_t(N_embd) + d;
        if (mixed) mixed[out_idx] = s;
        if (mixed_bf) {
            const uint16_t h = to_bf16(s);
            mixed_bf[out_idx] = h;
            if (mixed_bf_lo) mixed_bf_lo[out_idx] = to_bf16_lo(s, h);
        }
        if (mixed_h) mixed_h[out_idx] = __half_as_ushort(__float2half_rn(s));
    }
}

#include "hc_bridge_k1.inl"

bool dense_quant_wmma_enabled() {
    if (!strata::core::phoenix_prefill_policy().dense_wmma) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    return strata::kernels::qsa_prefill_phoenix_exact_policy(dev);
}

void check_launch(const char* name) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "strata prefill %s: %s\n", name, hipGetErrorString(e));
        std::exit(1);
    }
}

#if defined(STRATA_PHOENIX_Q5_RESIDENT)
bool q5_resident_rows(int64_t T) {
    // Screened full tiles and the one-row-short versions of the same grids.
    // Short, other ragged and non-measured shapes stay on K1's original path.
    return (T == 2047 || T == 2048 || T == 4095 || T == 4096) && core::phoenix_prefill_policy().q5_resident_wmma;
}
#endif

template<int QT>
void launch_typed(const uint8_t* w, const __half* x, float* y,
                  int T, int N, int K, int ldx, int ldy, float beta, hipStream_t s) {
    if (N <= 512 || T < 128) {
        const dim3 grid((unsigned)((T + 63) / 64), (unsigned)((N + 63) / 64));
        dense_quant_f16_wmma_kernel<QT, 64, 64, 4, 2><<<grid, 256, 0, s>>>(w, x, y, T, N, K, ldx, ldy, beta);
    } else if (N >= K) {
        // Wide-N (GDN qkv/z, QSA q, shared down): 128x64 halves VGPRs (~120 vs 239) for 2x occupancy (+30-38%).
        const dim3 grid((unsigned)((T + 63) / 64), (unsigned)((N + 127) / 128));
        dense_quant_f16_wmma_kernel<QT, 128, 64, 8, 1><<<grid, 256, 0, s>>>(w, x, y, T, N, K, ldx, ldy, beta);
    } else {
        // Deep-K (GDN out, QSA o): 128x128 amortizes weight decode over 128 tokens.
        const dim3 grid((unsigned)((T + 127) / 128), (unsigned)((N + 127) / 128));
        dense_quant_f16_wmma_kernel<QT, 128, 128, 8, 1><<<grid, 256, 0, s>>>(w, x, y, T, N, K, ldx, ldy, beta);
    }
}

}  // namespace

#if defined(STRATA_PHOENIX_GDN_PROJ_L2)
void dense_z_retire(const void* w, const uint16_t* x, uint16_t* y, int T, int ld,
                    const float* raw, float*, const float* gamma, float eps, void* stream) {
#if defined(STRATA_PHOENIX_Q5_RESIDENT)
    if (core::phoenix_prefill_policy().frontier && q5_resident_rows(T) && dense_quant_wmma_enabled() &&
        w && x && y && raw && gamma && ld >= kGdnZWidth &&
        ((uintptr_t(w) | uintptr_t(x) | uintptr_t(raw)) & 15u) == 0) {
        const dim3 grid(unsigned((T + kBN - 1) / kBN), kGdnZWidth / kGdnZHeadWidth);
        dense_z_retire_kernel<QT_Q5_K, kGdnZHeadWidth, kBN, 8, 1, true>
            <<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(
                static_cast<const uint8_t*>(w), reinterpret_cast<const __half*>(x), y, T, ld, raw, eps, gamma);
        check_launch("GDN Z retire");
        return;
    }
#else
    (void) w; (void) x; (void) y; (void) T; (void) ld;
    (void) raw; (void) gamma; (void) eps; (void) stream;
#endif
    // The caller has skipped the stock Z projection; it cannot consume y on refusal.
    std::fprintf(stderr, "strata prefill: GDN Z retire called without admission\n");
    std::exit(1);
}
#endif

bool dense_quant_wmma_handles(int ggml_type, int64_t T, int64_t N, int64_t K) {
    if (!dense_quant_wmma_enabled()) return false;
    if (T < 64 || K < 256) return false;
    if (ggml_type == QT_Q5_K || ggml_type == QT_Q6_K) {
        return N >= 64 && (K % 256 == 0);
    }
    if (ggml_type == QT_Q8_0) {
        // Leave narrow Q8_0 (HC down N=256, HC inject N=4, GDN a/b N=32) on fused gr_write_norm_rs_d4 + MMQ
        // to avoid materializing/reading the 33.5 MB FP16 xn16 tensor.
        return N >= 512 && (K % 64 == 0);
    }
    return false;
}

#if defined(STRATA_PHOENIX_Q6_K128)
namespace {
#include "dense_q6k_k128.inl"
}  // namespace
#endif

bool try_dense_quant_wmma_f16(const uint16_t* X, int ggml_type, const void* W_blocks,
                              float* Y, int64_t T, int64_t N, int64_t K,
                              int64_t ldy, float beta, int64_t ldx, void* stream) {
    if (!X || !W_blocks || !Y) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (!dense_quant_wmma_handles(ggml_type, T, N, K)) return false;

    const int eff_ldx = (ldx > K) ? int(ldx) : int(K);
    const int eff_ldy = (ldy > 0) ? int(ldy) : int(N);
    if (eff_ldy < N || (eff_ldx & 7) || (uintptr_t(X) & 15u) ||
        (ggml_type == QT_Q5_K && (uintptr_t(W_blocks) & 15u))) return false;
    auto* w = static_cast<const uint8_t*>(W_blocks);
    auto* x = reinterpret_cast<const __half*>(X);
    hipStream_t s = static_cast<hipStream_t>(stream);

#if defined(STRATA_PHOENIX_Q5_RESIDENT)
#if defined(STRATA_PHOENIX_FRONTIER)
    if (ggml_type == QT_Q5_K && N == 2048 && K == 4096 && eff_ldx == K && eff_ldy == N &&
        beta == 0.0f && !(uintptr_t(Y) & 15u) && core::phoenix_prefill_policy().frontier && q5_resident_rows(T)) {
        const dim3 grid((unsigned)((T + 127) / 128), (unsigned)(N / 128));
        dense_gdn_out_kernel<QT_Q5_K, 128, 128, 8, 1, true><<<grid, 256, 0, s>>>(w, x, Y, int(T));
        check_launch("Q5_K resident GDN output");
        static unsigned seen;
        trace_dense_recipe("q5-resident-out", int(T), int(N), int(K), seen);
        return true;
    }
#endif
    // Match the paid leaf: contiguous FP16 X, contiguous aligned FP32 projection,
    // no beta accumulation. dense_quant_wmma_handles already requires mixed gfx1103.
    if (ggml_type == QT_Q5_K && (N == 8192 || N == 4096) && K == 2048 &&
        eff_ldx == K && eff_ldy == N && beta == 0.0f && !(uintptr_t(Y) & 15u) && q5_resident_rows(T)) {
        const dim3 grid((unsigned)((T + 63) / 64), (unsigned)(N / 128));
        dense_quant_f16_wmma_kernel<QT_Q5_K, 128, 64, 8, 1, true><<<grid, 256, 0, s>>>(
            w, x, Y, int(T), int(N), int(K), eff_ldx, eff_ldy, beta);
        check_launch("Q5_K resident dense WMMA");
        static unsigned seen;
        trace_dense_recipe("q5-resident-direct", int(T), int(N), int(K), seen);
        return true;
    }
#endif
    if (ggml_type == QT_Q5_K) {
        launch_typed<QT_Q5_K>(w, x, Y, int(T), int(N), int(K), eff_ldx, eff_ldy, beta, s);
    } else if (ggml_type == QT_Q6_K) {
#if defined(STRATA_PHOENIX_Q6_K128)
        if (!try_launch_q6k_k128(w, x, Y, int(T), int(N), int(K), eff_ldx, eff_ldy, beta, s))
#endif
            launch_typed<QT_Q6_K>(w, x, Y, int(T), int(N), int(K), eff_ldx, eff_ldy, beta, s);
    } else {
        launch_typed<QT_Q8_0>(w, x, Y, int(T), int(N), int(K), eff_ldx, eff_ldy, beta, s);
    }
    check_launch("dense quant WMMA");
    return true;
}

#if defined(STRATA_PHOENIX_GDN_PROJ_L2)
bool try_dense_q5k_gdn_proj_l2(const uint16_t* X, const void* W, const float* taps,
                               float* seam, size_t seam_floats, float* H, int64_t T, void* stream) {
    if (T < 1792 || T > 4096 || !X || !W || !taps || !seam || !H || !dense_quant_wmma_enabled()) return false;
    if ((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W) |
         reinterpret_cast<uintptr_t>(taps) | reinterpret_cast<uintptr_t>(seam) |
         reinterpret_cast<uintptr_t>(H)) & 15u) return false;
    const unsigned tiles = (T + kBN - 1) / kBN;
    if (seam_floats < size_t(tiles) * 6 * kC) return false;
#if defined(STRATA_PHOENIX_Q5_RESIDENT)
    if (q5_resident_rows(T)) {
        static unsigned seen;
        trace_dense_recipe("q5-resident-fused", int(T), kC, 2048, seen);
#if defined(STRATA_PHOENIX_FRONTIER)
        if (core::phoenix_prefill_policy().frontier) {
            dense_qkv_fused_kernel<QT_Q5_K, 128, 128, 8, 1, true>
                <<<dim3((tiles + 1) / 2, kC / 128), 256, 0, static_cast<hipStream_t>(stream)>>>(
                    static_cast<const uint8_t*>(W), reinterpret_cast<const __half*>(X), H, int(T), taps, seam);
        } else
#endif
        {
            dense_qkv_fused_kernel<QT_Q5_K, 128, 64, 8, 1, true><<<dim3(tiles, kC / 128), 256, 0, static_cast<hipStream_t>(stream)>>>(
                static_cast<const uint8_t*>(W), reinterpret_cast<const __half*>(X), H, int(T), taps, seam);
        }
    } else
#endif
    {
        dense_qkv_fused_kernel<QT_Q5_K, 128, 64, 8, 1><<<dim3(tiles, kC / 128), 256, 0, static_cast<hipStream_t>(stream)>>>(
            static_cast<const uint8_t*>(W), reinterpret_cast<const __half*>(X), H, int(T), taps, seam);
    }
    check_launch("GDN projection+conv+L2");
    return true;
}

void dense_q5k_gdn_finish_l2(float* history, const float* seam, const float* taps, float* H, int64_t T, void* stream) {
    gdn_proj_l2_seam_history<<<dim3(kC / 128, (T + kBN - 1) / kBN), 32, 0, static_cast<hipStream_t>(stream)>>>(
        history, seam, taps, H, int(T));
    check_launch("GDN seam+history");
}
#endif

bool try_dense_q6k_hc_upmix_f16(const uint16_t* lo16, int wu_type, const void* W_q6k,
                                const float* R, const float* rs, const float* w_norm,
                                float* mixed, uint16_t* mixed_bf, uint16_t* mixed_h, uint16_t* mixed_bf_lo,
                                int64_t T, int64_t N_embd, int64_t LR, int64_t HC, void* stream) {
    if (!dense_quant_wmma_enabled()) return false;
    if (std::getenv("STRATA_F16_RANGE") != nullptr) return false;
    if (!lo16 || !W_q6k || !R || !rs || !w_norm) return false;
    if (wu_type != QT_Q6_K || LR != 256 || HC != 4 || T < 32 || N_embd <= 0 || (N_embd % 16) != 0) return false;

    const dim3 grid(unsigned(N_embd / 16), unsigned((T + 127) / 128));
    hipStream_t s = static_cast<hipStream_t>(stream);
    q6k_hc_upmix_f16_kernel<<<grid, 256, 0, s>>>(
        reinterpret_cast<const __half*>(lo16), static_cast<const uint8_t*>(W_q6k), R, rs, w_norm,
        mixed, mixed_bf, mixed_h, mixed_bf_lo, int(T), int(N_embd));
    check_launch("Q6_K HC upmix WMMA");
    return true;
}

bool hc_bridge_k1_ready(const uint16_t* lo16, const void* w, int64_t T) {
    return core::phoenix_prefill_policy().frontier && T >= 64 && T <= 4096 &&
           lo16 && (reinterpret_cast<uintptr_t>(lo16) & 15u) == 0 && w &&
           !std::getenv("STRATA_F16_RANGE") && dense_quant_wmma_handles(QT_Q6_K, T, 8192, 256);
}

bool hc_bridge_k1(const uint16_t* lo16, const void* w, const uint16_t* Rb, const float* rs,
                  const float* norm, float* mix, uint16_t* bf, uint16_t* h, int64_t T, void* stream) {
    if (!Rb || (reinterpret_cast<uintptr_t>(Rb) & 15u) != 0 || !rs || !norm || !h ||
        !hc_bridge_k1_ready(lo16, w, T)) return false;
    const dim3 grid(2048 / 16, unsigned((T + 127) / 128));
    q6k_hc_upmix_f16_bf16_bridge_kernel<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(lo16), static_cast<const uint8_t*>(w), Rb, rs, norm,
        mix, bf, h, nullptr, int(T), 2048);
    check_launch("Q6_K HC BF16 bridge upmix");
    return true;
}

}  // namespace strata::prefill
