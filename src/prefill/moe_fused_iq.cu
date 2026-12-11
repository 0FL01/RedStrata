// src/prefill/moe_fused_iq.cu - see include/strata/prefill/moe_fused_iq.hpp (#136: the native packs' prompt experts on
// the fused int8 kernels of moe_fused.cu).
//
// The arithmetic.  An activation block of 32 values is x = d_x * a, a = round(x / d_x) in -127..127, stored in natural
// order (per 64 values: 64 codes, then {d_0, d_1} and 8 unused bytes - 80 bytes, the Q2_0 path's size).  A weight
// block of 32 (or 16) values is w = d_w * q with q an int8: the i-quants' codebook entries with their signs applied
// (IQ2_XXS / IQ2_XS / IQ2_S: 0..43, IQ3_XXS: 0..62, IQ3_S: 0..15, IQ4_XS / IQ4_NL: -127..113), Q2_0's code - 1.  So
//     sum w x = d_w * d_x * sum q a,     |sum q a| <= 32 * 127 * 127 < 2^22,
// and the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of
// 1.5 * 2^23), so as_float(D) - 1.5 * 2^23 is the dot.  Per output and 32 values: that add, d_w * d_x, one fma (the
// formats with a scale per 16 values: two dots, each times its d_w, then d_x).  d_w is llama.cpp's own: IQ2_XXS
// d (2s + 1) / 8, IQ2_XS / IQ2_S d (2s + 1) / 8 per 16, IQ3_XXS d (2s + 1) / 4, IQ3_S d (2s + 1), IQ4_XS d (s - 32),
// IQ4_NL and Q2_0 d (dequantize_row_* in ggml-quants.c, mmq-load-tiles.cuh).
//
// The load stage.  Per 64 values of K (a stage), a thread decodes one 32-value sub-block of one of the work item's
// weight rows: its block bytes are read from the blob with 16-bit loads (the GGUF blocks are 2-byte aligned: 66 / 74 /
// 82 / 98 / 110 / 136 / 18 bytes) one stage ahead into registers (and two 256-value blocks ahead into L2), then turned
// into 32 int8 and the sub-block's scales in shared memory, double-buffered.  The codebooks live in shared memory (up
// to 8 KB, IQ2_S).  The activations arrive by cp.async, four stages deep, as in moe_fused.cu; the fragments come by
// ldmatrix.  The products are mma.sync m16n8k32 (m16n8k16 for the formats with a scale per 16 values); the epilogues
// (SwiGLU, H to int8 per 32 features; down into the per-slot rows) are moe_fused.cu's.
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/phoenix_exact.hpp"

#if defined(__HIPCC__)
#include "moe_f16_common.cuh"
#include "moe_f16_kq.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace strata::prefill::fused {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill fused experts (native): %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, 8 unused
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
// 16 warps, each 64 weight rows x 16 routed rows; WW of them along the weight rows and 16 / WW along the routed rows: a
// work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows of one expert) - 256 x 64 or 128 x 128, chosen
// per launch by the rows per expert (pick_ww)
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
__host__ __device__ constexpr int tile_rows(int ww) { return 256 / ww; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
// Turing: 2 (its copies are plain loads, so depth buys nothing, and 4 does not fit its 64 KB of shared memory)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int ASTAGES_DEV = 2;
constexpr bool T75_DEV = true;    // the Q2_0 stage epilogue in native_kernel: fewer instructions, its sums in another order
#else
constexpr int ASTAGES_DEV = ASTAGES;
constexpr bool T75_DEV = false;
#endif
constexpr int GU_ROWS_K = kMoeEmbd, D_ROWS_K = kMoeFF;   // K of gate/up (n_embd) and of down (n_ff): the compiled geometry's (2560 and 640 for Flash-Next)
// the weight rows of a product: gate/up 2 n_ff (1280), down n_embd (2560)
constexpr int GU_ROWS_N = kMoeGuRows, D_ROWS_N = kMoeEmbd;
constexpr int H_ROW_BYTES = D_ROWS_K / 64 * AB;   // bytes of a row of H in the int8 activation layout (800 for Flash-Next)
static_assert(GU_ROWS_K % 256 == 0 && D_ROWS_K % 64 == 0, "the native expert kernels: K of gate/up is whole 256-value super-blocks, K of down whole 64-value stages");

// the formats (ggml type ids)
constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS, T_IQ2_XS = GGML_TYPE_IQ2_XS, T_IQ2_S = GGML_TYPE_IQ2_S,
              T_IQ3_XXS = GGML_TYPE_IQ3_XXS, T_IQ3_S = GGML_TYPE_IQ3_S, T_IQ4_XS = GGML_TYPE_IQ4_XS,
              T_IQ4_NL = GGML_TYPE_IQ4_NL, T_Q2_0 = GGML_TYPE_Q2_0,
              // Aurora (opt-in, HIP gfx11 only): Unsloth UD-Q4_K_XL's experts - gate/up Q4_K (one layer Q5_K), down Q5_1
              // (five layers Q8_0).  Their weights are w = d_w q + m_w (a minimum), so a sub-block's dot is
              //   sum w x = d_x (d_w sum q a + m_w sum a):
              // the activation blocks carry sum a per 32 values in their eight spare bytes (quant_act_nat_kernel and
              // the H epilogue write it for every path; no other format reads it)
              T_Q4_K = GGML_TYPE_Q4_K, T_Q5_K = GGML_TYPE_Q5_K, T_Q5_1 = GGML_TYPE_Q5_1, T_Q8_0 = GGML_TYPE_Q8_0;
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_q2_0) == 18 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34,
              "the block layouts this file decodes");

// block bytes, scale per 16 values, codebook bytes in shared memory
__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34 : 18;
}
// the formats with a minimum (w = d q + m), and the raw words a sub-block's load stage holds
__host__ __device__ constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1; }
__host__ __device__ constexpr int raw_words(int t) {
    return t == T_Q4_K ? 10 : t == T_Q5_K ? 18 : t == T_Q5_1 ? 6 : t == T_Q8_0 ? 9 : 5;
}
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_XS || t == T_IQ2_S; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : 0;
}
__host__ __device__ constexpr size_t smem_bytes(int t, int ww, int astages = ASTAGES) {
    return (size_t) 2 * weight_rows(ww) * (WLD + 16) + (size_t) astages * tile_rows(ww) * AB +
           (size_t) tile_rows(ww) * 4 + grid_bytes(t);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

// ---- activations in natural order: one warp per 64 values
__global__ void quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = x[w * 64 + lane], v1 = x[w * 64 + 32 + lane];
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    uint8_t* out = xa + w * AB;
    const int c0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0, c1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
    out[lane] = (uint8_t) (int8_t) c0;
    out[32 + lane] = (uint8_t) (int8_t) c1;
    int s0 = c0, s1 = c1;   // the codes' sums per 32 values (the formats with a minimum read them)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    if (lane == 0) *(float4*) (out + 64) = make_float4(a0 / 127.0f, a1 / 127.0f, (float) s0, (float) s1);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// d = MAGIC + A (16 x 32 s8, row) * B (32 x 8 s8, col): the int32 dot with the magic bias already added (the C
// operand), so as_float(d) - 1.5 * 2^23 is the dot as a float
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
// the same at m16n8k16 (A 16 x 16, B 16 x 8)
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// four 8 x 16-byte matrices, row addresses from lanes 0-7, 8-15, 16-23, 24-31: lane (g, t) gets bytes 4t..4t+3 of row g
// of each - an mma fragment
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Turing (STRATA_PF_FUSED_SM75): plain copies instead of cp.async (the same bytes; the barriers around them stay), and
// the s8 MMAs as m8n8k16 - m16n8k32 is four (rows g / g + 8 by k 0-15 / 16-31), m16n8k16 two (rows g / g + 8), each
// pair starting from MAGIC.  The int32 sums are exact in any order: the same d as the sm_80 instructions.
__device__ __forceinline__ void cp16(void* dst, const void* src) { *(uint4*) dst = __ldg((const uint4*) src); }
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void mma8_s8(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma8_s8_c(int& d0, int& d1, uint32_t a, uint32_t b, int c) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c));
}
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma8_s8_c(d[0], d[1], a[0], b0, MAGIC);
    mma8_s8(d[0], d[1], a[2], b1);
    mma8_s8_c(d[2], d[3], a[1], b0, MAGIC);
    mma8_s8(d[2], d[3], a[3], b1);
}
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    mma8_s8_c(d[0], d[1], a0, b0, MAGIC);
    mma8_s8_c(d[2], d[3], a1, b0, MAGIC);
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
#endif
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750) || defined(__HIPCC__)
#if defined(__HIPCC__)
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
#endif
// ---- the load stage: a 32-value sub-block's bytes into registers, then int8 and scales
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// llama.cpp's sign unpacking: 7 bits of signs, the 8th their parity (bit 7 of v may be anything)
__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v) {
    v &= 0xFF;
    const uint32_t p = __popc(v) & 1;
    return (v ^ p << 7) * 0x01010101u;
}
// 8 bytes of a codebook entry with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y
__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}
#if defined(__HIPCC__)
// gfx11 (Aurora): the signs from a shared-memory table instead of the compare / subtract emulation.  An entry (one per
// sign byte b; for the 7-bit sign formats per 7 bits, the parity bit folded in) is {m0, c0, m1, c1}: m = 0xFF in the
// bytes whose sign bit is set (bits 0-3 for .x, 4-7 for .y), c = m & 0x01010101.  q = (g ^ m) + c is -g where the sign
// is set - the two's complement, byte-wise - and g elsewhere; no byte carries into the next, because no codebook entry
// has a zero byte (256 - g with g in 1..127; the grids' bytes are 1..62), so it is the bytes signed8 gives.
__device__ __forceinline__ void signed8t(uint32_t gx, uint32_t gy, const uint4 sg, uint32_t& qx, uint32_t& qy) {
    qx = (gx ^ sg.x) + sg.y;
    qy = (gy ^ sg.z) + sg.w;
}
__host__ __device__ constexpr int sign_entries(int t) { return t == T_IQ2_S || t == T_IQ3_S ? 256 : 128; }
__device__ __forceinline__ uint4 sign_entry(int i, bool parity) {
    uint32_t b = (uint32_t) i;
    if (parity) b ^= (__popc(b) & 1) << 7;
    const uint32_t m0 = __vcmpne4(((b & 15) * 0x01010101u) & 0x08040201u, 0),
                   m1 = __vcmpne4(((b >> 4) * 0x01010101u) & 0x08040201u, 0);
    return make_uint4(m0, m0 & 0x01010101u, m1, m1 & 0x01010101u);
}
#endif
// 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the high ones' in .y
// W (X5): direct-selector form on gfx: p = low 3 bits of each nibble picks within the table half, bit 3 picks the half;
// exhaustively bit-exact over all 2^32 inputs (X5). Disable with -DSTRATA_W_NO_T16.
#if defined(__HIPCC__) && !defined(STRATA_W_NO_T16)
__device__ __forceinline__ uint32_t table16_one(uint32_t x, const uint32_t (&t)[4]) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t[1], t[0], p), b = __builtin_amdgcn_perm(t[3], t[2], p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    lo = table16_one(q4, t);
    hi = table16_one(q4 >> 4, t);
}
#else
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}
#endif

// Raw bytes of sub-block `ib` of the block at `bp` (IQ: the 256-value super-block, ib 0..7; Q2_0: the 64-value block,
// ib 0..1; IQ4_NL: the 32-value block).
// 32 bits at a 2-byte aligned address (one load when it is 4-byte aligned)
__device__ __forceinline__ uint32_t ld32a(const uint8_t* p) {
    return ((uintptr_t) p & 3) == 0 ? *(const uint32_t*) p : ld32(p);
}
template <int T, int NW> __device__ __forceinline__ void load_unit(const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    static_assert(NW >= raw_words(T), "raw words");
    if constexpr (T == T_IQ2_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    } else if constexpr (T == T_IQ2_XS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16);
    } else if constexpr (T == T_IQ2_S) {
        w[0] = ld32(bp + 2 + 4 * ib); w[1] = ld32(bp + 34 + 4 * ib);
        w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) bp[74 + ib] << 24);
    } else if constexpr (T == T_IQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 66 + 4 * ib); w[3] = ld16(bp);
    } else if constexpr (T == T_IQ3_S) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 8 + 16 * ib + 4 * k);
        const uint32_t ls = ((bp[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(bp + 2) >> (2 * ib)) & 3) << 4);
        w[4] = ld16(bp) | (ls << 16);
    } else if constexpr (T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[4] = ld16(bp);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        // qs: 32 bytes of the sub-block pair (ib / 2), the nibble chosen in convert; w[8] = d | dmin << 16; w[9]: the
        // scale/min bytes (get_scale_min_k4's: ib < 4: sc[ib], sc[ib + 4]; else sc[ib + 4], sc[ib - 4], sc[ib]), ib << 24
        constexpr int QS = T == T_Q4_K ? 16 : 48;
        const uint8_t* q = bp + QS + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
        w[8] = ld32a(bp);
        const uint8_t* sc = bp + 4;
        w[9] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                      : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
        w[9] |= (uint32_t) ib << 24;
        if constexpr (T == T_Q5_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) w[10 + k] = ld32a(bp + 16 + 4 * k);   // qh
        }
    } else if constexpr (T == T_Q5_1) {   // d, m, qh, qs[16]
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(bp + 8 + 4 * k);
        w[4] = ld32a(bp + 4);
        w[5] = ld32a(bp);
    } else if constexpr (T == T_Q8_0) {   // d, qs[32]
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[8] = ld16(bp);
    } else {   // Q2_0
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    }
}

// The sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31).
template <int T, int NW>
__device__ __forceinline__ void convert(const uint32_t (&w)[NW], const uint8_t* grid, const uint32_t (&kv)[4],
                                        uint32_t (&q)[8], float& s0, float& s1, const uint4* sgn = nullptr) {
    if constexpr (T == T_Q4_K || T == T_Q5_K) {
        const int ib = (int) (w[9] >> 24), sh = 4 * (ib & 1);
        uint32_t sc, mn;
        if (ib < 4) { sc = w[9] & 63; mn = (w[9] >> 8) & 63; }
        else {
            sc = ((w[9] & 0xF) | (((w[9] >> 8) & 0xC0) >> 2));   // sc[ib + 4] & 15 | (sc[ib - 4] >> 6) << 4
            mn = (((w[9]) >> 4) & 0xF) | (((w[9] >> 16) & 0xC0) >> 2);   // sc[ib + 4] >> 4 | (sc[ib] >> 6) << 4
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = (w[k] >> sh) & 0x0F0F0F0Fu;
            if constexpr (T == T_Q5_K) q[k] |= ((w[10 + k] >> ib) & 0x01010101u) << 4;
        }
        s0 = half_at(w[8]) * (float) sc;
        s1 = -(half_at(w[8] >> 16) * (float) mn);
    } else if constexpr (T == T_Q5_1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            q[k] = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            q[4 + k] = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
        }
        s0 = half_at(w[5]);
        s1 = half_at(w[5] >> 16);
    } else if constexpr (T == T_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = w[k];
        s0 = s1 = half_at(w[8]);
    } else if constexpr (T == T_IQ2_XXS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(w[1] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
    } else if constexpr (T == T_IQ2_XS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(c >> 9) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(c >> 9), q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 16;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
    } else if constexpr (T == T_IQ2_S) {
        const uint2* g = (const uint2*) grid;
        const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, ((w[1] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 24;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
    } else if constexpr (T == T_IQ3_XXS) {
        const uint32_t* g = (const uint32_t*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0], g[i1], sgn[(w[2] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0], g[i1], unpack_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
    } else if constexpr (T == T_IQ3_S) {
        const uint32_t* g = (const uint32_t*) grid;
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                     sgn[(w[2] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                    ((w[2] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);
        s0 = s1 = T == T_IQ4_XS ? half_at(w[4]) * (float) ((int) (w[4] >> 16) - 32) : half_at(w[4]);
    } else {   // Q2_0: code - 1 via a byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        s0 = s1 = half_at(w[2]);
    }
}

template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S) return iq3s_grid;
    else return nullptr;
}
#endif

// One work item = (TR routed rows of expert e - one or two of group()'s 64-row tiles -, a block of WR weight rows);
// a persistent grid walks the batch's items.  GU: gate/up rows of WR / 2 features (format WT) against the rows'
// tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU: down rows (format WT) against H, FP32 into
// `dm`.  Warp (wf, wt): weight rows 64 wf.. as four m16 tiles (GU: a tile = 8 features, gate rows as mma rows 0-7 and
// up rows as 8-15, so a lane holds gate and up of one feature), routed rows 16 wt.. as two n8.
template <int WT, bool GU, int WW>
__global__ void __launch_bounds__(THREADS, 1)
native_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
              const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int TR = tile_rows(WW), WR = weight_rows(WW);
    constexpr int WT_BYTES = WR * WLD, WS_FLOATS = WR * 4, ACT_STAGE = TR * AB;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;   // 64-value stages along K
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR; // weight-row blocks per tile
    constexpr int ACT_LD = NS * AB;                       // bytes per activation row: 3200 (a token), 800 (a row's H)
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                               // [2][WR][WLD] decoded int8 weights
    float* ws = (float*) (smem + 2 * WT_BYTES);                       // [2][WR][4] their scales per 16 values
    uint8_t* stages = (uint8_t*) (ws + 2 * WS_FLOATS);                // [ASTAGES_DEV][TR][AB] activations
    int* srow = (int*) (stages + ASTAGES_DEV * ACT_STAGE);                // [TR] the activation row of each tile row
    uint8_t* sgrid = (uint8_t*) (srow + TR);                          // the codebook

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    // Local weight rows: m tile i of warp wf is rows 64 wf + 16 i.. (mma rows g and g + 8: rows +g and +8+g).  For
    // gate/up a tile is 8 features, its gate rows then its up rows, so a lane holds gate and up of one feature.  The
    // fragments come by ldmatrix: lane l gives the address of row (l & 7) of matrix l >> 3 - A: {rows 0-7, rows 8-15}
    // x {bytes 0-15, 16-31} of a 32-value chunk; B: {tokens nb0 + 0-7, + 8-15} x {bytes 0-15, 16-31}.
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    // this thread's decode unit (the first 2 WR threads): local weight row ur, sub-block uj of each stage
    const bool dec = tid < 2 * WR;
    const int ur = dec ? tid >> 1 : 0, uj = tid & 1;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        if ((row0 - tb.off[e]) % TR != 0) continue;              // a 64-row tile inside an earlier item's TR rows
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * WR;
        // local row ur: gate/up - feature (WR / 2) fb + 8 (ur >> 4) + (ur & 7), its up row when bit 3 is set
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        // gate/up in Q2_0 (64-value blocks): a block per stage, as the down rows read theirs
        constexpr bool GU256 = GU && WT != T_Q2_0;
        auto unit = [&](int s) -> const uint8_t* {                  // the block of stage s's sub-block
            if (GU256) return wrow + (s >> 2) * BS;
            return WT == T_IQ4_NL ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU256 ? 2 * (s & 3) + uj : uj; };
        // the weight bytes into L2 ahead of the register loads (one stage ahead only - less than a DRAM round trip):
        // gate/up PF super-blocks ahead (the row's two threads take a block's first and last line), down the whole row
        // slice at once (180 or 360 bytes a row)
        constexpr int PF = 2;
        constexpr int SBB = WT == T_Q2_0 ? 4 * BS : BS;              // bytes per 256 values of a row
        auto prefetch_sb = [&](int sb) {
            if (dec && sb < GU_ROWS_K / 256) pf_l2(wrow + sb * SBB + (uj ? SBB - 1 : 0));
        };
        if (GU) {
#pragma unroll
            for (int sb = 0; sb < PF; ++sb) prefetch_sb(sb);
        } else if (dec) {
            for (size_t o = 128 * (size_t) uj; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, geo.d_row - 1));
        }
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < TR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;
        __syncthreads();                                          // srow
        // the rows past the item's end are not loaded: a warp entirely past it skips the products, and the columns
        // of a partial one are never written (no reduction mixes columns)
        auto load_act = [&](int s) {
            uint8_t* st = stages + (s % ASTAGES_DEV) * ACT_STAGE;
            for (int c = tid; c < TR * 5; c += THREADS) {
                const int r = c / 5, q = c % 5;
                if (r < nrows) cp16(st + r * AB + q * 16, act + (size_t) srow[r] * ACT_LD + s * AB + q * 16);
            }
        };
        auto put = [&](const uint32_t (&raw)[5], int buf) {
            if (!dec) return;
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1);
            uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 32 * uj);
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
        };
#pragma unroll
        for (int s = 0; s < ASTAGES_DEV - 1; ++s) {
            if (s < NS) load_act(s);
            cp_commit();
        }
        uint32_t raw[5] = {0, 0, 0, 0, 0};
        if (dec) load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (dec) load_unit<WT>(unit(1), sub(1), raw);
        // a warp whose rows are all past the tile's end only takes part in the loads
        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        for (int s = 0; s < NS; ++s) {
            cp_wait<ASTAGES_DEV - 2>();
            __syncthreads();
            if (s + ASTAGES_DEV - 1 < NS) load_act(s + ASTAGES_DEV - 1);
            cp_commit();
            if (GU && (s & 3) == 0) prefetch_sb((s >> 2) + PF);
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES;
                const float* S = ws + (s & 1) * WS_FLOATS;
                const uint8_t* sa = stages + (s % ASTAGES_DEV) * ACT_STAGE;
                // the stage's scales: per weight row 4 (per 16 values), per routed row 2 (per 32)
                float2 dx[2][2];                                  // [n8 tile][column 2 tig + cc]
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) dx[n][cc] = *(const float2*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
                if constexpr (WT == T_Q2_0 && T75_DEV) {
                    // Turing, Q2_0: one d per 64 values, so the stage's two halves share their weight scale - each row's dot
                    // is d (dx_0 dot_0 + dx_1 dot_1): the activation scales per half, then d once
                    uint32_t bq0[4], bq1[4];                      // the two halves' {n0 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq0, sa + b_off);
                    ldsm4(bq1, sa + b_off + 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a0[4], a1[4];
                        ldsm4(a0, W + a_off + 16 * i * WLD);
                        ldsm4(a1, W + a_off + 16 * i * WLD + 32);
                        const float wa = S[(64 * wf + 16 * i + g) * 4], wb = S[(64 * wf + 16 * i + 8 + g) * 4];
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            int d0[4], d1[4];
                            mma32(d0, a0, bq0[2 * n], bq0[2 * n + 1]);
                            mma32(d1, a1, bq1[2 * n], bq1[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float t = fmaf(dx[n][q & 1].y, dotf(d1[q]), dx[n][q & 1].x * dotf(d0[q]));
                                acc[i][n][q] = fmaf(q < 2 ? wa : wb, t, acc[i][n][q]);
                            }
                        }
                    }
                } else
#pragma unroll
                for (int h = 0; h < 2; ++h) {                     // the stage's two 32-value halves
                    uint32_t bq[4];                               // {n0 bytes 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq, sa + b_off + 32 * h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];                            // {rows g, g + 8} x {bytes 0-15, 16-31}
                        ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                        const float2 swa = *(const float2*) (S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *(const float2*) (S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        const float wa0 = swa.x, wa1 = swa.y, wb0 = swb.x, wb1 = swb.y;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            if constexpr (K16) {
                                // a scale per 16 weights: the two halves' dots, each times its scale, then d_x
                                int d0[4], d1[4];
                                mma16(d0, a[0], a[1], bq[2 * n]);
                                mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]), (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                    acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v, acc[i][n][q]);
                                }
                            } else {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float p = (q < 2 ? wa0 : wb0) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                                    acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                }
                            }
                        }
                    }
                }
            }
            // the next stage's weights (into the other buffer, read after the next barrier).  (Decoding them before
            // this stage's products instead was slower on the RTX 5070: a layer of 2048 / 3584 / 8192 tokens, IQ2_S
            // 5.2 / 9.5 / 17.5 ms -> 6.0 / 10.2 / 18.3.)
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (dec && s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
            }
        }
        if (!on0) continue;
        if (GU) {
            // SwiGLU of feature (WR / 2) fb + 32 wf + 8 i + g (lane g of m tile i: rows 64 wf + 16 i + g and + 8), tile
            // rows nb0 + 8 n + 2 tig + c; H to int8 per row over the warp's 32 features (one 32-value half-block of the
            // down product's K)
            const int blk = WW * fb + wf;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float h[4], am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                        h[i] = gt / (1.0f + __expf(-gt)) * up;
                        am = fmaxf(am, fabsf(h[i]));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (blk >> 1) * AB;
                        const int hh = blk & 1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) __float2int_rn(h[i] * inv);
                        if (g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                        if (r < nrows) dm[(size_t) (row0 + r) * kMoeEmbd + rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g] = acc[i][n][q];
                    }
                }
        }
    }
#endif
}

#if defined(__HIPCC__)
// ---- Aurora (S23): the native packs' fused experts on RDNA3 gfx1100-gfx1103 matrix cores, v_wmma_i32_16x16x16_iu8
// (wave32).  The CUDA kernel's arithmetic: a 32-value sub-block decoded to int8 (load_unit / convert above) and its
// scales; per 32 values the int32 dot starts from MAGIC (the C operand), so as_float(d) - 1.5 * 2^23 is the dot; the
// formats with a scale per 16 values take each 16-value k-step's dot alone.  Fragments (gfx11): A lane l holds the 16
// k of row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l the 16 k of column l % 16, C/D lane l holds
// D[2i + l / 16][l % 16].  Both operands are in natural order: the decoded weights (LDS, double-buffered) and the
// activations (quant_act_nat_kernel; read by each lane from global/L2, a stage ahead).
// A work item = NW_ROWS weight rows x a 64-row tile; 8 waves: 4 along the weight rows (32 each) x 2 along the tile
// (32 each), each 2 x 2 WMMA tiles.  Gate/up: local row r is feature r / 2, its gate (r even) or up (r odd) row, so a
// lane pair l, l + 16 holds gate and up of one feature.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#define STRATA_NAT_WMMA 1
#else
#define STRATA_NAT_WMMA 0
#endif
#define NW_DROW(i, hi) (2 * (i) + (hi))
// The VGPR cap of the occupancy variant was measured before clang 22. From clang 22
// the cap is off (#1180: incorrect gfx1100 results), unless STRATA_W_LB requests it.
// NW_LB is shared by host/device launch templates; nw_capped applies the compiler gate.
#if defined(STRATA_W_LB)
constexpr int NW_LB = STRATA_W_LB;
#else
constexpr int NW_LB = 8;
#endif
constexpr bool nw_capped(int wt) {
#if defined(STRATA_W_LB) || !defined(__clang_major__) || __clang_major__ < 22
    (void) wt;
    return true;
#else
    (void) wt;
    return false;
#endif
}
typedef int nw_i4 __attribute__((ext_vector_type(4)));
typedef int nw_i8 __attribute__((ext_vector_type(8)));
constexpr int NW_ROWS = 128;
constexpr int NW_THREADS = 256;

// One A / B fragment: 16 int8 values per lane.
typedef uint4 nw_frag;
typedef nw_i4 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint4 v) { return nw_ab{(int) v.x, (int) v.y, (int) v.z, (int) v.w}; }
__device__ __forceinline__ nw_i8 nw_wmma(nw_ab a, nw_ab b, nw_i8 c) {
#if STRATA_NAT_WMMA
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    __builtin_trap();
    return c;
#endif
}

// W (X1): ALIAS = the H tile lives on the weight buffers (one extra barrier); LB > 0 = amdgpu_waves_per_eu(LB) (VGPR cap)
// where nw_capped(WT) says the cap applies.
// Disable both with -DSTRATA_W_NO_OCC (the launch sites then use <WT, GU, false, 0> and grid factor wgp_blocks).
template <int WT, bool GU, bool ALIAS = false, int LB = 0>
__global__ void __launch_bounds__(NW_THREADS) __attribute__((amdgpu_waves_per_eu(LB > 0 && nw_capped(WT) ? LB : 1)))
native_w11_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_WMMA
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;  // 64-value stages along K
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;     // work items per tile
    constexpr int ACT_LD = NS * AB;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    __shared__ __align__(16) uint8_t wtbuf[2 * NW_ROWS * WLD];
    uint8_t(*wt)[NW_ROWS][WLD] = reinterpret_cast<uint8_t(*)[NW_ROWS][WLD]>(wtbuf);
    __shared__ __align__(16) float ws[2][NW_ROWS][4];           // their scales per 16 values
    __shared__ __align__(16) uint8_t sgrid[GB];
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];                   // the signs of a sign byte, as byte masks
    __shared__ int srow[kTileRows];
    __shared__ float hs_sep[(GU && !ALIAS) ? kTileRows : 1][65];
    static_assert(!ALIAS || (size_t) kTileRows * 65 * 4 <= (size_t) 2 * NW_ROWS * WLD, "H tile must fit the weight buffers");
    float(*hs)[65] = ALIAS ? reinterpret_cast<float(*)[65]>(wtbuf) : hs_sep;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NW_THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += NW_THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int ur = tid >> 1, uj = tid & 1;                       // this thread's decode unit: row ur, sub-block uj
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if (GU) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)], int buf) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            uint4* d = (uint4*) &wt[buf][ur][32 * uj];
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) &ws[buf][ur][2 * uj] = make_float2(s0, s1);
        };
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);             // rows past the tile's end repeat its last one
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);
        __syncthreads();                                          // srow
        const bool on = 32 * wn < nrows;
        const uint8_t* brow[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) brow[nt] = act + (size_t) srow[32 * wn + 16 * nt + l16] * ACT_LD;
        float acc[2][2][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;
        nw_frag bq[2][4];        // B per 16-value k-step: bq[nt][2 h + kk] = k 32 h + 16 kk ..
        float2 bx[2], bsum[2];   // the activation scales, and (the formats with a minimum) the codes' sums per 32 values
        auto fetch_b = [&](int s, nw_frag (&q)[2][4], float2 (&x)[2], float2 (&sm)[2]) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint4* p = reinterpret_cast<const uint4*>(brow[nt] + s * AB);
                q[nt][0] = p[0]; q[nt][1] = p[1]; q[nt][2] = p[2]; q[nt][3] = p[3];
                x[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 64);
                if constexpr (has_min(WT)) sm[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 72);
                else sm[nt] = make_float2(0.0f, 0.0f);
            }
        };
        if (on) fetch_b(0, bq, bx, bsum);
        for (int s = 0; s < NS; ++s) {
            __syncthreads();                                      // stage s's weights are in buffer s & 1
            nw_frag nbq[2][4];
            float2 nbx[2], nbsum[2];
            if (on && s + 1 < NS) fetch_b(s + 1, nbq, nbx, nbsum);
            if (on) {
                const int bf = s & 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rb = 32 * wm + 16 * mt;
                        const uint4* ap = reinterpret_cast<const uint4*>(&wt[bf][rb + l16][32 * h]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[1]);
                        float w0[8], w1[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 sw = *reinterpret_cast<const float2*>(&ws[bf][rb + NW_DROW(i, hi)][2 * h]);
                            w0[i] = sw.x; w1[i] = sw.y;
                        }
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const float dx = h ? bx[nt].y : bx[nt].x;
                            const nw_ab B0 = nw_v(bq[nt][2 * h]), B1 = nw_v(bq[nt][2 * h + 1]);
                            const nw_i8 m = nw_i8{MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC};
                            if constexpr (K16) {
                                const nw_i8 d0 = nw_wmma(A0, B0, m), d1 = nw_wmma(A1, B1, m);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float v = fmaf(w1[i], dotf(d1[i]), w0[i] * dotf(d0[i]));
                                    acc[mt][nt][i] = fmaf(dx, v, acc[mt][nt][i]);
                                }
                            } else {
                                const nw_i8 d = nw_wmma(A1, B1, nw_wmma(A0, B0, m));
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    acc[mt][nt][i] = fmaf(w0[i] * dx, dotf(d[i]), acc[mt][nt][i]);
                                    if constexpr (has_min(WT)) acc[mt][nt][i] = fmaf(w1[i] * dx, h ? bsum[nt].y : bsum[nt].x, acc[mt][nt][i]);
                                }
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);                            // the other buffer: its readers passed this barrier
                __syncthreads();                                      // the writes of every thread are in LDS before the next stage reads them (#1180)
                if (s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                if (on) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        bx[nt] = nbx[nt];
                        bsum[nt] = nbsum[nt];
#pragma unroll
                        for (int j = 0; j < 4; ++j) bq[nt][j] = nbq[nt][j];
                    }
                }
            }
        }
        if constexpr (GU) {
            if constexpr (ALIAS) __syncthreads();                 // every wave is done reading the weight buffers
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = __shfl_xor_sync(0xffffffffu, acc[mt][nt][i], 16);
                            const float gt = acc[mt][nt][i];
                            if (hi == 0) hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + i] = gt / (1.0f + __expf(-gt)) * up;
                        }
                    }
            }
            __syncthreads();
            // H block fb (features 64 fb ..) to int8 per 32, natural order: a thread per (tile row, half)
            if (tid < 2 * kTileRows) {
                const int r = tid >> 1, hh = tid & 1;
                if (r < nrows) {
                    float am = 0.0f;
#pragma unroll 8
                    for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(hs[r][32 * hh + j]));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) fb * AB;
                    uint32_t wd[8] = {};
                    int csum = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int c = __float2int_rn(hs[r][32 * hh + j] * inv);
                        csum += c;
                        wd[j >> 2] |= (uint32_t) (uint8_t) (int8_t) c << (8 * (j & 3));
                    }
                    uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                    o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                    o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                    *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                    *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) csum;   // (the formats with a minimum)
                }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r = 32 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            float* d = dm + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
                        }
                    }
            }
        }
    }
#else
    __builtin_trap();
#endif
}

// STRATA_PF_F16=1 (gfx11): the other native formats on the F16 matrix cores - moe_f16_common.cuh's work item,
// staged activations and epilogues.  load_unit / convert decode each sub-block once into the weight tile in LDS (int8
// codes, the scales as half2), and each wave turns its own 16 rows into F16 before its products.  Gate/up rows 0..63
// are the item's gate rows, 64..127 its up rows; down rows are output rows.  The output differs from
// native_w11_kernel's (F16 products instead of int8 dots with float scales).
// gfx1151, IQ3_S / IQ4_NL, 16384 tokens x top 10 over 512 experts, one 128-expert launch (ms, native_w11_kernel ->
// this): gate/up 11.65 -> 9.87, down 6.11 -> 4.71; weights decoded to F16 in LDS (18 KB a block) were 9.83 and 5.71.
template <int WT, bool GU, int BN>
__global__ void __launch_bounds__(f16::THREADS)
native_f16_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_F16_DEVICE
    // (moe_fused_iq.cu has its own THREADS and AB: the f16 names are qualified where they collide)
    using namespace f16;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;  // 64-value stages along K
    constexpr int NFB = GU ? GU_NFB : D_NFB;
    constexpr int RW = raw_words(WT);
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    constexpr int WLD8 = 80;   // bytes per weight row: 64 int8 codes + 16 (rows 80 bytes apart spread a fragment read)
    constexpr int W_BYTES = ROWS * WLD8 + 2 * ROWS * 4;   // the codes, then the (s0, s1) half2 per row and sub-block
    constexpr int STAGE_BYTES = W_BYTES + ActStage<BN>::BYTES;
    static_assert(GU_EPI_BYTES <= STAGE_BYTES && D_EPI_BYTES <= STAGE_BYTES, "the epilogues fit the stage");
    __shared__ __align__(16) uint8_t lds[STAGE_BYTES];
    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[BN];
    uint8_t* s_w = lds;
    auto* s_sc = reinterpret_cast<uint32_t*>(lds + ROWS * WLD8);
    auto* s_act = reinterpret_cast<uint4*>(lds + W_BYTES);
    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;

    int fb, e, row0, nrows;
    if (!work_item<BN, NFB>(b, tb.ts, tb.tiles, tb.off, blockIdx.x, fb, e, row0, nrows)) return;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += f16::THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += f16::THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int live_tiles = (nrows + 15) / 16;
    const uint8_t* blob = b.blob[e - b.e0];
    if (tid < BN) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;   // tokens; H by routed row
    __syncthreads();

    const int ur = tid >> 1, uj = tid & 1;   // this thread's decode unit: weight-tile row ur, sub-block uj of a stage
    const uint8_t* wrow = GU ? blob + (ur >= 64 ? geo.up_off : 0) + (size_t) (fb * 64 + (ur & 63)) * geo.gu_row
                             : blob + geo.down_off + (size_t) (fb * ROWS + ur) * geo.d_row;
    const auto unit = [&](int s) -> const uint8_t* {
        if (GU) return wrow + (s >> 2) * BS;
        return (WT == T_IQ4_NL || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
    };
    const auto sub = [&](int s) { return GU ? 2 * (s & 3) + uj : uj; };
    uint32_t raw[RW];
    ActStage<BN> as;
    as.init(act, GU ? GU_ACT_LD : H_LD, srow, tid);
    const auto fetch_stage = [&](int s) {
        load_unit<WT>(unit(s), sub(s), raw);
        as.fetch(s);
    };
    // the sub-block as int8 codes and its scales into the weight tile
    const auto commit_stage = [&]() {
        uint32_t q[8];
        float s0, s1;
        convert<WT, RW>(raw, sgrid, kv, q, s0, s1, ssign);
        uint4* d = reinterpret_cast<uint4*>(s_w + ur * WLD8 + 32 * uj);
        d[0] = make_uint4(q[0], q[1], q[2], q[3]);
        d[1] = make_uint4(q[4], q[5], q[6], q[7]);
        s_sc[uj * ROWS + ur] = __builtin_bit_cast(uint32_t, __floats2half2_rn(s0, K16 ? s1 : s0));
        as.commit(s_act);
    };
    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // int8 codes to F16 per wave (gufo's Q8_0 decode): the sign bit flipped carries q + 128, a byte permute makes it
    // the mantissa of 1024 (exact), minus 1152 is q, then one packed multiply by the sub-block's scale
    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f), zero2 = __floats2half2_rn(0.0f, 0.0f);
    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;
        const uint4* wp = reinterpret_cast<const uint4*>(s_w + row * WLD8);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const uint4 c0 = wp[2 * kb], c1 = wp[2 * kb + 1];
            const __half2 sc = __builtin_bit_cast(__half2, s_sc[kb * ROWS + row]);
            const __half2 sc0 = __low2half2(sc), sc1 = __high2half2(sc);
            const uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            uint32_t hw[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // values 4i .. 4i + 3 (s0: values 0-15, s1: 16-31)
                const uint32_t c = words[i] ^ 0x80808080u;
                const uint32_t p0 = __builtin_amdgcn_perm(c, 0x64646464u, 0x01050004u);
                const uint32_t p1 = __builtin_amdgcn_perm(c, 0x64646464u, 0x03070206u);
                const __half2 s2 = i < 4 ? sc0 : sc1;
                hw[2 * i] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), s2, zero2));
                hw[2 * i + 1] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), s2, zero2));
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &hw[0], 32);
            __builtin_memcpy(&a_hi, &hw[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };
    fetch_stage(0);
    for (int s = 0; s < NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    if constexpr (GU) gu_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, out);
    else down_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, dm);
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}
#endif  // __HIPCC__

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// per device: whether every kernel here runs (sm_80+, device code in this build, fits), and their occupancy
struct DevInfo {
    bool done = false, ok = false;
    bool t75 = false;   // Turing (STRATA_PF_FUSED_SM75): the Q2_0 / Q2_0 layers only (what was set up and checked there)
    int sms = 0, occ = 1;
};
std::mutex g_mu;
DevInfo g_dev[32];

#if !defined(__HIPCC__)
// the activation stages of native_kernel on the current device: its ASTAGES_DEV (2 below sm_80)
int host_astages() {
    static int per[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return ASTAGES; }
    if (!per[dev]) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        per[dev] = strata::cc_major_of(major) < 8 ? 2 : ASTAGES;
    }
    return per[dev];
}
template <int T, bool GU, int WW> bool setup_ww(int& occ) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kernel<T, GU, WW>) != cudaSuccess || fa.ptxVersion < 75) return false;
    if (cudaFuncSetAttribute(native_kernel<T, GU, WW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) smem_bytes(T, WW, host_astages())) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kernel<T, GU, WW>, THREADS, smem_bytes(T, WW, host_astages())) !=
            cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    return true;
}
template <int T, bool GU> bool setup_one(int& occ) { return setup_ww<T, GU, 4>(occ) && setup_ww<T, GU, 2>(occ); }
#endif

#if defined(__HIPCC__)
// Resident blocks per multiprocessor for the gfx11 WMMA prompt-expert kernels' persistent grids.  HIP counts a gfx11
// WGP (two CUs, which these kernels use as one in the default WGP mode) as one multiprocessor, and the occupancy query
// answers 1 block for these kernels where 2 run side by side - so the grid was half the GPU's room.  gfx1151 (20
// WGPs), 8192 tokens x top 10, IQ3_S / IQ4_NL, one layer: 1 block per WGP 60.7 ms, 2 44.7, 3 49.9, 4 45.2 (the same
// work items and arithmetic: the results do not change).  STRATA_PF_OCC=N sets the blocks per WGP (an experiment knob).
static int wgp_blocks(int occ) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return env > 0 ? env : 2 * std::max(occ, 1);
}
// Occupancy variants W/X1 use four blocks per WGP. STRATA_PF_OCC_W overrides this
// for experiments; the default and retained RDNA3 arithmetic are unchanged.
static int occ_blocks() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC_W");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (env > 0) return env;
    return 4;
}
#endif
const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.done) return d;
    d.done = true;
#if defined(__HIPCC__)
    {   // gfx11 with this build's code: the WMMA kernels (one occupancy for all: the same shape and LDS budget)
        cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceProp prop;
        hipFuncAttributes fa{};
        const bool props = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        // the arch lists of STRATA_NAT_WMMA (gfx_arch.hpp: never a prefix - another gfx11 part
        // has the trapping body, which hipFuncGetAttributes and the occupancy query still accept).  And the body this
        // build loaded for the device is the real one: the __builtin_trap() stub (a gfx11-generic or
        // SPIR-V build on a listed card) declares no LDS, the real kernel at least its weight buffers.
        if (!props || !strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) ||
            hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_w11_kernel<T_IQ3_XXS, true>)) != hipSuccess ||
            fa.sharedSizeBytes < (size_t) 2 * NW_ROWS * WLD) {
            cudaGetLastError();
            return d;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_w11_kernel<T_IQ2_S, true>, NW_THREADS, 0) != hipSuccess)
            o = 0;
        d.ok = o >= 1;
        d.occ = d.ok ? o : 1;
        cudaGetLastError();
        return d;
    }
#else
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    major = strata::cc_major_of(major);   // STRATA_EMULATE_CC counts (tests)
    minor = strata::cc_minor_of(minor);
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
    // Turing (sm_75): the same kernels with plain copies and m8n8k16 MMAs, opt-in (STRATA_PF_FUSED_SM75=1)
    static const bool sm75 = [] { const char* v = std::getenv("STRATA_PF_FUSED_SM75"); return v != nullptr && v[0] == '1'; }();
    if (major < 8 && !(major == 7 && minor == 5 && sm75)) return d;
    int occ = 1 << 20;
    if (major < 8) {   // Turing: the canonical Q2_0 pack's kernels (the codebook formats' do not fit 64 KB at 4 warps a row)
        d.t75 = true;
        d.ok = setup_one<T_Q2_0, true>(occ) && setup_one<T_Q2_0, false>(occ);
        d.occ = d.ok ? occ : 1;
        cudaGetLastError();
        return d;
    }
    d.ok = setup_one<T_IQ2_XXS, true>(occ) && setup_one<T_IQ2_XS, true>(occ) && setup_one<T_IQ2_S, true>(occ) &&
           setup_one<T_IQ3_XXS, true>(occ) && setup_one<T_IQ3_S, true>(occ) && setup_one<T_IQ4_XS, true>(occ) &&
           setup_one<T_Q2_0, false>(occ) && setup_one<T_IQ4_NL, false>(occ);   // (Q2_0 gate/up is the Turing opt-in's only)
    d.occ = d.ok ? occ : 1;
    cudaGetLastError();
#endif
    return d;
}

// opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (the output differs from the FP16
// expert path's at rounding level; KL-gated, see aurora_s23.md)
bool kq_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_KQ");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
// STRATA_PF_F16=1 (gfx11): the formats native_f16_kernel takes (the K-quants are moe_f16_kq.cu's)
bool f16_gu(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool f16_d(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q8_0; }
bool gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS
#if !defined(__HIPCC__)
           || (t == T_Q2_0 && dev_info().t75)   // the canonical Q2_0 pack's gate/up: Turing opt-in only (sm_80+ keeps MMQ for it)
#endif
#if defined(__HIPCC__)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())   // the gfx11 kernels only
#endif
        ;
}
bool d_covered(int t) {
    return t == T_Q2_0 || t == T_IQ4_NL
#if defined(__HIPCC__)
           || ((t == T_Q5_1 || t == T_Q8_0) && kq_on())
#endif
        ;
}
// d_covered on this device: STRATA_PF_F16=1 also takes Q8_0 down on gfx11 without STRATA_PF_FUSED_KQ - the F16 kernel
// has no minimum term, and its output already differs from the int8 kernels' (UD-IQ4_XS: the five Q8_0-down layers
// would otherwise leave the fused path for MMQ).
bool d_covered_on(int t, const DevInfo& d) {
#if defined(__HIPCC__)
    if (t == T_Q8_0 && f16::requested()) return true;
#endif
    (void) d;
    return d_covered(t);
}

#if defined(__HIPCC__)
int host_astages() { return ASTAGES; }   // (#2145 defines it for CUDA above; HIP keeps the one depth)
#endif
template <int T, bool GU>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4) native_kernel<T, GU, 4><<<grid, THREADS, smem_bytes(T, 4, host_astages()), s>>>(b, g, tb, a, src, o, dm);
    else native_kernel<T, GU, 2><<<grid, THREADS, smem_bytes(T, 2, host_astages()), s>>>(b, g, tb, a, src, o, dm);
}

// The work item's shape for a layer of `n` routed rows over `n_expert` experts: 128 routed rows when an expert has
// about one such tile (56 to 112 rows on average), else 64.  Measured on the RTX 5070 (tests/cuda/prefill_fused_iq_test,
// a layer of 2048 / 3584 / 8192 tokens, ms, 64 -> 128): IQ2_S 5.2 -> 6.7, 9.5 -> 9.3, 17.5 -> 19.5; IQ2_XXS 4.2 ->
// 5.8, 7.4 -> 7.6, 13.6 -> 16.5; IQ3_S 5.6 -> 6.6, 10.2 -> 8.8, 18.4 -> 19.0; IQ3_XXS 5.1 -> 6.3, 9.1 -> 8.3, 16.5 ->
// 17.5 (256 rows was slower still).  STRATA_PF_FUSED_TILE=64|128 forces one.
int pick_ww(int64_t n, int n_expert) {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_TILE");
        const int t = v ? std::atoi(v) : 0;
        return t == 64 ? 4 : t == 128 ? 2 : 0;
    }();
    if (forced) return forced;
    const double avg = (double) n / std::max(n_expert, 1);
    return avg > 56.0 && avg <= 112.0 ? 2 : 4;
}

}  // namespace

bool native_supported(int gu_type, int d_type) {
    static const bool off = [] {   // STRATA_PF_FUSED_NATIVE=0: the native packs keep MMQ under STRATA_PF_FUSED=1 (A/B)
        const char* v = std::getenv("STRATA_PF_FUSED_NATIVE");
        return v != nullptr && v[0] == '0';
    }();
    if (off || !requested() || !gu_covered(gu_type)) return false;
    const DevInfo& d = dev_info();
    if (!d.ok || !d_covered_on(d_type, d)) return false;
    if (d.t75 && (gu_type != T_Q2_0 || d_type != T_Q2_0)) return false;
    return true;
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_nat_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act_native");
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    if (!d.ok || !gu_covered(g.gu_type) || !d_covered_on(g.d_type, d)) {
        std::fprintf(stderr, "prefill fused experts (native): types %d / %d are not covered here\n", g.gu_type, g.d_type);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
#if defined(__HIPCC__)
    {
        const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
        // W (X1): LDS alias of the H tile + waves_per_eu(8) (192 VGPRs) + 4 blocks per WGP, only for the types whose
        // kernels do not spill under the cap (measured: gate/up IQ2_*, IQ3_*, IQ4_XS 0-5 regs; down IQ4_NL 11, Q8_0 / Q2_0 0;
        // Q4_K / Q5_K gate/up and Q5_1 down spill 100+ and keep the old launch).
        // Those counts are from a clang before 22; from clang 22 nw_capped decides which of these kernels get the cap
        // (above NW_LB), and the launch is the same.
#ifdef STRATA_W_NO_OCC
        const bool occ_gu = false, occ_d = false;
#else
        const bool occ_gu = g.gu_type == T_IQ2_XXS || g.gu_type == T_IQ2_XS || g.gu_type == T_IQ2_S ||
                            g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S || g.gu_type == T_IQ4_XS;
        const bool occ_d = g.d_type == T_Q2_0 || g.d_type == T_Q8_0 || g.d_type == T_IQ4_NL;
#endif
        const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / NW_ROWS),
                                                           (int64_t) d.sms * (occ_gu ? occ_blocks() : wgp_blocks(d.occ)));
        const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / NW_ROWS),
                                                          (int64_t) d.sms * (occ_d ? occ_blocks() : wgp_blocks(d.occ)));
        const uint8_t* xa8 = (const uint8_t*) xa;
        uint8_t* ha8 = (uint8_t*) ha;
#define STRATA_NW_GU(T) do { if (occ_gu) native_w11_kernel<T, true, true, NW_LB><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); else native_w11_kernel<T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); } while (0)
        // STRATA_PF_F16=1: gfx11's F16 matrix cores - the K-quants' kernels (moe_f16_kq.cu) and native_f16_kernel for
        // f16_gu / f16_d
        const bool f16 = f16::requested();
        const bool f16_wide = f16::pick_bn(n, n_expert) == 2 * kTileRows;
#define STRATA_F16_LAUNCH(T, GU, NFB, ACT, OUT, DM) do { \
    const unsigned grid_f = (unsigned) std::max<int64_t>(1, tiles * (NFB)); \
    if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    else native_f16_kernel<T, GU, kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
} while (0)
        if (f16 && f16kq::covers(g.gu_type)) f16kq::gate_up(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, xa8, src, ha8, s);
        else if (f16 && f16_gu(g.gu_type)) {
#define STRATA_F16_GU(T) STRATA_F16_LAUNCH(T, true, f16::GU_NFB, xa8, ha8, nullptr)
            switch (g.gu_type) {
                case T_IQ2_XXS: STRATA_F16_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: STRATA_F16_GU(T_IQ2_XS); break;
                case T_IQ2_S: STRATA_F16_GU(T_IQ2_S); break;
                case T_IQ3_XXS: STRATA_F16_GU(T_IQ3_XXS); break;
                case T_IQ3_S: STRATA_F16_GU(T_IQ3_S); break;
                default: STRATA_F16_GU(T_IQ4_XS); break;
            }
#undef STRATA_F16_GU
        }
        else switch (g.gu_type) {
            case T_IQ2_XXS: STRATA_NW_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: STRATA_NW_GU(T_IQ2_XS); break;
            case T_IQ2_S: STRATA_NW_GU(T_IQ2_S); break;
            case T_IQ3_XXS: STRATA_NW_GU(T_IQ3_XXS); break;
            case T_IQ3_S: STRATA_NW_GU(T_IQ3_S); break;
            case T_Q4_K: STRATA_NW_GU(T_Q4_K); break;
            case T_Q5_K: STRATA_NW_GU(T_Q5_K); break;
            default: STRATA_NW_GU(T_IQ4_XS); break;
        }
#undef STRATA_NW_GU
#define STRATA_NW_D(T) do { if (occ_d) native_w11_kernel<T, false, true, NW_LB><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); else native_w11_kernel<T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); } while (0)
        if (f16 && f16kq::covers_down(g.d_type)) f16kq::down(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, ha8, dm, s);
        else if (f16 && f16_d(g.d_type)) {
            if (g.d_type == T_Q2_0) STRATA_F16_LAUNCH(T_Q2_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q8_0) STRATA_F16_LAUNCH(T_Q8_0, false, f16::D_NFB, ha8, nullptr, dm);
            else STRATA_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
        }
        else if (g.d_type == T_Q2_0) STRATA_NW_D(T_Q2_0);
        else if (g.d_type == T_Q5_1) STRATA_NW_D(T_Q5_1);
        else if (g.d_type == T_Q8_0) STRATA_NW_D(T_Q8_0);
        else STRATA_NW_D(T_IQ4_NL);
#undef STRATA_NW_D
#undef STRATA_F16_LAUNCH
        ck(cudaGetLastError(), "experts_native");
        return;
    }
#endif
    const int ww = pick_ww(n, n_expert);
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0: launch<T_Q2_0, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(cudaGetLastError(), "experts_native");
}

// ============================================================================
// Direct GGUF role-pointer FP16 WMMA MoE prefill (gfx11 HIP, STRATA_UMA_MOE_WMMA=1)
// ============================================================================
#if defined(__HIPCC__)
namespace {
typedef _Float16 rm_h16 __attribute__((ext_vector_type(16)));
typedef float rm_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t rm_u8 __attribute__((__vector_size__(32)));

__device__ __forceinline__ rm_f8 rm_wmma_f16(rm_h16 a, rm_h16 b, rm_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();
#endif
}

__device__ __forceinline__ __attribute__((convergent)) void rm_sync_lds() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t rm_swap_halves(uint32_t v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    uint32_t old;
    asm("" : "=v"(old));
    return uint32_t(__builtin_amdgcn_permlanex16(int(old), int(v), 0x76543210, 0xfedcba98, false, false));
#else
    return uint32_t(__shfl_xor(int(v), 16, 32));
#endif
}

__device__ __forceinline__ _Float16 rm_sat_f16(float f) {
    return (_Float16) __float2half_rn(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}

__device__ __forceinline__ void rm_codes_to_halves(uint32_t codes, __half2 magic, __half2 scale2, __half2 bias2,
                                                   __half2& lo, __half2& hi) {
    constexpr uint32_t kHalfMagic = 0x64646464u;
    const uint32_t p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004u);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206u);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

// Per-stage raw quantized weight words for BK=2 subblocks (64 K elements), loaded 1 stage ahead.
template <int WT>
struct RmStageW {
    uint32_t w0[2];
    uint32_t w1[2];
    uint32_t meta[2];
    uint4 q4_0;
    uint4 q4_1;
};

template <int WT>
__device__ __forceinline__ void rm_fetch_w(RmStageW<WT>& dst, const uint8_t* w_row, int kb0, int f_c) {
    constexpr int BS = block_bytes(WT);
    const int sb = kb0 >> 3;
    const int ib0 = kb0 & 7;
    const uint8_t* bp = w_row + (size_t) sb * BS;
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t d16 = ld16(bp);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int ib = ib0 + b;
            dst.w0[b] = ld32(bp + 2 + 8 * ib + 4 * f_c);
            dst.w1[b] = ld32(bp + 66 + 4 * ib);
            dst.meta[b] = d16;
        }
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t d16 = ld16(bp);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int ib = ib0 + b;
            dst.w0[b] = ld32(bp + 2 + 8 * ib + 4 * f_c);
            dst.w1[b] = ld16(bp + 74 + 4 * ib + 2 * f_c) | ((uint32_t) bp[66 + ib] << 16);
            const uint32_t sc4 = (bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
            dst.meta[b] = d16 | (sc4 << 16);
        }
    } else if constexpr (WT == T_IQ4_XS) {
        const uint32_t d16 = ld16(bp);
        const uint32_t sh = ld16(bp + 2);
        const uint8_t sl_byte = bp[4 + (ib0 >> 1)];
        const uint32_t ls0 = (sl_byte & 15u) | (((sh >> (2 * ib0)) & 3u) << 4);
        const uint32_t ls1 = ((sl_byte >> 4) & 15u) | (((sh >> (2 * (ib0 + 1))) & 3u) << 4);
        dst.meta[0] = d16 | (ls0 << 16);
        dst.meta[1] = d16 | (ls1 << 16);
        __builtin_memcpy(&dst.q4_0, bp + 8 + 16 * ib0, 16);
        __builtin_memcpy(&dst.q4_1, bp + 8 + 16 * (ib0 + 1), 16);
    } else {  // T_Q4_K
        __builtin_memcpy(&dst.q4_0, bp, 16);  // dm + scales[12]
        __builtin_memcpy(&dst.q4_1, bp + 16 + 32 * (ib0 >> 1) + 16 * f_c, 16);
    }
}

// Decode 16 weights for subblock (kb0 + kb) half `f_c` directly into VGPRs and exchange peer K16 via v_permlanex16.
template <int WT, bool CenteredIq4 = false>
__device__ __forceinline__ void rm_decode_k16_pair(
        const RmStageW<WT>& src, int kb0, int kb, int f_c, bool row_live,
        const uint8_t* __restrict__ sgrid, const uint32_t (&kv)[4], const uint4* __restrict__ ssign,
        rm_h16& a_lo, rm_h16& a_hi) {
    uint32_t q[4];
    float scale = 0.0f, bias = 0.0f;
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
        const uint32_t wq = src.w0[kb];
        const uint32_t w2 = src.w1[kb];
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t i0 = (wq >> (16 * l)) & 255u;
            const uint32_t i1 = (wq >> (16 * l + 8)) & 255u;
            const int ll = 2 * f_c + l;
            signed8t(g[i0], g[i1], ssign[(w2 >> (7 * ll)) & 127u], q[2 * l], q[2 * l + 1]);
        }
        scale = row_live ? (half_at(src.meta[kb]) * (float) (2 * (w2 >> 28) + 1) * 0.25f) : 0.0f;
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
        const uint32_t wq = src.w0[kb];
        const uint32_t sg = src.w1[kb] & 0xFFFFu;
        const uint32_t qh = (src.w1[kb] >> 16) & 255u;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int ll = 2 * f_c + l;
            const uint32_t i0 = ((wq >> (16 * l)) & 255u) | ((qh << (8 - 2 * ll)) & 256u);
            const uint32_t i1 = ((wq >> (16 * l + 8)) & 255u) | ((qh << (7 - 2 * ll)) & 256u);
            signed8t(g[i0], g[i1], ssign[(sg >> (8 * l)) & 255u], q[2 * l], q[2 * l + 1]);
        }
        scale = row_live ? (half_at(src.meta[kb]) * (float) (1 + 2 * (src.meta[kb] >> 16))) : 0.0f;
    } else if constexpr (WT == T_IQ4_XS) {
        const uint4 raw = (kb == 0) ? src.q4_0 : src.q4_1;
        const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
        const unsigned sh = 4u * unsigned(f_c);
#pragma unroll
        for (int k = 0; k < 4; ++k) q[k] = table16_one(rw[k] >> sh, kv);
        const int ls = int(src.meta[kb] >> 16);
        scale = row_live ? (half_at(src.meta[kb]) * float(ls - 32)) : 0.0f;
    } else {  // T_Q4_K
        const int sb32 = (kb0 & 7) + kb;
        const uint4 h = src.q4_0;
        const unsigned shift = 8u * (unsigned(sb32) & 3u);
        const uint32_t sc_b = h.y >> shift;
        const uint32_t mn_b = h.z >> shift;
        uint32_t sc, mn;
        if (sb32 < 4) {
            sc = sc_b & 0x3Fu;
            mn = mn_b & 0x3Fu;
        } else {
            const uint32_t pk = h.w >> shift;
            sc = (pk & 0x0Fu) | ((sc_b & 0xC0u) >> 2u);
            mn = ((pk >> 4u) & 0x0Fu) | ((mn_b & 0xC0u) >> 2u);
        }
        const __half2 dm = __builtin_bit_cast(__half2, h.x);
        scale = row_live ? (__low2float(dm) * float(sc)) : 0.0f;
        bias  = row_live ? -(__high2float(dm) * float(mn)) : 0.0f;
        const unsigned nsh = 4u * unsigned(kb);
        q[0] = (src.q4_1.x >> nsh) & 0x0F0F0F0Fu;
        q[1] = (src.q4_1.y >> nsh) & 0x0F0F0F0Fu;
        q[2] = (src.q4_1.z >> nsh) & 0x0F0F0F0Fu;
        q[3] = (src.q4_1.w >> nsh) & 0x0F0F0F0Fu;
    }
    constexpr float kMagic = (WT == T_Q4_K) ? -1024.0f : -1152.0f;
    const __half2 magic = __floats2half2_rn(kMagic, kMagic);
    const __half2 scale2 = __floats2half2_rn(scale, scale);
    const __half2 bias2 = __floats2half2_rn(bias, bias);
    __half2 hh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = (WT == T_Q4_K || CenteredIq4) ? q[i] : (q[i] ^ 0x80808080u);
        rm_codes_to_halves(c, magic, scale2, bias2, hh[2 * i], hh[2 * i + 1]);
    }
    rm_u8 own, peer;
    __builtin_memcpy(&own, &hh[0], 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) peer[i] = rm_swap_halves(own[i]);
    a_lo = __builtin_bit_cast(rm_h16, own);
    a_hi = __builtin_bit_cast(rm_h16, peer);
}

// The two measured header schedules use the same staged activations. IQ3
// only reuses metadata, while the IQ4_XS / Q4_K pair also unrolls the K256 steps.
enum class RmStagePlan { single, staged, direct_k128, reuse_header, unroll_k256 };

template <int WT>
__device__ __forceinline__ void rm_fetch_reused_header(
        RmStageW<WT>& dst, const uint8_t* w_row, int kb0, int f_c, uint4& header) {
    const int ib0 = kb0 & 7;
    const uint8_t* bp = w_row + size_t(kb0 >> 3) * block_bytes(WT);
    if constexpr (WT == T_IQ3_S || WT == T_IQ3_XXS) {
        if (ib0 == 0) {
            header.x = ld16(bp);
            if constexpr (WT == T_IQ3_S) {
                header.y = ld32(bp + 66);
                header.z = ld32(bp + 70);
                header.w = ld32(bp + 106);
            }
        }
        uint32_t qh = 0, sc = 0;
        if constexpr (WT == T_IQ3_S) {
            qh = (ib0 < 4 ? header.y : header.z) >> (8 * (ib0 & 3));
            sc = (header.w >> (4 * ib0)) & 255u;
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int ib = ib0 + b;
            dst.w0[b] = ld32(bp + 2 + 8 * ib + 4 * f_c);
            dst.meta[b] = header.x;
            if constexpr (WT == T_IQ3_XXS) {
                dst.w1[b] = ld32(bp + 66 + 4 * ib);
            } else {
                dst.w1[b] = ld16(bp + 74 + 4 * ib + 2 * f_c) | (((qh >> (8 * b)) & 255u) << 16);
                dst.meta[b] |= ((sc >> (4 * b)) & 15u) << 16;
            }
        }
    } else if constexpr (WT == T_Q4_K) {
        if (ib0 == 0) __builtin_memcpy(&header, bp, 16);
        dst.q4_0 = header;
        __builtin_memcpy(&dst.q4_1, bp + 16 + 32 * (ib0 >> 1) + 16 * f_c, 16);
    } else {
        static_assert(WT == T_IQ4_XS);
        if (ib0 == 0) {
            uint2 h;
            __builtin_memcpy(&h, bp, 8);
            header.x = h.x;
            header.y = h.y;
        }
        const uint32_t d16 = header.x & 65535u;
        const uint32_t sh = header.x >> 16;
        const uint32_t sl = (header.y >> (4 * ib0)) & 255u;
        dst.meta[0] = d16 | (((sl & 15u) | (((sh >> (2 * ib0)) & 3u) << 4)) << 16);
        dst.meta[1] = d16 | (((sl >> 4) | (((sh >> (2 * (ib0 + 1))) & 3u) << 4)) << 16);
        __builtin_memcpy(&dst.q4_0, bp + 8 + 16 * ib0, 16);
        __builtin_memcpy(&dst.q4_1, bp + 24 + 16 * ib0, 16);
    }
}

// Eight wave32 groups compute 64 gate/up pairs, keeping quantized weights
// in registers. X uses a padded LDS tile shared by all waves.
template <int WT, int BN = 64, RmStagePlan Plan = RmStagePlan::single>
__global__ void __launch_bounds__(256) moe_role_gu_silu_wmma_kernel(
        const strata::kernels::NativeExpertRoles* __restrict__ roles,
        const RoleTile* __restrict__ tiles,
        const uint16_t* __restrict__ X_f16,
        const int32_t* __restrict__ src_dev,
        _Float16* __restrict__ H_f16,
        int64_t K, int64_t n_ff, size_t gu_row) {
    static_assert(BN == 32 || BN == 64 || BN == 128);
    constexpr int BK = 2;
    constexpr bool kDirect = Plan == RmStagePlan::direct_k128;
    constexpr bool kUnroll = Plan == RmStagePlan::unroll_k256;
    constexpr bool kReuseHeader = kUnroll || Plan == RmStagePlan::reuse_header;
    constexpr bool kPingPong = kReuseHeader || Plan == RmStagePlan::staged;
    constexpr bool kCenteredIq4 = kUnroll && WT == T_IQ4_XS;
    constexpr int AK = kDirect ? 4 : BK;
    constexpr int kRows = 64;
    constexpr int kTokTiles = BN / 16;
    constexpr int kActStride = BN + 1;
    constexpr int kActWords = AK * 4 * kActStride;
    constexpr int kOutStride = kRows + 8;                // 72 halves = 16 B aligned
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int SGN = (WT == T_IQ3_XXS || WT == T_IQ3_S) ? sign_entries(WT) : 1;

    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    union SharedBuf {
        uint4 act[(kPingPong ? 2 : 1) * kActWords];
        _Float16 h_out[BN][kOutStride];
    };
    __shared__ __align__(16) SharedBuf smem;

    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;       // 0..7
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int f_c = half_id ^ (sub_lane & 1);

    const RoleTile rt = tiles[blockIdx.y];
    const int r_block = int(blockIdx.x) * kRows;
    if (r_block >= n_ff || rt.nrows <= 0) return;

    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(grid_src<WT>());
        for (int i = tid; i < grid_bytes(WT) / 4; i += 256) reinterpret_cast<uint32_t*>(sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += 256) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int code = kvalues_iq4nl[k] + (kCenteredIq4 ? 128 : 0);
            kv[k >> 2] |= uint32_t(uint8_t(code)) << (8 * (k & 3));
        }
    }

    const int live_tok_tiles = min(kTokTiles, (rt.nrows + 15) / 16);
    const int num_kb = int(K / 32);
    const strata::kernels::NativeExpertRoles er = roles[rt.expert];
    const int row = r_block + wave * 8 + (sub_lane & 7);
    const bool row_live = row < int(n_ff);
    const uint8_t* w_row = (sub_lane < 8 ? er.gate : er.up) + size_t(row_live ? row : (int(n_ff) - 1)) * gu_row;

    constexpr int kActFetch = (BN * AK * 4) / 256;
    const __half* a_src[kActFetch];
    int a_slot[kActFetch];
    const __half* x_h = reinterpret_cast<const __half*>(X_f16);
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int chunk = tid + i * 256;
        const int t = chunk / (AK * 4);
        const int sub = chunk % (AK * 4);
        const int src = (t < rt.nrows) ? src_dev[rt.row0 + t] : -1;
        a_src[i] = (src >= 0) ? (x_h + size_t(src) * size_t(K) + sub * 8) : nullptr;
        a_slot[i] = sub * kActStride + t;
    }

    uint4 header{};
    RmStageW<WT> sb0, sb1;
    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);

    auto fetch_stage = [&](RmStageW<WT>& dst, int kb0) {
        if constexpr (kReuseHeader) rm_fetch_reused_header<WT>(dst, w_row, kb0, f_c, header);
        else rm_fetch_w<WT>(dst, w_row, kb0, f_c);
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i] != nullptr)
                a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32);
        }
    };

    rm_f8 acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j)
        acc[j] = rm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto compute_stage = [&](const RmStageW<WT>& src, int kb0, int act_i = 0) {
        const uint4* raster = smem.act + act_i * 8 * kActStride + (kPingPong ? (kb0 / BK) % 2 * kActWords : 0);
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            rm_h16 a_lo, a_hi;
            rm_decode_k16_pair<WT, kCenteredIq4>(src, kb0, kb, f_c, row_live, sgrid, kv, ssign, a_lo, a_hi);
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) continue;
                const uint4* frag = raster + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
                uint4 b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) b[q] = frag[q * kActStride];
                rm_h16 b_lo, b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[j] = rm_wmma_f16(a_lo, b_lo, acc[j]);
                acc[j] = rm_wmma_f16(a_hi, b_hi, acc[j]);
            }
        }
    };

    auto run_stage = [&](const RmStageW<WT>& cur, RmStageW<WT>& nxt, int kb0) {
        const int offset = kPingPong ? (kb0 / BK) % 2 * kActWords : 0;
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) smem.act[a_slot[i] + offset] = a_data[i];
        rm_sync_lds();
        if (kb0 + BK < num_kb) fetch_stage(nxt, kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage(cur, kb0);
        if constexpr (!kPingPong) rm_sync_lds();
    };

    if constexpr (kDirect) {
        // Read a full K128 activation strip directly into LDS before issuing the two K64 steps.
        for (int kb0 = 0; kb0 < num_kb; kb0 += AK) {
#pragma unroll
            for (int i = 0; i < kActFetch; ++i) {
                const uint4 x = a_src[i] ? *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32)
                                         : make_uint4(0, 0, 0, 0);
                smem.act[a_slot[i]] = x;
            }
            rm_fetch_w<WT>(sb0, w_row, kb0, f_c);
            rm_sync_lds();
            rm_fetch_w<WT>(sb1, w_row, kb0 + BK, f_c);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(sb0, kb0, 0);
            compute_stage(sb1, kb0 + BK, 1);
            rm_sync_lds();
        }
    } else {
        // The first activation barrier also publishes the weight lookup tables.
        fetch_stage(sb0, 0);
        if constexpr (kUnroll) {
            for (int block = 0; block < num_kb / 8; ++block) {
#pragma unroll
                for (int k = 0; k < 8; k += 2 * BK) {
                    const int kb0 = block * 8 + k;
                    run_stage(sb0, sb1, kb0);
                    if (kb0 + BK < num_kb) run_stage(sb1, sb0, kb0 + BK);
                }
            }
        } else {
            for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
                run_stage(sb0, sb1, kb0);
                if (kb0 + BK < num_kb) run_stage(sb1, sb0, kb0 + BK);
            }
        }
        // The final activation read must retire before reusing the LDS for outputs.
        if constexpr (kPingPong) rm_sync_lds();
    }

    // SwiGLU combines the two halves of the accumulator before coalesced FP16 stores.
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
        if (j >= live_tok_tiles) continue;
        const int lt = j * 16 + sub_lane;
        _Float16* out_row = &smem.h_out[lt][wave * 8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g = acc[j][i];
            const float u = acc[j][i + 4];
            out_row[2 * i + half_id] = rm_sat_f16((g / (1.0f + __expf(-g))) * u);
        }
    }
    rm_sync_lds();

    const bool vec8_ok = (r_block + kRows <= n_ff) && ((n_ff & 7) == 0);
    if (vec8_ok) {
        // Eight vectors per token; each vector holds eight contiguous output rows.
#pragma unroll
        for (int v = 0; v < BN / 32; ++v) {
            const int idx = tid + v * 256;
            const int lt = idx >> 3;
            const int lr8 = (idx & 7) * 8;
            if (lt < rt.nrows) {
                const uint4 val = *reinterpret_cast<const uint4*>(&smem.h_out[lt][lr8]);
                *reinterpret_cast<uint4*>(H_f16 + size_t(rt.row0 + lt) * size_t(n_ff) + r_block + lr8) = val;
            }
        }
    } else {
        for (int idx = tid; idx < rt.nrows * kRows; idx += 256) {
            const int lt = idx / kRows;
            const int lr = idx % kRows;
            if (r_block + lr < n_ff)
                H_f16[size_t(rt.row0 + lt) * size_t(n_ff) + r_block + lr] = smem.h_out[lt][lr];
        }
    }
}

// Storage-only conversion from the paid gfx1103 compact Dm leaf. Round to
// nearest even after the FP32 WMMA sums have been scattered through FP32 LDS.
__device__ __forceinline__ uint16_t k3_bf16_dm_pack(float x) {
    return __builtin_bit_cast(uint16_t, (__bf16)x);
}
__device__ __forceinline__ uint2 k3_bf16_dm_pack4(float4 x) {
    return make_uint2(uint32_t(k3_bf16_dm_pack(x.x)) | (uint32_t(k3_bf16_dm_pack(x.y)) << 16),
                      uint32_t(k3_bf16_dm_pack(x.z)) | (uint32_t(k3_bf16_dm_pack(x.w)) << 16));
}

// Eight wave32 groups compute 128 down outputs. Accumulators retire through
// FP32 LDS; the compact path rounds to BF16 only at the global store.
template <int WT, typename DmT = float, int BN = 64, RmStagePlan Plan = RmStagePlan::single>
__global__ void __launch_bounds__(256) moe_role_down_wmma_kernel(
        const strata::kernels::NativeExpertRoles* __restrict__ roles,
        const RoleTile* __restrict__ tiles,
        const _Float16* __restrict__ H_f16,
        DmT* __restrict__ Dm,
        int64_t n_embd, int64_t K, size_t d_row) {
    static_assert(BN == 32 || BN == 64 || BN == 128);
    constexpr int BK = 2;
    constexpr bool kDirect = Plan == RmStagePlan::direct_k128;
    constexpr bool kUnroll = Plan == RmStagePlan::unroll_k256;
    constexpr bool kReuseHeader = kUnroll || Plan == RmStagePlan::reuse_header;
    constexpr bool kPingPong = kReuseHeader || Plan == RmStagePlan::staged;
    constexpr bool kCenteredIq4 = kUnroll && WT == T_IQ4_XS;
    constexpr int AK = kDirect ? 4 : BK;
    constexpr int BM = 128;
    constexpr int kTokTiles = BN / 16;
    constexpr int kActStride = BN + 1;
    constexpr int kActWords = AK * 4 * kActStride;
    constexpr int kOutStride = BM + 4;                   // 132 floats = 16 B aligned
    constexpr int kFlushToks = 16;                       // 16 * 132 * 4 = 8,448 B
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int SGN = (WT == T_IQ3_XXS || WT == T_IQ3_S) ? sign_entries(WT) : 1;

    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    union SharedBuf {
        uint4 act[(kPingPong ? 2 : 1) * kActWords];
        float out[kFlushToks * kOutStride];
    };
    __shared__ __align__(16) SharedBuf smem;

    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;       // 0..7
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int f_c = half_id ^ (sub_lane & 1);

    const RoleTile rt = tiles[blockIdx.y];
    const int r_block = int(blockIdx.x) * BM;
    if (r_block >= n_embd || rt.nrows <= 0) return;

    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(grid_src<WT>());
        for (int i = tid; i < grid_bytes(WT) / 4; i += 256) reinterpret_cast<uint32_t*>(sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += 256) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int code = kvalues_iq4nl[k] + (kCenteredIq4 ? 128 : 0);
            kv[k >> 2] |= uint32_t(uint8_t(code)) << (8 * (k & 3));
        }
    }

    const int live_tok_tiles = min(kTokTiles, (rt.nrows + 15) / 16);
    const int num_kb = int(K / 32);
    const uint8_t* down_base = roles[rt.expert].down;
    const int row = r_block + wave * 16 + sub_lane;
    const bool row_live = row < int(n_embd);
    const uint8_t* w_row = down_base + size_t(row_live ? row : (int(n_embd) - 1)) * d_row;

    constexpr int kActFetch = (BN * AK * 4) / 256;
    const __half* a_src[kActFetch];
    int a_slot[kActFetch];
    const __half* h_h = reinterpret_cast<const __half*>(H_f16);
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int chunk = tid + i * 256;
        const int t = chunk / (AK * 4);
        const int sub = chunk % (AK * 4);
        a_src[i] = (t < rt.nrows) ? (h_h + size_t(rt.row0 + t) * size_t(K) + sub * 8) : nullptr;
        a_slot[i] = sub * kActStride + t;
    }

    uint4 header{};
    RmStageW<WT> sb0, sb1;
    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);

    auto fetch_stage = [&](RmStageW<WT>& dst, int kb0) {
        if constexpr (kReuseHeader) rm_fetch_reused_header<WT>(dst, w_row, kb0, f_c, header);
        else rm_fetch_w<WT>(dst, w_row, kb0, f_c);
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i] != nullptr)
                a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32);
        }
    };

    rm_f8 acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j)
        acc[j] = rm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto compute_stage = [&](const RmStageW<WT>& src, int kb0, int act_i = 0) {
        const uint4* raster = smem.act + act_i * 8 * kActStride + (kPingPong ? (kb0 / BK) % 2 * kActWords : 0);
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            rm_h16 a_lo, a_hi;
            rm_decode_k16_pair<WT, kCenteredIq4>(src, kb0, kb, f_c, row_live, sgrid, kv, ssign, a_lo, a_hi);
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) continue;
                const uint4* frag = raster + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
                uint4 b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) b[q] = frag[q * kActStride];
                rm_h16 b_lo, b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[j] = rm_wmma_f16(a_lo, b_lo, acc[j]);
                acc[j] = rm_wmma_f16(a_hi, b_hi, acc[j]);
            }
        }
    };

    auto run_stage = [&](const RmStageW<WT>& cur, RmStageW<WT>& nxt, int kb0) {
        const int offset = kPingPong ? (kb0 / BK) % 2 * kActWords : 0;
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) smem.act[a_slot[i] + offset] = a_data[i];
        rm_sync_lds();
        if (kb0 + BK < num_kb) fetch_stage(nxt, kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage(cur, kb0);
        if constexpr (!kPingPong) rm_sync_lds();
    };

    if constexpr (kDirect) {
        // Read a full K128 activation strip directly into LDS before issuing the two K64 steps.
        for (int kb0 = 0; kb0 < num_kb; kb0 += AK) {
#pragma unroll
            for (int i = 0; i < kActFetch; ++i) {
                const uint4 x = a_src[i] ? *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32)
                                         : make_uint4(0, 0, 0, 0);
                smem.act[a_slot[i]] = x;
            }
            rm_fetch_w<WT>(sb0, w_row, kb0, f_c);
            rm_sync_lds();
            rm_fetch_w<WT>(sb1, w_row, kb0 + BK, f_c);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(sb0, kb0, 0);
            compute_stage(sb1, kb0 + BK, 1);
            rm_sync_lds();
        }
    } else {
        // The first activation barrier also publishes the weight lookup tables.
        fetch_stage(sb0, 0);
        if constexpr (kUnroll) {
            for (int block = 0; block < num_kb / 8; ++block) {
#pragma unroll
                for (int k = 0; k < 8; k += 2 * BK) {
                    const int kb0 = block * 8 + k;
                    run_stage(sb0, sb1, kb0);
                    if (kb0 + BK < num_kb) run_stage(sb1, sb0, kb0 + BK);
                }
            }
        } else {
            for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
                run_stage(sb0, sb1, kb0);
                if (kb0 + BK < num_kb) run_stage(sb1, sb0, kb0 + BK);
            }
        }
        // The final activation read must retire before reusing the LDS for outputs.
        if constexpr (kPingPong) rm_sync_lds();
    }

    // Coalesced float4 LDS epilogue (16 tokens x 128 floats = 512 float4s -> 2/thread per tile)
    const bool vec4_ok = (r_block + BM <= n_embd) && ((n_embd & 3) == 0);
    auto store_token_tile = [&](int j) {
        float* row_out = &smem.out[sub_lane * kOutStride + wave * 16];
#pragma unroll
        for (int i = 0; i < 8; ++i) row_out[2 * i + half_id] = acc[j][i];
        rm_sync_lds();
        const int t0 = j * 16;
        if (vec4_ok) {
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const int idx = tid + v * 256;
                const int lt = idx >> 5;
                const int lr4 = (idx & 31) * 4;
                const int r_loc = t0 + lt;
                if (r_loc < rt.nrows) {
                    const float4 val = *reinterpret_cast<const float4*>(&smem.out[lt * kOutStride + lr4]);
                    DmT* dst = Dm + size_t(rt.row0 + r_loc) * size_t(n_embd) + r_block + lr4;
                    if constexpr (std::is_same_v<DmT, uint16_t>) {
                        *reinterpret_cast<uint2*>(dst) = k3_bf16_dm_pack4(val);
                    } else {
                        *reinterpret_cast<float4*>(dst) = val;
                    }
                }
            }
        } else {
            for (int idx = tid; idx < 16 * BM; idx += 256) {
                const int lt = idx / BM;
                const int lr = idx % BM;
                const int r_loc = t0 + lt;
                if (r_loc < rt.nrows && r_block + lr < n_embd) {
                    const float v = smem.out[lt * kOutStride + lr];
                    const size_t dst = size_t(rt.row0 + r_loc) * size_t(n_embd) + r_block + lr;
                    if constexpr (std::is_same_v<DmT, uint16_t>) Dm[dst] = k3_bf16_dm_pack(v);
                    else Dm[dst] = v;
                }
            }
        }
        rm_sync_lds();
    };
    if constexpr (BN == 64) {
        for (int j = 0; j < live_tok_tiles; ++j) store_token_tile(j);
    } else {
#pragma unroll
        for (int j = 0; j < kTokTiles; ++j) {
            if (j >= live_tok_tiles) break;
            store_token_tile(j);
        }
    }
}

// The older explicit role-WMMA override remains unchanged outside the Phoenix recipe.
template <int WT>
__device__ __forceinline__ void rm_decode32_to_f16(
        const uint8_t* __restrict__ wrow, int k_tile,
        const uint8_t* __restrict__ sgrid, const uint32_t (&kv)[4], const uint4* __restrict__ ssign,
        _Float16* __restrict__ dst) {
    constexpr int RW = raw_words(WT);
    constexpr int BS = block_bytes(WT);
    const int sb = k_tile >> 8;
    const int ib = (k_tile >> 5) & 7;
    uint32_t raw[RW];
    load_unit<WT>(wrow + (size_t) sb * BS, ib, raw);
    uint32_t q[8];
    float s0, s1;
    convert<WT, RW>(raw, sgrid, kv, q, s0, s1, ssign);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    constexpr uint32_t HALF_MAGIC = 0x64646464u;
    if constexpr (WT == T_Q4_K) {
        const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);
        const __half2 sc2 = __floats2half2_rn(s0, s0);
        const __half2 b2 = __floats2half2_rn(s1, s1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w0 = q[2 * k], w1 = q[2 * k + 1];
            const __half2 h0 = __hfma2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w0, HALF_MAGIC, 0x01050004u)), magic), sc2, b2);
            const __half2 h1 = __hfma2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w0, HALF_MAGIC, 0x03070206u)), magic), sc2, b2);
            const __half2 h2 = __hfma2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w1, HALF_MAGIC, 0x01050004u)), magic), sc2, b2);
            const __half2 h3 = __hfma2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w1, HALF_MAGIC, 0x03070206u)), magic), sc2, b2);
            dst4[k] = make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                                 __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
        }
    } else {
        const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
        const __half2 sc2 = __floats2half2_rn(s0, s0);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w0 = q[2 * k] ^ 0x80808080u;
            const uint32_t w1 = q[2 * k + 1] ^ 0x80808080u;
            const __half2 h0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w0, HALF_MAGIC, 0x01050004u)), magic), sc2);
            const __half2 h1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w0, HALF_MAGIC, 0x03070206u)), magic), sc2);
            const __half2 h2 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w1, HALF_MAGIC, 0x01050004u)), magic), sc2);
            const __half2 h3 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w1, HALF_MAGIC, 0x03070206u)), magic), sc2);
            dst4[k] = make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                                 __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
        }
    }
}

// v4 Fused Gate + Up + SiLU -> FP16 H, reading original GGUF gate/up pointers directly.
// 32N x 64K tile: HALF the VGPRs (~112 vs ~200 -> 2x occupancy), HALF the barriers (32 vs 64 for K=2048),
// double-buffered bank-conflict-free LDS ([32][72]), 128 routed rows/block, 32 WMMAs/wave/barrier!
template <int WT>
__global__ void __launch_bounds__(128) moe_role_gu_silu_legacy_kernel(
        const strata::kernels::NativeExpertRoles* __restrict__ roles,
        const RoleTile* __restrict__ tiles,
        const uint16_t* __restrict__ X_f16,
        const int32_t* __restrict__ src_dev,
        _Float16* __restrict__ H_f16,
        int64_t K, int64_t n_ff, size_t gu_row) {
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int SGN = (WT == T_IQ3_XXS || WT == T_IQ3_S) ? sign_entries(WT) : 1;

    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    alignas(16) __shared__ _Float16 bg_lds[2][32][72];  // 9 KiB double-buffered, padded stride 144B
    alignas(16) __shared__ _Float16 bu_lds[2][32][72];  // 9 KiB double-buffered, padded stride 144B
    __shared__ int32_t srow[128];

    const int tid = threadIdx.x;    // 0..127
    const int wave = tid >> 5;      // 0..3
    const int lane = tid & 31;      // 0..31
    const int lane_lo = lane & 15;  // 0..15
    const int lane_hi = lane >> 4;  // 0..1

    const RoleTile rt = tiles[blockIdx.y];
    const int n_tile = blockIdx.x * 32;
    if (n_tile >= n_ff) return;

    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += 128) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += 128) ssign[i] = sign_entry(i, SGN == 128);
    }
    srow[tid] = (tid < rt.nrows) ? src_dev[rt.row0 + tid] : -1;
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    __syncthreads();

    const strata::kernels::NativeExpertRoles er = roles[rt.expert];
    const int is_up = tid >> 6;         // 0: gate (tid 0..63), 1: up (tid 64..127)
    const int local_t = tid & 63;       // 0..63
    const int ur = local_t >> 1;        // 0..31 row within 32N tile
    const int uj = local_t & 1;         // 0 or 1 (which 32-elem half of K=64)
    const uint8_t* my_wrow = (is_up ? er.up : er.gate) + (size_t) (n_tile + ur) * gu_row;
    const bool my_n_ok = (n_tile + ur) < n_ff;

    auto load_tile = [&](int buf, int k_tile) {
        _Float16* my_lds = is_up ? &bu_lds[buf][ur][uj * 32] : &bg_lds[buf][ur][uj * 32];
        if (my_n_ok) {
            rm_decode32_to_f16<WT>(my_wrow, k_tile + uj * 32, sgrid, kv, ssign, my_lds);
        } else {
            uint4* d4 = reinterpret_cast<uint4*>(my_lds);
            d4[0] = d4[1] = d4[2] = d4[3] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    load_tile(0, 0);
    __syncthreads();

    rm_f8 g0[2], g1[2], u0[2], u1[2];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        g0[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        g1[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        u0[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        u1[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const int tok0 = srow[wave * 32 + lane_lo];
    const int tok1 = srow[wave * 32 + 16 + lane_lo];
    const bool has_r1 = (wave * 32 + 16) < rt.nrows;
    int cur = 0;

    for (int k_tile = 0; k_tile < K; k_tile += 64) {
        const int nxt = 1 - cur;
        if (k_tile + 64 < K) load_tile(nxt, k_tile + 64);

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            rm_h16 af0, af1;
            if (tok0 >= 0) {
                __builtin_memcpy(&af0, X_f16 + (int64_t) tok0 * K + k_tile + ks * 16, sizeof(af0));
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) af0[i] = (_Float16) 0.0f;
            }
            if (has_r1 && tok1 >= 0) {
                __builtin_memcpy(&af1, X_f16 + (int64_t) tok1 * K + k_tile + ks * 16, sizeof(af1));
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) af1[i] = (_Float16) 0.0f;
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                rm_h16 bf_g, bf_u;
                __builtin_memcpy(&bf_g, &bg_lds[cur][ni * 16 + lane_lo][ks * 16], sizeof(bf_g));
                __builtin_memcpy(&bf_u, &bu_lds[cur][ni * 16 + lane_lo][ks * 16], sizeof(bf_u));
                g0[ni] = rm_wmma_f16(af0, bf_g, g0[ni]);
                u0[ni] = rm_wmma_f16(af0, bf_u, u0[ni]);
                if (has_r1) {
                    g1[ni] = rm_wmma_f16(af1, bf_g, g1[ni]);
                    u1[ni] = rm_wmma_f16(af1, bf_u, u1[ni]);
                }
            }
        }
        __syncthreads();
        cur = nxt;
    }

    const int r_base0 = wave * 32;
    const int r_base1 = r_base0 + 16;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int out_n = n_tile + ni * 16 + lane_lo;
        if (out_n < n_ff) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r0 = r_base0 + 2 * i + lane_hi;
                if (r0 < rt.nrows) {
                    const float g = g0[ni][i], u = u0[ni][i];
                    H_f16[(int64_t) (rt.row0 + r0) * n_ff + out_n] = (_Float16) ((g / (1.0f + __expf(-g))) * u);
                }
                if (has_r1) {
                    const int r1 = r_base1 + 2 * i + lane_hi;
                    if (r1 < rt.nrows) {
                        const float g = g1[ni][i], u = u1[ni][i];
                        H_f16[(int64_t) (rt.row0 + r1) * n_ff + out_n] = (_Float16) ((g / (1.0f + __expf(-g))) * u);
                    }
                }
            }
        }
    }
}

// v4 Down projection from FP16 H -> FP32 Dm, reading original GGUF down pointer directly.
// 32N x 128K tile: ONLY 4 barriers for all K=512, HALF the VGPRs (V~100 vs V=240 -> 2-3x occupancy),
// double-buffered bank-conflict-free LDS ([32][136]), 128 routed rows/block, 32 WMMAs/wave/barrier!
template <int WT>
__global__ void __launch_bounds__(128) moe_role_down_legacy_kernel(
        const strata::kernels::NativeExpertRoles* __restrict__ roles,
        const RoleTile* __restrict__ tiles,
        const _Float16* __restrict__ H_f16,
        float* __restrict__ Dm,
        int64_t n_embd, int64_t K, size_t d_row) {
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int SGN = (WT == T_IQ3_XXS || WT == T_IQ3_S) ? sign_entries(WT) : 1;

    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    alignas(16) __shared__ _Float16 bd_lds[2][32][136];  // 17.4 KiB double-buffered, padded stride 272B

    const int tid = threadIdx.x;    // 0..127
    const int wave = tid >> 5;      // 0..3
    const int lane = tid & 31;      // 0..31
    const int lane_lo = lane & 15;  // 0..15
    const int lane_hi = lane >> 4;  // 0..1

    const RoleTile rt = tiles[blockIdx.y];
    const int n_block = blockIdx.x * 64;
    if (n_block >= n_embd) return;

    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += 128) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += 128) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    __syncthreads();

    const uint8_t* down_base = roles[rt.expert].down;
    const int ur = tid >> 2;   // 0..31 weight row
    const int uj = tid & 3;    // 0..3 (which 32-elem sub-block of K=128)
    const int r_in0 = wave * 32 + lane_lo;
    const int r_in1 = r_in0 + 16;
    const bool has_r1 = (wave * 32 + 16) < rt.nrows;
    const _Float16* h_row0 = (r_in0 < rt.nrows) ? (H_f16 + (int64_t) (rt.row0 + r_in0) * K) : nullptr;
    const _Float16* h_row1 = (has_r1 && r_in1 < rt.nrows) ? (H_f16 + (int64_t) (rt.row0 + r_in1) * K) : nullptr;
    const int r_base0 = wave * 32;
    const int r_base1 = r_base0 + 16;

    for (int n_sub = 0; n_sub < 2; ++n_sub) {
        const int n_tile = n_block + n_sub * 32;
        if (n_tile >= n_embd) break;
        const uint8_t* my_wrow = down_base + (size_t) (n_tile + ur) * d_row;
        const bool my_n_ok = (n_tile + ur) < n_embd;

        auto load_tile = [&](int buf, int k_tile) {
            _Float16* my_lds = &bd_lds[buf][ur][uj * 32];
            if (my_n_ok) {
                rm_decode32_to_f16<WT>(my_wrow, k_tile + uj * 32, sgrid, kv, ssign, my_lds);
            } else {
                uint4* d4 = reinterpret_cast<uint4*>(my_lds);
                d4[0] = d4[1] = d4[2] = d4[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        };

        load_tile(0, 0);
        __syncthreads();

        rm_f8 c0[2], c1[2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            c0[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            c1[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

        int cur = 0;
        for (int k_tile = 0; k_tile < K; k_tile += 128) {
            const int nxt = 1 - cur;
            if (k_tile + 128 < K) load_tile(nxt, k_tile + 128);

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                rm_h16 af0, af1;
                if (h_row0) {
                    __builtin_memcpy(&af0, h_row0 + k_tile + ks * 16, sizeof(af0));
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) af0[i] = (_Float16) 0.0f;
                }
                if (h_row1) {
                    __builtin_memcpy(&af1, h_row1 + k_tile + ks * 16, sizeof(af1));
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) af1[i] = (_Float16) 0.0f;
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    rm_h16 bf;
                    __builtin_memcpy(&bf, &bd_lds[cur][ni * 16 + lane_lo][ks * 16], sizeof(bf));
                    c0[ni] = rm_wmma_f16(af0, bf, c0[ni]);
                    if (has_r1) c1[ni] = rm_wmma_f16(af1, bf, c1[ni]);
                }
            }
            __syncthreads();
            cur = nxt;
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int out_n = n_tile + ni * 16 + lane_lo;
            if (out_n < n_embd) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r0 = r_base0 + 2 * i + lane_hi;
                    if (r0 < rt.nrows) Dm[(int64_t) (rt.row0 + r0) * n_embd + out_n] = c0[ni][i];
                    if (has_r1) {
                        const int r1 = r_base1 + 2 * i + lane_hi;
                        if (r1 < rt.nrows) Dm[(int64_t) (rt.row0 + r1) * n_embd + out_n] = c1[ni][i];
                    }
                }
            }
        }
    }
}
template <typename Launch>
void dispatch_role_type(int type, Launch launch) {
    switch (type) {
        case T_IQ3_XXS: return launch(std::integral_constant<int, T_IQ3_XXS>{});
        case T_IQ3_S: return launch(std::integral_constant<int, T_IQ3_S>{});
        case T_IQ4_XS: return launch(std::integral_constant<int, T_IQ4_XS>{});
        case T_Q4_K: return launch(std::integral_constant<int, T_Q4_K>{});
        default:
            std::fprintf(stderr, "routed WMMA: unsupported weight type %d\n", type);
            std::exit(1);
    }
}

#if defined(STRATA_PHOENIX_FRONTIER)
// Only the two measured format pairs use header reuse. IQ3_S -> IQ4_XS
// stays on the direct K128 activation strip; the narrow span stays single-buffered.
template <int WT, bool GateUp, bool Wide, typename Launch>
void dispatch_k3_plan(const NativeGeom& g, Launch launch) {
    using Plan = RmStagePlan;
    if constexpr (!Wide) {
        launch(std::integral_constant<Plan, Plan::single>{});
    } else {
        if constexpr (GateUp ? WT == T_IQ3_XXS : WT == T_IQ3_S) {
            if (g.gu_type == T_IQ3_XXS && g.d_type == T_IQ3_S)
                return launch(std::integral_constant<Plan, Plan::reuse_header>{});
        }
        if constexpr (GateUp ? WT == T_IQ4_XS : WT == T_Q4_K) {
            if (g.gu_type == T_IQ4_XS && g.d_type == T_Q4_K)
                return launch(std::integral_constant<Plan, Plan::unroll_k256>{});
        }
        if constexpr (GateUp ? WT == T_IQ3_S : WT == T_IQ4_XS) {
            if (g.gu_type == T_IQ3_S && g.d_type == T_IQ4_XS)
                return launch(std::integral_constant<Plan, Plan::direct_k128>{});
        }
        launch(std::integral_constant<Plan, Plan::staged>{});
    }
}

struct RmCompactLaunch {
    const strata::kernels::NativeExpertRoles* roles;
    const NativeGeom& geom;
    const uint16_t* x;
    const int32_t* src;
    _Float16* h;
    uint16_t* dm;
    int64_t n_embd;
    int64_t n_ff;
    cudaStream_t stream;

    template <int BN, bool Wide = (BN != 32)>
    void gate_up(const RoleTile* tiles, int count) const {
        if (count == 0) return;
        const dim3 grid((unsigned) ((n_ff + 63) / 64), (unsigned) count);
        dispatch_role_type(geom.gu_type, [&](auto type) {
            constexpr int WT = decltype(type)::value;
            dispatch_k3_plan<WT, true, Wide>(geom, [&](auto plan) {
                moe_role_gu_silu_wmma_kernel<WT, BN, decltype(plan)::value><<<grid, 256, 0, stream>>>(
                    roles, tiles, x, src, h, n_embd, n_ff, geom.gu_row);
            });
        });
    }

    template <int BN, bool Wide = (BN != 32)>
    void down(const RoleTile* tiles, int count) const {
        if (count == 0) return;
        const dim3 grid((unsigned) ((n_embd + 127) / 128), (unsigned) count);
        dispatch_role_type(geom.d_type, [&](auto type) {
            constexpr int WT = decltype(type)::value;
            dispatch_k3_plan<WT, false, Wide>(geom, [&](auto plan) {
                moe_role_down_wmma_kernel<WT, uint16_t, BN, decltype(plan)::value><<<grid, 256, 0, stream>>>(
                    roles, tiles, h, dm, n_embd, n_ff, geom.d_row);
            });
        });
    }
};

void require_k3_frontier(int n_tiles, int64_t n_embd, int64_t n_ff) {
    // K256 GGUF blocks; both LDS schedules read complete stages with no K tail.
    if (!core::phoenix_prefill_policy().frontier || n_tiles < 0 || n_embd <= 0 || n_ff <= 0 ||
        n_embd % 256 != 0 || n_ff % 256 != 0) {
        std::fprintf(stderr, "routed K3 requires the Phoenix frontier policy and K256-aligned expert dimensions\n");
        std::exit(1);
    }
}
#endif  // STRATA_PHOENIX_FRONTIER

}  // namespace
#endif

bool role_wmma_supported(int gu_type, int d_type) {
#if defined(__HIPCC__)
    auto ok = [](int t) { return t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS || t == T_Q4_K; };
    if (!ok(gu_type) || !ok(d_type)) return false;
    static thread_local int cached_dev = -1;
    static thread_local bool cached_ok = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    if (dev != cached_dev) {
        cudaDeviceProp prop{};
        cached_ok = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                     strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName));
        cached_dev = dev;
        cudaGetLastError();
    }
    return cached_ok;
#else
    (void) gu_type; (void) d_type;
    return false;
#endif
}

void experts_role_wmma_f16(const strata::kernels::NativeExpertRoles* layer_roles, const NativeGeom& g,
                           const RoleTile* tiles, int n_tiles, const uint16_t* x_f16, const int32_t* src_dev,
                           void* h_buf, float* dm, int64_t n_embd, int64_t n_ff, void* stream) {
#if defined(__HIPCC__)
    if (n_tiles <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    _Float16* h_f16 = reinterpret_cast<_Float16*>(h_buf);
    const bool paired = core::phoenix_prefill_policy().mixed;
    const int gu_rows = paired ? 64 : 32;
    const dim3 grid_gu((unsigned) ((n_ff + gu_rows - 1) / gu_rows), (unsigned) n_tiles);
    dispatch_role_type(g.gu_type, [&](auto type) {
        if (paired) {
            moe_role_gu_silu_wmma_kernel<decltype(type)::value><<<grid_gu, 256, 0, s>>>(
                layer_roles, tiles, x_f16, src_dev, h_f16, n_embd, n_ff, g.gu_row);
        } else {
            moe_role_gu_silu_legacy_kernel<decltype(type)::value><<<grid_gu, 128, 0, s>>>(
                layer_roles, tiles, x_f16, src_dev, h_f16, n_embd, n_ff, g.gu_row);
        }
    });
    const int d_rows = paired ? 128 : 64;
    const dim3 grid_d((unsigned) ((n_embd + d_rows - 1) / d_rows), (unsigned) n_tiles);
    dispatch_role_type(g.d_type, [&](auto type) {
        if (paired) {
            moe_role_down_wmma_kernel<decltype(type)::value><<<grid_d, 256, 0, s>>>(
                layer_roles, tiles, h_f16, dm, n_embd, n_ff, g.d_row);
        } else {
            moe_role_down_legacy_kernel<decltype(type)::value><<<grid_d, 128, 0, s>>>(
                layer_roles, tiles, h_f16, dm, n_embd, n_ff, g.d_row);
        }
    });
    ck(cudaGetLastError(), "experts_role_wmma_f16");
#else
    (void) layer_roles; (void) g; (void) tiles; (void) n_tiles; (void) x_f16;
    (void) src_dev; (void) h_buf; (void) dm; (void) n_embd; (void) n_ff; (void) stream;
    std::fprintf(stderr, "experts_role_wmma_f16: not built for gfx11 WMMA\n");
    std::exit(1);
#endif
}

void experts_role_k3_bf16_dm(const strata::kernels::NativeExpertRoles* layer_roles, const NativeGeom& g,
                             const RoleTile* tiles, int n_tiles, const uint16_t* x_f16, const int32_t* src_dev,
                             void* h_buf, uint16_t* dm, int64_t n_embd, int64_t n_ff, void* stream) {
#if defined(__HIPCC__) && defined(STRATA_PHOENIX_FRONTIER)
    if (n_tiles == 0) return;
    require_k3_frontier(n_tiles, n_embd, n_ff);
    const RmCompactLaunch launch{layer_roles, g, x_f16, src_dev, reinterpret_cast<_Float16*>(h_buf),
                                 dm, n_embd, n_ff, (cudaStream_t) stream};
    launch.gate_up<64, false>(tiles, n_tiles);
    launch.down<64, false>(tiles, n_tiles);
    ck(cudaGetLastError(), "experts_role_k3_bf16_dm");
#else
    (void) layer_roles; (void) g; (void) tiles; (void) n_tiles; (void) x_f16;
    (void) src_dev; (void) h_buf; (void) dm; (void) n_embd; (void) n_ff; (void) stream;
    std::fprintf(stderr, "experts_role_k3_bf16_dm: not built for the Phoenix frontier\n");
    std::exit(1);
#endif
}

void experts_role_k3_bf16_span(const strata::kernels::NativeExpertRoles* layer_roles, const NativeGeom& g,
                               const RoleTile* tiles, int n_tiles, int n32, int n64, const uint16_t* x_f16,
                               const int32_t* src_dev, void* h_buf, uint16_t* dm, int64_t n_embd, int64_t n_ff,
                               void* stream) {
#if defined(__HIPCC__) && defined(STRATA_PHOENIX_FRONTIER)
    require_k3_frontier(n_tiles, n_embd, n_ff);
    if (n32 < 0 || n64 < 0 || n32 > n_tiles || n64 > n_tiles - n32) {
        std::fprintf(stderr, "experts_role_k3_bf16_span: invalid tile counts\n");
        std::exit(1);
    }
    if (n_tiles == 0) return;
    const int n128 = n_tiles - n32 - n64;
    const RmCompactLaunch launch{layer_roles, g, x_f16, src_dev, reinterpret_cast<_Float16*>(h_buf),
                                 dm, n_embd, n_ff, (cudaStream_t) stream};
    launch.gate_up<32>(tiles, n32);
    launch.gate_up<64>(tiles + n32, n64);
    launch.gate_up<128>(tiles + n32 + n64, n128);
    launch.down<32>(tiles, n32);
    launch.down<64>(tiles + n32, n64);
    launch.down<128>(tiles + n32 + n64, n128);
    ck(cudaGetLastError(), "experts_role_k3_bf16_span");
#else
    (void) layer_roles; (void) g; (void) tiles; (void) n_tiles; (void) n32; (void) n64; (void) x_f16;
    (void) src_dev; (void) h_buf; (void) dm; (void) n_embd; (void) n_ff; (void) stream;
    std::fprintf(stderr, "experts_role_k3_bf16_span: not built for the Phoenix frontier\n");
    std::exit(1);
#endif
}

}  // namespace strata::prefill::fused
