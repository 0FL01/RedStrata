// src/prefill/mmq_tiles.cu - see include/strata/prefill/moe_mmq.hpp (mmq::run_tiles).  A compact grid over the
// routed experts' actual column tiles: llama.cpp's own MMQ tile body (mul_mat_q_process_tile, ggml-cuda mmq.cuh, MIT)
// with the block -> (expert, column offset) map read from a list instead of blockIdx.y/z over a group's max_rows.
#include "strata/prefill/moe_mmq.hpp"
#include "strata/core/phoenix_exact.hpp"

#include "common.cuh"
#include "mmq.cuh"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::prefill::mmq {

#if defined(GGML_USE_HIP) && defined(STRATA_PHOENIX_ROLE_MMQ)
namespace {

// The non-stream-k MoE branch of mul_mat_q for one listed tile: expert t.x, its rows [t.y, t.y + J).  blockIdx.x is
// the weight row tile; with `x_alt` the row tiles past `nty` use the second matrix (gate then up), written `alt_dst`
// floats further along each destination row.
template <ggml_type type, int J>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, false), ggml_cuda_mmq_get_occupancy(type, J, false))
__global__ void mmq_tiles_kernel(const char* __restrict__ x, const char* __restrict__ x_alt, int nty, int alt_dst,
                                 const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                                 const int32_t* __restrict__ bounds, float* __restrict__ dst,
                                 const int2* __restrict__ tiles, int blocks_per_ne00, int nrows_x, int stride_row_x,
                                 int ncols_y, int stride_col_dst, int stride_channel_x) {
    if (ggml_cuda_mmq_get_config(type, J, false).type == GGML_TYPE_COUNT) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, false) / warp_size;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, false);
    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);

    const int2 t = tiles[blockIdx.y];
    int it = blockIdx.x;
    const char* xs = x;
    float* ds = dst;
    if (it >= nty) {
        it -= nty;
        xs = x_alt;
        ds = dst + alt_dst;
    }
    const int col_low = bounds[t.x] + t.y;
    const int col_diff = bounds[t.x + 1] - col_low;

    extern __shared__ int ids_dst_shared[];
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
        const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
        if (j0 + nwarps * warp_size > J && j >= J) break;
        ids_dst_shared[j] = ids_dst[col_low + j];
    }
    __syncthreads();

    const int offset_y = col_low * sz;
    const int offset_x = t.x * stride_channel_x + it * I * stride_row_x;
    mul_mat_q_process_tile<type, J, false, false>(xs, offset_x, y + offset_y, ids_dst_shared, ds + it * I, nullptr,
                                                  nullptr, stride_row_x, ncols_y, stride_col_dst,
                                                  nrows_x - it * I - 1, col_diff - 1, 0, blocks_per_ne00);
}

// Direct-register narrow-r routed MMQ (active by default under STRATA_PHOENIX_MMQ_TILES=1 on gfx1103;
// STRATA_PHOENIX_MMQ_NARROW_R=0 disables) for 1..4 rows/expert on IQ3_S, IQ3_XXS, IQ4_XS, and Q4_K.
// 8 lanes per output row (sub = 0..7) read each 256-value super-block coalesced, unpack directly into registers
// with llama.cpp's exact codebook/scale formulas, dot against RMAX <= 4 active Q8_1 rows held in LDS via sudot4,
// and accumulate in exact sub=0..7 FP32 FMA order (bit-identical to J=16 MMQ).
template <ggml_type type, int RMAX>
__launch_bounds__(128)
__global__ void mmq_narrow_r_kernel(const char* __restrict__ x, const char* __restrict__ x_alt, int nty, int alt_dst,
                                    const block_q8_1_mmq* __restrict__ y, const int32_t* __restrict__ ids_dst,
                                    const int32_t* __restrict__ bounds, float* __restrict__ dst,
                                    const int2* __restrict__ tiles, int blocks_per_ne00, int stride_row_x,
                                    int ncols_y, int stride_col_dst, int stride_channel_x) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    static_assert(sizeof(block_q8_1_mmq) == 144 && sizeof(block_q8_1_mmq) % 16 == 0);
    const int2 t = tiles[blockIdx.y];
    const int col_low = bounds[t.x] + t.y;
    const int col_diff = min(RMAX, bounds[t.x + 1] - col_low);
    if (col_diff <= 0) return;

    int it = (int) blockIdx.x;
    const char* xs = x;
    float* ds = dst;
    if (it >= nty) {
        it -= nty;
        xs = x_alt;
        ds = dst + alt_dst;
    }

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row_in_wave = lane >> 3;
    const int sub = lane & 7;
    const int r = it * 16 + wave * 4 + row_in_wave;
    const int half = sub >> 2;
    const int s4 = sub & 3;

    alignas(16) __shared__ block_q8_1_mmq s_y[2][RMAX];
    float sum[RMAX];
#pragma unroll
    for (int jj = 0; jj < RMAX; ++jj) sum[jj] = 0.0f;

    const size_t row_block_off = (size_t) t.x * (size_t) stride_channel_x + (size_t) r * (size_t) stride_row_x;
    const int n_vec4_half = col_diff * (int) (sizeof(block_q8_1_mmq) / 16);
    const int n_vec4_tot = 2 * n_vec4_half;

    for (int kb = 0; kb < blocks_per_ne00; ++kb) {
        const uint4* src0 = reinterpret_cast<const uint4*>(y + (size_t) (2 * kb + 0) * ncols_y + col_low);
        const uint4* src1 = reinterpret_cast<const uint4*>(y + (size_t) (2 * kb + 1) * ncols_y + col_low);
        uint4* dst0 = reinterpret_cast<uint4*>(s_y[0]);
        uint4* dst1 = reinterpret_cast<uint4*>(s_y[1]);
        for (int idx = tid; idx < n_vec4_tot; idx += 128) {
            if (idx < n_vec4_half) dst0[idx] = src0[idx];
            else dst1[idx - n_vec4_half] = src1[idx - n_vec4_half];
        }
        __syncthreads();

        int w_qs[8];
        float dA = 0.0f;
        float2 dmA_q4k = make_float2(0.0f, 0.0f);
        if constexpr (type == GGML_TYPE_IQ3_S) {
            const block_iq3_s* bxi = reinterpret_cast<const block_iq3_s*>(xs) + row_block_off + kb;
            const int2 qs_packed = make_int2(get_int_b2(bxi->qs, 2 * sub + 0), get_int_b2(bxi->qs, 2 * sub + 1));
            const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
            const int qh = bxi->qh[sub];
            const int signs_packed_32 = get_int_b2(bxi->signs, sub);
            const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
#pragma unroll
            for (int l = 0; l < QR3_S; ++l) {
                const int2 grid_pos = make_int2(
                    iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100)],
                    iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)]);
                const int signs0 = __vcmpne4(((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21), 0);
                const int signs1 = __vcmpne4(((signs_packed_8[l] & 0x30) << 3) | ((signs_packed_8[l] & 0xC0) << 17), 0);
                w_qs[2 * l + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
                w_qs[2 * l + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
            }
            const int ls = 1 + 2 * ((bxi->scales[sub / 2] >> (((2 * sub) << 1) & 0x04)) & 0x0F);
            const float d = bxi->d;
            dA = ls * d;
        } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
            const block_iq3_xxs* bxi = reinterpret_cast<const block_iq3_xxs*>(xs) + row_block_off + kb;
            const int2 q3_packed = make_int2(get_int_b2(bxi->qs, 2 * sub + 0), get_int_b2(bxi->qs, 2 * sub + 1));
            const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
            const uint32_t aux32 = get_int_b2(bxi->qs, QK_K / 16 + sub);
#pragma unroll
            for (int l = 0; l < QR3_XXS; ++l) {
                const int2 grid_pos = make_int2(iq3xxs_grid[q3[2 * l + 0]], iq3xxs_grid[q3[2 * l + 1]]);
                const uint32_t signs = unpack_ksigns(aux32 >> (7 * l));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                w_qs[2 * l + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
                w_qs[2 * l + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
            }
            const int ls = aux32 >> 28;
            const float d = bxi->d;
            dA = (ls * d + d / 2) / 2;
        } else if constexpr (type == GGML_TYPE_IQ4_XS) {
            const block_iq4_xs* bxi = reinterpret_cast<const block_iq4_xs*>(xs) + row_block_off + kb;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int aux_q4 = get_int_b4(bxi->qs, 4 * sub + l);
                const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
                w_qs[l + 0] = v.x;
                w_qs[l + 4] = v.y;
            }
            const float d = __half2float(bxi->d);
            const int ls = ((bxi->scales_l[sub / 2] >> (4 * (sub & 1))) & 0x0F) |
                           (((bxi->scales_h >> (2 * sub)) & 0x03) << 4);
            dA = d * (ls - 32);
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            const block_q4_K* bxi = reinterpret_cast<const block_q4_K*>(xs) + row_block_off + kb;
            const int qs_base = 8 * (sub >> 1);
            const int sh = 4 * (sub & 1);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                w_qs[e] = (get_int_b4(bxi->qs, qs_base + e) >> sh) & 0x0F0F0F0F;
            }
            const int* scales = reinterpret_cast<const int*>(bxi->scales);
            const int ksc = sub >> 2;
            const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
            const int m32 = unpack_scales_q45_K(scales, ksc + 2);
            const uint8_t sc_u = reinterpret_cast<const uint8_t*>(&sc32)[sub & 3];
            const uint8_t m_u = reinterpret_cast<const uint8_t*>(&m32)[sub & 3];
            const half2 dm = bxi->dm * make_half2(1.0f, -1.0f);
            dmA_q4k = __half22float2(dm * make_half2(sc_u, m_u));
        }

#pragma unroll
        for (int jj = 0; jj < RMAX; ++jj) {
            if (jj >= col_diff) break;
            const block_q8_1_mmq& yb = s_y[half][jj];
            int C = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                int yv;
                __builtin_memcpy(&yv, yb.qs + 32 * s4 + 4 * e, 4);
                C = __builtin_amdgcn_sudot4(true, w_qs[e], true, yv, C, false);
            }
            if constexpr (type == GGML_TYPE_Q4_K) {
                const float2 dsB = __half22float2(yb.ds4[s4]);
                const float d_term = dmA_q4k.x * dsB.x;
                const float m_term = dmA_q4k.y;
                const float Cf = (float) C;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const float dts = __shfl(d_term, s, 8);
                    const float Cfs = __shfl(Cf, s, 8);
                    const float mts = __shfl(m_term, s, 8);
                    if (sub == 0) {
                        const float2 dsBs = __half22float2(s_y[s >> 2][jj].ds4[s & 3]);
                        sum[jj] = __fmaf_rn(dts, Cfs, sum[jj]);
                        sum[jj] = __fmaf_rn(mts, dsBs.y, sum[jj]);
                    }
                }
            } else {
                const float t = (float) C * dA;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const float ts = __shfl(t, s, 8);
                    if (sub == 0) {
                        sum[jj] = __fmaf_rn(ts, s_y[s >> 2][jj].d4[s & 3], sum[jj]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (sub == 0) {
#pragma unroll
        for (int jj = 0; jj < RMAX; ++jj) {
            if (jj < col_diff) ds[(size_t) ids_dst[col_low + jj] * (size_t) stride_col_dst + r] = sum[jj];
        }
    }
#else
    GGML_UNUSED_VARS(x, x_alt, nty, alt_dst, y, ids_dst, bounds, dst, tiles, blocks_per_ne00, stride_row_x, ncols_y,
                     stride_col_dst, stride_channel_x);
    NO_DEVICE_CODE;
#endif
}

// Runtime gfx1103 wave32 gate (belt-and-suspenders alongside compile-time STRATA_PHOENIX_ROLE_MMQ).
bool is_phoenix_gfx1103() {
    static thread_local int cached = -1;
    static thread_local bool ok = false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (dev != cached) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        ok = std::strncmp(prop.gcnArchName, "gfx1103", 7) == 0 && prop.warpSize == 32;
        cached = dev;
    }
    return ok;
}

// Opt-in dense Q6_K (STRATA_PHOENIX_Q6K_MUL24=1): llama.cpp's WMMA vec_dot with the integer scale product C * sc as a
// 24-bit multiply.  For 16 Q6_K codes in [-32, 31] times Q8_1 codes in [-128, 127], C is in [-65024, 65536] and sc is
// an int8 in [-128, 127]: both operands fit signed 24-bit, their product is in [-8388608, 8323072] (exact in int32 and
// FP32), so v_mul_i32_i24 matches v_mul_lo_u32 bit-for-bit.  The float steps match llama.cpp's stock expression on the
// qualified ROCm 10.2 build (convert to float, multiply by dA, then fused into sum with dB).
template <int J>
static __device__ __forceinline__ void vec_dot_q6_K_mul24(const int* __restrict__ x, const int* __restrict__ y,
                                                          float* __restrict__ sum, const int k00) {
#if defined(AMD_WMMA_AVAILABLE)
    constexpr ggml_type type = GGML_TYPE_Q6_K;
    constexpr bool fallback = false;
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16, 4, int, input_layout> tile_A;
    typedef tile<16, 4, int, input_layout> tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx = rows_per_warp / tile_C::I;
    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);
    const int* x_qs = (const int*) x;
    const float* x_df = (const float*) x_qs + MMQ_TILE_NE_K * 2;
    const int* x_sc = (const int*) x_df + MMQ_TILE_NE_K / QI6_K;
    const int* y_qs = (const int*) y + 4;
    const float* y_df = (const float*) y;
    const int i0 = (threadIdx.y / ntx) * rows_per_warp;
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;
        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) load_ldmatrix(A[n], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                    const int8_t* sc = (const int8_t*) (x_sc + i * sram_stride + k00 / 16);
                    const float t = (float) __mul24(C.x[l], (int) sc[k01 / 4]) * x_df[i * sram_stride];
                    float& s = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
                    s = __fmaf_rn(t, dB, s);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, sum, k00);
    NO_DEVICE_CODE;
#endif
}

// mul_mat_q_process_tile with vec_dot_q6_K_mul24 (load_tiles and write_back are llama.cpp's).
template <int J>
static __device__ __forceinline__ void process_tile_q6k(const char* __restrict__ x, const int offset_x,
                                                        const int* __restrict__ y, const int* __restrict__ ids_dst,
                                                        float* __restrict__ dst, const int stride_row_x,
                                                        const int ncols_y, const int stride_col_dst,
                                                        const int tile_x_max_i, const int tile_y_max_j,
                                                        const int kb0_stop) {
    constexpr ggml_type type = GGML_TYPE_Q6_K;
    constexpr bool fallback = false;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr ggml_cuda_mmq_load_tiles_t load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, fallback>();
    constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<type, J, fallback>();
    extern __shared__ int data_mul_mat_q[];
    int* tile_y = data_mul_mat_q + J;
    int* tile_x = tile_y + GGML_PAD(J * MMQ_TILE_Y_K, nwarps * warp_size);
    constexpr int ne_block = QK8_1_MMQ;
    constexpr int ITER_K = ggml_cuda_mmq_get_K_vram(type, J, fallback);
    constexpr int blocks_per_iter = ITER_K / qk;
    float sum[J * I / (nwarps * warp_size)] = {0.0f};
    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
    for (int kb0 = 0; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        load_tiles(x, tile_x, offset_x + kb0, tile_x_max_i, stride_row_x);
        {
            const int* by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                const int l = l0 + threadIdx.y * warp_size + threadIdx.x;
                tile_y[l] = by0[l];
            }
        }
        __syncthreads();
        vec_dot_q6_K_mul24<J>(tile_x, tile_y, sum, 0);
        __syncthreads();
        {
            const int* by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                const int l = l0 + threadIdx.y * warp_size + threadIdx.x;
                tile_y[l] = by0[l];
            }
        }
        __syncthreads();
        vec_dot_q6_K_mul24<J>(tile_x, tile_y, sum, MMQ_TILE_NE_K);
        __syncthreads();
    }
    write_back(sum, ids_dst, dst, nullptr, stride_col_dst, tile_x_max_i, tile_y_max_j);
}

// One dense Q6_K matrix, columns [0, ncols): block (row tile it, column tile J).
// Synthesizes identity destination indices col_low + j in LDS (no global ID table read or OOB precondition).
template <int J>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(GGML_TYPE_Q6_K, J, false), ggml_cuda_mmq_get_occupancy(GGML_TYPE_Q6_K, J, false))
__global__ void mmq_dense_q6k_kernel(const char* __restrict__ x, const int* __restrict__ y, float* __restrict__ dst,
                                     int blocks_per_ne00, int nrows_x, int ncols, int stride_col_dst) {
    if (ggml_cuda_mmq_get_config(GGML_TYPE_Q6_K, J, false).type == GGML_TYPE_COUNT) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(GGML_TYPE_Q6_K, J, false) / warp_size;
    constexpr int I = ggml_cuda_mmq_get_I(GGML_TYPE_Q6_K, J, false);
    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
    const int it = blockIdx.x, col_low = blockIdx.y * J;
    extern __shared__ int ids_dst_shared[];
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
        const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
        if (j0 + nwarps * warp_size > J && j >= J) break;
        ids_dst_shared[j] = col_low + j;
    }
    __syncthreads();
    process_tile_q6k<J>(x, it * I * blocks_per_ne00, y + col_low * sz, ids_dst_shared, dst + it * I, blocks_per_ne00,
                        ncols, stride_col_dst, nrows_x - it * I - 1, ncols - col_low - 1, blocks_per_ne00);
}

// Opt-in narrow Q8_0 (STRATA_PHOENIX_Q8_NARROW=1): w_rows <= 16 (e.g. HC inject's 4 rows) times `ncols` Q8_1 rows
// without the 64/128-row fallback MMQ tile.  Matches vec_dot_q8_0_q8_1_mma (D4 layout) per-output arithmetic: exact
// 32-value int dot C via gfx11 sudot4 in K-block order, then sum = fmaf((float) C * dA, dB, sum).
template <int NR>
__global__ void __launch_bounds__(256) q8_narrow_kernel(const block_q8_0* __restrict__ w, int n_rows, int bpr,
                                                        const block_q8_1_mmq* __restrict__ y, int ncols,
                                                        float* __restrict__ dst, int ld) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    static_assert(sizeof(block_q8_1_mmq) % 16 == 0 && offsetof(block_q8_1_mmq, qs) % 16 == 0);
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ncols) return;
    float sum[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) sum[r] = 0.0f;
    for (int kb = 0; kb < bpr / 4; ++kb) {
        const block_q8_1_mmq* b = y + (size_t) kb * ncols + j;
        int yq[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int4 v;
            __builtin_memcpy(&v, b->qs + 16 * i, sizeof(v));
            yq[4 * i + 0] = v.x;
            yq[4 * i + 1] = v.y;
            yq[4 * i + 2] = v.z;
            yq[4 * i + 3] = v.w;
        }
        float d4[4];
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) d4[s4] = b->d4[s4];
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                if (r >= n_rows) break;
                const block_q8_0* wb = w + (size_t) r * bpr + kb * 4 + s4;
                int C = 0;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t wu = (uint32_t) (uint8_t) wb->qs[4 * e] |
                                        ((uint32_t) (uint8_t) wb->qs[4 * e + 1] << 8) |
                                        ((uint32_t) (uint8_t) wb->qs[4 * e + 2] << 16) |
                                        ((uint32_t) (uint8_t) wb->qs[4 * e + 3] << 24);
                    C = __builtin_amdgcn_sudot4(true, __builtin_bit_cast(int, wu), true, yq[8 * s4 + e], C, false);
                }
                const float t = (float) C * __half2float(wb->d);
                sum[r] = __fmaf_rn(t, d4[s4], sum[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
        if (r < n_rows) dst[(size_t) j * ld + r] = sum[r];
#else
    GGML_UNUSED_VARS(w, n_rows, bpr, y, ncols, dst, ld);
    NO_DEVICE_CODE;
#endif
}

// Parallel-row scalar-broadcast Q8_0 D4 kernel for narrow matrices (N <= 16, e.g. HC inject N=4, K=8192):
// Each wave computes one output row r = blockIdx.y across 32 tokens j = blockIdx.x*32 + lane, so every
// block_q8_0 is wave-uniform (scalar broadcast) with 4x..12x higher CU occupancy at T<=256 and zero shuffles.
// Bit-identical to q8_narrow_kernel and MMQ Q8_0 (same sudot4 + fmaf((float)C*dA, dB, sum) in exact K order).
__global__ void __launch_bounds__(32) q8_narrow_row_kernel(const block_q8_0* __restrict__ w, int n_rows, int bpr,
                                                           const block_q8_1_mmq* __restrict__ y, int ncols,
                                                           float* __restrict__ dst, int ld) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    static_assert(sizeof(block_q8_1_mmq) % 16 == 0 && offsetof(block_q8_1_mmq, qs) % 16 == 0);
    const int r = (int) blockIdx.y;
    const int j = (int) blockIdx.x * 32 + (int) threadIdx.x;
    if (r >= n_rows || j >= ncols) return;
    float sum = 0.0f;
    const block_q8_0* wr = w + (size_t) r * bpr;
    for (int kb = 0; kb < bpr / 4; ++kb) {
        const block_q8_1_mmq* b = y + (size_t) kb * ncols + j;
        int yq[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int4 v;
            __builtin_memcpy(&v, b->qs + 16 * i, sizeof(v));
            yq[4 * i + 0] = v.x;
            yq[4 * i + 1] = v.y;
            yq[4 * i + 2] = v.z;
            yq[4 * i + 3] = v.w;
        }
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
            const block_q8_0* wb = wr + kb * 4 + s4;
            int C = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                uint32_t wu;
                __builtin_memcpy(&wu, wb->qs + 4 * e, 4);
                C = __builtin_amdgcn_sudot4(true, __builtin_bit_cast(int, wu), true, yq[8 * s4 + e], C, false);
            }
            const float t = (float) C * __half2float(wb->d);
            sum = __fmaf_rn(t, b->d4[s4], sum);
        }
    }
    dst[(size_t) j * ld + r] = sum;
#else
    GGML_UNUSED_VARS(w, n_rows, bpr, y, ncols, dst, ld);
    NO_DEVICE_CODE;
#endif
}

namespace p3 {
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP_SIZE);
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ uint16_t hf_sat(float f) {
    return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}
// Exact quantize_mmq_q8_1_f16_kernel<MMQ_Q8_1_DS_LAYOUT_D4> body for 4 contiguous elements in a 32-value scale group.
__device__ __forceinline__ void quant_d4_4(float4 xi, block_q8_1_mmq* y, int64_t ib, int iqs) {
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }
    const float d_inv = amax == 0.0f ? 0.0f : (127.0f / amax);
    char4 q;
    q.x = (int8_t) roundf(xi.x * d_inv);
    q.y = (int8_t) roundf(xi.y * d_inv);
    q.z = (int8_t) roundf(xi.z * d_inv);
    q.w = (int8_t) roundf(xi.w * d_inv);
    const float d = amax == 0.0f ? 0.0f : (1.0f / d_inv);
    char4* yqs4 = (char4*) y[ib].qs;
    yqs4[iqs / 4] = q;
    if (iqs % 32 == 0) y[ib].d4[iqs / 32] = d;
}
}  // namespace p3

// Opt-in (STRATA_PHOENIX_HC_WRITE_Q8=1): exact gr_write_norm_rs_kernel (N=2048, HC=4, f16img=2) fused with
// quantize_mmq_q8_1_f16_kernel<D4> through a 4 KiB LDS FP16 stage, eliminating the 67 MB/call xn16 write+read.
__global__ void __launch_bounds__(256) gr_write_norm_rs_d4_kernel(float* __restrict__ R, const float* __restrict__ bo,
                                                                  const float* __restrict__ inj, int64_t inj_ld,
                                                                  const float* __restrict__ w, float eps,
                                                                  float* __restrict__ rs_out,
                                                                  block_q8_1_mmq* __restrict__ y, int ne1) {
    constexpr int kN = 2048, kHC = 4, kPer = kN / 256;
    __shared__ float sh[32];
    __shared__ uint16_t s_f16[kN];
    const int64_t row = blockIdx.x;
    const int64_t t = row / kHC;
    const int c = (int) (row % kHC);
    float* r = R + row * kN;
    const float sc = 2.0f * p3::sigm(inj[t * inj_ld + c] / (float) kHC);
    float v[kPer];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < kN; d += 256, ++k) {
        const float x = fmaf(bo[t * kN + d], sc, r[d]);
        r[d] = x;
        v[k] = x;
        // Match gr_write_norm_rs_kernel under STRATA_PHOENIX_HC_ORDERED_RMS=1: round each square into ss in order.
        ss = __fmaf_rn(x, x, ss);
    }
    const float rs = rsqrtf(p3::block_sum(ss, sh) / (float) kN + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < kN; d += 256, ++k) {
        float x = v[k] * rs * w[c * kN + d];
        // Prevent clang from contracting (v*rs)*w + fp16 convert into single-rounded v_fma_mixlo_f16,
        // matching stock gr_write_norm_rs_kernel's separate v_mul_f32 + v_cvt_f16_f32 double rounding.
        asm("" : "+v"(x));
        s_f16[d] = p3::hf(x);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int i0 = (p * 256 + threadIdx.x) * 4;
        const float4 xi = make_float4(__half2float(__ushort_as_half(s_f16[i0 + 0])),
                                      __half2float(__ushort_as_half(s_f16[i0 + 1])),
                                      __half2float(__ushort_as_half(s_f16[i0 + 2])),
                                      __half2float(__ushort_as_half(s_f16[i0 + 3])));
        const int64_t k_block = (int64_t) c * (kN / QK8_1_MMQ) + (i0 / QK8_1_MMQ);
        const int iqs = i0 % QK8_1_MMQ;
        p3::quant_d4_4(xi, y, k_block * ne1 + t, iqs);
    }
}

#include "hc_bridge_d4.inl"

// Update and normalize the compact residual in place, without touching the FP32 spill buffer.
__global__ void __launch_bounds__(256) gr_write_norm_rs_d4_carry_kernel(uint16_t* __restrict__ Rb, const float* __restrict__ bo,
                                                                  const float* __restrict__ inj, int64_t inj_ld,
                                                                  const float* __restrict__ w, float eps,
                                                                  float* __restrict__ rs_out,
                                                                  block_q8_1_mmq* __restrict__ y, int ne1) {
    // A CTA owns the four HC rows of one token. Each lane holds four
    // adjacent RMS stripes; XOR 4/2/1 across lanes replaces 16/8/4 in
    // the scalar tree, then the last two levels are local to the lane.
    __shared__ float part[4][8];
    const int c = threadIdx.x / 64, a = threadIdx.x % 64, t = blockIdx.x;
    const int row = t * 4 + c;
    uint16_t* residual = Rb + row * 2048;
    const float sc = 2.0f * p3::sigm(inj[t * inj_ld + c] / 4.0f);
    float v[8][4], ss[4] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d = (k * 64 + a) * 4;
        uint16_t bits[4];
        float u[4];
        __builtin_memcpy(bits, residual + d, sizeof(bits));
        __builtin_memcpy(u, bo + t * 2048 + d, sizeof(u));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float x = fmaf(u[p], sc, __uint_as_float(uint32_t(bits[p]) << 16));
            uint32_t b = __float_as_uint(x);
            b += 0x7fffu + ((b >> 16) & 1u);
            bits[p] = uint16_t(b >> 16);
            v[k][p] = __uint_as_float(b & 0xffff0000u);
            ss[p] = __fmaf_rn(v[k][p], v[k][p], ss[p]);
        }
        __builtin_memcpy(residual + d, bits, sizeof(bits));
    }
#pragma unroll
    for (int o = 4; o; o >>= 1) {
#pragma unroll
        for (int p = 0; p < 4; ++p) ss[p] += __shfl_xor(ss[p], o, 32);
    }
    if (!(a & 7)) part[c][a / 8] = (ss[0] + ss[2]) + (ss[1] + ss[3]);
    __syncthreads();
    float sum = part[c][a & 7];
#pragma unroll
    for (int o = 4; o; o >>= 1) sum += __shfl_xor(sum, o, 32);
    const float rs = rsqrtf(sum / 2048.0f + eps);
    if (!a) rs_out[row] = rs;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d = (k * 64 + a) * 4;
        float z[4];
        __builtin_memcpy(z, w + c * 2048 + d, sizeof(z));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float x = v[k][p] * rs * z[p];
            asm("" : "+v"(x));  // Preserve separate FP32 multiply and FP16 conversion.
            z[p] = __half2float(__ushort_as_half(p3::hf(x)));
        }
        p3::quant_d4_4(make_float4(z[0], z[1], z[2], z[3]), y, (c * 16 + d / 128) * ne1 + t, d % 128);
    }
}

// Opt-in (STRATA_PHOENIX_HC_SILU_Q8=1): exact gr_silu_f16 (LR=256, HC=4) fused with quantize_mmq_q8_1_f16_kernel<D4>
// in registers (64 threads = 2 wave32s per token, 4 values per thread = 256 values = 2 Q8_1 blocks).
__global__ void __launch_bounds__(64) gr_silu_d4_kernel(const float* __restrict__ lo, block_q8_1_mmq* __restrict__ y,
                                                        int ne1) {
    constexpr int kLR = 256, kHC = 4;
    const int64_t t = blockIdx.x;
    const int i0 = threadIdx.x * 4;
    const float* row = lo + t * kLR + i0;
    float f[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float x = row[e] / (float) kHC;
        const float v = x / (1.0f + __expf(-x));
        f[e] = __half2float(__ushort_as_half(p3::hf_sat(v)));
    }
    const float4 xi = make_float4(f[0], f[1], f[2], f[3]);
    const int64_t k_block = i0 / QK8_1_MMQ;
    const int iqs = i0 % QK8_1_MMQ;
    p3::quant_d4_4(xi, y, k_block * ne1 + t, iqs);
}

template <ggml_type type, int J>
void launch_tiles(const TileLaunch& L, const int2* tiles, int n, cudaStream_t s) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(type, J, false, cc);
    const int nbytes_shared = (int) mmq_get_nbytes_shared(c, cc);
    CUDA_SET_SHARED_MEMORY_LIMIT((mmq_tiles_kernel<type, J>), nbytes_shared);
    const int nty = (int) (L.w_rows / c.I);
    const int qk = ggml_blck_size(type);
    const dim3 grid((unsigned) (L.w_alt ? 2 * nty : nty), (unsigned) n, 1);
    const dim3 block(32, c.nthreads / 32, 1);
    mmq_tiles_kernel<type, J><<<grid, block, nbytes_shared, s>>>(
        (const char*) L.w, (const char*) L.w_alt, nty, (int) L.alt_dst, (const int*) L.xq, L.ids, L.bounds, L.dst,
        tiles, (int) (L.w_cols / qk), (int) L.w_rows, (int) (L.w_cols / qk), (int) L.total_rows, (int) L.ld_dst,
        (int) (L.expert_bytes / ggml_type_size(type)));
}

template <ggml_type type>
bool launch_type(const TileLaunch& L, int J, const int2* tiles, int n, cudaStream_t s) {
    switch (J) {
        case 16: launch_tiles<type, 16>(L, tiles, n, s); return true;
        case 32: launch_tiles<type, 32>(L, tiles, n, s); return true;
        case 48: launch_tiles<type, 48>(L, tiles, n, s); return true;
        case 64: launch_tiles<type, 64>(L, tiles, n, s); return true;
        case 96: launch_tiles<type, 96>(L, tiles, n, s); return true;
        case 128: launch_tiles<type, 128>(L, tiles, n, s); return true;
        default: return false;
    }
}

template <ggml_type type, int RMAX>
void launch_narrow_r(const TileLaunch& L, const int2* tiles, int n, cudaStream_t s) {
    const int nty = (int) (L.w_rows / 16);
    const int qk = ggml_blck_size(type);
    const dim3 grid((unsigned) (L.w_alt ? 2 * nty : nty), (unsigned) n, 1);
    mmq_narrow_r_kernel<type, RMAX><<<grid, 128, 0, s>>>(
        (const char*) L.w, (const char*) L.w_alt, nty, (int) L.alt_dst, (const block_q8_1_mmq*) L.xq, L.ids, L.bounds,
        L.dst, tiles, (int) (L.w_cols / qk), (int) (L.w_cols / qk), (int) L.total_rows, (int) L.ld_dst,
        (int) (L.expert_bytes / ggml_type_size(type)));
}

template <ggml_type type>
bool launch_narrow_r_type(const TileLaunch& L, int rmax, const int2* tiles, int n, cudaStream_t s) {
    switch (rmax) {
        case 1: launch_narrow_r<type, 1>(L, tiles, n, s); return true;
        case 2: launch_narrow_r<type, 2>(L, tiles, n, s); return true;
        case 4: launch_narrow_r<type, 4>(L, tiles, n, s); return true;
        default: return false;
    }
}

}  // namespace

bool tiles_narrow_r_supported(int t, int64_t w_rows) {
    if (w_rows <= 0 || w_rows % 16 != 0 || !is_phoenix_gfx1103()) return false;
    switch ((ggml_type) t) {
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
#if defined(STRATA_MMQ_KQUANTS) && !defined(STRATA_KQ_DSO)
        case GGML_TYPE_Q4_K:
#endif
            return true;
        default:
            return false;
    }
}

bool run_tiles_narrow_r(const TileLaunch& L, int rmax, const void* tiles, int n, void* stream) {
    if (n <= 0) return true;
    if (!tiles_narrow_r_supported(L.type, L.w_rows) || ((uintptr_t) L.xq & 15u) != 0) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    const int2* tl = (const int2*) tiles;
    bool ok = false;
    switch ((ggml_type) L.type) {
        case GGML_TYPE_IQ3_XXS: ok = launch_narrow_r_type<GGML_TYPE_IQ3_XXS>(L, rmax, tl, n, s); break;
        case GGML_TYPE_IQ3_S: ok = launch_narrow_r_type<GGML_TYPE_IQ3_S>(L, rmax, tl, n, s); break;
        case GGML_TYPE_IQ4_XS: ok = launch_narrow_r_type<GGML_TYPE_IQ4_XS>(L, rmax, tl, n, s); break;
#if defined(STRATA_MMQ_KQUANTS) && !defined(STRATA_KQ_DSO)
        case GGML_TYPE_Q4_K: ok = launch_narrow_r_type<GGML_TYPE_Q4_K>(L, rmax, tl, n, s); break;
#endif
        default: break;
    }
    if (!ok) return false;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill mmq narrow_r: launch failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool tiles_supported(int t, int64_t w_rows) {
    if (w_rows % 128 != 0) return false;
    switch ((ggml_type) t) {
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS:
#if defined(STRATA_MMQ_KQUANTS) && !defined(STRATA_KQ_DSO)
        case GGML_TYPE_Q4_K:
#endif
            break;
        default: return false;
    }
    // Every width keeps I, the K tile and the SRAM layout of J=16 and none is stream-k: a column's bits do not depend
    // on the width of the tile it is computed in (the condition whole_tiles checks for the group launches).
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const ggml_cuda_mmq_config c0 = ggml_cuda_mmq_get_config((ggml_type) t, 16, false, cc);
    if (c0.type == GGML_TYPE_COUNT) return false;
    for (int J : {16, 32, 48, 64, 96, 128}) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, false, cc);
        if (c.type == GGML_TYPE_COUNT || c.stream_k || c.I != c0.I || c.K_vram != c0.K_vram ||
            c.sram_layout != c0.sram_layout || mmq_get_nbytes_shared(c, cc) > ggml_cuda_info().devices[id].smpbo)
            return false;
    }
    return true;
}

bool run_tiles(const TileLaunch& L, int J, const void* tiles, int n, void* stream) {
    if (n <= 0) return true;
    const cudaStream_t s = (cudaStream_t) stream;
    const int2* tl = (const int2*) tiles;
    bool ok = false;
    switch ((ggml_type) L.type) {
        case GGML_TYPE_IQ3_XXS: ok = launch_type<GGML_TYPE_IQ3_XXS>(L, J, tl, n, s); break;
        case GGML_TYPE_IQ3_S: ok = launch_type<GGML_TYPE_IQ3_S>(L, J, tl, n, s); break;
        case GGML_TYPE_IQ4_XS: ok = launch_type<GGML_TYPE_IQ4_XS>(L, J, tl, n, s); break;
#if defined(STRATA_MMQ_KQUANTS) && !defined(STRATA_KQ_DSO)
        case GGML_TYPE_Q4_K: ok = launch_type<GGML_TYPE_Q4_K>(L, J, tl, n, s); break;
#endif
        default: break;
    }
    if (!ok) return false;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill mmq tiles: launch failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int J>
bool launch_dense_q6k(const void* w, int64_t w_rows, int64_t w_cols, const void* xq, int64_t rows, float* dst,
                      int64_t ld_dst, cudaStream_t s) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(GGML_TYPE_Q6_K, J, false, cc);
    if (c.type == GGML_TYPE_COUNT || c.stream_k || c.I <= 0 || w_rows % c.I != 0) return false;
    const size_t smem = mmq_get_nbytes_shared(c, cc);
    if (smem > ggml_cuda_info().devices[id].smpbo) return false;
    const int nbytes_shared = (int) smem;
    CUDA_SET_SHARED_MEMORY_LIMIT((mmq_dense_q6k_kernel<J>), nbytes_shared);
    const dim3 grid((unsigned) (w_rows / c.I), (unsigned) ((rows + J - 1) / J), 1);
    const dim3 block(32, c.nthreads / 32, 1);
    mmq_dense_q6k_kernel<J><<<grid, block, nbytes_shared, s>>>(
        (const char*) w, (const int*) xq, dst, (int) (w_cols / ggml_blck_size(GGML_TYPE_Q6_K)), (int) w_rows,
        (int) rows, (int) ld_dst);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill mmq q6k: launch failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool run_dense_q6k(const void* w, int64_t w_rows, int64_t w_cols, const void* xq, int64_t rows, float* dst,
                   int64_t ld_dst, void* stream) {
    if (!w || !xq || !dst || w_rows <= 0 || w_rows > INT_MAX || w_rows % 128 != 0 ||
        w_cols <= 0 || w_cols > INT_MAX || w_cols % 256 != 0 || rows <= 0 || rows > INT_MAX ||
        ld_dst < w_rows || ld_dst > INT_MAX || !is_phoenix_gfx1103()) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t min_tiles = (rows + 127) / 128;
    int best_j = 128;
    for (int j : {16, 32, 48, 64, 96, 128}) {
        if ((rows + j - 1) / j == min_tiles) { best_j = j; break; }
    }
    switch (best_j) {
        case 16: return launch_dense_q6k<16>(w, w_rows, w_cols, xq, rows, dst, ld_dst, s);
        case 32: return launch_dense_q6k<32>(w, w_rows, w_cols, xq, rows, dst, ld_dst, s);
        case 48: return launch_dense_q6k<48>(w, w_rows, w_cols, xq, rows, dst, ld_dst, s);
        case 64: return launch_dense_q6k<64>(w, w_rows, w_cols, xq, rows, dst, ld_dst, s);
        case 96: return launch_dense_q6k<96>(w, w_rows, w_cols, xq, rows, dst, ld_dst, s);
        default: return launch_dense_q6k<128>(w, w_rows, w_cols, xq, rows, dst, ld_dst, s);
    }
}

bool run_q8_narrow(const void* w, int64_t w_rows, int64_t w_cols, const void* xq, int64_t rows, float* dst,
                   int64_t ld_dst, void* stream) {
    if (!w || !xq || !dst || ((uintptr_t) xq & 15u) != 0 || w_rows <= 0 || w_rows > 16 ||
        w_cols <= 0 || w_cols > INT_MAX || w_cols % 256 != 0 || rows <= 0 || rows > INT_MAX ||
        ld_dst < w_rows || ld_dst > INT_MAX || !is_phoenix_gfx1103()) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const block_q8_0*) w;
    const auto* Y = (const block_q8_1_mmq*) xq;
    const int bpr = (int) (w_cols / 32), n = (int) w_rows, ncols = (int) rows, ld = (int) ld_dst;
    static const bool narrow_row = [] {
        const char* e = std::getenv("STRATA_PHOENIX_Q8_NARROW_ROW");
        return e == nullptr || e[0] != '0';
    }();
    if (narrow_row && ncols <= 256) {
        const dim3 grid((unsigned) ((ncols + 31) / 32), (unsigned) n);
        q8_narrow_row_kernel<<<grid, 32, 0, s>>>(W, n, bpr, Y, ncols, dst, ld);
    } else {
        const dim3 grid((unsigned) ((rows + 255) / 256)), block(256);
        if (n <= 4) q8_narrow_kernel<4><<<grid, block, 0, s>>>(W, n, bpr, Y, ncols, dst, ld);
        else q8_narrow_kernel<16><<<grid, block, 0, s>>>(W, n, bpr, Y, ncols, dst, ld);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill q8 narrow: launch failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool hc_bridge_device() {
    return core::phoenix_prefill_policy().frontier && is_phoenix_gfx1103();
}

bool gr_write_norm_rs_d4(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm, float eps,
                         float* rs_out, void* xq, int64_t T, int64_t N, int64_t HC, void* stream,
                         uint16_t* Rb, bool bridge_in) {
    if ((!R && !Rb) || !bo || !inj || !w_norm || !rs_out || !xq || N != 2048 || HC != 4 || T <= 0 || T > INT_MAX / 4 ||
        inj_ld < HC || !is_phoenix_gfx1103()) return false;
    if (Rb && (!core::phoenix_prefill_policy().frontier || T < 64 || T > 4096 ||
               (reinterpret_cast<uintptr_t>(Rb) & 15u) != 0)) return false;
    if (bridge_in && !Rb) return false;
    if (!R) {
        gr_write_norm_rs_d4_carry_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            Rb, bo, inj, inj_ld, w_norm, eps, rs_out, (block_q8_1_mmq*) xq, (int) T);
    } else if (Rb && bridge_in) {
        gr_write_norm_rs_d4_bridge_in_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
            R, Rb, bo, inj, inj_ld, w_norm, eps, rs_out, (block_q8_1_mmq*) xq, (int) T);
    } else if (Rb) {
        gr_write_norm_rs_d4_bridge_out_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
            R, Rb, bo, inj, inj_ld, w_norm, eps, rs_out, (block_q8_1_mmq*) xq, (int) T);
    } else {
        gr_write_norm_rs_d4_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
            R, bo, inj, inj_ld, w_norm, eps, rs_out, (block_q8_1_mmq*) xq, (int) T);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill gr_write_norm_rs_d4: launch failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool gr_silu_d4(const float* lo, void* xq, int64_t T, int64_t LR, int64_t HC, void* stream) {
    if (!lo || !xq || LR != 256 || HC != 4 || T <= 0 || T > INT_MAX || !is_phoenix_gfx1103()) return false;
    gr_silu_d4_kernel<<<(unsigned) T, 64, 0, (cudaStream_t) stream>>>(lo, (block_q8_1_mmq*) xq, (int) T);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill gr_silu_d4: launch failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#else
bool tiles_supported(int, int64_t) { return false; }
bool run_tiles(const TileLaunch&, int, const void*, int, void*) { return false; }
bool tiles_narrow_r_supported(int, int64_t) { return false; }
bool run_tiles_narrow_r(const TileLaunch&, int, const void*, int, void*) { return false; }
bool run_dense_q6k(const void*, int64_t, int64_t, const void*, int64_t, float*, int64_t, void*) { return false; }
bool run_q8_narrow(const void*, int64_t, int64_t, const void*, int64_t, float*, int64_t, void*) { return false; }
bool gr_write_norm_rs_d4(float*, const float*, const float*, int64_t, const float*, float, float*, void*, int64_t,
                         int64_t, int64_t, void*, uint16_t*, bool) { return false; }
bool hc_bridge_device() { return false; }
bool gr_silu_d4(const float*, void*, int64_t, int64_t, int64_t, void*) { return false; }
#endif

}  // namespace strata::prefill::mmq
