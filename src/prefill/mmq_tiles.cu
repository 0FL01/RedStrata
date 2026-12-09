// src/prefill/mmq_tiles.cu - see include/strata/prefill/moe_mmq.hpp (mmq::run_tiles).  A compact grid over the
// routed experts' actual column tiles: llama.cpp's own MMQ tile body (mul_mat_q_process_tile, ggml-cuda mmq.cuh, MIT)
// with the block -> (expert, column offset) map read from a list instead of blockIdx.y/z over a group's max_rows.
#include "strata/prefill/moe_mmq.hpp"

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

}  // namespace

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
    const dim3 grid((unsigned) ((rows + 255) / 256)), block(256);
    const cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const block_q8_0*) w;
    const auto* Y = (const block_q8_1_mmq*) xq;
    const int bpr = (int) (w_cols / 32), n = (int) w_rows, ncols = (int) rows, ld = (int) ld_dst;
    if (n <= 4) q8_narrow_kernel<4><<<grid, block, 0, s>>>(W, n, bpr, Y, ncols, dst, ld);
    else q8_narrow_kernel<16><<<grid, block, 0, s>>>(W, n, bpr, Y, ncols, dst, ld);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill q8 narrow: launch failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool gr_write_norm_rs_d4(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm, float eps,
                         float* rs_out, void* xq, int64_t T, int64_t N, int64_t HC, void* stream) {
    if (!R || !bo || !inj || !w_norm || !rs_out || !xq || N != 2048 || HC != 4 || T <= 0 || T > INT_MAX / 4 ||
        inj_ld < HC || !is_phoenix_gfx1103()) return false;
    gr_write_norm_rs_d4_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
        R, bo, inj, inj_ld, w_norm, eps, rs_out, (block_q8_1_mmq*) xq, (int) T);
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
bool run_dense_q6k(const void*, int64_t, int64_t, const void*, int64_t, float*, int64_t, void*) { return false; }
bool run_q8_narrow(const void*, int64_t, int64_t, const void*, int64_t, float*, int64_t, void*) { return false; }
bool gr_write_norm_rs_d4(float*, const float*, const float*, int64_t, const float*, float, float*, void*, int64_t,
                         int64_t, int64_t, void*) { return false; }
bool gr_silu_d4(const float*, void*, int64_t, int64_t, int64_t, void*) { return false; }
#endif

}  // namespace strata::prefill::mmq
