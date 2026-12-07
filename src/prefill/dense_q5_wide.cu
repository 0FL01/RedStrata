// RDNA2 wide dense Q5_K for full 4096-token pieces.
// Share the pinned Q5_K weight loader and DS4 dot/scale code with ordinary MMQ.
#include "mmq.cuh"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::prefill::mmq {
namespace {

constexpr int TFull = 4096, I = 128, J = 64, W = 32, NW = 8;
constexpr auto Ty = GGML_TYPE_Q5_K;
constexpr int YK = MMQ_TILE_Y_K;
constexpr int YWords = GGML_PAD(J * YK, W * NW);
constexpr auto X = mmq_get_dp4a_tile_x_sizes(Ty, I);
constexpr int XWords = X.qs + X.dm + X.sc;
constexpr int SharedBytes = (YWords + XWords) * sizeof(int);

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void q5_wide_dot(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback);

    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q5_K, I);
    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + txs.qs;
    const int   * x_sc = (const int   *) x_dm + txs.dm;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR5_K*VDR_Q5_K_Q8_1_MMQ) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                const uint8_t * sc = ((const uint8_t *) &x_sc[i * (MMQ_TILE_NE_K/8) + i/8 + k00/32]) + 2*(k01/16);

                // Layout adaptation from edwinbrowwn/llama.cpp-rdna2 7ebde0f4: Q8_1 windows are 16B aligned.
                static_assert(MMQ_TILE_Y_K % 4 == 0 && QR5_K * VDR_Q5_K_Q8_1_MMQ == 16);
                alignas(16) int u[16];
#pragma unroll
                for(int w=0; w<4; ++w)
                    __builtin_memcpy(u+4*w, __builtin_assume_aligned(y_qs+j*MMQ_TILE_Y_K+k01+4*w,16), 16);
                sum[j0/nwarps*I/warp_size + i0/warp_size] += vec_dot_q5_K_q8_1_impl_mmq(
                    &x_qs[i*(QR5_K*MMQ_TILE_NE_K + 1) + k0], u, sc, sc+8,
                    x_dm[i], &y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }
        }
    }
}

// Reuse one aligned 128-value activation panel per half, preserving DS4 order.
template <int N, int K>
__global__ __launch_bounds__(W * NW, 2) void strata_rdna2_dense_q5_wide(
        const char* __restrict__ x, const int* __restrict__ y, float* __restrict__ out, int T, int ld) {
#if defined(RDNA2)
    static_assert(N % I == 0 && K % QK_K == 0 && TFull % J == 0);
    static_assert(ggml_cuda_mmq_get_K_vram(Ty, J, false) == QK_K);
    static_assert(ggml_cuda_get_physical_warp_size() == W);
    static_assert(ggml_cuda_mmq_get_I(Ty, J, false) == I);
    static_assert(ggml_cuda_mmq_get_nthreads(Ty, J, false) == W * NW);
    static_assert(!ggml_cuda_mmq_get_stream_k(Ty, J, false));
    static_assert(YK == 36 && sizeof(block_q8_1_mmq) == YK * sizeof(int) && YWords % 4 == 0);
    extern __shared__ __align__(16) int storage[];
    int* const yt = storage;
    int* const xt = storage + YWords;
    const int tid = threadIdx.y * W + threadIdx.x;
    const int x0 = blockIdx.x * I * (K / QK_K);
    const int* const yb = y + blockIdx.y * J * YK;
    float sum[I * J / (W * NW)] = {};
    for (int b = 0; b < K / QK_K; ++b) {
        const int* const in0 = yb + (2 * b + 0) * T * YK;
        const int* const in1 = yb + (2 * b + 1) * T * YK;
        ggml_cuda_mmq_load_tiles_q5_K<Ty, J, false>(x, xt, x0 + b, I - 1, K / QK_K);
#pragma unroll
        for (int i = 0; i < J * YK; i += W * NW) yt[i + tid] = in0[i + tid];
        __syncthreads();
        q5_wide_dot<Ty, J, false>(xt, yt, sum, 0);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < J * YK; i += W * NW) yt[i + tid] = in1[i + tid];
        __syncthreads();
        q5_wide_dot<Ty, J, false>(xt, yt, sum, MMQ_TILE_NE_K);
        __syncthreads();
    }
    float* const dst = out + static_cast<size_t>(blockIdx.y) * J * ld + blockIdx.x * I;
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += NW) {
        const int j = j0 + threadIdx.y;
#pragma unroll
        for (int i0 = 0; i0 < I; i0 += W) {
            dst[j * ld + i0 + threadIdx.x] = sum[(j0 / NW) * (I / W) + i0 / W];
        }
    }
#endif // RDNA2
}

// Match mul_mat_q_switch_J for this dense Context product (ncols_opt = TFull).
// Do not substitute a different footprint just because the leaf itself fits.
bool active_rdna2_j64() {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) return false;
    static thread_local int last = -1;
    static thread_local bool allowed = false;
    if (dev == last) return allowed;
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, dev) != hipSuccess) return false;
    last = dev;
    allowed = false;
    if (!kernels::gfx_arch_is_rdna2(props.gcnArchName) || props.maxThreadsPerBlock < W * NW ||
            props.sharedMemPerBlock < SharedBytes || mmq_get_q8_1_ds_layout(Ty) != MMQ_Q8_1_DS_LAYOUT_DS4) return false;
    const auto& d = ggml_cuda_info().devices[dev];
    if (!GGML_CUDA_CC_IS_RDNA2(d.cc) || d.warp_size != W) return false;
    int best_j = 0, best_tiles = INT_MAX;
    for (int j = 8; j <= 128 && best_tiles > 1; j += 8) {
        const auto c = ggml_cuda_mmq_get_config(Ty, j, false, d.cc);
        if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, d.cc) > d.smpbo) continue;
        const int tiles = (TFull + c.J - 1) / c.J;
        if (tiles < best_tiles) {
            best_tiles = tiles;
            best_j = c.J;
        }
    }
    const auto c = ggml_cuda_mmq_get_config(Ty, J, false, d.cc);
    allowed = best_j == J && c.nthreads == W * NW && c.I == I && c.K_vram == QK_K && !c.stream_k;
    return allowed;
}

template <int N, int K>
void launch_dense_q5_wide(const void* w, const void* xq, float* dst, int ld, void* stream) {
    const dim3 grid(N / I, TFull / J), block(W, NW);
    strata_rdna2_dense_q5_wide<N, K><<<grid, block, SharedBytes, static_cast<hipStream_t>(stream)>>>(
        static_cast<const char*>(w), static_cast<const int*>(xq), dst, TFull, ld);
    if (const auto rc = hipGetLastError(); rc != hipSuccess) {
        // Unlike a refused admission, a failed launch is a real worker error.
        std::fprintf(stderr, "prefill mmq: RDNA2 dense Q5_K wide: %s\n", hipGetErrorString(rc));
        std::exit(1);
    }
}
} // namespace

bool try_dense_q5_wide(const void* w, int type, int64_t n, int64_t k, int64_t t,
                       const void* xq, float* dst, int64_t ld, void* stream) {
    if (type != Ty || t != TFull || (ld != n && ld != n + 8) || !w || !xq || !dst ||
            ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(xq) |
              reinterpret_cast<uintptr_t>(dst)) & 15u)) return false;
    // These are the three measured trunk shapes; no padded K/N or row tails.
    if (k == 2048 && n == 8192 && active_rdna2_j64())
        launch_dense_q5_wide<8192, 2048>(w, xq, dst, static_cast<int>(ld), stream);
    else if (k == 2048 && n == 4096 && active_rdna2_j64())
        launch_dense_q5_wide<4096, 2048>(w, xq, dst, static_cast<int>(ld), stream);
    else if (k == 4096 && n == 2048 && active_rdna2_j64())
        launch_dense_q5_wide<2048, 4096>(w, xq, dst, static_cast<int>(ld), stream);
    else return false;
    return true;
}
} // namespace strata::prefill::mmq
