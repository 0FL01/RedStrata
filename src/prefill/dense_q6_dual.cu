// RDNA2 dual-stage dense Q6_K for full 4096-token pieces.
// Share the pinned Q6_K weight loader and D4 dot/scale code with ordinary MMQ.
#include "mmq.cuh"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::prefill::mmq {
namespace {

constexpr int N = 8192, K = 2048, TFull = 4096, I = 128, J = 64, W = 32, NW = 8;
constexpr auto Ty = GGML_TYPE_Q6_K;
constexpr int YK = MMQ_TILE_Y_K;
constexpr int YWords = GGML_PAD(J * YK, W * NW);
constexpr auto X = mmq_get_dp4a_tile_x_sizes(Ty, I);
constexpr int XWords = X.qs + X.dm + X.sc;
constexpr int DualBytes = (2 * YWords + XWords) * sizeof(int);

// Two 128-value Y tiles share the same 256-value X decode. Only staging changes;
// every Q6_K FP32 update is issued in the same order as the pinned product.
__global__ __launch_bounds__(W * NW, 2) void strata_rdna2_dense_q6_dual(
        const char* __restrict__ x, const int* __restrict__ y, float* __restrict__ out, int T, int ld) {
#if defined(RDNA2)
    static_assert(ggml_cuda_get_physical_warp_size() == W);
    static_assert(ggml_cuda_mmq_get_I(Ty, J, false) == I);
    static_assert(ggml_cuda_mmq_get_nthreads(Ty, J, false) == W * NW);
    static_assert(!ggml_cuda_mmq_get_stream_k(Ty, J, false));
    static_assert(YK == 36 && sizeof(block_q8_1_mmq) == YK * sizeof(int));
    constexpr auto dx = mmq_get_dp4a_tile_x_sizes(Ty, I);
    static_assert(XWords == dx.qs + dx.dm + dx.sc);
    extern __shared__ int storage[];
    int* const y0 = storage;
    int* const y1 = storage + YWords;
    int* const xt = storage + 2 * YWords;
    const int tid = threadIdx.y * W + threadIdx.x;
    const int x0 = blockIdx.x * I * (K / QK_K);
    const int* const yb = y + blockIdx.y * J * YK;
    float sum[I * J / (W * NW)] = {};
    for (int b = 0; b < K / QK_K; ++b) {
        const int* const in0 = yb + (2 * b + 0) * T * YK;
        const int* const in1 = yb + (2 * b + 1) * T * YK;
        ggml_cuda_mmq_load_tiles_q6_K<Ty, J, false>(x, xt, x0 + b, I - 1, K / QK_K);
#pragma unroll
        for (int i = 0; i < J * YK; i += W * NW) {
            y0[i + tid] = in0[i + tid];
            y1[i + tid] = in1[i + tid];
        }
        __syncthreads();
        ggml_cuda_mmq_vec_dot_q6_K_q8_1_dp4a<Ty, J, false>(xt, y0, sum, 0);
        ggml_cuda_mmq_vec_dot_q6_K_q8_1_dp4a<Ty, J, false>(xt, y1, sum, MMQ_TILE_NE_K);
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

bool active_rdna2() {
    // Query the active HIP device, not the build target or device zero. Cache only immutable properties.
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) return false;
    static thread_local int last = -1;
    static thread_local bool allowed = false;
    if (dev != last) {
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, dev) != hipSuccess) return false;
        const auto& d = ggml_cuda_info().devices[dev];
        allowed = kernels::gfx_arch_is_rdna2(props.gcnArchName) && props.warpSize == W &&
                  GGML_CUDA_CC_IS_RDNA2(d.cc) &&
                  props.maxThreadsPerBlock >= W * NW && props.sharedMemPerBlock >= DualBytes;
        last = dev;
    }
    return allowed;
}
} // namespace

bool try_dense_q6_dual(const void* w, int type, int64_t n, int64_t k, int64_t t,
                       const void* xq, float* dst, int64_t ld, void* stream) {
if (type != Ty || n != N || k != K || t != TFull || (ld != N && ld != N + 8) ||
            !w || !xq || !dst || (reinterpret_cast<uintptr_t>(w) & 1u) ||
            (reinterpret_cast<uintptr_t>(xq) & 3u) || (reinterpret_cast<uintptr_t>(dst) & 3u) || !active_rdna2()) return false;
    const dim3 grid(N / I, TFull / J), block(W, NW);
    strata_rdna2_dense_q6_dual<<<grid, block, DualBytes, static_cast<hipStream_t>(stream)>>>(
        static_cast<const char*>(w), static_cast<const int*>(xq), dst, TFull, static_cast<int>(ld));
    if (const auto rc = hipGetLastError(); rc != hipSuccess) {
        // Unlike a refused admission, a failed launch is a real worker error.
        std::fprintf(stderr, "prefill mmq: RDNA2 dense Q6_K dual: %s\n", hipGetErrorString(rc));
        std::exit(1);
    }
    return true;
}
} // namespace strata::prefill::mmq
