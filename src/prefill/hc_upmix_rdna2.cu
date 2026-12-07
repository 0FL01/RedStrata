// Exact Q6_K up projection and HC mix for the native Qwen4 trunk.
#include "mmq.cuh"
#include "strata/kernels/gfx_arch.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::mmq {
namespace {

constexpr int N = 2048, C = 4, D = N * C, K = 256;
constexpr int W = 32, NW = 8, I = W * C, J = 64;
constexpr auto Ty = GGML_TYPE_Q6_K;
constexpr int YK = MMQ_TILE_Y_K;
constexpr int YWords = J * YK;
constexpr auto X = mmq_get_dp4a_tile_x_sizes(Ty, I);
static_assert(YK == 36 && sizeof(block_q8_1_mmq) == 144);
static_assert(K == QK_K && YWords % (W * NW) == 0);

// A CTA owns W consecutive d columns, all C streams, J tokens.
// Local I = [c][d_lane], whereas the GGUF rows are [c][d].
template <bool HCLayout>
__device__ __forceinline__ int q6_source_row(int i) {
    if constexpr (HCLayout) return (i / W) * N + (i % W);
    else return i;
}
#include "hc_upmix_q6_load.cuh"

namespace stock_mix {
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// The BF16 GEMMs' second operand (STRATA_PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// Match stock finite clamping, preserve NaNs, then use the same FP16 conversion.
__device__ __forceinline__ uint16_t hf_sat(float f) {
    return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}
__device__ __forceinline__ uint16_t act16(float f, bool act_f16) { return act_f16 ? hf_sat(f) : bf(f); }
} // namespace stock_mix

// Two activation halves share the weight decode, with or without the BF16-low store.
template <int Mode, bool Dual>
__global__ __launch_bounds__(W * NW, 2) void hc_upmix_rdna2_kernel(const char* __restrict__ w, const int* __restrict__ q,
        const float* __restrict__ xn, float* __restrict__ out, uint16_t* __restrict__ out16,
        uint16_t* __restrict__ out_h, uint16_t* __restrict__ out_lo, int T, bool act_f16) {
#if defined(RDNA2)
    static_assert(ggml_cuda_get_physical_warp_size() == W);
    static_assert(ggml_cuda_mmq_get_I(Ty, J, false) == I);
    static_assert(ggml_cuda_mmq_get_nthreads(Ty, J, false) == W * NW);
    static_assert(!ggml_cuda_mmq_get_stream_k(Ty, J, false));
    extern __shared__ int lds[];
    int* const y0 = lds;
    int* const y1 = Dual ? lds + YWords : lds;
    int* const xt = lds + (Dual ? 2 * YWords : YWords);
    const int tid = threadIdx.y * W + threadIdx.x;
    const int x0 = blockIdx.x * (Mode == 0 ? I : W);
    const int t0 = blockIdx.y * J;
    const auto stage = [&](int* yy, int half) {
#pragma unroll
        for (int i = 0; i < YWords; i += W * NW) {
            const int ii = i + tid;
            const int t = t0 + ii / YK;
            yy[ii] = t < T ? q[(t + half*T)*YK + ii%YK] : 0;
        }
    };
    float sum[J / NW * C] = {};
    load_q6<Ty, J, false, (Mode != 0)>(w, xt, x0, I - 1, 1);
    stage(y0, 0);
    if constexpr (Dual) stage(y1, 1);
    __syncthreads();
    ggml_cuda_mmq_vec_dot_q6_K_q8_1_dp4a<Ty,J,false>(xt, y0, sum, 0);
    if constexpr (!Dual) {
        __syncthreads();
        stage(y1, 1);
        __syncthreads();
    }
    ggml_cuda_mmq_vec_dot_q6_K_q8_1_dp4a<Ty,J,false>(xt, y1, sum, MMQ_TILE_NE_K);
#pragma unroll
    for (int jt = 0; jt < J / NW; ++jt) {
        const int t = t0 + jt * NW + threadIdx.y;
        const int d = x0 + threadIdx.x;
        if (t >= T) continue;
        if constexpr (Mode < 2) {
#pragma unroll
            for (int c = 0; c < C; ++c)
                out[t*D + d + c*(Mode == 0 ? W : N)] = sum[jt*C + c];
        } else {
            using namespace stock_mix;
            const int64_t i = t*N + d;
            auto* const mixed = out;
            auto* const mixed16 = out16;
            auto* const mixed_h = out_h;
            auto* const mixed16_lo = Mode == 3 ? out_lo : nullptr;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int64_t j = t * D + c * N + d;
                s = fmaf(xn[j], sigm(sum[jt*C + c]), s);
            }
            s /= (float) C;
            mixed[i] = s;
            if (mixed16) {
                const uint16_t h = stock_mix::act16(s, act_f16);
                mixed16[i] = h;
                if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
            }
            if (mixed_h) mixed_h[i] = hf(s);

        }
    }
#endif // RDNA2
}


constexpr int shmem(bool dual) { return (X.qs + X.dm + X.sc + YWords * (dual ? 2 : 1)) * sizeof(int); }
static_assert(shmem(false) == 45136 && shmem(true) == 54352);
}  // namespace

bool hc_upmix_rdna2_ready() {
    // Multi-arch binaries may select a different device for another stage. Cache readiness per device, not globally.
    static std::atomic<int8_t> cache[64]{};
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= 64) return false;
    const int8_t c = cache[device].load(std::memory_order_relaxed);
    if (c) return c == 2;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
    const bool ready = strata::kernels::gfx_arch_is_rdna2(prop.gcnArchName) && prop.warpSize == W &&
                       GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[device].cc) &&
                       prop.sharedMemPerBlock >= shmem(true);
    cache[device].store(ready ? 2 : 1, std::memory_order_relaxed);
    return ready;
}

void hc_upmix_rdna2(const void* w, const void* q, const float* xn, float* mixed, uint16_t* mixed16,
                    uint16_t* mixed_h, uint16_t* mixed_lo, int T, bool act_f16, void* stream) {
    const dim3 grid(N/W, (T+J-1)/J), block(W, NW);
    const auto cs = static_cast<hipStream_t>(stream);
    const auto* weights = static_cast<const char*>(w);
    const auto* d4 = static_cast<const int*>(q);
    if (mixed_lo) {
        hc_upmix_rdna2_kernel<3, true><<<grid,block,shmem(true),cs>>>(weights,d4,xn,mixed,mixed16,mixed_h,mixed_lo,T,act_f16);
    } else {
        hc_upmix_rdna2_kernel<2, true><<<grid,block,shmem(true),cs>>>(weights,d4,xn,mixed,mixed16,mixed_h,nullptr,T,act_f16);
    }
    const auto rc = hipGetLastError();
    if (rc != hipSuccess) {
        std::fprintf(stderr, "prefill mmq: native HC upmix launch failed: %s\n", hipGetErrorString(rc));
        std::exit(1);
    }
}

}  // namespace strata::prefill::mmq
