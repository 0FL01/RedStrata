// Ordered dense HC inject. D4 is [group of 128 K][token][4 scales, 128 codes].
#include "strata/prefill/moe_mmq.hpp"

#if defined(STRATA_HIP_HC_Q8_NARROW_QUALIFIED)
#include "strata/kernels/gfx_arch.hpp"
#include "common.cuh"
#include "mmq.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::mmq {
namespace {
constexpr int K = 8192, N = 4, Wave = 32;
constexpr int WeightBlocks = K / QK8_0, D4Groups = K / QK8_1_MMQ;
static_assert(sizeof(block_q8_0) == 34 && offsetof(block_q8_0, qs) == 2);
static_assert(sizeof(block_q8_1_mmq) == 144 && offsetof(block_q8_1_mmq, qs) == 16 && QK8_1_MMQ == 128);

#if defined(RDNA2)
// Load a pair of GGUF blocks from their naturally dword-aligned start. The even block's codes start at
// +2; the odd block starts at +34 and its codes are dword-aligned at +36. No padding or repack required.
// This also gives the compiler uniform addresses and aligned loads for the weight data.
template <int parity>
__device__ __forceinline__ void unpack(const uint32_t* w, int (&code)[8], float& d) {
    const uint32_t h = w[0];
    const uint16_t bits = parity ? uint16_t(h >> 16) : uint16_t(h);
    d = __half2float(__ushort_as_half(bits));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if constexpr (parity == 0) code[j] = int((w[j] >> 16) | (w[j + 1] << 16));
        else code[j] = int(w[j + 1]);
    }
}
#endif

__global__ __launch_bounds__(Wave) void hc_q8_narrow_kernel(const uint32_t* __restrict__ w,
        const block_q8_1_mmq* __restrict__ x, float4* __restrict__ y, int T) {
#if defined(RDNA2)
    const int lane = int(threadIdx.x), first = int(blockIdx.x) * Wave;
    constexpr int Chunk = sizeof(block_q8_1_mmq) / sizeof(int4);
    static_assert(Chunk == 9);
    __shared__ int4 tile[Wave * Chunk];
    const int chunks = min(Wave, T - first) * Chunk;
    int4 q[8];
    float sum[N] = {};
    constexpr int row_words = WeightBlocks * sizeof(block_q8_0) / sizeof(uint32_t);
    // Never partition or tree-reduce K: each output visits all 256 blocks in the pin's order.
    for (int g = 0; g < D4Groups; ++g) {
        const auto* src = reinterpret_cast<const int4*>(x + g * T + first);
        // Coalesced 16-byte chunks shared by the one wave in this block. Only the last tile has a tail.
#pragma unroll
        for (int j = 0; j < Chunk; ++j) {
            const int c = j * Wave + lane;
            tile[c] = c < chunks ? src[c] : make_int4(0, 0, 0, 0);
        }
        __syncthreads();
        const int4 d = tile[lane * Chunk];
        const int scales[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = tile[lane * Chunk + j + 1];
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float dx = __int_as_float(scales[b]);
            const int4 a0 = q[2*b], a1 = q[2*b+1];
            const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int n = 0; n < N; ++n) {
                int weight[8];
                float dw;
                const auto* wb = w + n * row_words + g * 34 + (b / 2) * 17 + (b % 2) * 8;
                if (b % 2 == 0) unpack<0>(wb, weight, dw);
                else unpack<1>(wb, weight, dw);
                int dot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = ggml_cuda_dp4a(weight[j], a[j], dot);
                // Pin ISA: v_mul_f32 for dw*dx, then v_fmac_f32 on the converted integer DOT4 sum.
                // Keep the conversion separate; otherwise the backend can fold it into v_fma_mix_f32.
                float scale;
                asm("v_mul_f32 %0, %1, %2" : "=v"(scale) : "v"(dw), "v"(dx));
                sum[n] = __builtin_fmaf(scale, float(dot), sum[n]);
            }
        }
    }
    if (first + lane < T) y[first + lane] = make_float4(sum[0], sum[1], sum[2], sum[3]);
#endif
}

bool rdna2_wave32() {
    static std::atomic<int8_t> cache[64]{};
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    const int8_t c = cache[dev].load(std::memory_order_relaxed);
    if (c) return c == 2;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
    const bool ready = prop.warpSize == Wave && kernels::gfx_arch_is_rdna2(prop.gcnArchName) &&
                       GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[dev].cc);
    cache[dev].store(ready ? 2 : 1, std::memory_order_relaxed);
    return ready;
}
}  // namespace

bool hc_q8_narrow(const void* w, int type, int64_t n, int64_t k, int64_t T, const void* xq, float* dst,
                  int64_t ld, void* stream) {
    if (type != GGML_TYPE_Q8_0 || n != N || k != K || ld != N || T <= 4032 || T > 4096 ||
        !w || !xq || !dst || (reinterpret_cast<uintptr_t>(w) & 3u) ||
        ((reinterpret_cast<uintptr_t>(xq) | reinterpret_cast<uintptr_t>(dst)) & 15u) || !rdna2_wave32()) return false;
    hc_q8_narrow_kernel<<<(T + Wave - 1) / Wave, Wave, 0, static_cast<hipStream_t>(stream)>>>(
        static_cast<const uint32_t*>(w), static_cast<const block_q8_1_mmq*>(xq), reinterpret_cast<float4*>(dst), int(T));
    if (const auto rc = hipGetLastError(); rc != hipSuccess) {
        std::fprintf(stderr, "prefill: HC narrow Q8 inject launch: %s\n", hipGetErrorString(rc));
        std::exit(1);
    }
    return true;
}
}  // namespace strata::prefill::mmq
#else
namespace strata::prefill::mmq {
bool hc_q8_narrow(const void*, int, int64_t, int64_t, int64_t, const void*, float*, int64_t, void*) {
    return false; // Both callers keep their stock MMQ fallback on this D4 input.
}
}  // namespace strata::prefill::mmq
#endif
