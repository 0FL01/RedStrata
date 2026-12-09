// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{dsv4-hc.cu,scale.cu,unary.cu,unary.cuh}.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int THREADS = 256;
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
// ggml SCALE uses scale*x+bias, including its +0 bias. Retain this operation
// explicitly so compile-time zero does not change signed-zero behavior.
__device__ __forceinline__ float scale_zero_bias(float x, float scale) {
    return __fmaf_rn(scale, x, 0.0f);
}
__global__ void down_silu(float* lo, int count, float scale) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(count)) return;
    const float x = scale_zero_bias(lo[i], scale);
    lo[i] = x / (1.0f + expf(-x));
}
template<bool Fused>
__global__ void pre_gated(const float* __restrict__ xn, float* __restrict__ gate,
                          float* __restrict__ mixed, int n_embd, int hc, float scale) {
    const std::size_t d = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= std::size_t(n_embd)) return;
    const std::size_t t = blockIdx.y;
    xn += t * std::size_t(n_embd) * hc;
    gate += t * std::size_t(n_embd) * hc;
    mixed += t * std::size_t(n_embd);
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const std::size_t i = std::size_t(c) * n_embd + d;
        const float x = xn[i], w = sigmoid(gate[i]);
        const float product = __fmul_rn(x, w);
        gate[i] = product;
        if constexpr (Fused) sum = __fmaf_rn(x, w, sum);
        else sum = c == 0 ? product : __fadd_rn(sum, product);
    }
    if constexpr (Fused) mixed[d] = scale * sum;
    else mixed[d] = scale_zero_bias(sum, scale);
}
__global__ void post(const float* residual, const float* __restrict__ block_out,
                     const float* __restrict__ inject, float* output,
                     int n_embd, int hc, float scale) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_embd) * hc) return;
    const std::size_t t = blockIdx.y;
    residual += t * std::size_t(n_embd) * hc;
    block_out += t * std::size_t(n_embd);
    inject += t * std::size_t(hc);
    output += t * std::size_t(n_embd) * hc;
    const int c = int(i / n_embd), d = int(i % n_embd);
    const float weight = scale_zero_bias(sigmoid(scale_zero_bias(inject[c], scale)), 2.0f);
    // Exact residual/output alias is supported; no other thread reads residual[i].
    output[i] = __fmaf_rn(block_out[d], weight, residual[i]);
}
// `post` for n tokens (blockIdx.y = token): the same expression per element
__global__ void post_multi(const float* residual, const float* __restrict__ block_out,
                           const float* __restrict__ inject, float* output, int n_embd, int hc, float scale,
                           long long r_stride, long long b_stride, long long i_stride) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_embd) * hc) return;
    const long long t = blockIdx.y;
    residual += t * r_stride; output += t * r_stride; block_out += t * b_stride; inject += t * i_stride;
    const int c = int(i / n_embd), d = int(i % n_embd);
    const float weight = scale_zero_bias(sigmoid(scale_zero_bias(inject[c], scale)), 2.0f);
    // Exact residual/output alias is supported; no other thread reads residual[i].
    output[i] = __fmaf_rn(block_out[d], weight, residual[i]);
}
// ---- the hyper-connection read's element-wise stages fused (native multi-token HC read) ----
struct HcQ81 { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ float hc_warp_sum(float x) {   // native_mmvq.cu warp_sum / native_gr_norm.cu norm_warp_sum
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
    return x;
}
__device__ __forceinline__ float hc_warp_max(float x) {   // native_mmvq.cu warp_max
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset, 32));
    return x;
}
// native_quantize_q8_1_kernel's per-element body for element i (a warp holds one whole 32-element block)
__device__ __forceinline__ void hc_quant_q8_1(float xi, std::size_t i, HcQ81* y) {
    const float amax = hc_warp_max(fabsf(xi));
    const float sum = hc_warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = q8_1_ds(d, sum);
}
// post (optional) + weighted_rms_norm<1024> + native_quantize_q8_1 for one (stream, token) row of n_embd: each stage
// the same per-element expression and the norm the same per-thread order and block reduction as the separate kernels.
template<bool Apply>
__launch_bounds__(1024, 1)
__global__ void hc_post_norm_q8(float* R, const float* __restrict__ block_out, const float* __restrict__ inject,
                                const float* __restrict__ gamma, float* __restrict__ xn, HcQ81* __restrict__ q8,
                                int n_embd, int hc, float scale, float epsilon) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    const int c = blockIdx.x, t = blockIdx.y;
    const std::size_t row_offset = (std::size_t(t) * hc + c) * n_embd;
    float* in = R + row_offset;
    gamma += std::size_t(c) * n_embd;
    float partial = 0.0f;
    if constexpr (Apply) {
        const float weight = scale_zero_bias(sigmoid(scale_zero_bias(inject[std::size_t(t) * hc + c], scale)), 2.0f);
        for (int col = tid; col < n_embd; col += BlockSize) {
            const float value = __fmaf_rn(block_out[std::size_t(t) * n_embd + col], weight, in[col]);
            in[col] = value;
            partial += value * value;
        }
    } else {
        for (int col = tid; col < n_embd; col += BlockSize) {
            const float value = in[col];
            partial += value * value;
        }
    }
    __shared__ float sums[32];
    partial = hc_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = hc_warp_sum(partial);
    const float mean = partial / n_embd;
    const float rscale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_embd; col += BlockSize) {
        // two separately rounded products, as `scale * input[col] * gamma[col]` in weighted_rms_norm. Without the pragma
        // HIP contracts the product into the Q8_1 block sum's first shuffle-add (v_fmac with an unrounded operand; even
        // __fmul_rn lowers to `fmul contract`), which changed the sum field's bits.
#pragma clang fp contract(off)
        const float v = rscale * in[col] * gamma[col];
        xn[row_offset + col] = v;
        hc_quant_q8_1(v, row_offset + col, q8);
    }
}
// down_silu + native_quantize_q8_1 over count contiguous values
__global__ void hc_silu_q8(float* lo, HcQ81* __restrict__ q8, int count, float scale) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(count)) return;   // count is a multiple of 32: only whole warps return
    const float x = scale_zero_bias(lo[i], scale);
    const float v = x / (1.0f + expf(-x));   // down_silu: a quotient, which no contraction touches
    lo[i] = v;
    hc_quant_q8_1(v, i, q8);
}
// pre_gated with mixed's Q8_1 image written beside it (STRATA_PHOENIX_PRE_Q8): the same mixed value, then
// native_quantize_q8_1's warp max / sum, scale and rounding on it (n_embd is a multiple of 32: whole warps).
template<bool Fused>
__global__ void pre_gated_q8(const float* __restrict__ xn, float* __restrict__ gate, float* __restrict__ mixed,
                             HcQ81* __restrict__ q8, int n_embd, int hc, float scale) {
    const std::size_t d = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= std::size_t(n_embd)) return;
    const std::size_t t = blockIdx.y;
    xn += t * std::size_t(n_embd) * hc;
    gate += t * std::size_t(n_embd) * hc;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const std::size_t i = std::size_t(c) * n_embd + d;
        const float x = xn[i], w = sigmoid(gate[i]);
        const float product = __fmul_rn(x, w);
        gate[i] = product;
        if constexpr (Fused) sum = __fmaf_rn(x, w, sum);
        else sum = c == 0 ? product : __fadd_rn(sum, product);
    }
    float m;
    if constexpr (Fused) m = scale * sum;
    else m = scale_zero_bias(sum, scale);
    mixed[t * std::size_t(n_embd) + d] = m;
    hc_quant_q8_1(m, t * std::size_t(n_embd) + d, q8);
}
void check_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % alignof(float))
        throw std::invalid_argument("native GR postops require non-null four-byte aligned pointers");
}
void check_shape(int n, int hc) {
    if (n <= 0 || hc <= 0 || std::uint64_t(n) * hc > std::uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("native GR postops require positive bounded dimensions");
}
unsigned blocks(std::size_t n) { return unsigned((n + THREADS - 1) / THREADS); }
void check_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("native GR postops launch: ") + cudaGetErrorString(error));
}
} // namespace

void native_gr_down_silu(float* lo, int hc_lr, int hc, void* stream) {
    check_shape(hc_lr, hc);
    check_pointer(lo);
    down_silu<<<blocks(hc_lr), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(lo, hc_lr, 1.0f / float(hc));
    check_launch();
}
void native_gr_pre_gated(const float* xn, float* gate, float* mixed,
                         int n_embd, int hc, bool fused_layer, void* stream) {
    native_gr_pre_gated_multi(xn, gate, mixed, n_embd, hc, 1, fused_layer, stream);
}
void native_gr_pre_gated_multi(const float* xn, float* gate, float* mixed,
                               int n_embd, int hc, int n_tok, bool fused_layer, void* stream) {
    if (n_tok <= 0)
        throw std::invalid_argument("native GR postops require positive n_tok");
    check_shape(n_embd, hc);
    check_pointer(xn); check_pointer(gate); check_pointer(mixed);
    const dim3 grid{blocks(n_embd), unsigned(n_tok), 1u};
    if (fused_layer)
        pre_gated<true><<<grid, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(xn, gate, mixed, n_embd, hc, 1.0f / float(hc));
    else
        pre_gated<false><<<grid, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(xn, gate, mixed, n_embd, hc, 1.0f / float(hc));
    check_launch();
}
bool native_gr_pre_gated_multi_q8(const float* xn, float* gate, float* mixed, void* q8_1,
                                  int n_embd, int hc, int n_tok, bool fused_layer, void* stream) {
    if (n_tok <= 0 || n_embd % 32 != 0) return false;
    check_shape(n_embd, hc);
    check_pointer(xn); check_pointer(gate); check_pointer(mixed); check_pointer(q8_1);
    const dim3 grid{blocks(n_embd), unsigned(n_tok), 1u};
    auto* q8 = static_cast<HcQ81*>(q8_1);
    if (fused_layer)
        pre_gated_q8<true><<<grid, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(xn, gate, mixed, q8, n_embd, hc, 1.0f / float(hc));
    else
        pre_gated_q8<false><<<grid, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(xn, gate, mixed, q8, n_embd, hc, 1.0f / float(hc));
    check_launch();
    return true;
}
void native_gr_post(const float* residual, const float* block_out, const float* inject,
                    float* output, int n_embd, int hc, void* stream) {
    native_gr_post_multi(residual, block_out, inject, output, n_embd, hc, 1, stream);
}
void native_gr_post_multi(const float* residual, const float* block_out, const float* inject,
                          float* output, int n_embd, int hc, int n_tok, void* stream) {
    if (n_tok <= 0)
        throw std::invalid_argument("native GR postops require positive n_tok");
    check_shape(n_embd, hc);
    check_pointer(residual); check_pointer(block_out); check_pointer(inject); check_pointer(output);
    const dim3 grid{blocks(std::size_t(n_embd) * hc), unsigned(n_tok), 1u};
    post<<<grid, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        residual, block_out, inject, output, n_embd, hc, 1.0f / float(hc));
    check_launch();
}
void native_gr_post_multi(const float* residual, const float* block_out, const float* inject, float* output,
                          int n_embd, int hc, int n_tok, long long r_stride, long long b_stride, long long i_stride,
                          void* stream) {
    check_shape(n_embd, hc);
    check_pointer(residual); check_pointer(block_out); check_pointer(inject); check_pointer(output);
    if (n_tok < 1) return;
    post_multi<<<dim3(blocks(std::size_t(n_embd) * hc), unsigned(n_tok)), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        residual, block_out, inject, output, n_embd, hc, 1.0f / float(hc), r_stride, b_stride, i_stride);
    check_launch();
}
} // namespace strata::kernels

namespace strata::kernels {
bool native_gr_post_norm_q8_multi(float* R, const float* block_out, const float* inject, bool apply, const float* gamma,
                                  float* xn, void* q8_1, int n_embd, int hc, int n_tok, float epsilon, void* stream) {
    if (n_embd < 1024 || n_embd % 32 != 0 || hc <= 0 || n_tok <= 0 || !std::isfinite(epsilon) || epsilon < 0.0f) return false;
    check_pointer(R); check_pointer(gamma); check_pointer(xn); check_pointer(q8_1);
    if (apply) { check_pointer(block_out); check_pointer(inject); }
    const dim3 grid{unsigned(hc), unsigned(n_tok), 1u};
    const auto st = static_cast<cudaStream_t>(stream);
    if (apply)
        hc_post_norm_q8<true><<<grid, 1024, 0, st>>>(R, block_out, inject, gamma, xn, static_cast<HcQ81*>(q8_1), n_embd, hc,
                                                     1.0f / float(hc), epsilon);
    else
        hc_post_norm_q8<false><<<grid, 1024, 0, st>>>(R, block_out, inject, gamma, xn, static_cast<HcQ81*>(q8_1), n_embd,
                                                      hc, 1.0f / float(hc), epsilon);
    check_launch();
    return true;
}
bool native_gr_silu_q8(float* lo, void* q8_1, int count, int hc, void* stream) {
    if (count <= 0 || count % 32 != 0 || hc <= 0) return false;
    check_pointer(lo); check_pointer(q8_1);
    hc_silu_q8<<<blocks(count), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(lo, static_cast<HcQ81*>(q8_1), count,
                                                                                  1.0f / float(hc));
    check_launch();
    return true;
}
}  // namespace strata::kernels
