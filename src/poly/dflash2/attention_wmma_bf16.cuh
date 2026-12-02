#pragma once

// Wave/fragment layout adapted from Strata d31256b7, attn_part_wmma_gfx11_kernel.
// Copyright (c) 2026 Niko1221 and the Strata contributors. MIT; see LICENSE.
#include "attention_exact.cuh"
#include "strata/kernels/bf16_bits.hpp"

#include <algorithm>

namespace dflash2::wmma_bf16 {

constexpr int query_count = block * exact_gqa;
constexpr int key_tile = 32, chunk_keys = 256;
constexpr int max_chunks = (window - 1 + block + chunk_keys - 1) / chunk_keys;
constexpr int part_stride = 2 + head_dim;
constexpr int qk_stride = head_dim + 8, pv_stride = key_tile + 8;
static_assert(query_count == 32 && kv_heads == 8 && head_dim == 128);
static_assert(max_chunks <= 32 && chunk_keys % key_tile == 0);
static_assert(max_chunks * kv_heads * query_count * part_stride <= block * q_heads * exact_score_stride);

// Committed K/V are laid out [group][physical ring slot][dimension]. Round once on append;
// the eight ephemeral rows are converted on read and never enter this ring.
__global__ void store_committed(const float* k, const float* v, uint16_t* kr, uint16_t* vr, int rows, int start) {
    using strata::kernels::bf16_from_f32;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * kv_width) return;
    const int row = i / kv_width, group = (i % kv_width) / head_dim, d = i % head_dim;
    const int dst = (group * window + (start + row) % window) * head_dim + d;
    kr[dst] = bf16_from_f32(k[i]);
    vr[dst] = bf16_from_f32(v[i]);
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx11_generic__)
using Bf16Fragment = __bf16 __attribute__((ext_vector_type(16)));
using F32Fragment = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Bf16Fragment load_fragment(const uint16_t* src) {
    struct { uint4 low, high; } bits{
        *reinterpret_cast<const uint4*>(src), *reinterpret_cast<const uint4*>(src + 8)};
    return __builtin_bit_cast(Bf16Fragment, bits);
}

__device__ __forceinline__ F32Fragment mma(Bf16Fragment a, Bf16Fragment b, F32Fragment c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ uint2 load_kv(const uint16_t* ring, const float* noise, int start,
                                        int group, int key, int end, int dim) {
    using strata::kernels::bf16_from_f32;
    if (key >= end) return make_uint2(0, 0);
    if (key < start)
        return *reinterpret_cast<const uint2*>(ring + (group * window + key % window) * head_dim + dim);
    const float4 v = *reinterpret_cast<const float4*>(noise + ((key - start) * kv_heads + group) * head_dim + dim);
    return make_uint2(uint32_t(bf16_from_f32(v.x)) | uint32_t(bf16_from_f32(v.y)) << 16,
                      uint32_t(bf16_from_f32(v.z)) | uint32_t(bf16_from_f32(v.w)) << 16);
}
#endif

__global__ __launch_bounds__(128) void partial_attention(const float* q, const uint16_t* ctx_k,
    const uint16_t* ctx_v, const float* noise_k, const float* noise_v, float* partial, int start, int first_key) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx11_generic__)
    using strata::kernels::bf16_from_f32;
    __shared__ __align__(16) uint16_t qs[query_count][qk_stride];
    __shared__ __align__(16) union {
        uint16_t k[key_tile][qk_stride];
        uint16_t vt[head_dim][pv_stride];
    } kv;
    __shared__ __align__(16) uint16_t probabilities[query_count][pv_stride];
    __shared__ float scores[query_count][key_tile + 1];
    __shared__ float maxima[query_count], sums[query_count], rescale[query_count];

    // Two 16-query waves by two 16-key waves. The second wave coordinate becomes the V tile in PV.
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int lane16 = lane % 16, lane_half = lane / 16;
    const int group = blockIdx.x, chunk = blockIdx.y;
    const int chunk_begin = first_key + chunk * chunk_keys;
    const int end = min(start + block, chunk_begin + chunk_keys);
    const int q_base = (wave / 2) * 16, k_base = (wave % 2) * 16, dim_base = (wave % 2) * 64;
    float* const part = partial + (chunk * kv_heads + group) * query_count * part_stride;

    for (int i = tid; i < query_count * head_dim; i += 128) {
        const int qi = i / head_dim, d = i % head_dim;
        const int q_head = (qi / exact_gqa) * q_heads + group * exact_gqa + qi % exact_gqa;
        qs[qi][d] = bf16_from_f32(q[q_head * head_dim + d]);
    }
    if (tid < query_count) {
        maxima[tid] = -INFINITY;
        sums[tid] = 0.f;
    }
    F32Fragment out[4]{};

    for (int key_base = chunk_begin; key_base < end; key_base += key_tile) {
        #pragma unroll
        for (int i = tid; i < key_tile * (head_dim / 4); i += 128) {
            const int key = i / (head_dim / 4), d = (i % (head_dim / 4)) * 4;
            *reinterpret_cast<uint2*>(&kv.k[key][d]) = load_kv(ctx_k, noise_k, start, group, key_base + key, end, d);
        }
        __syncthreads();

        F32Fragment dot{};
        #pragma unroll
        for (int d = 0; d < head_dim; d += 16) {
            dot = mma(load_fragment(&qs[q_base + lane16][d]), load_fragment(&kv.k[k_base + lane16][d]), dot);
        }
        const int tile_key = k_base + lane16;
        const int absolute_key = key_base + tile_key;
        #pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int qi = q_base + 2 * row + lane_half;
            const int lo = start + qi / exact_gqa - (window - 1);
            const bool visible = absolute_key < end && absolute_key >= lo;
            scores[qi][tile_key] = visible ? dot[row] * 0.0883883476483f : -INFINITY;
        }
        __syncthreads();

        // Four lanes per query. Keep the online denominator in FP32 and round only the PV input.
        {
            const int qi = tid / 4, sub = tid % 4, offset = sub * 8;
            float v[8], tile_max = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = scores[qi][offset + i];
                tile_max = fmaxf(tile_max, v[i]);
            }
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 1, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 2, 32));
            const float owned_max = sub == 0 ? maxima[qi] : 0.f;
            const float old_max = __shfl(owned_max, lane - sub, 32);
            const float new_max = fmaxf(old_max, tile_max);
            const float factor = old_max == -INFINITY ? 0.f : expf(old_max - new_max);
            float tile_sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = v[i] == -INFINITY ? 0.f : expf(v[i] - new_max);
                probabilities[qi][offset + i] = bf16_from_f32(p);
                tile_sum += p;
            }
            tile_sum += __shfl_xor(tile_sum, 1, 32);
            tile_sum += __shfl_xor(tile_sum, 2, 32);
            if (sub == 0) {
                maxima[qi] = new_max;
                sums[qi] = fmaf(sums[qi], factor, tile_sum);
                rescale[qi] = factor;
            }
        }

        // The last barrier made K storage available; transpose V into it alongside softmax.
        #pragma unroll
        for (int i = tid; i < key_tile * (head_dim / 4); i += 128) {
            const int key = i / (head_dim / 4), d = (i % (head_dim / 4)) * 4;
            const uint2 v = load_kv(ctx_v, noise_v, start, group, key_base + key, end, d);
            kv.vt[d + 0][key] = uint16_t(v.x);
            kv.vt[d + 1][key] = uint16_t(v.x >> 16);
            kv.vt[d + 2][key] = uint16_t(v.y);
            kv.vt[d + 3][key] = uint16_t(v.y >> 16);
        }
        __syncthreads();

        const Bf16Fragment p0 = load_fragment(&probabilities[q_base + lane16][0]);
        const Bf16Fragment p1 = load_fragment(&probabilities[q_base + lane16][16]);
        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            #pragma unroll
            for (int row = 0; row < 8; ++row)
                out[dc][row] *= rescale[q_base + 2 * row + lane_half];
            const int d = dim_base + dc * 16 + lane16;
            out[dc] = mma(p0, load_fragment(&kv.vt[d][0]), out[dc]);
            out[dc] = mma(p1, load_fragment(&kv.vt[d][16]), out[dc]);
        }
        __syncthreads();
    }

    if (tid < query_count) {
        part[tid * part_stride] = maxima[tid];
        part[tid * part_stride + 1] = sums[tid];
    }
    #pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
        const int d = dim_base + dc * 16 + lane16;
        #pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int qi = q_base + 2 * row + lane_half;
            part[qi * part_stride + 2 + d] = out[dc][row];
        }
    }
#else
    (void)q; (void)ctx_k; (void)ctx_v; (void)noise_k; (void)noise_v;
    (void)partial; (void)start; (void)first_key;
    __builtin_trap(); // Host dispatch only admits RDNA3 devices.
#endif
}

__global__ __launch_bounds__(128) void merge_attention(const float* partial, float* output, int chunks) {
    constexpr int chunk_stride = kv_heads * query_count * part_stride;
    __shared__ float weights[max_chunks], inv_sum;
    const int query = blockIdx.x / q_heads, q_head = blockIdx.x % q_heads;
    const int group = q_head / exact_gqa, qi = query * exact_gqa + q_head % exact_gqa;
    const int dim = threadIdx.x;
    partial += (group * query_count + qi) * part_stride;

    if (dim < 32) {
        const float local_max = dim < chunks ? partial[dim * chunk_stride] : -INFINITY;
        float common = local_max;
        for (int d = 16; d; d >>= 1) common = fmaxf(common, __shfl_xor(common, d, 32));
        const float w = local_max == -INFINITY ? 0.f : expf(local_max - common);
        if (dim < chunks) weights[dim] = w;
        const float denom = wave_sum(dim < chunks ? w * partial[dim * chunk_stride + 1] : 0.f);
        if (dim == 0) inv_sum = denom > 0.f ? 1.f / denom : 0.f;
    }
    __syncthreads();

    float value = 0.f;
    for (int i = 0; i < chunks; ++i)
        value = fmaf(weights[i], partial[i * chunk_stride + 2 + dim], value);
    output[blockIdx.x * head_dim + dim] = value * inv_sum;
}

inline void attend(const float* q, const uint16_t* ctx_k, const uint16_t* ctx_v,
                   const float* noise_k, const float* noise_v, float* scratch, float* output,
                   int start, int first_valid, hipStream_t stream) {
    // The per-query mask shifts the lower bound inside this common span. This starting bound
    // also keeps the kernel from reading stale ring slots during a partial rebuild after reset.
    const int first_key = std::max(first_valid, start - (window - 1));
    const int chunks = (start + block - first_key + chunk_keys - 1) / chunk_keys;
    partial_attention<<<dim3(kv_heads, chunks), 128, 0, stream>>>(
        q, ctx_k, ctx_v, noise_k, noise_v, scratch, start, first_key);
    merge_attention<<<block * q_heads, 128, 0, stream>>>(scratch, output, chunks);
}

} // namespace dflash2::wmma_bf16
