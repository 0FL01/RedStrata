// Inkling-2-Mini's loop visits, short convolutions and relative attention. The GGUF has 24 sets of weights;
// the three core traversals reuse those weights and expert slots, not the sequence state.
#include "inkling2.hpp"

#include "inkling_attend.hpp"
#include "inkling_attend_lean.hpp"
#include "inkling_dspark.hpp"
#include "inkling_kv_policy.hpp"
#include "inkling_v4_refit.hpp"
#include "runtime.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <type_traits>
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace strata::poly {
namespace {

constexpr int kThreads = 128;
constexpr int kRowWidth = 2304;   // Inkling2::kWidth, for the kernels that keep a whole row in registers
constexpr int kKvWidth = 1024;    // Inkling2::kKey
constexpr int kValueTile = 128;
int div_up(int a, int b) { return (a + b - 1) / b; }

static_assert(sizeof(uint4) == inkling::kSwaCopyAlign && alignof(uint4) <= inkling::kSwaCopyAlign);
struct SwaCopyPlanes {
    uint4* ring[4];
    uint4* stage[4];
    int stride[4];   // vectors per row
};

template <bool Gather>
__global__ void swa_tail_copy(SwaCopyPlanes p, int ring, int ring_head, int stage_head, int rows) {
    const int j = blockIdx.y, stride = p.stride[j], i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!stride || i >= rows * stride) return;   // FP16 has no scale planes
    const int row = i / stride;
    int slot = ring_head + row;
    if (slot >= ring) slot -= ring;   // at most one ring, in either direction
    const int in_ring = slot * stride + i - row * stride, in_stage = stage_head * stride + i;
    if constexpr (Gather) p.stage[j][in_stage] = p.ring[j][in_ring];
    else p.ring[j][in_ring] = p.stage[j][in_stage];
}

// LoopCD-Logits (Inkling2::guide_logits()): a block a row.  Adaptive: the top two probabilities of softmax(z) from
// one pass of (largest, second largest counting ties, sum of exp(z - largest)), w = omega (1 - (p1 - p2)); then
// z + w (z - z_ref) in place, FP32.  Tokens from `keep` on (the control tokens) keep z when keep < vocab.
constexpr int kGuideThreads = 1024;
struct Top2 {
    float m1, m2, s;
};
__device__ inline Top2 top2_merge(Top2 a, Top2 b) {
    Top2 r;
    r.m1 = fmaxf(a.m1, b.m1);
    r.m2 = fmaxf(fminf(a.m1, b.m1), fmaxf(a.m2, b.m2));
    r.s = (a.s > 0.f ? a.s * expf(a.m1 - r.m1) : 0.f) + (b.s > 0.f ? b.s * expf(b.m1 - r.m1) : 0.f);
    return r;
}
__global__ void __launch_bounds__(kGuideThreads) loop_guide_kernel(const float* z, const float* zr, float* out,
                                                                  int vocab, int keep, float omega, int adaptive,
                                                                  float* w_out, uint32_t skip = 0) {
    const float* row = z + (size_t) blockIdx.x * vocab;
    const float* ref = zr ? zr + (size_t) blockIdx.x * vocab : nullptr;   // null: sharpen, z + w z
    float* dst = out + (size_t) blockIdx.x * vocab;
    __shared__ Top2 part[kGuideThreads];
    __shared__ float w_row;
    if (adaptive) {
        Top2 t{-INFINITY, -INFINITY, 0.f};
        for (int i = threadIdx.x; i < vocab; i += kGuideThreads) {
            const float x = row[i];
            if (x > t.m1) {
                t.s = t.s * expf(t.m1 - x) + 1.f;
                t.m2 = t.m1;
                t.m1 = x;
            } else {
                t.s += expf(x - t.m1);
                t.m2 = fmaxf(t.m2, x);
            }
        }
        part[threadIdx.x] = t;
        __syncthreads();
        for (int half = kGuideThreads / 2; half > 0; half /= 2) {
            if (threadIdx.x < half) part[threadIdx.x] = top2_merge(part[threadIdx.x], part[threadIdx.x + half]);
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const Top2 r = part[0];
            const float margin = (1.f - expf(r.m2 - r.m1)) / r.s;   // p1 - p2
            w_row = omega * (1.f - margin);
            if (w_out) w_out[blockIdx.x] = w_row;
        }
        __syncthreads();
    } else if (threadIdx.x == 0) {
        w_row = omega;
        if (w_out) w_out[blockIdx.x] = omega;
    }
    __syncthreads();
    const float w = skip >> blockIdx.x & 1u ? 0.f : w_row;
    const int stop = keep < vocab ? keep : vocab;
    for (int i = threadIdx.x; i < stop; i += kGuideThreads) dst[i] = fmaf(w, row[i] - (ref ? ref[i] : 0.f), row[i]);
    if (dst != row)
        for (int i = stop + threadIdx.x; i < vocab; i += kGuideThreads) dst[i] = row[i];
}
// LoopCD-Hidden: s + w (s - s_ref), in place.
__global__ void loop_extrapolate_kernel(float* s, const float* ref, float w, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) s[i] = fmaf(w, s[i] - ref[i], s[i]);
}

constexpr int kCaptureRows = 128, kImportRows = 1024;
constexpr size_t kScaleBytes = inkling::kKvScales * sizeof(uint16_t);

bool kv_switch(const char* name) {
    const char* p = std::getenv(name);
    if (!p || std::strcmp(p, "0") == 0) return false;
    if (std::strcmp(p, "1") == 0) return true;
    throw std::invalid_argument(std::string(name) + " expects 0 or 1");
}

template <bool Maximum> __device__ float wave_reduce(float x) {
    for (int d = 16; d > 0; d /= 2) {
        const float y = __shfl_down(x, d, 32);
        if constexpr (Maximum) x = fmaxf(x, y);
        else x += y;
    }
    return x;
}

template <bool Maximum = false> __device__ float block_reduce(float x, float* waves) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
    x = wave_reduce<Maximum>(x);
    if (lane == 0) waves[wave] = x;
    __syncthreads();
    if (wave == 0) {
        x = lane < kThreads / 32 ? waves[lane] : Maximum ? -INFINITY : 0.f;
        x = wave_reduce<Maximum>(x);
        if (lane == 0) waves[0] = x;
    }
    __syncthreads();
    const float result = waves[0];
    __syncthreads();
    return result;
}

struct MixInputs { const float* x[5]; };

// A depth query attends all finished blocks and the current partial block. RMS-normalized states are values too.
// Each input's two sums take the same per-thread order and the same reduction tree as one block_reduce() each, but
// a thread loads its 18 values of every input at once and all ten sums go up the tree together: a single block (one
// token) waits for memory once, not 36 times. The products are fused as the compiler fuses them in the per-element
// loops (explicitly: with five inputs in registers it would not).
__device__ __forceinline__ void mix_row(const MixInputs& in, int count, const float* query, float* out, size_t row) {
    constexpr int kMost = 5, kWaves = kThreads / 32, kPer = kRowWidth / kThreads;
    static_assert(kRowWidth % kThreads == 0, "a row is whole loads of the block");
    __shared__ float waves[2 * kMost][kWaves];
    float x[kMost][kPer], q[kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k) q[k] = query[threadIdx.x + k * kThreads];
#pragma unroll
    for (int j = 0; j < kMost; ++j)
        if (j < count)
#pragma unroll
            for (int k = 0; k < kPer; ++k) x[j][k] = in.x[j][row + threadIdx.x + k * kThreads];
    const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        if (j >= count) break;
        float ss = 0.f, dot = 0.f;
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            ss = __fmaf_rn(x[j][k], x[j][k], ss);
            dot = __fmaf_rn(x[j][k], q[k], dot);
        }
        ss = wave_reduce<false>(ss);
        dot = wave_reduce<false>(dot);
        if (lane == 0) {
            waves[2 * j][wave] = ss;
            waves[2 * j + 1][wave] = dot;
        }
    }
    __syncthreads();
    if (wave == 0)
#pragma unroll
        for (int v = 0; v < 2 * kMost; ++v) {
            if (v >= 2 * count) break;
            const float y = wave_reduce<false>(lane < kWaves ? waves[v][lane] : 0.f);
            if (lane == 0) waves[v][0] = y;
        }
    __syncthreads();
    float scale[kMost], w[kMost], top = -INFINITY;
#pragma unroll
    for (int j = 0; j < kMost; ++j)
        if (j < count) {
            scale[j] = rsqrtf(waves[2 * j][0] / kRowWidth + 1.e-6f);
            w[j] = waves[2 * j + 1][0] * scale[j] * rsqrtf((float) kRowWidth);
            top = fmaxf(top, w[j]);
        }
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kMost; ++j)
        if (j < count) sum += (w[j] = expf(w[j] - top));
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        float val = 0.f;
#pragma unroll
        for (int j = 0; j < kMost; ++j)
            if (j < count) val = __fmaf_rn(w[j] * scale[j], x[j][k], val);
        out[row + threadIdx.x + k * kThreads] = val / sum;
    }
}

__global__ void mix_kernel(MixInputs in, int count, const float* query, float* out) {
    mix_row(in, count, query, out, (size_t) blockIdx.x * kRowWidth);
}

// A visit's streams (Inkling2::heads()): stream blockIdx.y's query and output, each row as mix_kernel's.
struct Streams3 {
    const float* query[3];
    float* out[3];
};
__global__ void mix3_kernel(MixInputs in, int count, Streams3 s) {
    mix_row(in, count, s.query[blockIdx.y], s.out[blockIdx.y], (size_t) blockIdx.x * kRowWidth);
}

__global__ void control_kernel(float* cur, const float* msg, const float* gain, const float* forget, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) cur[i] = (1.f - tanhf(forget[i])) * cur[i] + tanhf(gain[i]) * msg[i];
}

// One thread owns one channel and keeps its raw input history across the chunk. In GGUF the static taps
// run oldest to newest; the input-dependent taps of each KV head start with the current token.
// With `snap`, a window's (Engine::window()): the state after each of its tokens but the last as well, token t's
// `stride` floats after token t - 1's, at the place the state has in state_ (Engine::keep() puts one back).
__device__ __forceinline__ void conv_channel(float* x, float* state, const float* w, const float* dynamic, int width,
                                             int n, int i, float* snap = nullptr, size_t stride = 0) {
    float* h = state + 3 * i;
    float a = h[0], b = h[1], c = h[2];
    w += 4 * i;
    const float scale = dynamic ? 1.f / 3.f : 0.4472135954999579f;
    for (int t = 0; t < n; ++t) {
        const size_t at = (size_t) t * width + i;
        const float d = x[at];
        float s = a * w[0] + b * w[1] + c * w[2] + d * w[3];
        if (dynamic) {
            const float* p = dynamic + 4 * (t * (width / 128) + i / 128);
            s += d * p[0] + c * p[1] + b * p[2] + a * p[3];
        }
        x[at] = (d + s) * scale;
        a = b;
        b = c;
        c = d;
        if (snap && t + 1 < n) {
            float* k = snap + (size_t) t * stride + 3 * i;
            k[0] = a;
            k[1] = b;
            k[2] = c;
        }
    }
    h[0] = a;
    h[1] = b;
    h[2] = c;
}

__global__ void conv_kernel(float* x, float* state, const float* w, const float* dynamic, int width, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) conv_channel(x, state, w, dynamic, width, n, i);
}

// The decode switch's launches that each do what two to four of the ones above do, with the same sums.
struct Conv {
    float* x;
    float* state;
    const float* w;
    const float* dynamic;
    float* snap = nullptr;   // conv_channel()'s
};
// K's and V's convolutions (kKey channels each) in one launch.
__global__ void conv2_kernel(Conv k, Conv v, int width, int n, size_t stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool second = i >= width;
    if (second) i -= width;
    if (i >= width) return;
    const Conv& c = second ? v : k;
    conv_channel(c.x, c.state, c.w, c.dynamic, width, n, i, c.snap, stride);
}

// A static convolution of x (plus `add`, the CPU experts' sum, when there is one) added to the residual r, as
// axpy(add, 1, x), conv() and axpy(x, 1, r) do. With `depth`, a block of layers starts: depth takes r and r takes x,
// as axpy(r, 1, depth) and axpy(x, 1, r) without adding do. With `moe`, the routed experts' rows in the router's
// order (STRATA_INKLING_TAIL_MOE, one token's: n == 1) are the x itself, as the add_scaled() chain wrote it into fo_:
// the same sums, one launch less.
__global__ void conv_add_kernel(float* x, const float* add, float* state, const float* w, float* r, float* depth,
                                int width, int n, bool clean, TailSum moe, float* snap = nullptr, size_t stride = 0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    if (moe.n)
        for (int t = 0; t < n; ++t) {
            const size_t at = (size_t) t * width + i;
            // fo_ was 0 where add_scaled() started (moe_shared()), so this chain is its sums bit for bit
            float v = 0.f;
            for (int k = 0; k < moe.n; ++k) v = v + moe.x[k][at] * moe.w[k];
            x[at] = v;
        }
    if (add)
        for (int t = 0; t < n; ++t) x[(size_t) t * width + i] = x[(size_t) t * width + i] + add[(size_t) t * width + i];
    conv_channel(x, state, w, nullptr, width, n, i, snap, stride);
    for (int t = 0; t < n; ++t) {
        const size_t at = (size_t) t * width + i;
        if (depth) {
            depth[at] = r[at];
            r[at] = x[at];
        } else r[at] = r[at] + x[at];
        if (clean) x[at] = 0.f;   // fo_: the next layer's experts add into it (moe_shared())
    }
}

// A prompt batch's convolution in spans of kConvSpan tokens, a thread a channel and span: conv_halo_kernel keeps the
// three raw inputs before each span (the state's before the first) and conv_span_kernel computes each span as
// conv_kernel does, with the same sums, so the results are conv_kernel's bit for bit.
constexpr int kConvSpan = 64;
__global__ void conv_halo_kernel(const float* x, const float* state, float* halo, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, span = blockIdx.y;
    if (i >= width) return;
    float* to = halo + ((size_t) span * width + i) * 3;
    for (int j = 0; j < 3; ++j) {
        const int t = span * kConvSpan - 3 + j;
        to[j] = t >= 0 ? x[(size_t) t * width + i] : state[3 * i + 3 + t];
    }
}

__global__ void conv_span_kernel(float* x, float* state, const float* halo, const float* w, const float* dynamic,
                                 int width, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, span = blockIdx.y;
    if (i >= width) return;
    const float* from = halo + ((size_t) span * width + i) * 3;
    float a = from[0], b = from[1], c = from[2];
    w += 4 * i;
    const float scale = dynamic ? 1.f / 3.f : 0.4472135954999579f;
    const int first = span * kConvSpan, end = min(n, first + kConvSpan);
    for (int t = first; t < end; ++t) {
        const size_t at = (size_t) t * width + i;
        const float d = x[at];
        float s = a * w[0] + b * w[1] + c * w[2] + d * w[3];
        if (dynamic) {
            const float* p = dynamic + 4 * (t * (width / 128) + i / 128);
            s += d * p[0] + c * p[1] + b * p[2] + a * p[3];
        }
        x[at] = (d + s) * scale;
        a = b;
        b = c;
        c = d;
    }
    if (end == n) {
        float* h = state + 3 * i;
        h[0] = a;
        h[1] = b;
        h[2] = c;
    }
}

__device__ __forceinline__ void head_norm(float* x, const float* w, int width, int heads, float clip, float eps,
                                          int64_t pos, int floor, float alpha, int head, int row, float* waves) {
    const int i = threadIdx.x;
    float* dest = x + ((size_t) row * heads + head) * width;
    const float v = i < width ? dest[i] * (w ? w[head * width + i] : 1.f) : 0.f;
    const float ss = block_reduce(v * v, waves);
    const float s = clip > 0.f ? fminf(1.f, clip / (sqrtf(ss) + 1.e-6f)) : rsqrtf(ss / width + eps);
    const float tau = floor > 0 ? 1.f + alpha * logf(fmaxf(1.f, float(pos + row + 1) / floor)) : 1.f;
    if (i < width) dest[i] = v * s * tau;
}

__global__ void head_norm_kernel(float* x, const float* w, int width, int heads, float clip, float eps,
                                 int64_t pos, int floor, float alpha) {
    __shared__ float waves[kThreads / 32];
    head_norm(x, w, width, heads, clip, eps, pos, floor, alpha, blockIdx.x, blockIdx.y, waves);
}

// Q's, K's, V's and the relative terms' norms in one launch, a block a head as head_norm_kernel.
struct HeadNorm {
    float* x;
    const float* w;
    int width, heads;
    float clip;
    int floor;
};
struct HeadNorms { HeadNorm s[4]; };
__global__ void head_norms_kernel(HeadNorms h, float eps, int64_t pos, float alpha) {
    __shared__ float waves[kThreads / 32];
    int head = blockIdx.x, j = 0;
    while (j < 3 && head >= h.s[j].heads) head -= h.s[j++].heads;
    const HeadNorm& s = h.s[j];
    head_norm(s.x, s.w, s.width, s.heads, s.clip, eps, pos, s.floor, alpha, head, blockIdx.y, waves);
}

// One decode row's conv2_kernel, head_norms_kernel and store2_q8_kernel in one launch, a block a head as
// head_norms_kernel: a K or V head's block first convolves its channels (a thread a channel, as conv2_kernel), then
// norms the head, then each wave writes its 32 values' Q8_0 block as store2_q8_kernel does (the block's maximum by
// shuffles: the same maximum, so the same scale and codes).  The normed K and V stay in k and v as well.
struct KvStore {
    int8_t *kc, *vc;
    __half *ks, *vs;
    int64_t at;     // the row's place in the K cache and in an ordinary V cache
    int64_t vat = -1;   // a separate Q8 V hot ring, when set
};
template <bool V4 = false>
__global__ void heads_kv_kernel(Conv k, Conv v, HeadNorms h, KvStore c, float eps, int64_t pos, float alpha,
                                size_t stride) {
    __shared__ float waves[kThreads / 32];
    int head = blockIdx.x, j = 0;
    while (j < 3 && head >= h.s[j].heads) head -= h.s[j++].heads;
    static_assert(kThreads == 128, "a thread a value of a 128-wide K or V head");
    const int i = head * kThreads + threadIdx.x;
    if (j == 1 || j == 2) {
        const Conv& cv = j == 2 ? v : k;
        conv_channel(cv.x, cv.state, cv.w, cv.dynamic, kKvWidth, 1, i, cv.snap, stride);
    }
    const HeadNorm& s = h.s[j];
    head_norm(s.x, s.w, s.width, s.heads, s.clip, eps, pos, s.floor, alpha, head, 0, waves);
    if (j != 1 && j != 2) return;
    const float x = s.x[i];
    float amax = fmaxf(0.f, fabsf(x));   // store2_q8_kernel's maximum starts at 0: a NaN does not count
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const float id = d > 0.f ? 1.0f / d : 0.0f;
    constexpr int nb = kKvWidth / 32;
    const size_t at = V4 && j == 2 ? c.vat : c.at;
    if (threadIdx.x % 32 == 0) (j == 2 ? c.vs : c.ks)[at * nb + i / 32] = __float2half(d);
    float q = rintf(x * id);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    (j == 2 ? c.vc : c.kc)[at * kKvWidth + i] = (int8_t) q;
}

// K and V into their Q8_0 caches in one launch, as store_q8_kernel writes them, a row at (pos + row) % ring (or
// pos + row in a full layer's cache).
__global__ void store2_q8_kernel(const float* k, const float* v, int8_t* kc, __half* ks, int8_t* vc, __half* vs,
                                 int64_t pos, int ring, int rows) {
    constexpr int nb = kKvWidth / 32;
    int gb = blockIdx.x * blockDim.x + threadIdx.x;
    if (gb >= 2 * nb * rows) return;
    const bool second = gb >= nb * rows;
    if (second) gb -= nb * rows;
    const int row = gb / nb, blk = gb % nb;
    const int64_t at = ring ? (pos + row) % ring : pos + row;
    const float* xr = (second ? v : k) + (size_t) row * kKvWidth + blk * 32;
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
    const float d = amax / 127.0f;
    const float id = d > 0.f ? 1.0f / d : 0.0f;
    (second ? vs : ks)[(size_t) at * nb + blk] = __float2half(d);
    int8_t* cr = (second ? vc : kc) + (size_t) at * kKvWidth + blk * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float q = rintf(xr[j] * id);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        cr[j] = (int8_t) q;
    }
}

// A loop stream's control (Inkling2::control) in three launches instead of seven, the first: the message as
// mix_kernel mixes the banks, and the RMS norms of the stream and the message side by side in pair.
__device__ __forceinline__ void control_in_row(const float* bank0, const float* bank1, const float* query,
                                               const float* in, float* msg, float* pair, size_t row) {
    constexpr int kPer = kRowWidth / kThreads, kWaves = kThreads / 32;
    __shared__ float waves[6][kWaves];
    float b0[kPer], b1[kPer], x[kPer], q[kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = threadIdx.x + k * kThreads;
        q[k] = query[i];
        b0[k] = bank0[row + i];
        b1[k] = bank1[row + i];
        x[k] = in[row + i];
    }
    float sums[6] = {};   // the banks' squares and products with the query, the stream's squares, the message's
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        sums[0] = __fmaf_rn(b0[k], b0[k], sums[0]);
        sums[1] = __fmaf_rn(b0[k], q[k], sums[1]);
        sums[2] = __fmaf_rn(b1[k], b1[k], sums[2]);
        sums[3] = __fmaf_rn(b1[k], q[k], sums[3]);
        sums[4] += x[k] * x[k];
    }
    const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
    const auto reduce = [&](int first, int count) {
        for (int j = first; j < first + count; ++j) {
            const float y = wave_reduce<false>(sums[j]);
            if (lane == 0) waves[j][wave] = y;
        }
        __syncthreads();
        if (wave == 0)
            for (int j = first; j < first + count; ++j) {
                const float y = wave_reduce<false>(lane < kWaves ? waves[j][lane] : 0.f);
                if (lane == 0) waves[j][0] = y;
            }
        __syncthreads();
        for (int j = first; j < first + count; ++j) sums[j] = waves[j][0];
    };
    reduce(0, 5);
    const float s0 = rsqrtf(sums[0] / kRowWidth + 1.e-6f), s1 = rsqrtf(sums[2] / kRowWidth + 1.e-6f);
    float w0 = sums[1] * s0 * rsqrtf((float) kRowWidth), w1 = sums[3] * s1 * rsqrtf((float) kRowWidth);
    const float top = fmaxf(w0, w1);
    w0 = expf(w0 - top);
    w1 = expf(w1 - top);
    const float sum = w0 + w1;
    float m[kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        float val = __fmaf_rn(w0 * s0, b0[k], 0.f);
        val = __fmaf_rn(w1 * s1, b1[k], val);
        m[k] = val / sum;
        msg[row + threadIdx.x + k * kThreads] = m[k];
        sums[5] += m[k] * m[k];
    }
    __syncthreads();
    reduce(5, 1);
    const float sx = 1.0f / sqrtf(sums[4] / float(kRowWidth) + 1.e-6f), sm = 1.0f / sqrtf(sums[5] / float(kRowWidth) + 1.e-6f);
    float* out = pair + 2 * row;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = threadIdx.x + k * kThreads;
        out[i] = x[k] * sx;
        out[kRowWidth + i] = m[k] * sm;
    }
}

__global__ void control_in_kernel(const float* bank0, const float* bank1, const float* query, const float* in,
                                  float* msg, float* pair) {
    control_in_row(bank0, bank1, query, in, msg, pair, (size_t) blockIdx.x * kRowWidth);
}

// The streams' control (Inkling2::heads()): stream blockIdx.y's, each row as the one-stream kernels'.
struct Control3 {
    const float* query[3];
    float* cur[3];
    float* msg[3];
    float* pair[3];
    const float* gain[3];
    const float* forget[3];
    const float* rank[3];
    const uint16_t* gain_h[3];     // instead of gain/forget: BF16-exact halves (STRATA_PHOENIX_BF16_EXACT)
    const uint16_t* forget_h[3];
};
__global__ void control_in3_kernel(const float* bank0, const float* bank1, Control3 c) {
    const int s = blockIdx.y;
    control_in_row(bank0, bank1, c.query[s], c.cur[s], c.msg[s], c.pair[s], (size_t) blockIdx.x * kRowWidth);
}

// Four weights: floats, or the upper halves of BF16-exact floats (STRATA_PHOENIX_BF16_EXACT), the same values.
__device__ __forceinline__ float4 ctl4(const float* p, int i) { return reinterpret_cast<const float4*>(p)[i]; }
__device__ __forceinline__ float4 ctl4(const uint16_t* p, int i) {
    const uint2 h = reinterpret_cast<const uint2*>(p)[i];
    return make_float4(__uint_as_float(h.x << 16), __uint_as_float(h.x & 0xffff0000u), __uint_as_float(h.y << 16),
                       __uint_as_float(h.y & 0xffff0000u));
}

// The third: the gain and the forget gate of each value from the rank, eight lanes an output, applied to the stream.
template <typename W>
__device__ __forceinline__ void control_out_body(const W* gain, const W* forget, const float* rank,
                                                 const float* msg, float* cur, int ranks) {
    const int lane = threadIdx.x % 8, o = blockIdx.x * 32 + threadIdx.x / 8, t = blockIdx.y;
    const W* g = gain + (size_t) o * ranks;
    const W* f = forget + (size_t) o * ranks;
    const float4* r = reinterpret_cast<const float4*>(rank + (size_t) t * ranks);
    float ga = 0.f, fa = 0.f;
    for (int i = lane; i < ranks / 4; i += 8) {
        const float4 a = ctl4(g, i), b = ctl4(f, i), x = r[i];
        ga += a.x * x.x + a.y * x.y + a.z * x.z + a.w * x.w;
        fa += b.x * x.x + b.y * x.y + b.z * x.z + b.w * x.w;
    }
#pragma unroll
    for (int d = 4; d > 0; d /= 2) {
        ga += __shfl_xor(ga, d, 32);
        fa += __shfl_xor(fa, d, 32);
    }
    if (lane == 0) {
        const size_t at = (size_t) t * kRowWidth + o;
        cur[at] = (1.f - tanhf(fa)) * cur[at] + tanhf(ga) * msg[at];
    }
}

template <typename W>
__global__ void __launch_bounds__(256) control_out_kernel(const W* gain, const W* forget, const float* rank,
                                                          const float* msg, float* cur, int ranks) {
    control_out_body<W>(gain, forget, rank, msg, cur, ranks);
}

template <typename W>
__global__ void __launch_bounds__(256) control_out3_kernel(Control3 c, int ranks) {
    const int s = blockIdx.z;
    if constexpr (std::is_same_v<W, float>) control_out_body<W>(c.gain[s], c.forget[s], c.rank[s], c.msg[s], c.cur[s], ranks);
    else control_out_body<W>(c.gain_h[s], c.forget_h[s], c.rank[s], c.msg[s], c.cur[s], ranks);
}

}  // namespace

Inkling2::~Inkling2() {
    if (phoenix_trim_headroom_)
        std::fprintf(stderr, "strata-poly: STRATA_PHOENIX_TRIM_HEADROOM=1 deferred %llu clean expert trims\n",
                     (unsigned long long) phoenix_deferred_trims_);
    // Report actual hits once, on normal shutdown. No log or device synchronization in the visit loop.
    if (suffix_h2_)
        std::fprintf(stderr, "SUFFIX_H2 calls=%lld rows=%lld first_pos=%lld first_rows=%d last_pos=%lld last_rows=%d\n",
                     (long long) suffix_h2_calls_, (long long) suffix_h2_rows_, (long long) suffix_h2_first_pos_,
                     suffix_h2_first_rows_, (long long) suffix_h2_last_pos_, suffix_h2_last_rows_);
}

void Inkling2::load_geometry() {
    int device = 0;
    cudaDeviceProp p{};
    ck(cudaGetDevice(&device), "Inkling device");
    ck(cudaGetDeviceProperties(&p, device), "Inkling device properties");
    const bool rdna2 = kernels::gfx_arch_is_rdna2(p.gcnArchName);
    const bool rdna3 = p.warpSize == 32 && kernels::gfx_arch_is_rdna3(p.gcnArchName);
    if (!rdna2 && !rdna3)
        throw std::runtime_error("Inkling-2-Mini requires a wave32 HIP RDNA2 or RDNA3 card");
    const auto enabled = [](const char* name) {
        const char* value = std::getenv(name);
        return value && std::strcmp(value, "1") == 0;
    };
    // The full-batch global H2 workspace tradeoff was measured only on the 12-CU Phoenix APU.
    h2_prestage_ = kernels::gfx_arch_is(p.gcnArchName, "gfx1103") && enabled("STRATA_RDNA3_H2_PRESTAGE") &&
                   enabled("STRATA_INKLING_FLASH_H2") && enabled("STRATA_INKLING_LANE_PROB");
    const char* exact = std::getenv("STRATA_RDNA3_EXACT_MULTI");
    const char* mmvq = std::getenv("STRATA_RDNA3_MMVQ");
    rdna3_exact_multi_ = rdna3 && exact && std::strcmp(exact, "1") == 0 && !(mmvq && std::strcmp(mmvq, "0") == 0);
    // Measured on 12-CU Phoenix (HIP reports six WGPs). Neither slot variant changes routing.
    const bool phoenix = rdna3 && kernels::gfx_arch_is(p.gcnArchName, "gfx1103") && p.multiProcessorCount == 6;
    phoenix_micro_moe_ = phoenix && enabled("STRATA_PHOENIX_MICRO_MOE");
    phoenix_pair_w1_ = phoenix && enabled("STRATA_PHOENIX_PAIR_W1");
#ifdef __linux__
    phoenix_trim_headroom_ = phoenix && enabled("STRATA_PHOENIX_TRIM_HEADROOM");
    // Measured on Phoenix (ROCm 7.13 and 10.2): hipMemGetInfo counts unmapped and released VMM pages as free at once,
    // so the wait for returned VRAM must start from a reading taken before the unmaps.
    phoenix_unmap_base_ = phoenix && enabled("STRATA_PHOENIX_UNMAP_BASE");
#endif
    if (const char* fit = std::getenv("STRATA_INKLING_FIT_STAGE")) fit_stage_ = std::strcmp(fit, "1") == 0;
    if (const char* lease = std::getenv("STRATA_INKLING_DECODE_STAGE")) decode_stage_ = std::strcmp(lease, "1") == 0;
    const char* scratch_alias = std::getenv("STRATA_INKLING_SCRATCH_ALIAS");
    inkling_scratch_alias_ = scratch_alias && std::strcmp(scratch_alias, "1") == 0;
    if (opt_.batch || !opt_.layer_split.empty() || opt_.tail_skip || opt_.skip_weight > 0.f)
        throw std::runtime_error("Inkling-2-Mini requires one sequence and one card, without expert skipping");
    // STRATA_INKLING_COLD_SKIP: tiers separated by ';', each share=F,visits=A-B[:C-D][,host=N][,max=N][,cap=F]
    // [,heavy=H,heavymax=K] (host 2, max 1 and cap 1 unless given; heavymax with H or more on the CPU; a later tier's visits override an earlier one's), plus
    // shadow=1 in any tier.  On those logical visits a serial step leaves out its weakest experts outside VRAM
    // (Engine::moe()).
    if (const char* spec = std::getenv("STRATA_INKLING_COLD_SKIP"); spec && *spec && std::strcmp(spec, "0") != 0) {
        ColdSkip c;
        const auto bad = [](const std::string& why) {
            return std::runtime_error("STRATA_INKLING_COLD_SKIP: " + why);
        };
        const auto whole_int = [&](const std::string& t) {
            size_t used = 0;
            int v = 0;
            try { v = std::stoi(t, &used); } catch (const std::exception&) { used = 0; }
            if (t.empty() || used != t.size()) throw bad("not an integer: " + t);
            return v;
        };
        const auto whole_float = [&](const std::string& t) {
            size_t used = 0;
            float v = 0.f;
            try { v = std::stof(t, &used); } catch (const std::exception&) { used = 0; }
            if (t.empty() || used != t.size()) throw bad("not a number: " + t);
            return v;
        };
        const auto split = [](const std::string& t, char sep) {
            std::vector<std::string> out;
            for (size_t at = 0; at <= t.size();) {
                size_t end = t.find(sep, at);
                if (end == std::string::npos) end = t.size();
                if (end > at) out.push_back(t.substr(at, end - at));
                at = end + 1;
            }
            return out;
        };
        for (const std::string& tier : split(spec, ';')) {
            float share = 0.f, cap = 1.f;
            int host = 2, most = 1, heavy = 0, heavy_max = 0;
            uint64_t visits = 0;
            for (const std::string& item : split(tier, ',')) {
                const size_t eq = item.find('=');
                if (eq == std::string::npos || eq + 1 == item.size()) throw bad("expected key=value, got " + item);
                const std::string key = item.substr(0, eq), val = item.substr(eq + 1);
                if (key == "share") share = whole_float(val);
                else if (key == "cap") cap = whole_float(val);
                else if (key == "host") host = whole_int(val);
                else if (key == "max") most = whole_int(val);
                else if (key == "heavy") heavy = whole_int(val);
                else if (key == "heavymax") heavy_max = whole_int(val);
                else if (key == "renorm")
                    throw bad("renorm was retired; remove the key (including renorm=0). Old renorm=1 sessions need a fresh prefill");
                else if (key == "shadow") {
                    if (val != "0" && val != "1") throw bad("shadow is 0 or 1");
                    c.shadow = val == "1";
                }
                else if (key == "visits") {
                    for (const std::string& range : split(val, ':')) {
                        const size_t dash = range.find('-');
                        const int lo = whole_int(range.substr(0, dash));
                        const int hi = dash == std::string::npos ? lo : whole_int(range.substr(dash + 1));
                        if (lo < 0 || hi >= kVisits || lo > hi) throw bad("visits are 0.." + std::to_string(kVisits - 1));
                        for (int v = lo; v <= hi; ++v) visits |= uint64_t{1} << v;
                    }
                } else throw bad("unknown key " + key);
            }
            if (!(share > 0.f && share < 1.f) || most < 1 || host < 1 || !(cap > 0.f) || !visits ||
                heavy < 0 || heavy_max < 0 || (heavy > 0) != (heavy_max > 0) ||
                (heavy > 0 && (heavy <= host || heavy_max <= most)))
                throw bad("each tier needs share in (0,1) and visits; max and host at least 1, cap above 0; heavy and "
                          "heavymax together, above host and max");
            for (int v = 0; v < kVisits; ++v)
                if (visits >> v & 1u) {
                    c.share[v] = share;
                    c.cap[v] = cap;
                    c.min_host[v] = host;
                    c.max[v] = most;
                    c.heavy_host[v] = heavy;
                    c.heavy_max[v] = heavy_max;
                }
            std::fprintf(stderr, "strata-poly: STRATA_INKLING_COLD_SKIP: visits %#llx: at most %d expert(s) outside VRAM "
                                 "under %.1f%% of a step's weight (%.1f%% together) with %d or more on the CPU, %d with %d "
                                 "or more\n",
                         (unsigned long long) visits, most, 100.0 * share, 100.0 * std::min(cap, 1.f), host,
                         heavy ? heavy_max : most, heavy ? heavy : host);
        }
        c.on = true;
        cold_skip_ = c;
        std::fprintf(stderr, "strata-poly: STRATA_INKLING_COLD_SKIP: %s\n",
                     c.shadow ? "shadow: decided and counted, every expert computed" : "left out on the CPU path");
    }
    // STRATA_INKLING_LOOPCD=MODE[,omega=W][,pass=B][,control=guide|keep][,think=guide|skip|only]: MODE off, logits
    // (fixed w), adaptive (w (1 - (p1 - p2)), omega 0.5 unless given), sharpen (control arm, no reference) or hidden
    // (omega required); pass 1 or 2 is the reference.
    if (const char* spec = std::getenv("STRATA_INKLING_LOOPCD"); spec && *spec && std::strcmp(spec, "off") != 0 &&
                                                                  std::strcmp(spec, "0") != 0) {
        const auto bad = [](const std::string& why) { return std::runtime_error("STRATA_INKLING_LOOPCD: " + why); };
        std::string s(spec);
        const size_t comma = s.find(',');
        const std::string mode = s.substr(0, comma);
        bool have_omega = false;
        if (mode == "logits") guide_ = Guide::kLogits;
        else if (mode == "adaptive") guide_ = Guide::kAdaptive, omega_ = 0.5f, have_omega = true;
        else if (mode == "hidden") guide_ = Guide::kHidden;
        else if (mode == "sharpen") guide_ = Guide::kSharpen, omega_ = 0.5f, have_omega = true;
        else throw bad("mode is off, logits, adaptive, sharpen or hidden, not " + mode);
        for (size_t at = comma; at != std::string::npos && at < s.size();) {
            const size_t end = s.find(',', at + 1);
            const std::string item = s.substr(at + 1, end == std::string::npos ? std::string::npos : end - at - 1);
            at = end;
            const size_t eq = item.find('=');
            if (eq == std::string::npos) throw bad("expected key=value, got " + item);
            const std::string key = item.substr(0, eq), val = item.substr(eq + 1);
            size_t used = 0;
            if (key == "omega") {
                try { omega_ = std::stof(val, &used); } catch (const std::exception&) { used = 0; }
                if (val.empty() || used != val.size() || !(omega_ >= 0.f) || omega_ > 8.f) throw bad("omega in [0, 8]");
                have_omega = true;
            } else if (key == "pass") {
                try { ref_pass_ = std::stoi(val, &used); } catch (const std::exception&) { used = 0; }
                if (val.empty() || used != val.size() || ref_pass_ < 1 || ref_pass_ > 2) throw bad("pass is 1 or 2");
            } else if (key == "think") {
                if (val == "guide") guide_think_ = 0;
                else if (val == "skip") guide_think_ = 1;
                else if (val == "only") guide_think_ = 2;
                else throw bad("think is guide, skip or only");
            } else if (key == "control") {
                if (val == "guide") guide_control_ = 0;
                else if (val == "keep") guide_control_ = 1;
                else throw bad("control is guide or keep");
            } else throw bad("unknown key " + key);
        }
        if (!have_omega) throw bad(mode + " needs omega=W");
        if (omega_ == 0.f) guide_ = Guide::kOff;   // w 0 is the model as trained: no slots, no launches
        ref_run_ = guide_ == Guide::kLogits || guide_ == Guide::kAdaptive;
        if (ref_run_) slots_ = kVisits + kBlock;
        std::fprintf(stderr, "strata-poly: STRATA_INKLING_LOOPCD: %s, omega %g, reference pass %d%s%s\n",
                     guide_ == Guide::kOff ? "off (omega 0)" : mode.c_str(), omega_, ref_pass_,
                     reference_coda() ? ", reference coda in slots 48-53" : "",
                     guide_control_ ? ", control tokens keep the strong logits" : "");
        if (guide_think_) {
            std::fprintf(stderr, "strata-poly: STRATA_INKLING_LOOPCD: %s thinking blocks\n",
                         guide_think_ == 1 ? "no guidance inside" : "guidance only inside");
            think_at_.assign((size_t) opt_.max_context + 1, 0);
        }
    }
    if (const char* p = std::getenv("STRATA_INKLING_PASSES"); p && *p) {
        passes_ = std::atoi(p);
        if (passes_ != 1 && passes_ != 3) throw std::runtime_error("STRATA_INKLING_PASSES is 1 or 3");
        if (passes_ == 1 && guide_ != Guide::kOff) throw std::runtime_error("STRATA_INKLING_PASSES=1 is without LoopCD");
        if (passes_ == 1) std::fputs("strata-poly: STRATA_INKLING_PASSES=1: diagnostic one-pass model\n", stderr);
    }
    // diagnostic: the reference slots allocated (and charged) but never run, for placement-matched oracle runs
    if (const char* r = std::getenv("STRATA_INKLING_RESERVE_REF"); r && std::strcmp(r, "1") == 0) {
        slots_ = kVisits + kBlock;
        std::fputs("strata-poly: STRATA_INKLING_RESERVE_REF=1: reference slots allocated, not run\n", stderr);
    }
    if (const char* t = std::getenv("STRATA_INKLING_ROUTE_TAPE"); t && *t) {
        route_tape_ = std::fopen(t, "w");
        if (!route_tape_) throw std::runtime_error(std::string("STRATA_INKLING_ROUTE_TAPE: cannot write ") + t);
    }
    if (const char* t = std::getenv("STRATA_INKLING_LOOPCD_TAPE"); t && *t) {
        tape_ = std::fopen(t, "wb");
        if (!tape_) throw std::runtime_error(std::string("STRATA_INKLING_LOOPCD_TAPE: cannot write ") + t);
    }
    // --draft-model is the DSpark drafter, a model of its own and not a file with a block load_shape() would look
    // for.  Without it the model checks no guesses: a window of one token.
    std::unique_ptr<Shards> drafter = std::move(dg_);
    opt_.draft = false;
    const char* flash = std::getenv("STRATA_INKLING_FLASH");
    flash_ = flash && flash[0] == '1' && flash[1] == '\0';
    if (flash_) std::fputs("strata-poly: STRATA_INKLING_FLASH=1: fused attention for prompt batches\n", stderr);
    const char* prefetch = std::getenv("STRATA_INKLING_PREFETCH");
    prefetch_early_ = prefetch && prefetch[0] == '1' && prefetch[1] == '\0';
    if (prefetch_early_)
        std::fputs("strata-poly: STRATA_INKLING_PREFETCH=1: prompt experts queued before router readback\n", stderr);
    const char* kcopy = std::getenv("STRATA_INKLING_KCOPY");
    kcopy_ = kcopy && kcopy[0] == '1' && kcopy[1] == '\0';
    if (kcopy_)
        std::fputs("strata-poly: STRATA_INKLING_KCOPY=1: prompt router scores and expert tables copied by a kernel\n",
                   stderr);
    const char* decode = std::getenv("STRATA_INKLING_DECODE");
    decode_ = decode && decode[0] == '1' && decode[1] == '\0';
    wave_gemv_ = head_warps_ = situ_q8_ = decode_;
    // A miss in a once-visited layer (0-5, 18-23) stalls the card: the CPU's experts there are 2-3 a visit and the
    // card waited 200-340 us a visit for them, against 5-70 us in the core visits, whose card experts hide one or two.
    // Counted per visit, the core's uses (three a token) held ~1,200 of the ~1,330 slots.  Weighed twice, forced decode
    // 39.07 -> 40.15 tok/s and 16K 30.87 -> 32.65 (RX 6700 XT; 1.5 to 3 measured the same).
    if (decode_) {
        use_w_.assign(kPhysical, 1.f);
        for (int il = 0; il < kPhysical; ++il)
            if (il < kStart || il >= kStart + kCore) use_w_[(size_t) il] = 2.f;
    }
    if (decode_) std::fputs("strata-poly: STRATA_INKLING_DECODE=1: decode kernels for a few tokens at a time\n", stderr);
    const char* q4_slots = std::getenv("STRATA_INKLING_Q4_0_SLOTS");
    inkling_q4_0_slots_ = decode_ && rdna2 &&
                         q4_slots && q4_slots[0] == '1' && q4_slots[1] == '\0';
    if (inkling_q4_0_slots_)
        std::fputs("strata-poly: STRATA_INKLING_Q4_0_SLOTS=1: four-row expert MMVQ on RDNA2\n", stderr);
#if defined(STRATA_POLY_INKLING_MIXED_W1)
    const char* mixed_w1 = std::getenv("STRATA_INKLING_MIXED_W1");
    inkling_mixed_w1_ = decode_ && rdna2 && mixed_w1 && mixed_w1[0] == '1' && mixed_w1[1] == '\0';
    if (inkling_mixed_w1_)
        std::fputs("strata-poly: STRATA_INKLING_MIXED_W1=1: mixed expert MMVQ for one token on RDNA2\n", stderr);
    const char* mixed_verify = std::getenv("STRATA_INKLING_MIXED_VERIFY");
    inkling_mixed_verify_ = decode_ && rdna2 && uses_exact_verifier() && mixed_verify &&
                            std::strcmp(mixed_verify, "1") == 0;
    if (inkling_mixed_verify_)
        std::fputs("strata-poly: STRATA_INKLING_MIXED_VERIFY=1: mixed expert MMVQ for verified windows on RDNA2\n",
                   stderr);
#endif
    const char* q4_dense = std::getenv("STRATA_INKLING_Q4_0_DENSE");
    dense_q4_0_ = decode_ && rdna2 &&
                  q4_dense && q4_dense[0] == '1' && q4_dense[1] == '\0';
    if (dense_q4_0_)
        std::fputs("strata-poly: STRATA_INKLING_Q4_0_DENSE=1: grouped four-row Q4_0 projections on RDNA2\n", stderr);
    const char* norm_q8 = std::getenv("STRATA_INKLING_NORM_Q8");
    norm_q8_ = decode_ && norm_q8 && norm_q8[0] == '1' && norm_q8[1] == '\0';
    if (norm_q8_)
        std::fputs("strata-poly: STRATA_INKLING_NORM_Q8=1: a visit's stream norms and their Q8_1 in one launch\n",
                   stderr);
    const char* tail_moe = std::getenv("STRATA_INKLING_TAIL_MOE");
    moe_tail_ = decode_ && tail_moe && tail_moe[0] == '1' && tail_moe[1] == '\0';
    if (moe_tail_)
        std::fputs("strata-poly: STRATA_INKLING_TAIL_MOE=1: a fused visit's routed experts summed in its tail launch\n",
                   stderr);
    const char* route_dual = std::getenv("STRATA_INKLING_ROUTE_DUAL");
    route_dual_ = decode_ && route_dual && route_dual[0] == '1' && route_dual[1] == '\0';
    if (route_dual_)
        std::fputs("strata-poly: STRATA_INKLING_ROUTE_DUAL=1: the router's copies to the host ride its producers\n",
                   stderr);
    if (!q8() && opt_.kv_format != KvFmt::kFp16)
        throw std::runtime_error("Inkling-2-Mini supports Q8_0 or FP16 KV");
    // Measured on the 12-CU Phoenix APU only (docs/goals/rdna3-decode-speed): the router and loop controllers are
    // F32 tensors whose values are all exact BF16; half the bytes, the same floats and the same sums.
    // =1 holds the saved arena out of expert placement (the F32 run's placement), =2 gives it to the cache.
    // The halves kernels match the F32 ones in the default -O3 build; -ffast-math may reorder them differently.
    if (const char* v = std::getenv("STRATA_PHOENIX_BF16_EXACT"); phoenix && decode_ && v && (!std::strcmp(v, "1") ||
                                                                                          !std::strcmp(v, "2"))) {
        f32_halves_ = true;
        f32_halves_release_ = v[0] == '2';
    }
    k256_ = kv_switch("STRATA_INKLING_K256");
    v4_ = kv_switch("STRATA_INKLING_V4");
    v4_scalar_ = v4_ && kv_switch("STRATA_INKLING_V4_SCALAR");
    suffix_h2_ = v4_ && kv_switch("STRATA_INKLING_SUFFIX_H2") &&
                 rdna2;
    if (suffix_h2_)
        std::fputs("strata-poly: STRATA_INKLING_SUFFIX_H2=1: approximate Flash16 H2 on wide global V4 calls\n",
                   stderr);
#if !defined(STRATA_POLY_V4_REFIT_HOST)
    if (v4_) throw std::runtime_error("Inkling V4 needs a build with the host refit codec");
#endif
    if (k256_ || v4_) {
        if (!q8() || !decode_ || drafter || opt_.max_context > inkling::kKvPage * inkling::kKvMaxPages)
            throw std::runtime_error("Inkling K256/V4 needs Q8_0 KV, STRATA_INKLING_DECODE=1, no DSpark and at most 262144 rows");
        if (v4_ && (!opt_.kv_grow || opt_.vram_pool))
            throw std::runtime_error("Inkling V4 needs growing KV without --kv-whole or --vram-pool");
    }
    const int window = opt_.window;
    opt_.window = 1;
    load_shape();

    const auto need = [](bool ok, const char* key) {
        if (!ok) throw std::runtime_error(std::string("not an Inkling-2-Mini layout: ") + key);
    };
    const auto integer = [&](const char* key, int expected) { need(shape_i(key) == expected, key); };
    loop_layout_ = gg_->get("general.architecture")->s == "inkling2_loop";
    const int declared_layers = loop_layout_ ? kPhysical : kVisits;
    need(n_layer_ == declared_layers && n_embd_ == kWidth && n_expert_ == 128 && n_used_ == 8 && n_ff_exp_ == 1152,
         "layers, width or experts");
    integer(loop_layout_ ? "loop.count" : "num_loops", 3);
    integer(loop_layout_ ? "loop.start" : "loop.core_start", kStart);
    integer(loop_layout_ ? "loop.end" : "loop.core_end", kStart + kCore);
    if (loop_layout_) {
        const auto* varying = meta_in(*gg_, "loop.varying");
        need(!varying || (varying->is_num() && varying->u == 0), "variable loop");
    }
    integer("loop.gate_rank", kRank);
    integer("attn_res.block_size", kBlock);
    integer("attention.sliding_window", kWindow);
    integer("attention.relative_length", kRelative);
    integer("attention.relative_extent", kWindow);
    integer("shortconv.l_cache", kTaps);
    integer("rope.dimension_count", 0);
    for (const char* key : {"attention.key_length", "attention.value_length", "attention.key_length_swa",
                            "attention.value_length_swa"}) integer(key, kHead);
    const auto array = [&](const char* key, auto expected) {
        const auto* value = meta_in(*gg_, key);
        need(value && value->count == (uint64_t) declared_layers && value->items.size() == (size_t) declared_layers, key);
        for (int i = 0; i < declared_layers; ++i) need(value->items[i].u == (uint64_t) expected(i), key);
    };
    array("attention.head_count", [](int) { return kHeads; });
    array("attention.head_count_kv", [](int) { return kKv; });
    array("attention.sliding_window_pattern", [](int i) { return local(i); });
    padded_vocab_ = n_vocab_;
    n_vocab_ = shape_i("vocab_size_unpadded");
    const auto* tokens = gg_->get("tokenizer.ggml.tokens");
    need(n_vocab_ == 200058 && padded_vocab_ == 201024 && tokens && tokens->count == (uint64_t) n_vocab_, "vocabulary");
    need(gg_->find("output.weight") && !draft_, "output or draft");
    qk_clip_ = shape_f("attention.qk_clip");
    r_clip_ = shape_f("attention.relative_clip");
    floor_ = shape_i("attention.log_scale_floor");
    alpha_ = shape_f("attention.log_scale_alpha");
    expert_scale_ = shape_f("expert_weights_scale");
    cap_ = shape_f("final_logit_softcapping");
    situ_ = {shape_f("activation.situ_beta"), shape_f("activation.situ_linear_beta")};
    for (float value : {rms_eps_, qk_clip_, r_clip_, expert_scale_, cap_, situ_.beta, situ_.linear_beta})
        need(std::isfinite(value) && value > 0.f, "numerical parameters");
    need(std::isfinite(alpha_) && alpha_ >= 0.f && floor_ > 0, "log scale");
    n_layer_ = kPhysical;
    looped_ = true;
    if (const char* value = std::getenv("STRATA_EXPERT_EPOCH"); value && std::strcmp(value, "0") != 0) {
        if (!decode_ || drafter || !q8() || k256_ || v4_ || std::getenv("STRATA_FREEZE_EXPERTS") || !opt_.expert_swaps)
            throw std::runtime_error("STRATA_EXPERT_EPOCH needs dense Inkling decode, swaps and no expert freeze or DSpark");
        if (std::strcmp(value, "turn") == 0) expert_epoch_ = opt_.max_context;
        else if (std::strcmp(value, "adaptive") == 0) expert_epoch_ = -1;
        else {
            char* end = nullptr;
            const long rows = std::strtol(value, &end, 10);
            if (*end || rows < 2 || rows > opt_.max_context)
                throw std::runtime_error("STRATA_EXPERT_EPOCH expects 0, 2..max_context, turn or adaptive");
            expert_epoch_ = (int) rows;
        }
        std::fprintf(stderr, "strata-poly: STRATA_EXPERT_EPOCH=%s: publish expert trades at decode boundaries\n", value);
    }
    if (const char* value = std::getenv("STRATA_EXPERT_LAYER_JOIN"); value && std::strcmp(value, "1") == 0) {
        static_assert(kPhysical <= 32, "the deferred expert mask fits all physical Inkling layers");
        if (expert_epoch_ <= 0 || !opt_.gpu_experts || !rdna2)
            throw std::runtime_error("STRATA_EXPERT_LAYER_JOIN=1 needs RDNA2 Inkling decode with fixed expert epochs");
        expert_layer_join_ = true;
    }
    clamp_exp_.assign(kPhysical + 1, INFINITY);
    if (uses_dflash2()) {
        if (!decode_ || !q8() || k256_ || v4_ || drafter ||
            (!rdna2 && !rdna3_exact_multi_) || device != 0)
            throw std::runtime_error("DFlash2 needs device 0, dense Q8_0 KV and STRATA_INKLING_DECODE=1 "
                                     "(RDNA2, or RDNA3 with STRATA_RDNA3_EXACT_MULTI=1 and RDNA3 MMVQ)");
        if (window > opt_.prompt_batch)
            throw std::runtime_error("DFlash2 needs --prompt-batch at least --window");
        if (opt_.max_context > dflash2::max_positions)
            throw std::runtime_error("--max-context exceeds the DFlash2 position limit");
        opt_.window = window > 0 ? window : std::min(kDsBlock, opt_.prompt_batch);
    }
    if (uses_lookup_epoch()) {
        const char* compact = std::getenv("STRATA_INKLING_COMPACT_SWA");
        if (expert_epoch_ != 4 || !compact || std::strcmp(compact, "1") || !decode_ || !q8() || k256_ || v4_ ||
            drafter || !rdna2 || device != 0 ||
            !opt_.gpu_experts || opt_.ram_experts_mib != -1 || opt_.prompt_batch < 4 ||
            (window != 0 && window != 4))
            throw std::runtime_error("--lookup-epoch needs full host experts with GPU caching, dense Q8 compact SWA, "
                                     "fixed epoch 4 and one RDNA2 Inkling decode worker");
        if (expert_layer_join_)
            throw std::runtime_error("--lookup-epoch cannot be combined with STRATA_EXPERT_LAYER_JOIN=1");
        opt_.window = 4;
        std::fputs("strata-poly: lookup-epoch verifier active (E4, W1/W2/W4, no draft model)\n", stderr);
    }
    if (drafter) {
        const char* lease = std::getenv("STRATA_INKLING_DSPARK_LEASE");
        if (lease && std::strcmp(lease, "1") == 0) {
            if (!rdna2 || !decode_ || !q8() || k256_ || v4_ || expert_epoch_ || opt_.batch ||
                opt_.ram_experts_mib != -1 || opt_.tail_skip || opt_.skip_weight > 0.f)
                throw std::runtime_error("STRATA_INKLING_DSPARK_LEASE needs one RDNA2 Inkling DSpark sequence, "
                                         "dense Q8 KV, --ram-experts-mib -1 and no epoch or legacy route skip");
            draft_lease_ = true;
            std::fputs("strata-poly: STRATA_INKLING_DSPARK_LEASE=1: publish placement between rounds; "
                       "not the serial W1 target policy\n", stderr);
        }
        const char* reuse_v = std::getenv("STRATA_INKLING_DSPARK_REUSE_V");
        ds_reuse_v_ = rdna2 &&
                      reuse_v && reuse_v[0] == '1' && reuse_v[1] == '\0';
        if (ds_reuse_v_)
            std::fputs("strata-poly: STRATA_INKLING_DSPARK_REUSE_V=1: reuse drafter attention values on RDNA2\n",
                       stderr);
        // a window's guesses need the short convolutions' state after each of its tokens, which the decode switch's
        // kernels leave (layer_head(), layer_tail())
        if (!decode_) throw std::runtime_error("the DSpark drafter of Inkling-2-Mini needs STRATA_INKLING_DECODE=1");
        const char* group = std::getenv("STRATA_INKLING_DSPARK_TARGET_GROUP");
        ds_attend_group_ = q8() && rdna2 &&
                           group && group[0] == '1' && group[1] == '\0';
        if (ds_attend_group_)
            std::fputs("strata-poly: STRATA_INKLING_DSPARK_TARGET_GROUP=1: group long verifier attention rows on RDNA2\n",
                       stderr);
        // its block of 8 rows goes through the scratch that holds a call's rows
        if (opt_.prompt_batch < kDsBlock)
            throw std::runtime_error("the DSpark drafter of Inkling-2-Mini needs --prompt-batch 8 or more");
        load_drafter_shape(*drafter);
        dg_ = std::move(drafter);
        block_ = dg_.get();   // the file the drafter's tensors are read from (home())
        draft_ = true;
        block_layer_ = false;
        cols_kernels_ = true;
        opt_.draft = true;
        opt_.window = window > 0 ? std::min(window, kDsBlock) : kDsBlock;
        ds_rows_ = std::min(kDsBlock - 1, opt_.window - 1);
        std::fprintf(stderr, "strata-poly: DSpark drafter %s: up to %d guesses a window\n", opt_.draft_model.c_str(),
                     ds_rows_);
    }
}

// The drafter's shape must be the one graph_inkling2 runs for this model (llama.cpp's dspark.cpp): three layers of
// this width and heads, the 8-token block, taps at visits 5, 23, 41 and the output, a recurrent head of rank 256.
void Inkling2::load_drafter_shape(const Shards& g) {
    const std::string file = opt_.draft_model;
    const auto need = [&](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error(file + " is not the DSpark drafter of Inkling-2-Mini: " + what);
    };
    const MetaValue* arch = g.get("general.architecture");
    need(arch && arch->s == "dflash", "its architecture is not 'dflash'");
    need(g.find("dspark_hidden_out.weight") && g.find("markov_w1.weight") && g.find("joint_proj.weight") &&
             g.find("dspark_fuse.weight"),
         "no Inkling2 DSpark head (dspark_hidden_out, markov_w1, joint_proj, dspark_fuse)");
    const auto must = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = meta_in(g, key);
        need(v != nullptr, std::string("no dflash.") + key);
        return *v;
    };
    const auto is = [&](const char* key, uint64_t value) { need(must(key).u == value, std::string("dflash.") + key); };
    is("block_count", kDsLayers);
    is("embedding_length", kWidth);
    is("feed_forward_length", kDsFfn);
    is("attention.head_count", kHeads);
    is("attention.head_count_kv", kKv);
    is("attention.key_length", kHead);
    is("attention.value_length", kHead);
    is("rope.dimension_count", kHead);
    is("block_size", kDsBlock);
    is("attention.sliding_window", kWindow);
    is("vocab_size_unpadded", (uint64_t) n_vocab_);
    need(must("sample_from_anchor").u == 0 && must("attention.causal").u == 0,
         "it samples from the anchor or is causal");
    const MetaValue& taps = must("target_layers");
    need(taps.items.size() == 4 && taps.items[0].u == (uint64_t) kTap[0] && taps.items[1].u == (uint64_t) kTap[1] &&
             taps.items[2].u == (uint64_t) kTap[2] && taps.items[3].u == (uint64_t) kVisits,
         "its target_layers are not [5, 23, 41, 48]");
    const MetaValue& pattern = must("attention.sliding_window_pattern");
    need(pattern.items.size() == kDsLayers, "dflash.attention.sliding_window_pattern");
    for (int l = 0; l < kDsLayers; ++l) need((pattern.items[(size_t) l].u != 0) == ds_swa(l), "its window pattern");
    ds_eps_ = (float) must("attention.layer_norm_rms_epsilon").f;
    ds_cap_ = (float) must("final_logit_softcapping").f;
    ds_theta_ = std::pow((float) must("rope.freq_base").f, -2.f / kHead);
    need(std::isfinite(ds_eps_) && ds_eps_ > 0.f && std::isfinite(ds_cap_) && ds_cap_ > 0.f && ds_theta_ > 0.f,
         "its epsilon, logit cap or rope base");
    const TensorInfo* w1 = g.find("markov_w1.weight");
    need(w1->type == GGML_TYPE_F16 && w1->shape.size() == 2 && w1->shape[0] == (uint64_t) kDsRank &&
             w1->shape[1] >= (uint64_t) n_vocab_,
         "markov_w1 is not F16 [256, vocabulary]");
    const TensorInfo* fuse = g.find("dspark_fuse.weight");
    need(fuse->type == kTypeF32 && fuse->elements() == 4 * (kDsLayers + 1), "dspark_fuse is not F32 [4, 4]");
    const TensorInfo* hidden = g.find("dspark_hidden_out.weight");
    const TensorInfo* hidden_b = g.find("dspark_hidden_out.bias");
    need(hidden->type == GGML_TYPE_F16 && hidden->elements() == (uint64_t) kDsRank * kWidth && hidden_b &&
             hidden_b->type == kTypeF32 && hidden_b->elements() == (uint64_t) kWidth,
         "dspark_hidden_out is not F16 [256, 2304] with an F32 bias");
}

void Inkling2::begin_pass() {
    const auto part = [&](const char* name, int rows) { return upload(gg_->find(name), name, kWidth, rows, kF32); };
    token_norm_ = part("token_embd_norm.weight", 1);
    output_query_ = part("output_res_query.weight", 1);
    if (!loop_layout_) {
        loop_query_ = part("loop_res_query.weight", 2 * kCore);
        loop_kv_query_ = part("loop_kv_res_query.weight", 2 * kCore);
    }
}

void Inkling2::load_layer(int il) {
    Block& b = blocks_[il];
    Layer& L = layers_[il];
    const auto part = [&](const char* name, int cols, int rows = 1, Want want = kF32) {
        return upload(tensor(il, name), blk(il, name), cols, rows, want);
    };
    b.q = part("attn_q.weight", kWidth, kQuery, kAnyMat);
    b.k = part("attn_k.weight", kWidth, kKey, kAnyMat);
    b.v = part("attn_v.weight", kWidth, kKey, kAnyMat);
    b.o = part("attn_output.weight", kQuery, kWidth, kAnyMat);
    b.gate = part("attn_gate.weight", kWidth, kQuery, kAnyMat);
    b.rel = part("attn_rel.weight", kWidth, kRelative * kHeads, kAnyMat);
    b.sink = part("attn_sink_proj.weight", kWidth, kHeads);
    b.qclip = part("attn_q_clip.weight", kHead, kHeads);
    b.rclip = part("attn_rel_clip.weight", kRelative, kHeads);
    b.table = part("attn_rel_bias.weight", kRelative, kWindow);
    b.kconv = part("attn_k_conv.weight", kTaps, kKey);
    b.vconv = part("attn_v_conv.weight", kTaps, kKey);
    b.aconv = part("attn_post_conv.weight", kTaps, kWidth);
    b.fconv = part("ffn_post_conv.weight", kTaps, kWidth);
    if (local(il)) L.attn_norm = part("attn_norm.weight", kWidth);
    else {
        L.attn_norm = part("attn_q_inp_norm.weight", kWidth);
        b.knorm = part("attn_k_inp_norm.weight", kWidth);
        b.vnorm = part("attn_v_inp_norm.weight", kWidth);
        b.kproj = part("attn_k_conv_proj.weight", kWidth, kTaps * kKv);
        b.vproj = part("attn_v_conv_proj.weight", kWidth, kTaps * kKv);
    }
    if (il > 0) b.aquery = part("attn_res_query.weight", kWidth, local(il) ? 1 : 3);
    b.fquery = part("ffn_res_query.weight", kWidth);
    L.ffn_norm = part("ffn_norm.weight", kWidth);
    if (!tensor(il, "ffn_gate_up_exps.weight"))
        throw std::runtime_error(blk(il, "ffn_gate_up_exps.weight is required for Inkling-2-Mini"));
    load_moe(il, false);
    if ((L.gu_type == GGML_TYPE_NVFP4 && L.h_s_gate.empty()) ||
        (L.d_type == GGML_TYPE_NVFP4 && L.h_s_down.empty()))
        throw std::runtime_error(blk(il, "NVFP4 experts require their scales"));
    const auto* bias = tensor(il, "exp_probs_b.bias");
    if (!bias || bias->type != kTypeF32 || bias->elements() != (uint64_t) n_expert_)
        throw std::runtime_error(blk(il, "exp_probs_b.bias must be an F32 expert vector"));
    b.bias.resize(n_expert_);
    home(*bias).payload(*bias);
    std::memcpy(b.bias.data(), home(*bias).data(*bias), b.bias.size() * sizeof(float));

    if (il >= kStart && il < kStart + kCore) {
        const char* streams[4] = {"attn", "k", "v", "mlp"};
        const char* loop_streams[4] = {"q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"};
        if (loop_layout_) b.message_query = part("loop_msg_query.weight", kWidth, 4);
        for (int i = 0; i < 4; ++i) {
            const std::string pre = std::string("loop_") + (loop_layout_ ? loop_streams[i] : streams[i]);
            const Want want = f32_halves_ ? kF32Exact16 : kF32;
            b.control[i] = {part((pre + "_down.weight").c_str(), 2 * kWidth, kRank, want),
                            part((pre + "_gain.weight").c_str(), kRank, kWidth, want),
                            part((pre + "_forget.weight").c_str(), kRank, kWidth, want)};
        }
    }
}

// The drafter's weights (both passes of load(): the first adds up the arena).  The recurrent head's token table and
// hidden_out stay on the host: a step reads one row of the table, and hidden_out goes into W' (prepare_head()).
void Inkling2::load_drafter() {
    const Shards& g = *dg_;
    const auto up = [&](const std::string& name, int64_t n_in, int64_t n_out, Want want) {
        const TensorInfo* t = g.find(name);
        if (!t) throw std::runtime_error(opt_.draft_model + " has no " + name);
        return upload(t, name, n_in, n_out, want);
    };
    for (int l = 0; l < kDsLayers; ++l) {
        DsLayer& L = ds_[(size_t) l];
        const auto name = [&](const char* n) { return "blk." + std::to_string(l) + "." + n; };
        L.attn_norm = up(name("attn_norm.weight"), kWidth, 1, kF32);
        L.ffn_norm = up(name("ffn_norm.weight"), kWidth, 1, kF32);
        L.ctx_norm = up(name("dflare_norm.weight"), kWidth, 1, kF32);
        L.q = up(name("attn_q.weight"), kWidth, kQuery, kAnyMat);
        L.k = up(name("attn_k.weight"), kWidth, kKey, kAnyMat);
        L.v = up(name("attn_v.weight"), kWidth, kKey, kAnyMat);
        L.o = up(name("attn_output.weight"), kQuery, kWidth, kAnyMat);
        L.k_ctx = up(name("attn_k_ctx.weight"), kWidth, kKey, kAnyMat);
        L.v_ctx = up(name("attn_v_ctx.weight"), kWidth, kKey, kAnyMat);
        L.q_norm = up(name("attn_q_norm.weight"), kHead, 1, kF32);
        L.k_norm = up(name("attn_k_norm.weight"), kHead, 1, kF32);
        L.k_ctx_norm = up(name("attn_k_ctx_norm.weight"), kHead, 1, kF32);
        L.gate = up(name("ffn_gate.weight"), kWidth, kDsFfn, kAnyMat);
        L.up = up(name("ffn_up.weight"), kWidth, kDsFfn, kAnyMat);
        L.down = up(name("ffn_down.weight"), kDsFfn, kWidth, kAnyMat);
    }
    ds_out_norm_ = up("output_norm.weight", kWidth, 1, kF32);
    ds_mask_ = up("mask_embd.weight", kWidth, 1, kF32);
    ds_rnn_norm_ = up("dspark_norm.weight", kWidth, 1, kF32);
    ds_joint_ = up("joint_proj.weight", 2 * kDsRank + 2 * kWidth, 3 * kDsRank, kF32);
    ds_joint_b_ = up("joint_proj.bias", 3 * kDsRank, 1, kF32);

    const auto host = [&](const char* name) {
        const TensorInfo* t = g.find(name);
        g.payload(*t);
        return g.data(*t);
    };
    const float* fuse = (const float*) host("dspark_fuse.weight");
    for (int r = 0; r <= kDsLayers; ++r) {   // a row's weights over the four taps: softmax(dspark_fuse[r])
        float most = -INFINITY, sum = 0.f;
        for (int j = 0; j < 4; ++j) most = std::max(most, fuse[r * 4 + j]);
        for (int j = 0; j < 4; ++j) sum += ds_mix_[r][j] = std::exp(fuse[r * 4 + j] - most);
        for (int j = 0; j < 4; ++j) ds_mix_[r][j] /= sum;
    }
    ds_w1_ = host("markov_w1.weight");
    const uint16_t* hidden = (const uint16_t*) host("dspark_hidden_out.weight");
    ds_hidden_.resize((size_t) kWidth * kDsRank);
    for (size_t i = 0; i < ds_hidden_.size(); ++i) ds_hidden_[i] = ggml_fp16_to_fp32(hidden[i]);
    const float* bias = (const float*) host("dspark_hidden_out.bias");
    ds_hidden_b_.assign(bias, bias + kWidth);
}

size_t Inkling2::recurrent_floats() const { return (size_t) slots_ * kConvFloats; }
size_t Inkling2::kv_bytes() const {
    return 2 * (q8() ? kKey + (kKey / 32) * sizeof(uint16_t) : kKey * sizeof(uint16_t));
}
size_t Inkling2::native_session_row_bytes() const { return slots_ / kBlock * kv_bytes() + (draft_ ? ds_row_bytes() : 0); }
size_t Inkling2::card_row_bytes() const {
    return native_session_row_bytes() - (v4_ ? (slots_ / kBlock) * inkling::kV4Columns : 0);
}
int Inkling2::card_session_layout() const { return v4_ ? inkling::kV4DiskLayout : 0; }
size_t Inkling2::native_session_state_bytes() const { return state_n_ * sizeof(float) + swa_state_bytes(); }
size_t Inkling2::session_transfer_scratch() const {
    return v4_ ? std::max(kCaptureRows * (kKey + kScaleBytes), kImportRows * (inkling::kV4Columns + kScaleBytes)) : 0;
}

void Inkling2::alloc_caches() {
    const int visits = slots_ - slots_ / kBlock;
    const char* compact = std::getenv("STRATA_INKLING_COMPACT_SWA");
    const bool enabled = compact && compact[0] == '1' && compact[1] == '\0';
    swa_plan_ = inkling::plan_swa(opt_.max_context, kWindow, rows_, std::min(opt_.window, rows_), visits, kv_bytes(),
                                 (size_t) rows_ * kWidth * sizeof(float), enabled);
    const int ring = swa_plan_.ring_rows;
    if (enabled) {
        if (swa_plan_.saved_bytes)
            std::fprintf(stderr, "strata-poly: STRATA_INKLING_COMPACT_SWA=1: %d -> %d rows per target SWA visit; "
                         "%zu-byte stage in %s, %zu bytes saved\n", std::min(opt_.max_context, kWindow + rows_ - 1),
                         ring, (size_t) swa_plan_.stage_rows * kv_bytes(),
                         swa_plan_.borrow_input ? "input_[0]" : "dedicated scratch", swa_plan_.saved_bytes);
        else std::fputs("strata-poly: STRATA_INKLING_COMPACT_SWA=1: stock allocation is no larger\n", stderr);
    }
    auto* rings = (uint8_t*) seq_alloc((size_t) visits * ring * kv_bytes(), "Inkling SWA KV");
    const size_t wide = kKey * (q8() ? 1 : sizeof(uint16_t));
    const size_t scale = q8() ? kKey / 32 * sizeof(uint16_t) : 0;
    uint8_t* hot = nullptr;
    if (v4_) {
        if (!vmm_) throw std::runtime_error("Inkling V4 needs HIP virtual memory management for growing KV");
        hot_rows_ = inkling::v4_hot_rows(opt_.max_context, rows_);
        const size_t bytes = (slots_ / kBlock) * (size_t) hot_rows_ * (wide + scale);
        hot_bytes_ = (bytes + grain_ - 1) / grain_ * grain_;
        hot = (uint8_t*) seq_alloc(hot_bytes_, "Inkling global Q8 V hot rings");
        std::fprintf(stderr, "strata-poly: Inkling V4: hot rows per global visit %d, fixed backing %zu bytes, host refit %s\n",
                     hot_rows_, hot_bytes_, v4_scalar_ ? "scalar" : "auto");
    }
    if (k256_)
        std::fprintf(stderr, "strata-poly: Inkling K256/P128: %s\n",
                     inkling::k256_worthwhile(opt_.max_context) ? "serial generation only, growing index"
                                                              : "context too short to skip any pages; dense");
    for (int i = 0; i < slots_; ++i) {
        Cache& c = caches_[i];
        for (int j = 0; j < 4; ++j) {
            const size_t stride = j % 2 ? scale : wide;
            auto& p = c.planes[j];
            p = {nullptr, stride};
            if (!stride) continue;
            if (local(i)) {
                p.data = rings;
                rings += (size_t) ring * stride;
            } else if (v4_ && j >= 2) {
                p.data = hot;
                hot += (size_t) hot_rows_ * stride;
                const size_t cold_stride = j == 2 ? inkling::kV4Columns : scale;
                c.cold_v[j - 2] = {(uint8_t*) kv_alloc(cold_stride, 1), cold_stride};
            } else p.data = (uint8_t*) kv_alloc(stride, 1);
        }
        if (!local(i) && k256_ && inkling::k256_worthwhile(opt_.max_context))
            c.index = (uint32_t*) kv_alloc(inkling::kKvIndexPageBytes, inkling::kKvPage);
    }
    if (!draft_) return;
    // the drafter's K/V, Q8_0 whatever --kv is: its window layers keep the last kWindow positions, the other every one
    for (int l = 0; l < kDsLayers; ++l)
        for (int j = 0; j < 4; ++j) {
            const size_t stride = j % 2 ? kKey / 32 * sizeof(uint16_t) : kKey;
            auto& p = ds_cache_[(size_t) l].planes[j];
            p = {nullptr, stride};
            p.data = ds_swa(l) ? (uint8_t*) seq_alloc((size_t) kWindow * stride, "DSpark window KV")
                               : (uint8_t*) kv_alloc(stride, 1);
        }
}

size_t Inkling2::kv_codec_saved_bytes(int64_t rows) const {
    if (!v4_ || !rows) return 0;
    const size_t gran = pool_on_ ? pg_ : grain_;
    const auto rounded = [gran](size_t n) { return (n + gran - 1) / gran * gran; };
    size_t native = 0, actual = hot_bytes_;
    for (int i = 0; i < slots_; ++i) if (!local(i)) {
        const Cache& c = caches_[i];
        for (int v = 0; v < 2; ++v) {
            const auto at = reinterpret_cast<uintptr_t>(c.cold_v[v].data);
            const auto map = std::find_if(kv_.begin(), kv_.end(), [at](const Kv& k) { return k.base == at; });
            if (map == kv_.end()) return 0;
            actual += std::max(map->mapped, rounded((size_t) rows * map->bytes));
            native += rounded((size_t) rows * c.planes[2 + v].stride);
        }
    }
    return native > actual ? native - actual : 0;
}

void Inkling2::seal(Cache& c, int64_t pos) {
    if (!pos) c.sealed = 0;   // reset() does not have to sweep any KV planes
    const int64_t stop = inkling::v4_seal(pos);
    if (stop < c.sealed || pos - c.sealed > hot_rows_)
        throw std::logic_error("Inkling V4: live hot tail is not resident");
    inkling::seal_v4({c.planes[2].data, (const uint16_t*) c.planes[3].data}, hot_rows_, c.cold_v[0].data,
                    (uint16_t*) c.cold_v[1].data, c.sealed, stop, cs(st_));
    c.sealed = stop;
}

void Inkling2::hot_transfer(const Plane& p, int64_t first, int64_t n, uint8_t* dst, const uint8_t* src) {
    for (int64_t done = 0; done < n;) {
        const int64_t slot = (first + done) % hot_rows_, m = std::min(n - done, hot_rows_ - slot);
        const size_t bytes = (size_t) m * p.stride, off = (size_t) done * p.stride;
        uint8_t* card = p.data + slot * p.stride;
        if (dst) ck(cudaMemcpy(dst + off, card, bytes, cudaMemcpyDeviceToHost), "save Inkling hot V");
        else ck(cudaMemcpy(card, src + off, bytes, cudaMemcpyHostToDevice), "load Inkling hot V");
        done += m;
    }
}

void Inkling2::save_hybrid_rows(int64_t first, int64_t n, uint8_t* dst) {
#if defined(STRATA_POLY_V4_REFIT_HOST)
    if (first > pos_ || n > pos_ - first) throw std::logic_error("save_rows: outside live hybrid rows");
    std::vector<uint8_t> scratch;
    const auto pack = v4_scalar_ ? codec::pack_refit_scalar : codec::pack_refit;
    for (int i = 0; i < slots_; ++i) if (!local(i)) {
        const Cache& c = caches_[i];
        for (int j = 0; j < 2; ++j) {
            const Plane& p = c.planes[j];
            const size_t bytes = (size_t) n * p.stride;
            ck(cudaMemcpy(dst, p.data + first * p.stride, bytes, cudaMemcpyDeviceToHost), "save Inkling Q8 K");
            dst += bytes;
        }
        const int64_t cold = std::clamp(c.sealed - first, int64_t{0}, n);
        uint8_t* codes = dst;
        uint8_t* scales = codes + n * inkling::kV4Columns;
        if (cold) {
            ck(cudaMemcpy(codes, c.cold_v[0].data + first * inkling::kV4Columns, cold * inkling::kV4Columns,
                          cudaMemcpyDeviceToHost), "save Inkling V4 codes");
            ck(cudaMemcpy(scales, c.cold_v[1].data + first * kScaleBytes, cold * kScaleBytes,
                          cudaMemcpyDeviceToHost), "save Inkling V4 scales");
        }
        // A row record is canonical V4, whether this row was still hot or not. The separate checkpoint carries
        // the exact Q8 hot bytes; the temporary refit does not mutate the hot ring or the live seal.
        for (int64_t at = cold; at < n; at += kCaptureRows) {
            const int m = (int) std::min<int64_t>(kCaptureRows, n - at);
            if (scratch.empty()) scratch.resize(kCaptureRows * (kKey + kScaleBytes));
            uint8_t* src_scales = scratch.data() + kCaptureRows * kKey;
            hot_transfer(c.planes[2], first + at, m, scratch.data(), nullptr);
            hot_transfer(c.planes[3], first + at, m, src_scales, nullptr);
            pack(scratch.data(), src_scales, m, codes + at * inkling::kV4Columns, scales + at * kScaleBytes);
        }
        dst = scales + n * kScaleBytes;
    }
#else
    (void) first; (void) n; (void) dst;
    throw std::logic_error("Inkling V4 host refit is unavailable");
#endif
}

void Inkling2::touch_host_pages(uint8_t* dst, size_t bytes) const {
    if (!dst || bytes < (size_t(2) << 20) || !workers_ || workers_->threads() <= 1) return;
    constexpr size_t kTouchJob = size_t(2) << 20;
    const int jobs = (int) (bytes / kTouchJob + (bytes % kTouchJob != 0));
    const auto touch_pages = [dst, bytes](int job) {
        constexpr size_t kJob = size_t(2) << 20, kStep = 4096;
        const size_t first = (size_t) job * kJob, end = std::min(bytes, first + kJob);
        volatile uint8_t* const out = dst;
        for (size_t at = first; at < end; at += kStep) out[at] = 0;
        if (first < end) out[end - 1] = 0;
    };
    workers_->run(jobs, std::ref(touch_pages));
}

void Inkling2::fence_stage(const char* what) {
    if (decode_stage_) release_decode_stage();
    if (up_) ck(cudaStreamSynchronize(cs(up_)), what);
    ck(cudaStreamSynchronize(cs(st_)), what);
    staged_.clear();
    staged_il_ = -1;
}

void Inkling2::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first > opt_.max_context || n > opt_.max_context - first)
        throw std::logic_error("save_rows: outside context");
    if (!n) return;
    ck(cudaStreamSynchronize(cs(st_)), "save Inkling rows");
    if (v4_) return save_hybrid_rows(first, n, dst);
    static const bool pack = [] {
        const char* p = std::getenv("STRATA_INKLING_STATE_PACK");
        return p && p[0] == '1' && p[1] == '\0';
    }();
    if (pack && !draft_ && !recording_ && !split_ && !next_) {
        const size_t total = (size_t) n * card_row_bytes();
        touch_host_pages(dst, total);
        if (direct_stage_ && stage_ && stage_bytes_ >= total) {
            fence_stage("pack Inkling rows");
            uint8_t* out = stage_;
            for (int i = 0; i < slots_; ++i) if (!local(i)) {
                for (const auto& p : caches_[i].planes) if (p.stride) {
                    const size_t bytes = (size_t) n * p.stride;
                    ck(cudaMemcpyAsync(out, p.data + first * p.stride, bytes, cudaMemcpyDeviceToDevice, cs(st_)),
                       "pack Inkling rows");
                    out += bytes;
                }
            }
            ck(cudaMemcpyAsync(dst, stage_, total, cudaMemcpyDeviceToHost, cs(st_)), "save packed Inkling rows");
            ck(cudaStreamSynchronize(cs(st_)), "save packed Inkling rows");
            return;
        }
        uint8_t* out = dst;
        for (int i = 0; i < slots_; ++i) if (!local(i)) {
            for (const auto& p : caches_[i].planes) if (p.stride) {
                const size_t bytes = (size_t) n * p.stride;
                ck(cudaMemcpyAsync(out, p.data + first * p.stride, bytes, cudaMemcpyDeviceToHost, cs(st_)),
                   "save Inkling rows");
                out += bytes;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "save Inkling rows");
        return;
    }
    for (int i = 0; i < slots_; ++i) if (!local(i)) {
        for (const auto& p : caches_[i].planes) if (p.stride) {
            const size_t bytes = (size_t) n * p.stride;
            ck(cudaMemcpy(dst, p.data + first * p.stride, bytes, cudaMemcpyDeviceToHost), "save Inkling rows");
            dst += bytes;
        }
    }
    if (draft_)
        for (const auto& p : ds_cache_[1].planes) {
            const size_t bytes = (size_t) n * p.stride;
            ck(cudaMemcpy(dst, p.data + first * p.stride, bytes, cudaMemcpyDeviceToHost), "save DSpark rows");
            dst += bytes;
        }
}

void Inkling2::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || count < 0 || n < 0 || from > opt_.max_context || count > opt_.max_context - from ||
        first - from > count || n > count - (first - from))
        throw std::logic_error("load_rows: outside saved rows");
    if (!n) return;
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load Inkling rows");
    static const bool pack = [] {
        const char* p = std::getenv("STRATA_INKLING_STATE_PACK");
        return p && p[0] == '1' && p[1] == '\0';
    }();
    if (pack && !v4_ && !draft_ && !recording_ && !split_ && !next_) {
        const size_t total = (size_t) n * card_row_bytes();
        if (first == from && n == count && direct_stage_ && stage_ && stage_bytes_ >= total) {
            fence_stage("unpack Inkling rows");
            ck(cudaMemcpyAsync(stage_, src, total, cudaMemcpyHostToDevice, cs(st_)), "load packed Inkling rows");
            const uint8_t* in = stage_;
            for (int i = 0; i < slots_; ++i) if (!local(i)) {
                Cache& c = caches_[i];
                c.indexed = std::min(c.indexed, (int) (first / inkling::kKvPage));
                for (int j = 0; j < 4; ++j) {
                    const auto& p = c.planes[j];
                    if (!p.stride) continue;
                    const size_t bytes = (size_t) n * p.stride;
                    ck(cudaMemcpyAsync(p.data + first * p.stride, in, bytes, cudaMemcpyDeviceToDevice, cs(st_)),
                       "unpack Inkling rows");
                    in += bytes;
                }
            }
            ck(cudaStreamSynchronize(cs(st_)), "load packed Inkling rows");
            return;
        }
        for (int i = 0; i < slots_; ++i) if (!local(i)) {
            Cache& c = caches_[i];
            c.indexed = std::min(c.indexed, (int) (first / inkling::kKvPage));
            for (int j = 0; j < 4; ++j) {
                const auto& p = c.planes[j];
                if (!p.stride) continue;
                ck(cudaMemcpyAsync(p.data + first * p.stride, src + (first - from) * p.stride, (size_t) n * p.stride,
                                   cudaMemcpyHostToDevice, cs(st_)), "load Inkling rows");
                src += (size_t) count * p.stride;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "load Inkling rows");
        return;
    }
    for (int i = 0; i < slots_; ++i) if (!local(i)) {
        Cache& c = caches_[i];
        c.indexed = std::min(c.indexed, (int) (first / inkling::kKvPage));
        for (int j = 0; j < 4; ++j) {
            const auto& p = v4_ && j >= 2 ? c.cold_v[j - 2] : c.planes[j];
            if (!p.stride) continue;
            ck(cudaMemcpy(p.data + first * p.stride, src + (first - from) * p.stride, (size_t) n * p.stride,
                          cudaMemcpyHostToDevice), "load Inkling rows");
            src += (size_t) count * p.stride;
        }
    }
    if (draft_)
        for (const auto& p : ds_cache_[1].planes) {
            ck(cudaMemcpy(p.data + first * p.stride, src + (first - from) * p.stride, (size_t) n * p.stride,
                          cudaMemcpyHostToDevice), "load DSpark rows");
            src += (size_t) count * p.stride;
        }
}

void Inkling2::import_native_rows(const uint8_t* src, int64_t first, int64_t n, int64_t end) {
#if defined(STRATA_POLY_V4_REFIT_HOST)
    if (!v4_ || first < 0 || end > opt_.max_context || end < first || n < 1 || n > end - first)
        throw std::logic_error("invalid native Inkling session row range for V4");
    cover(end);
    ck(cudaStreamSynchronize(cs(st_)), "import native Inkling rows");
    const int64_t cold = std::clamp(inkling::v4_seal(end) - first, int64_t{0}, n);
    std::vector<uint8_t> scratch(cold ? kImportRows * (inkling::kV4Columns + kScaleBytes) : 0);
    const auto pack = v4_scalar_ ? codec::pack_refit_scalar : codec::pack_refit;
    for (int i = 0; i < slots_; ++i) if (!local(i)) {
        Cache& c = caches_[i];
        c.indexed = std::min(c.indexed, (int) (first / inkling::kKvPage));
        for (int j = 0; j < 2; ++j) {
            const Plane& p = c.planes[j];
            const size_t bytes = (size_t) n * p.stride;
            ck(cudaMemcpy(p.data + first * p.stride, src, bytes, cudaMemcpyHostToDevice), "import Inkling Q8 K");
            src += bytes;
        }
        const uint8_t* scales = src + n * kKey;
        for (int64_t at = 0; at < cold; at += kImportRows) {
            const int m = (int) std::min<int64_t>(kImportRows, cold - at);
            uint8_t* refitted = scratch.data() + kImportRows * inkling::kV4Columns;
            pack(src + at * kKey, scales + at * kScaleBytes, m, scratch.data(), refitted);
            ck(cudaMemcpy(c.cold_v[0].data + (first + at) * inkling::kV4Columns, scratch.data(),
                          m * inkling::kV4Columns, cudaMemcpyHostToDevice), "import Inkling V4 codes");
            ck(cudaMemcpy(c.cold_v[1].data + (first + at) * kScaleBytes, refitted, m * kScaleBytes,
                          cudaMemcpyHostToDevice), "import Inkling V4 scales");
        }
        hot_transfer(c.planes[2], first + cold, n - cold, nullptr, src + cold * kKey);
        hot_transfer(c.planes[3], first + cold, n - cold, nullptr, scales + cold * kScaleBytes);
        src = scales + n * kScaleBytes;
    }
#else
    (void) src; (void) first; (void) n; (void) end;
    throw std::logic_error("Inkling V4 host refit is unavailable");
#endif
}

void Inkling2::import_native_state(const uint8_t* src, int64_t pos) {
    if (!v4_ || pos < 1 || pos > opt_.max_context) throw std::logic_error("invalid native Inkling state for V4");
    ck(cudaStreamSynchronize(cs(st_)), "import native Inkling state");
    ck(cudaMemcpy(state_, src, state_n_ * sizeof(float), cudaMemcpyHostToDevice), "import native Inkling state");
    load_swa_state(src + state_n_ * sizeof(float), pos);
    for (int i = 0; i < slots_; ++i) if (!local(i)) {
        caches_[i].sealed = inkling::v4_seal(pos);
        caches_[i].indexed = 0;
    }
    pos_ = pos;
    ahead_pos_ = -1;
    on_state_loaded(pos);
}

size_t Inkling2::swa_state_bytes() const {
    return (slots_ - slots_ / kBlock) * (size_t) std::min(opt_.max_context, kWindow - 1) * kv_bytes() +
           (draft_ ? 2 * (size_t) std::min(opt_.max_context, kWindow) * ds_row_bytes() : 0);
}

size_t Inkling2::extra_bytes() const {
    return swa_state_bytes() + (v4_ ? (slots_ / kBlock) * (size_t) inkling::v4_checkpoint_rows(opt_.max_context) *
                                      (kKey + kScaleBytes) : 0);
}

void Inkling2::ring_state(int visit, int64_t pos, const uint8_t* src, uint8_t* dst) {
    const int64_t keep = std::min(opt_.max_context, kWindow - 1);
    const int64_t first = std::max<int64_t>(0, pos - keep);
    for (const auto& p : caches_[visit].planes) if (p.stride) {
        if (dst) std::memset(dst, 0, (size_t) (keep - (pos - first)) * p.stride);
        for (int64_t i = first; i < pos;) {
            const auto [at, n] = inkling::swa_ring_span(i, pos, swa_plan_.ring_rows);
            const size_t off = (size_t) (i - (pos - keep)) * p.stride, bytes = (size_t) n * p.stride;
            if (dst) ck(cudaMemcpy(dst + off, p.data + at * p.stride, bytes, cudaMemcpyDeviceToHost), "save Inkling SWA");
            else ck(cudaMemcpy(p.data + at * p.stride, src + off, bytes, cudaMemcpyHostToDevice), "load Inkling SWA");
            i += n;
        }
        if (dst) dst += keep * p.stride;
        else src += keep * p.stride;
    }
}

// A drafter window layer's last kWindow rows before `pos`, from the ring (dst) or into it (src): a plane after another,
// the oldest row first, zeros before the sequence's first row.
void Inkling2::ds_ring(int l, int64_t pos, const uint8_t* src, uint8_t* dst) {
    const int64_t keep = std::min(opt_.max_context, kWindow);
    const int64_t first = std::max<int64_t>(0, pos - keep);
    for (const auto& p : ds_cache_[(size_t) l].planes) {
        if (dst) std::memset(dst, 0, (size_t) (keep - (pos - first)) * p.stride);
        for (int64_t i = first; i < pos;) {
            const int64_t at = i % kWindow, n = std::min(pos - i, kWindow - at);
            const size_t off = (size_t) (i - (pos - keep)) * p.stride, bytes = (size_t) n * p.stride;
            if (dst) ck(cudaMemcpy(dst + off, p.data + at * p.stride, bytes, cudaMemcpyDeviceToHost), "save DSpark");
            else ck(cudaMemcpy(p.data + at * p.stride, src + off, bytes, cudaMemcpyHostToDevice), "load DSpark");
            i += n;
        }
        if (dst) dst += keep * p.stride;
        else src += keep * p.stride;
    }
}

void Inkling2::save_card_state(uint8_t* dst) {
    static const bool pack = [] {
        const char* p = std::getenv("STRATA_INKLING_STATE_PACK");
        return p && p[0] == '1' && p[1] == '\0';
    }();
    if (pack && !v4_ && looped_ && try_pack_state(dst)) {
        static const bool logged = [] {
            std::fputs("strata-poly: STRATA_INKLING_STATE_PACK=1: packed checkpoints in expert stage\n", stderr);
            return true;
        }();
        (void) logged;
        return;
    }
    if (v4_) {
        // Bring the seal to the committed position, without modifying its exact hot tail. Packed rows below
        // this checkpoint's seal now exist even if no more inputs are evaluated before a rollback.
        for (int i = 0; i < slots_; ++i) if (!local(i)) seal(caches_[i], pos_);
        if (pack && looped_) {
            static const bool pack_v4 = [] {
                const char* p = std::getenv("STRATA_INKLING_V4_STATE_PACK");
                return p && p[0] == '1' && p[1] == '\0';
            }();
            if (pack_v4 && try_pack_state(dst)) {
                static const bool logged = [] {
                    std::fputs("strata-poly: STRATA_INKLING_V4_STATE_PACK=1: packed checkpoints in expert stage\n",
                               stderr);
                    return true;
                }();
                (void) logged;
                return;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "save hybrid Inkling state");
        uint8_t* out = dst + native_session_state_bytes();
        const int64_t first = inkling::v4_seal(pos_), n = pos_ - first;
        const int64_t keep = inkling::v4_checkpoint_rows(opt_.max_context);
        for (int i = 0; i < slots_; ++i) if (!local(i))
            for (int v = 2; v < 4; ++v) {
                const Plane& p = caches_[i].planes[v];
                const size_t valid = (size_t) n * p.stride;
                std::memset(out + valid, 0, (size_t) (keep - n) * p.stride);
                hot_transfer(p, first, n, out, nullptr);
                out += keep * p.stride;
            }
    }
    Engine::save_card_state(dst);
}

bool Inkling2::try_pack_state(uint8_t* dst) {
    // save_state() joined st_. Use only the complete one-card, non-DSpark layout and the expert stage's
    // currently mapped capacity; never allocate or widen it here.
    if (!dst || draft_ || !direct_stage_ || !stage_ || split_ || next_ || recording_ ||
        lo_ != 0 || hi_ != n_layer_ || n_layer_ != kPhysical || layers_.size() != kPhysical ||
        state_n_ != rec_n_ || rec_n_ != (size_t) slots_ * kConvFloats || !state_ ||
        swa_plan_.ring_rows <= 0 || pos_ < 0 || pos_ > opt_.max_context)
        return false;
    const size_t state_bytes = state_n_ * sizeof(float), bytes = card_state_bytes();
    if (stage_bytes_ < bytes) return false;
    const int64_t keep = std::min(opt_.max_context, kWindow - 1);
    const int64_t first = std::max<int64_t>(0, pos_ - keep);
    const size_t one = (size_t) keep * kv_bytes();
    const size_t prefix_bytes = state_bytes + (slots_ - slots_ / kBlock) * one;
    const int64_t hot_keep = v4_ ? inkling::v4_checkpoint_rows(opt_.max_context) : 0;
    const int64_t hot_first = v4_ ? inkling::v4_seal(pos_) : 0;
    if (bytes != prefix_bytes + (slots_ / kBlock) * (size_t) hot_keep * (kKey + kScaleBytes) ||
        swa_plan_.ring_rows < keep)
        return false;
    if (v4_) {
        if (!q8() || hot_rows_ < hot_keep || pos_ - hot_first > hot_keep) return false;
        for (int i = 0; i < slots_; ++i) if (!local(i)) {
            const auto& p = caches_[i].planes;
            if (!p[2].data || p[2].stride != kKey || !p[3].data || p[3].stride != kScaleBytes) return false;
        }
    }
    for (int i = 0; i < slots_; ++i) if (local(i))
        for (int j = 0; j < 4; ++j) {
            const auto& p = caches_[i].planes[j];
            const size_t stride = j % 2 ? (q8() ? kKey / 32 * sizeof(uint16_t) : 0)
                                       : kKey * (q8() ? 1 : sizeof(uint16_t));
            if (p.stride != stride || (stride && !p.data)) return false;
        }

    // Fault this checkpoint in parallel before the bulk D2H.
    touch_host_pages(dst, bytes);

    // stage_ no longer holds weights, including if an enqueue below throws. clear() retains capacity.
    fence_stage("pack Inkling state");
    ck(cudaMemsetAsync(stage_, 0, bytes, cs(st_)), "pack Inkling state padding");
    ck(cudaMemcpyAsync(stage_, state_, state_bytes, cudaMemcpyDeviceToDevice, cs(st_)),
       "pack Inkling convolution state");
    for (int i = 0; i < slots_; ++i) if (local(i)) {
        uint8_t* plane = stage_ + state_bytes + (i - i / kBlock) * one;
        for (const auto& p : caches_[i].planes) if (p.stride) {
            // Same source row, destination padding and oldest-first order as ring_state().
            for (int64_t row = first; row < pos_;) {
                const auto [at, count] = inkling::swa_ring_span(row, pos_, swa_plan_.ring_rows);
                const size_t off = (size_t) (row - (pos_ - keep)) * p.stride;
                ck(cudaMemcpyAsync(plane + off, p.data + at * p.stride, (size_t) count * p.stride,
                                   cudaMemcpyDeviceToDevice, cs(st_)), "pack Inkling SWA state");
                row += count;
            }
            plane += (size_t) keep * p.stride;
        }
    }
    if (v4_) {
        // Unlike SWA there is no left padding. Keep the native Q8 tail in chronological order, then zeros.
        uint8_t* plane = stage_ + prefix_bytes;
        for (int i = 0; i < slots_; ++i) if (!local(i))
            for (int v = 2; v < 4; ++v) {
                const Plane& p = caches_[i].planes[v];
                for (int64_t row = hot_first; row < pos_;) {
                    const int64_t at = row % hot_rows_, count = std::min(pos_ - row, hot_rows_ - at);
                    ck(cudaMemcpyAsync(plane + (size_t) (row - hot_first) * p.stride, p.data + at * p.stride,
                                       (size_t) count * p.stride, cudaMemcpyDeviceToDevice, cs(st_)),
                       "pack Inkling hot V state");
                    row += count;
                }
                plane += (size_t) hot_keep * p.stride;
            }
    }
    ck(cudaMemcpyAsync(dst, stage_, bytes, cudaMemcpyDeviceToHost, cs(st_)), "save packed Inkling state");
    ck(cudaStreamSynchronize(cs(st_)), "save packed Inkling state");
    // No caller can start its next prefetch or narrow/unmap stage_ until all copies above have completed.
    return true;
}

bool Inkling2::try_unpack_state(const uint8_t* src, int64_t pos) {
    static const bool pack = [] {
        const char* p = std::getenv("STRATA_INKLING_STATE_PACK");
        return p && p[0] == '1' && p[1] == '\0';
    }();
    if (!pack || !src || draft_ || v4_ || !looped_ || !direct_stage_ || !stage_ || split_ || next_ || recording_ ||
        lo_ != 0 || hi_ != n_layer_ || n_layer_ != kPhysical || layers_.size() != kPhysical ||
        state_n_ != rec_n_ || rec_n_ != (size_t) slots_ * kConvFloats || !state_ ||
        swa_plan_.ring_rows <= 0 || pos < 0 || pos > opt_.max_context)
        return false;
    const size_t state_bytes = state_n_ * sizeof(float), bytes = card_state_bytes();
    if (stage_bytes_ < bytes) return false;
    const int64_t keep = std::min(opt_.max_context, kWindow - 1);
    const int64_t first = std::max<int64_t>(0, pos - keep);
    const size_t one = (size_t) keep * kv_bytes();
    if (bytes != state_bytes + (slots_ - slots_ / kBlock) * one || swa_plan_.ring_rows < keep) return false;
    for (int i = 0; i < slots_; ++i) if (local(i))
        for (int j = 0; j < 4; ++j) {
            const auto& p = caches_[i].planes[j];
            const size_t stride = j % 2 ? (q8() ? kKey / 32 * sizeof(uint16_t) : 0)
                                       : kKey * (q8() ? 1 : sizeof(uint16_t));
            if (p.stride != stride || (stride && !p.data)) return false;
        }
    fence_stage("unpack Inkling state");
    ck(cudaMemcpyAsync(stage_, src, bytes, cudaMemcpyHostToDevice, cs(st_)), "load packed Inkling state");
    ck(cudaMemcpyAsync(state_, stage_, state_bytes, cudaMemcpyDeviceToDevice, cs(st_)),
       "unpack Inkling convolution state");
    for (int i = 0; i < slots_; ++i) {
        if (!local(i)) {
            caches_[i].indexed = std::min(caches_[i].indexed, (int) (pos / inkling::kKvPage));
            continue;
        }
        const uint8_t* plane = stage_ + state_bytes + (i - i / kBlock) * one;
        for (const auto& p : caches_[i].planes) if (p.stride) {
            for (int64_t row = first; row < pos;) {
                const auto [at, count] = inkling::swa_ring_span(row, pos, swa_plan_.ring_rows);
                const size_t off = (size_t) (row - (pos - keep)) * p.stride;
                ck(cudaMemcpyAsync(p.data + at * p.stride, plane + off, (size_t) count * p.stride,
                                   cudaMemcpyDeviceToDevice, cs(st_)), "unpack Inkling SWA state");
                row += count;
            }
            plane += (size_t) keep * p.stride;
        }
    }
    ck(cudaStreamSynchronize(cs(st_)), "load packed Inkling state");
    return true;
}

void Inkling2::on_reset() {
    ring_valid_lo_ = 0;
    ring_valid_hi_ = 0;
    ring_high_water_ = 0;
}

void Inkling2::on_state_loaded(int64_t pos) {
    const int64_t keep = std::min(opt_.max_context, kWindow - 1);
    ring_valid_lo_ = std::max<int64_t>(0, pos - keep);
    ring_valid_hi_ = pos;
    ring_high_water_ = pos;
}

bool Inkling2::has_swa_delta() const {
    const int64_t keep = std::min(opt_.max_context, kWindow - 1);
    return looped_ && q8() && !v4_ && !k256_ && !draft_ && !split_ && !next_ &&
           opt_.batch == 0 && bound_ == 0 && lo_ == 0 && hi_ == n_layer_ &&
           n_layer_ == kPhysical && layers_.size() == kPhysical &&
           state_n_ == rec_n_ && rec_n_ == (size_t) slots_ * kConvFloats &&
           state_ != nullptr && swa_plan_.ring_rows >= keep;
}

size_t Inkling2::conv_state_bytes() const { return has_swa_delta() ? state_n_ * sizeof(float) : 0; }

size_t Inkling2::swa_row_bytes() const {
    return has_swa_delta() ? (slots_ - slots_ / kBlock) * kv_bytes() : 0;
}

Engine::SwaRange Inkling2::resident_swa_rows() const {
    if (!has_swa_delta() || win_ != 0 || ring_valid_lo_ == INT64_MAX) return {0, 0};
    const int64_t hi = std::min(ring_valid_hi_, pos_);
    if (ring_valid_lo_ >= hi) return {0, 0};
    return {ring_valid_lo_, hi};
}

void Inkling2::save_conv_state(uint8_t* dst) {
    if (!has_swa_delta() || !dst || win_ != 0 || recording_)
        throw std::logic_error("save_conv_state: unavailable or unsettled engine state");
    ck(cudaStreamSynchronize(cs(st_)), "save Inkling conv state");
    const size_t bytes = state_n_ * sizeof(float);
    touch_host_pages(dst, bytes);
    ck(cudaMemcpy(dst, state_, bytes, cudaMemcpyDeviceToHost), "save Inkling conv state");
}

void Inkling2::load_conv_state(const uint8_t* src, int64_t pos) {
    if (!has_swa_delta() || !src || win_ != 0 || recording_ || pos < 0 || pos > opt_.max_context)
        throw std::logic_error("load_conv_state: invalid state or position");
    if (expert_join_layers_) settle_swaps();
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "load Inkling conv state");
    ck(cudaStreamSynchronize(cs(st_)), "load Inkling conv state");
    ck(cudaMemcpy(state_, src, state_n_ * sizeof(float), cudaMemcpyHostToDevice), "load Inkling conv state");
    pos_ = pos;
    ahead_pos_ = -1;
    on_state_loaded(pos);
    if (uses_dflash2()) rewind_features(pos);
}

void Inkling2::save_swa_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (!has_swa_delta() || !dst || win_ != 0 || recording_ || first < 0 || n <= 0 ||
        n > swa_plan_.ring_rows || first > pos_ || n > pos_ - first)
        throw std::logic_error("save_swa_rows: invalid range or unsettled state");
    const SwaRange live = resident_swa_rows();
    if (first < live.lo || first + n > live.hi)
        throw std::logic_error("save_swa_rows: requested rows are no longer resident in the SWA ring");
    const size_t total = (size_t) n * swa_row_bytes();
    touch_host_pages(dst, total);
    if (direct_stage_ && stage_ && stage_bytes_ >= total) {
        fence_stage("pack Inkling SWA rows");
        uint8_t* out = stage_;
        for (int i = 0; i < slots_; ++i) if (local(i)) {
            for (const auto& p : caches_[i].planes) if (p.stride) {
                for (int64_t row = first; row < first + n;) {
                    const auto [at, count] = inkling::swa_ring_span(row, first + n, swa_plan_.ring_rows);
                    const size_t bytes = (size_t) count * p.stride;
                    ck(cudaMemcpyAsync(out, p.data + at * p.stride, bytes, cudaMemcpyDeviceToDevice, cs(st_)),
                       "pack Inkling SWA rows");
                    out += bytes;
                    row += count;
                }
            }
        }
        ck(cudaMemcpyAsync(dst, stage_, total, cudaMemcpyDeviceToHost, cs(st_)), "save packed Inkling SWA rows");
        ck(cudaStreamSynchronize(cs(st_)), "save packed Inkling SWA rows");
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "save Inkling SWA rows");
    uint8_t* out = dst;
    for (int i = 0; i < slots_; ++i) if (local(i)) {
        for (const auto& p : caches_[i].planes) if (p.stride) {
            for (int64_t row = first; row < first + n;) {
                const auto [at, count] = inkling::swa_ring_span(row, first + n, swa_plan_.ring_rows);
                const size_t bytes = (size_t) count * p.stride;
                ck(cudaMemcpyAsync(out, p.data + at * p.stride, bytes, cudaMemcpyDeviceToHost, cs(st_)),
                   "save Inkling SWA rows");
                out += bytes;
                row += count;
            }
        }
    }
    ck(cudaStreamSynchronize(cs(st_)), "save Inkling SWA rows");
}

void Inkling2::load_swa_rows(const uint8_t* src, int64_t from, int64_t count,
                             int64_t first, int64_t n, int64_t target_pos) {
    if (!has_swa_delta() || !src || win_ != 0 || recording_ ||
        from < 0 || count <= 0 || first < from || n <= 0 || first - from > count || n > count - (first - from) ||
        target_pos < 0 || target_pos > opt_.max_context || n > swa_plan_.ring_rows ||
        first < std::max<int64_t>(0, target_pos - swa_plan_.ring_rows) || first + n > target_pos)
        throw std::logic_error("load_swa_rows: invalid range or target position");
    // Invalidate live SWA provenance while overwriting ring slots; load_conv_state() publishes the restored window.
    ring_valid_lo_ = INT64_MAX;
    ring_valid_hi_ = 0;
    const size_t total = (size_t) n * swa_row_bytes();
    if (first == from && n == count && direct_stage_ && stage_ && stage_bytes_ >= total) {
        fence_stage("unpack Inkling SWA rows");
        ck(cudaMemcpyAsync(stage_, src, total, cudaMemcpyHostToDevice, cs(st_)), "load packed Inkling SWA rows");
        const uint8_t* in = stage_;
        for (int i = 0; i < slots_; ++i) if (local(i)) {
            for (const auto& p : caches_[i].planes) if (p.stride) {
                for (int64_t row = first; row < first + n;) {
                    const auto [at, cnt] = inkling::swa_ring_span(row, first + n, swa_plan_.ring_rows);
                    const size_t bytes = (size_t) cnt * p.stride;
                    ck(cudaMemcpyAsync(p.data + at * p.stride, in, bytes, cudaMemcpyDeviceToDevice, cs(st_)),
                       "unpack Inkling SWA rows");
                    in += bytes;
                    row += cnt;
                }
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "load packed Inkling SWA rows");
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "load Inkling SWA rows");
    for (int i = 0; i < slots_; ++i) if (local(i)) {
        for (const auto& p : caches_[i].planes) if (p.stride) {
            const uint8_t* plane_src = src + (size_t) (first - from) * p.stride;
            for (int64_t row = first; row < first + n;) {
                const auto [at, cnt] = inkling::swa_ring_span(row, first + n, swa_plan_.ring_rows);
                const size_t bytes = (size_t) cnt * p.stride;
                ck(cudaMemcpyAsync(p.data + at * p.stride, plane_src, bytes, cudaMemcpyHostToDevice, cs(st_)),
                   "load Inkling SWA rows");
                plane_src += bytes;
                row += cnt;
            }
            src += (size_t) count * p.stride;
        }
    }
    ck(cudaStreamSynchronize(cs(st_)), "load Inkling SWA rows");
}

void Inkling2::save_layer(int il, int64_t pos, uint8_t* dst) {
    if (draft_ && il == kPhysical - 1) {   // the drafter's rings, behind the model's
        uint8_t* at = dst + state_n_ * sizeof(float) +
                      (slots_ - slots_ / kBlock) * (size_t) std::min(opt_.max_context, kWindow - 1) * kv_bytes();
        for (int l = 0; l < kDsLayers; ++l)
            if (ds_swa(l)) {
                ds_ring(l, pos, nullptr, at);
                at += (size_t) std::min(opt_.max_context, kWindow) * ds_row_bytes();
            }
    }
    for (int i = 0; i < slots_; ++i) if (physical(i) == il) {
        const size_t at = (size_t) i * kConvFloats;
        ck(cudaMemcpy(dst + at * sizeof(float), state_ + at, kConvFloats * sizeof(float), cudaMemcpyDeviceToHost),
           "save Inkling convolution");
        if (local(i)) {
            const size_t offset = (i - i / kBlock) * (size_t) std::min(opt_.max_context, kWindow - 1) * kv_bytes();
            ring_state(i, pos, nullptr, dst + state_n_ * sizeof(float) + offset);
        }
    }
}

void Inkling2::load_swa_state(const uint8_t* src, int64_t pos) {
    const size_t one = (size_t) std::min(opt_.max_context, kWindow - 1) * kv_bytes();
    for (int i = 0; i < slots_; ++i) if (local(i)) {
        ring_state(i, pos, src, nullptr);
        src += one;
    }
    if (draft_)
        for (int l = 0; l < kDsLayers; ++l)
            if (ds_swa(l)) {
                ds_ring(l, pos, src, nullptr);
                src += (size_t) std::min(opt_.max_context, kWindow) * ds_row_bytes();
            }
}

void Inkling2::load_extra(const uint8_t* src, int64_t pos) {
    load_swa_state(src, pos);
    src += swa_state_bytes();
    const int keep = inkling::v4_checkpoint_rows(opt_.max_context);
    for (int i = 0; i < slots_; ++i) if (!local(i)) {
        Cache& c = caches_[i];
        c.indexed = std::min(c.indexed, (int) (pos / inkling::kKvPage));
        if (!v4_) continue;
        const int64_t first = inkling::v4_seal(pos), n = pos - first;
        for (int v = 2; v < 4; ++v) {
            const Plane& p = c.planes[v];
            hot_transfer(p, first, n, nullptr, src);
            src += keep * p.stride;
        }
        c.sealed = first;
    }
}

size_t Inkling2::assign_attention_scratch() {
    // A tile takes kValueTile scores and one kHead-wide partial value vector per query head. Keep room
    // for a single query at the configured limit, but share that room across queries on shorter prefixes.
    constexpr int target_tiles = (1 << 20) / (kHeads * kValueTile);
    attend_tiles_ = std::max(div_up(opt_.max_context, kValueTile),
                             std::min(target_tiles, rows_ * div_up(opt_.max_context, kValueTile)));
    const size_t start = scratch_at_;
    scores_ = fbuf(inkling::plain_score_floats(attend_tiles_));
    partial_ = fbuf(inkling::plain_partial_floats(attend_tiles_));
    const size_t plain_end = scratch_at_;
    if (!decode_) return plain_end - start;
    // Plain attention needs both buffers together. Decode, verifiers and hybrid attention only use chunks_.
    if (inkling_scratch_alias_) scratch_at_ = start;
    const size_t chunk_start = scratch_at_;
    chunks_ = fbuf((uses_exact_verifier() ? inkling::verifier_group4_floats() : inkling::decode_floats()) +
                   (k256_ && inkling::k256_worthwhile(opt_.max_context) ? inkling::k256_scratch_floats() : 0));
    const size_t separate = plain_end - start + scratch_at_ - chunk_start;
    scratch_at_ = std::max(plain_end, scratch_at_);
    return separate;
}

size_t Inkling2::assign_head_scratch() {
    const size_t n = rows_, width = n * kWidth;
    const size_t start = scratch_at_;
    q_ = fbuf(n * kQuery);
    k_ = fbuf(n * kKey);
    v_ = fbuf(n * kKey);
    att_ = fbuf(n * kQuery);
    gate_ = fbuf(n * kQuery);
    rel_ = fbuf(n * kHeads * kRelative);
    sink_ = fbuf(n * kHeads);
    taps_ = fbuf(n * kKv * kTaps);
    if (!inkling_scratch_alias_) halo_ = fbuf((size_t) div_up(rows_, kConvSpan) * 3 * kWidth);
    const size_t attention_start = scratch_at_;
    const size_t attention_separate = assign_attention_scratch();
    const size_t attention_saved = attention_separate - (scratch_at_ - attention_start);
    if (decode_) {
        taps2_ = fbuf(n * kKv * kTaps);
        attq_ = fbuf((size_t) kStageRows * (kQuery / 32) * 36 / sizeof(float));   // Q8_1: 36 bytes a block of 32
        kq8_ = fbuf((size_t) (kWidth / 32) * 36 / sizeof(float));
        vq8_ = fbuf((size_t) (kWidth / 32) * 36 / sizeof(float));
        // heads(): the three streams of up to kStageRows - 1 decode rows
        const size_t w3 = 3 * (size_t) kStageRows * kWidth;
        s3cur_ = fbuf(w3);
        s3msg_ = fbuf(w3);
        s3pair_ = fbuf(2 * w3);
        s3rank_ = fbuf(3 * (size_t) kStageRows * kRank);
        s3in_ = fbuf(w3);
        s3q8_ = fbuf(3 * (size_t) kStageRows * kernels::native_q8_1_bytes(kWidth) / sizeof(float));
    }
    for (auto& x : input_) x = fbuf(width);
    if (inkling_scratch_alias_) assign_control_scratch();
    return scratch_at_ - start + attention_saved;
}

void Inkling2::assign_control_scratch() {
    const size_t n = rows_, width = n * kWidth;
    msg_ = fbuf(width);
    pair_ = fbuf(2 * width);
    rank_ = fbuf(n * kRank);
    gain_ = fbuf(width);
    forget_ = fbuf(width);
}

void Inkling2::assign_scratch() {
    const size_t n = rows_, width = n * kWidth;
    // Large convolutions need the halo in both the head and the tail. Keep it outside the aliased views.
    if (inkling_scratch_alias_) halo_ = fbuf((size_t) div_up(rows_, kConvSpan) * 3 * kWidth);
    else assign_head_scratch();
    if (swa_plan_.stage_rows) {
        // fbuf() runs first without a backing allocation. Budget dedicated space in both
        // passes; bind a borrowed slice only once input_[0] has its real pointer.
        uint8_t* stage = nullptr;
        if (swa_plan_.borrow_input) {
            // Sink projection is the last reader on a local visit. It, staging, attention,
            // commit, and the next writer (including drafter_kept()) all use st_.
            stage = (uint8_t*) input_[0];
            if (stage) {
                constexpr size_t align = inkling::kSwaCopyAlign;
                stage += (align - (uintptr_t) stage % align) % align;
            }
        } else stage = (uint8_t*) fbuf(swa_plan_.scratch_bytes / sizeof(float));
        // The HIP allocation and every fbuf offset are at least 16-byte aligned; so are the plane strides.
        const size_t wide = kKey * (q8() ? 1 : sizeof(uint16_t));
        const size_t scale = q8() ? kKey / 32 * sizeof(uint16_t) : 0;
        for (int j = 0; j < 4; ++j) {
            const size_t stride = j % 2 ? scale : wide;
            swa_stage_.planes[j] = {stride ? stage : nullptr, stride};
            if (stage) stage += (size_t) swa_plan_.stage_rows * stride;
        }
    }
    for (auto& x : depth_) x = fbuf(width);
    prelude_ = fbuf(width);
    bank0_ = fbuf(width);
    bank1_ = fbuf(width);
    if (guide_ != Guide::kOff) {
        if (draft_ || uses_dflash2() || v4_ || k256_)
            throw std::runtime_error("STRATA_INKLING_LOOPCD: not with a drafter, V4 or K256");
        if (reference_coda()) {
            ref_rows_ = std::max(1, opt_.window);
            ref_h_ = fbuf((size_t) ref_rows_ * kWidth);
            ref_z_ = fbuf((size_t) ref_rows_ * n_vocab_);
            ref_w_ = fbuf((size_t) ref_rows_);
            if (const char* p = std::getenv("STRATA_INKLING_LOOPCD_PAIRED")) paired_ = std::strcmp(p, "0") != 0;
            if (const char* p = std::getenv("STRATA_INKLING_LOOPCD_SKIP")) ref_skip_ = std::strcmp(p, "0") != 0;
            if (paired_ && output_.type == GGML_TYPE_Q6_K && head_warps_) {
                const int pr = std::min(2 * ref_rows_, 8);
                pair_h_ = fbuf((size_t) pr * kWidth);
                pair_z_ = fbuf((size_t) pr * n_vocab_);
                pair_q8_ = fbuf((size_t) pr * kernels::native_q8_1_bytes(kWidth) / sizeof(float) + 1);
            } else paired_ = false;
        } else if (guide_ == Guide::kHidden && ref_pass_ == 1) {   // Hidden from pass 1: visit 30 overwrites the banks
            hid_x_ = fbuf(width);
            hid_b_ = fbuf(width);
        }
    }
    if (!inkling_scratch_alias_) assign_control_scratch();
    if (uses_dflash2()) {
        df_taps_ = fbuf(4 * width);
        if (df_taps_ && !dflash2_) {
            if (rdna3_exact_multi_ ? output_.type != GGML_TYPE_Q5_K : output_.type != GGML_TYPE_Q6_K)
                throw std::runtime_error("DFlash2 requires a Q6_K target head on RDNA2 or a Q5_K target head on RDNA3");
            ck(cudaStreamSynchronize(cs(st_)), "share target head with DFlash2");
            dflash2_ = std::make_unique<dflash2::Runtime>(opt_.dflash2_model.c_str(), opt_.model.c_str(), output_.p);
        }
    }
    if (!draft_) return;
    ds_taps_ = fbuf(3 * width);
    const size_t b = kDsBlock;
    ds_x_ = fbuf(b * kWidth);
    ds_xa_ = fbuf(b * kWidth);
    ds_q_ = fbuf(b * kQuery);
    ds_qr_ = fbuf(b * kQuery);
    ds_k_ = fbuf(b * kKey);
    ds_kr_ = fbuf(b * kKey);
    ds_v_ = fbuf(b * kKey);
    ds_ao_ = fbuf(b * kQuery);
    ds_out_ = fbuf(b * kWidth);
    ds_g_ = fbuf(b * kDsFfn);
    ds_u_ = fbuf(b * kDsFfn);
    ds_h_ = fbuf(b * kDsFfn);
    ds_cur_ = fbuf(b * kWidth);
    ds_base_ = fbuf((b - 1) * (size_t) n_vocab_);
    ds_state_ = fbuf(kDsRank);
    ds_w1row_ = fbuf(kDsRank);
    ds_jx_ = fbuf(2 * kDsRank + 2 * kWidth);
    ds_jo_ = fbuf(3 * kDsRank);
    ds_lat_ = fbuf(kDsRank);
    ds_att_ = fbuf(dspark::attend_floats());
    ds_b2_ = fbuf((size_t) n_vocab_);
    ds_w2_ = (uint16_t*) fbuf(((size_t) kDsRank * n_vocab_ + 1) / 2);
    if (!ds_host_) ds_host_ = (float*) hmalloc(b * kWidth * sizeof(float), "pinned memory");
    ds_head_ready_ = false;
}

void Inkling2::conv(float* x, float* state, const float* w, const float* dynamic, int width, int n) {
    if (n <= kConvSpan) {
        conv_kernel<<<div_up(width, kThreads), kThreads, 0, cs(st_)>>>(x, state, w, dynamic, width, n);
        return;
    }
    const dim3 grid(div_up(width, kThreads), div_up(n, kConvSpan));
    conv_halo_kernel<<<grid, kThreads, 0, cs(st_)>>>(x, state, halo_, width);
    conv_span_kernel<<<grid, kThreads, 0, cs(st_)>>>(x, state, halo_, w, dynamic, width, n);
}

void Inkling2::copy_swa(const Cache& live, int ring_head, int stage_head, int n, bool gather) {
    if (!n) return;
    SwaCopyPlanes p{};
    for (int j = 0; j < 4; ++j) {
        p.ring[j] = (uint4*) live.planes[j].data;
        p.stage[j] = (uint4*) swa_stage_.planes[j].data;
        p.stride[j] = (int) (live.planes[j].stride / sizeof(uint4));
    }
    const dim3 grid(div_up(n * p.stride[0], kThreads), 4);
    const int ring = swa_plan_.ring_rows;
    if (gather) swa_tail_copy<true><<<grid, kThreads, 0, cs(st_)>>>(p, ring, ring_head, stage_head, n);
    else swa_tail_copy<false><<<grid, kThreads, 0, cs(st_)>>>(p, ring, ring_head, stage_head, n);
    ck(cudaGetLastError(), gather ? "gather Inkling SWA" : "commit Inkling SWA");
}

void Inkling2::store(const float* x, Cache& c, int side, int64_t pos, int ring, int n) {
    auto& values = c.planes[2 * side];
    auto& scales = c.planes[2 * side + 1];
    if (ring) pos %= ring;
    for (int at = 0; at < n;) {
        const int m = ring ? std::min(n - at, ring - (int) pos) : n;
        if (q8()) store_q8(x, (int8_t*) values.data, (uint16_t*) scales.data, kKey, pos, m, st_);
        else store_f16(x, (uint16_t*) values.data, kKey, pos, m, st_);
        at += m;
        x += (size_t) m * kKey;
        pos = 0;
    }
}

void Inkling2::attention(const Block& b, int n) {
    const bool swa = local(visit_);
    const bool hybrid = v4_ && !swa;
    Cache& live = caches_[visit_];
    const int live_ring = swa ? swa_plan_.ring_rows : 0;
    const auto layout = swa && swa_plan_.stage_rows ? inkling::swa_stage_layout(pos_, kWindow)
                                                    : inkling::SwaStageLayout{};
    const bool staged = swa && swa_plan_.stage_rows && !layout.fits_ring(n, live_ring);
    Cache& c = staged ? swa_stage_ : live;
    const int ring = staged ? 0 : live_ring;
    // Only the target local attention uses this shifted coordinate. Relative distances and the
    // capped decode span are identical, and the shift is a multiple of the Flash key tile.
    const int64_t pos = staged ? layout.append() : pos_;
    if (staged) copy_swa(live, (int) (layout.first % live_ring), layout.head, layout.history, true);
    if (kv_stored_) {
        kv_stored_ = false;
    } else if (fused(n) && q8() && !hybrid) {
        const int blocks = 2 * (kKey / 32) * n;
        store2_q8_kernel<<<div_up(blocks, 256), 256, 0, cs(st_)>>>(
            k_, v_, (int8_t*) c.planes[0].data, (__half*) c.planes[1].data, (int8_t*) c.planes[2].data,
            (__half*) c.planes[3].data, pos, ring, n);
    } else {
        store(k_, c, 0, pos, ring, n);
        store(v_, c, 1, pos, hybrid ? hot_rows_ : ring, n);
    }
    inkling::Attend a;
    a.q = q_;
    a.rel = rel_;
    a.table = fp(b.table);
    a.sink = sink_;
    a.gate = gate_;
    a.k = {c.planes[0].data, (const uint16_t*) c.planes[1].data};
    a.v = {c.planes[2].data, (const uint16_t*) c.planes[3].data};
    a.pos = pos;
    a.n = n;
    a.window = swa ? kWindow : 0;
    a.ring = ring;
    a.out = att_;
    if (exact_window_ && n > 1 && (c.index || (hybrid && c.sealed)))
        throw std::logic_error("Inkling exact verifier does not support sparse or mixed V4 attention");
    const inkling::V4View mixed = hybrid ? inkling::V4View{
        {c.cold_v[0].data, (const uint16_t*) c.cold_v[1].data}, c.sealed, hot_rows_} : inkling::V4View{};
    if (c.index) {
        // A rewind can leave a partial last page that is about to be overwritten. No entry at or after that
        // page survives, even when the current run is interrupted before its Engine position advances.
        const int first = std::min(c.indexed, (int) (pos_ / inkling::kKvPage));
        const int stop = (int) ((pos_ + n) / inkling::kKvPage);
        inkling::k256_build(a.k, c.index, first, stop, cs(st_));
        c.indexed = stop;
        if (serial_decode_ && n == 1 && !windowed_ && inkling::attend_k256(a, mixed, c.index, chunks_, cs(st_), attq_))
            return;
    }
    // The original readers remain valid while the hot ring is unwrapped and no V4 row can be visible yet.
    if (hybrid && c.sealed) {
        void* q8_out = fused(n) ? attq_ : nullptr;
        if (suffix_h2_ && n >= kStageRows && inkling::try_attend_compact_suffix_h2(a, mixed, chunks_, cs(st_), q8_out)) {
            if (!suffix_h2_calls_) {
                suffix_h2_first_pos_ = pos_;
                suffix_h2_first_rows_ = n;
            }
            ++suffix_h2_calls_;
            suffix_h2_rows_ += n;
            suffix_h2_last_pos_ = pos_;
            suffix_h2_last_rows_ = n;
            return;
        }
        inkling::attend_v4(a, mixed, chunks_, cs(st_), q8_out);
        return;
    }
    // Prompt batches only: a token's answer and short calls keep the plain kernels and their sums.
    if (flash_ && n >= kStageRows) {
        void* prestage = !swa && !hybrid && !c.index && inkling::h2_prestage_shape(pos_, n) ? h2_prestage_scratch_ : nullptr;
        inkling::attend_flash(a, cs(st_), prestage);
    }
    else if (decode_ && n < kStageRows) {
        if (exact_window_ && n > 1)
            inkling::attend_verifier(a, chunks_, uses_exact_verifier() ? inkling::verifier_group4_floats()
                                                                      : inkling::decode_floats(),
                                     cs(st_), attq_, uses_exact_verifier());
        else inkling::attend_decode(a, chunks_, cs(st_), attq_, ds_attend_group_);
    }
    else inkling::attend_plain(a, scores_, partial_, attend_tiles_, cs(st_));
    if (staged) {
        // Only new rows need copying back. Short/verifier calls already wrote into their own ring.
        const int count = std::min(n, live_ring), skip = n - count;
        copy_swa(live, (int) ((pos_ + skip) % live_ring), layout.append() + skip, count, false);
    }
}

void Inkling2::depth_mix(const float* query, float* dst, int first, int n) {
    static_assert(kWidth == kRowWidth);
    const size_t at = (size_t) first * kWidth;
    MixInputs m{};
    for (int i = 0; i < depth_n_; ++i) m.x[i] = depth_[i] + at;
    m.x[depth_n_] = r_ + at;
    mix_kernel<<<n, kThreads, 0, cs(st_)>>>(m, depth_n_ + 1, query, dst);
}

// Both formats use the same previous-pass bank; they store its Q, K, V and FFN query rows differently.
const float* Inkling2::message_query(const Block& b, int il, int stream) const {
    if (loop_layout_) return fp(b.message_query) + stream * kWidth;
    const size_t row = 2 * (size_t) (il - kStart) + (stream >= 2 ? 1 : 0);
    return fp(stream == 0 || stream == 3 ? loop_query_ : loop_kv_query_) + row * kWidth;
}

void Inkling2::control(const Block& b, int il, int stream, float* in, int n) {
    const float* query = message_query(b, il, stream);
    if (fused(n)) control_in_kernel<<<n, kThreads, 0, cs(st_)>>>(bank0_, bank1_, query, in, msg_, pair_);
    else {
        mix_kernel<<<n, kThreads, 0, cs(st_)>>>(MixInputs{{bank0_, bank1_}}, 2, query, msg_);
        rms_norm(in, nullptr, pair_, kWidth, n, 1.e-6f, st_, 2 * kWidth);
        rms_norm(msg_, nullptr, pair_ + kWidth, kWidth, n, 1.e-6f, st_, 2 * kWidth);
    }
    const Control& c = b.control[stream];
    if (fused(n) && c.gain.type == kTypeF32 && c.forget.type == kTypeF32 && c.gain.scale == 1.f &&
        c.forget.scale == 1.f) {
        lin(c.down, pair_, rank_, n);
        control_out_kernel<float><<<dim3(kWidth / 32, n), 256, 0, cs(st_)>>>(fp(c.gain), fp(c.forget), rank_, msg_, in,
                                                                             kRank);
        return;
    }
    if (fused(n) && c.gain.type == kTypeF32H && c.forget.type == kTypeF32H) {
        lin(c.down, pair_, rank_, n);
        control_out_kernel<uint16_t><<<dim3(kWidth / 32, n), 256, 0, cs(st_)>>>(
            (const uint16_t*) c.gain.p, (const uint16_t*) c.forget.p, rank_, msg_, in, kRank);
        return;
    }
    lin(c.down, pair_, rank_, n);
    lin(c.gain, rank_, gain_, n);
    lin(c.forget, rank_, forget_, n);
    control_kernel<<<div_up(n * kWidth, kThreads), kThreads, 0, cs(st_)>>>(in, msg_, gain_, forget_, n * kWidth);
}

// Decode rows of a visit with three streams (q, k, v): each stream's mix, control and norm as control() and
// layer_head()'s loop do them, all three in each launch, into s3in_ (the streams one after the other).  Five launches
// in place of fifteen with the control, two in place of six without; every row bit for bit the per-stream launches'.
// False, and nothing launched, where the per-stream path has to run (a prompt batch, the first layer, a control that
// is not the F32 products control() fuses).
bool Inkling2::heads(const Block& b, int il, bool swa, bool loop, int n, const Dev* const* norm) {
    if (!fused(n) || il == 0 || !s3in_ || depth_n_ + 1 > 5) return false;
    // all nine control matrices F32, or all nine BF16-exact halves (kTypeF32H)
    const bool halves = loop && b.control[0].down.type == kTypeF32H;
    const uint32_t kind = halves ? kTypeF32H : kTypeF32;
    if (loop)
        for (const Control& c : {b.control[0], b.control[1], b.control[2]})
            if (c.down.type != kind || c.down.scale != 1.f || c.gain.type != kind || c.forget.type != kind ||
                c.gain.scale != 1.f || c.forget.scale != 1.f || c.down.n_in != 2 * kWidth || c.down.n_out != kRank)
                return false;
    const size_t w = (size_t) n * kWidth;
    MixInputs m{};
    for (int i = 0; i < depth_n_; ++i) m.x[i] = depth_[i];
    m.x[depth_n_] = r_;
    Streams3 ms{};
    for (int i = 0; i < 3; ++i) {
        ms.query[i] = fp(b.aquery) + (swa ? 0 : i * kWidth);
        ms.out[i] = s3cur_ + i * w;
    }
    mix3_kernel<<<dim3(n, 3), kThreads, 0, cs(st_)>>>(m, depth_n_ + 1, ms);
    if (loop) {
        Control3 c{};
        F32Segments down;
        for (int i = 0; i < 3; ++i) {
            c.query[i] = message_query(b, il, i);
            c.cur[i] = s3cur_ + i * w;
            c.msg[i] = s3msg_ + i * w;
            c.pair[i] = s3pair_ + 2 * i * w;
            if (halves) {
                c.gain_h[i] = (const uint16_t*) b.control[i].gain.p;
                c.forget_h[i] = (const uint16_t*) b.control[i].forget.p;
                down.h[i] = (const uint16_t*) b.control[i].down.p;
            } else {
                c.gain[i] = fp(b.control[i].gain);
                c.forget[i] = fp(b.control[i].forget);
                down.w[i] = fp(b.control[i].down);
            }
            c.rank[i] = s3rank_ + (size_t) i * n * kRank;
            down.x[i] = c.pair[i];
            down.y[i] = s3rank_ + (size_t) i * n * kRank;
        }
        control_in3_kernel<<<dim3(n, 3), kThreads, 0, cs(st_)>>>(bank0_, bank1_, c);
        // lin(c.down, pair_, rank_, n) of each stream: gemv_f32_waves() with a row of outputs to its input
        gemv_f32_waves_segments(down, 3, 2 * kWidth, kRank, kRank, n, st_);
        if (halves) control_out3_kernel<uint16_t><<<dim3(kWidth / 32, n, 3), 256, 0, cs(st_)>>>(c, kRank);
        else control_out3_kernel<float><<<dim3(kWidth / 32, n, 3), 256, 0, cs(st_)>>>(c, kRank);
    }
    if (norm_q8_) {   // the three stream norms and their Q8_1 in one launch (s3in_ then already Q8_1 in s3q8_)
        kernels::NormQ8Row rs[3];
        // a stream's Q8_1 rows are n of them, back to back as the flat quantize laid them out: the stream's
        // slot in s3q8_ starts n rows in (layer_head's `wq` below reads at the same stride)
        const size_t wq = (size_t) n * kernels::native_q8_1_bytes(kWidth);
        for (int i = 0; i < 3; ++i)
            rs[i] = {s3cur_ + i * w, fp(*norm[i]), s3in_ + i * w, (uint8_t*) s3q8_ + i * wq};
        kernels::native_rms_norm_q8_1_rows(rs, 3, kWidth, n, rms_eps_, sum_threads(kWidth), st_);
        return true;
    }
    NormSegments ns;
    for (int i = 0; i < 3; ++i) {
        ns.x[i] = s3cur_ + i * w;
        ns.w[i] = fp(*norm[i]);
        ns.y[i] = s3in_ + i * w;
    }
    rms_norm_segments(ns, 3, kWidth, n, rms_eps_, st_);
    return true;
}

void Inkling2::run_visits(int n) {
    struct H2Workspace {
        void*& ptr;
        cudaError_t release() { return ptr ? cudaFree(std::exchange(ptr, nullptr)) : cudaSuccess; }
        ~H2Workspace() { release(); }
    } scratch{h2_prestage_scratch_};
    if (h2_prestage_ && flash_ && q8() && !v4_ && !k256_ && inkling::h2_prestage_shape(pos_, n)) {
        // Leave headroom for KV growth and do not trade away experts when the workspace does not fit.
        constexpr int64_t leave_mib = 2048;
        constexpr int64_t scratch_mib = inkling::kH2PrestageBytes >> 20;
        if (vram_free_mib() >= scratch_mib + leave_mib) {
            void* p = nullptr;
            const auto e = cudaMalloc(&p, inkling::kH2PrestageBytes);
            if (e == cudaSuccess) {
                h2_prestage_scratch_ = p;
                std::fprintf(stderr, "strata-poly: STRATA_RDNA3_H2_PRESTAGE=1: %lld MiB global H2 workspace\n",
                             static_cast<long long>(scratch_mib));
            } else if (e == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();   // the stock path needs no extra buffer
            } else {
                ck(e, "Inkling H2 workspace");
            }
        }
    }
    // Engine::input already put the projected patches in r_. Only token embeddings take the learned norm.
    const auto norm_text = [&](int first, int count) {
        const size_t at = (size_t) first * kWidth;
        rms_norm(r_ + at, fp(token_norm_), cur_ + at, kWidth, count, rms_eps_, st_);
        axpy(cur_ + at, 1.f, r_ + at, count * kWidth, false, st_);
    };
    if (guide_think_ && tok_)   // the thinking phase after each position, from the tokens fed (THINK opens, other controls close)
        for (int t = 0; t < n; ++t) {
            const int64_t p = pos_ + t;
            const int32_t id = tok_[t];
            const uint8_t before = p > 0 ? think_at_[(size_t) p - 1] : 0;
            think_at_[(size_t) p] = id == kThinkToken ? 1 : id >= kControlFirst ? 0 : before;
        }
    int first = 0;
    for (const Image& im : images_) {   // sorted, non-overlapping; a prompt chunk can cut through a picture
        if (im.at >= pos_ + n) break;
        if (im.at + im.n <= pos_) continue;
        if (im.at > pos_ + first) norm_text(first, (int) (im.at - pos_) - first);
        first = (int) std::min<int64_t>(n, im.at + im.n - pos_);
    }
    if (first < n) norm_text(first, n - first);
    fo_clean_ = false;   // fo_ is what the last call left
    // half a warp an NVFP4 expert row for this call's few tokens only (iq_set_slot_lanes() is the process's)
    kernels::iq_set_slot_lanes(fused(n));
    struct Lanes {
        ~Lanes() { kernels::iq_set_slot_lanes(false); }
    } lanes;
    depth_n_ = 0;
    const int64_t prev_lo = ring_valid_lo_, prev_hi = ring_valid_hi_, prev_hw = ring_high_water_;
    // Conservatively invalidate before modifying SWA rings; publish only after all 48 visits enqueue cleanly.
    ring_valid_lo_ = INT64_MAX;
    ring_valid_hi_ = 0;
    for (visit_ = 0; visit_ < kVisits; ++visit_) {
        if (visit_ == kStart) axpy(r_, 1.f, prelude_, n * kWidth, false, st_);
        if (passes_ == 1 && visit_ == kStart + kCore) visit_ = kCoda;   // diagnostic: the coda reads pass 1
        if (visit_ == kStart + kCore || visit_ == kStart + 2 * kCore) {
            // The old partial and the one just before it are the previous pass's two core blocks.
            axpy(depth_[2], 1.f, bank0_, n * kWidth, false, st_);
            axpy(r_, 1.f, bank1_, n * kWidth, false, st_);
            const int done = (visit_ - kStart) / kCore;   // the core pass that just finished
            if (done == ref_pass_) {
                // r_ and depth_[0..2] are now exactly what a model of `done` passes hands its coda.
                if (reference_coda()) run_reference(n);
                else if (hid_x_) {
                    axpy(r_, 1.f, hid_x_, n * kWidth, false, st_);
                    axpy(depth_[2], 1.f, hid_b_, n * kWidth, false, st_);
                }
            }
            axpy(prelude_, 1.f, r_, n * kWidth, false, st_);
            depth_n_ = 1;
        }
        if (visit_ == kCoda && guide_ == Guide::kHidden) {
            // pass 3's state and its later block, away from pass ref_pass_'s (the banks hold pass 2's here)
            const float* ref_x = hid_x_ ? hid_x_ : bank1_;
            const float* ref_b = hid_x_ ? hid_b_ : bank0_;
            const int count = n * kWidth;
            loop_extrapolate_kernel<<<div_up(count, 256), 256, 0, cs(st_)>>>(r_, ref_x, omega_, count);
            loop_extrapolate_kernel<<<div_up(count, 256), 256, 0, cs(st_)>>>(depth_[2], ref_b, omega_, count);
        }
        if (float* taps = df_taps_ ? df_taps_ : ds_taps_)
            for (int j = 0; j < 3; ++j)
                if (visit_ == kTap[j])
                    ck(cudaMemcpyAsync(taps + (size_t) j * rows_ * kWidth, r_, (size_t) n * kWidth * sizeof(float),
                                       cudaMemcpyDeviceToDevice, cs(st_)),
                       "Inkling draft taps");
        layer(physical(visit_), n);
    }
    // Free after the last ordered reader, before the next batch can grow KV or reconsider expert placement.
    ck(scratch.release(), "releasing Inkling H2 workspace");
    const int64_t new_hw = std::max(prev_hw, pos_ + n);
    const int64_t ring_min = swa_plan_.ring_rows > 0 ? std::max<int64_t>(0, new_hw - swa_plan_.ring_rows) : INT64_MAX;
    if (prev_lo != INT64_MAX && prev_lo <= pos_ && pos_ <= prev_hi && swa_plan_.ring_rows > 0) {
        ring_valid_lo_ = std::max(prev_lo, ring_min);
        ring_valid_hi_ = pos_ + n;
    } else if (pos_ == 0 && swa_plan_.ring_rows > 0) {
        ring_valid_lo_ = ring_min;
        ring_valid_hi_ = n;
    }
    ring_high_water_ = new_hw;
}

// The reference coda: physical layers 18..23 again, in slots 48..53, on the state after core pass ref_pass_ (r_ and
// depth_[0..2] as run_visits() leaves them at the restart), every row of the call so that its causal history is
// whole; then the head's depth mix and norm of the rows the call may score into ref_h_.  The restart that follows
// reloads r_ and depth_n_, so nothing else has to be put back.
void Inkling2::run_reference(int n) {
    static_assert(physical(kVisits) == kCoda - 2 * kCore && physical(kVisits + kBlock - 1) == kPhysical - 1);
    const int at = visit_;
    for (visit_ = kVisits; visit_ < slots_; ++visit_) layer(physical(visit_), n);
    visit_ = at;
    ref_n_ = n <= ref_rows_ ? n : 1;
    ref_first_ = n - ref_n_;
    depth_mix(fp(output_query_), cur_, ref_first_, ref_n_);
    rms_norm(cur_, fp(out_norm_), ref_h_, kWidth, ref_n_, rms_eps_, st_);
}

// Rows of a call (first .. first + rows, at pos_ + row) that guide_think_ leaves unguided, a bit each.
uint32_t Inkling2::skip_rows(int first, int rows) const {
    uint32_t m = 0;
    if (!guide_think_) return m;
    for (int r = 0; r < rows && r < 32; ++r) {
        const bool inside = think_at_[(size_t) (pos_ + first + r)] != 0;
        if ((guide_think_ == 1) == inside) m |= 1u << r;
    }
    return m;
}

void Inkling2::guide_logits(float* logits, int first, int rows) {
    const auto tape = [&](const float* z, int count) {   // diagnostic, synchronous
        std::vector<float> h((size_t) count * n_vocab_);
        ck(cudaStreamSynchronize(cs(st_)), "LoopCD tape");
        ck(cudaMemcpy(h.data(), z, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "LoopCD tape");
        std::fwrite(h.data(), sizeof(float), h.size(), tape_);
    };
    if (guide_ == Guide::kSharpen) {
        loop_guide_kernel<<<rows, kGuideThreads, 0, cs(st_)>>>(logits, nullptr, logits, n_vocab_,
                                                               guide_control_ ? kControlFirst : n_vocab_, omega_, 1,
                                                               nullptr, skip_rows(first, rows));
        return;
    }
    if (guide_ != Guide::kLogits && guide_ != Guide::kAdaptive) {
        if (tape_) {
            const int32_t head[2] = {rows, 0};
            std::fwrite(head, sizeof head, 1, tape_);
            tape(logits, rows);
            std::fflush(tape_);
        }
        return;
    }
    if (first < ref_first_ || first + rows > ref_first_ + ref_n_)
        throw std::logic_error("LoopCD: the reference head has no logits for these rows");
    lin(output_, ref_h_ + (size_t) (first - ref_first_) * kWidth, ref_z_, rows);
    finish_logits(ref_z_, rows);
    const int keep = guide_control_ ? kControlFirst : n_vocab_;
    if (tape_) {
        const int32_t head[2] = {rows, 1};
        std::fwrite(head, sizeof head, 1, tape_);
        tape(logits, rows);
        tape(ref_z_, rows);
    }
    loop_guide_kernel<<<rows, kGuideThreads, 0, cs(st_)>>>(logits, ref_z_, logits, n_vocab_, keep, omega_,
                                                           guide_ == Guide::kAdaptive ? 1 : 0, tape_ ? ref_w_ : nullptr,
                                                           skip_rows(first, rows));
    if (tape_) {
        std::vector<float> w((size_t) rows);
        ck(cudaStreamSynchronize(cs(st_)), "LoopCD tape");
        ck(cudaMemcpy(w.data(), ref_w_, w.size() * sizeof(float), cudaMemcpyDeviceToHost), "LoopCD tape");
        std::fwrite(w.data(), sizeof(float), w.size(), tape_);
        tape(logits, rows);
        std::fflush(tape_);
    }
}

// Strong and reference rows through one read of the Q6_K head (native_q6_k_mmvq_warps_cols: a column's sums are
// native_q6_k_mmvq_warps()'s, the strong row's head for a single token), then both soft caps and the contrast into
// `logits`.  Up to four rows a call; more, or another head, go the separate way.
bool Inkling2::paired_head(const float* h, float* logits, int first, int rows) {
    if (!reference_coda() || !paired_ || 2 * rows > 8 || output_.n_out != n_vocab_ || first < ref_first_ ||
        first + rows > ref_first_ + ref_n_)
        return false;
    const size_t row = (size_t) kWidth * sizeof(float);
    ck(cudaMemcpyAsync(pair_h_, h, rows * row, cudaMemcpyDeviceToDevice, cs(st_)), "LoopCD paired head");
    ck(cudaMemcpyAsync(pair_h_ + (size_t) rows * kWidth, ref_h_ + (size_t) (first - ref_first_) * kWidth, rows * row,
                       cudaMemcpyDeviceToDevice, cs(st_)), "LoopCD paired head");
    kernels::native_quantize_q8_1(pair_h_, pair_q8_, kWidth * 2 * rows, 1, st_);
    if (!kernels::native_q6_k_mmvq_warps_cols(output_.p, pair_q8_, pair_z_, kWidth, n_vocab_, 2 * rows, st_))
        throw std::logic_error("LoopCD paired head: Q6_K columns kernel refused the shape");
    finish_logits(pair_z_, 2 * rows);
    const float* zs = pair_z_;
    const float* zr = pair_z_ + (size_t) rows * n_vocab_;
    const auto tape = [&](const float* z, int count) {
        std::vector<float> hbuf((size_t) count * n_vocab_);
        ck(cudaStreamSynchronize(cs(st_)), "LoopCD tape");
        ck(cudaMemcpy(hbuf.data(), z, hbuf.size() * sizeof(float), cudaMemcpyDeviceToHost), "LoopCD tape");
        std::fwrite(hbuf.data(), sizeof(float), hbuf.size(), tape_);
    };
    if (tape_) {
        const int32_t head[2] = {rows, 1};
        std::fwrite(head, sizeof head, 1, tape_);
        tape(zs, rows);
        tape(zr, rows);
    }
    loop_guide_kernel<<<rows, kGuideThreads, 0, cs(st_)>>>(zs, zr, logits, n_vocab_,
                                                           guide_control_ ? kControlFirst : n_vocab_, omega_,
                                                           guide_ == Guide::kAdaptive ? 1 : 0, tape_ ? ref_w_ : nullptr,
                                                           skip_rows(first, rows));
    if (tape_) {
        std::vector<float> w((size_t) rows);
        ck(cudaStreamSynchronize(cs(st_)), "LoopCD tape");
        ck(cudaMemcpy(w.data(), ref_w_, w.size() * sizeof(float), cudaMemcpyDeviceToHost), "LoopCD tape");
        std::fwrite(w.data(), sizeof(float), w.size(), tape_);
        tape(logits, rows);
        std::fflush(tape_);
    }
    return true;
}

float* Inkling2::feature_output() {
    return df_taps_ ? df_taps_ + 3 * (size_t) rows_ * kWidth : nullptr;
}

void Inkling2::features_kept(int n) {
    if (!dflash2_) return;
    const size_t plane = (size_t) rows_ * kWidth;
    ck(cudaStreamSynchronize(cs(st_)), "DFlash2 committed features");
    dflash2_->append(pos_, n, {df_taps_, df_taps_ + plane, df_taps_ + 2 * plane, df_taps_ + 3 * plane});
}

void Inkling2::rewind_features(int64_t pos) {
    if (!dflash2_) return;
    dflash2_->reset(pos);
}

bool Inkling2::dflash2_ready(bool full_window) const {
    return dflash2_ && dflash2_->ready(pos_, full_window);
}

bool Inkling2::dflash2_failed() const { return dflash2_ && !dflash2_->usable(); }

bool Inkling2::dflash2_cpu_shortlist() const {
    return dflash2_ && dflash2_->cpu_shortlist();
}

void Inkling2::dflash2_propose(int32_t anchor, int k, int32_t* out, dflash2::Shortlist* shortlist) {
    if (!dflash2_ready()) throw std::logic_error("DFlash2 is warming its context");
    dflash2::Proposal p;
    dflash2_->propose(pos_, anchor, k, p, false, false, shortlist, workers_.get());
    std::copy_n(p.ids.begin(), k, out);
}

void Inkling2::layer_head(Layer& L, int il, int n) {
    const Block& b = blocks_[il];
    // STRATA_INKLING_TAIL_MOE: this visit's cached experts wait in tail_sum_ for the tail launch, or fo_ holds
    // their add_scaled() sums as before.  One token only: the record carries no rows.  Every visit starts fresh.
    tail_sum_.n = 0;
    tail_record_ = moe_tail_ && fused(n) && L.moe && n == 1;
    const bool swa = local(visit_), loop = messages();
    kv_stored_ = false;
    if (v4_ && !swa) {
        Cache& c = caches_[visit_];
        seal(c, pos_);    // before the fused heads kernel can write a new hot row
        if (pos_ + n - c.sealed > hot_rows_) throw std::logic_error("Inkling V4: input does not fit the hot ring");
    }
    const Dev* norm[3] = {&L.attn_norm, swa ? &L.attn_norm : &b.knorm, swa ? &L.attn_norm : &b.vnorm};
    const int streams = swa && !loop ? 1 : 3;
    const float *xq = input_[0], *xk = xq, *xv = xq;
    const void *kq = nullptr, *vq = nullptr;   // K's and V's own inputs as Q8_1, when heads() quantized them
    const bool mmv = n < kStageRows;
    const bool three = streams == 3 && heads(b, il, swa, loop, n, norm);
    bool q8in = three;   // the stream inputs are Q8_1 already (heads(), or the loop below when it fuses)
    if (three) {
        const size_t w = (size_t) n * kWidth, wq = (size_t) n * kernels::native_q8_1_bytes(kWidth);
        xq = s3in_;
        xk = s3in_ + w;
        xv = s3in_ + 2 * w;
        // the three inputs lie one after the other, and a Q8_1 block never straddles two: one launch for all
        // (heads() wrote their Q8_1 too when norm_q8_)
        if (!norm_q8_) kernels::native_quantize_q8_1(s3in_, s3q8_, kWidth * n * 3, 1, st_);
        kq = (const uint8_t*) s3q8_ + wq;
        vq = (const uint8_t*) s3q8_ + 2 * wq;
    } else {
        for (int i = 0; i < streams; ++i) {
            if (il == 0) axpy(r_, 1.f, cur_, n * kWidth, false, st_);
            else depth_mix(fp(b.aquery) + (swa ? 0 : i * kWidth), cur_, 0, n);
            if (loop) control(b, il, i, cur_, n);
            // this stream's norm and its Q8_1 in one launch; K and V write their own single-row buffers
            if (norm_q8_ && mmv && (streams == 1 || n == 1)) {
                void* q = streams == 1 || i == 0 ? xq_ : i == 1 ? (void*) kq8_ : (void*) vq8_;
                const kernels::NormQ8Row r{cur_, fp(*norm[i]), input_[i], q};
                kernels::native_rms_norm_q8_1_rows(&r, 1, kWidth, n, rms_eps_, sum_threads(kWidth), st_);
                q8in = true;
            } else rms_norm(cur_, fp(*norm[i]), input_[i], kWidth, n, rms_eps_, st_);
        }
        if (streams == 3) {
            xk = input_[1];
            xv = input_[2];
            if (q8in && n == 1) kq = kq8_, vq = vq8_;
        }
    }
    // MMVQ uses the same Q8_1 input for Q, relative bias and the attention gate (also K and V when
    // they share the input). The matrix-matrix prompt path uses its own layout instead.
    if (mmv && !q8in) kernels::native_quantize_q8_1(xq, xq_, kWidth * n, 1, st_);
    const void* shared = three ? s3q8_ : mmv ? xq_ : nullptr;
    if (fused(n) && (n == 1 || (exact_window_ && rdna3_exact_multi_)))
        project(b, xq, xk, xv, streams == 1, shared, kq, vq, n);
    else {
        lin(b.q, xq, q_, n, shared);
        lin(b.k, xk, k_, n, streams == 1 ? shared : kq);
        lin(b.v, xv, v_, n, streams == 1 ? shared : vq);
        lin(b.rel, xq, rel_, n, shared);
        lin(b.gate, xq, gate_, n, shared);
    }
    lin(b.sink, xq, sink_, n);

    float* hist = state_ + (size_t) visit_ * kConvFloats;
    const auto kv_conv = [&](float* x, float* state, const Dev& w, const Dev& dyn, const float* input) {
        if (!swa) lin(dyn, input, taps_, n);
        conv(x, state, fp(w), swa ? nullptr : taps_, kKey, n);
    };
    const int floor = swa ? 0 : floor_;
    if (fused(n)) {
        if (!swa) {
            lin(b.kproj, xk, taps_, n);
            lin(b.vproj, xv, taps2_, n);
        }
        const Conv ck{k_, hist, fp(b.kconv), swa ? nullptr : taps_, snap_of(hist)};
        const Conv cv{v_, hist + 3 * kKey, fp(b.vconv), swa ? nullptr : taps2_, snap_of(hist + 3 * kKey)};
        HeadNorms h{{{q_, fp(b.qclip), kHead, kHeads, qk_clip_, floor}, {k_, nullptr, kHead, kKv, qk_clip_, 0},
                     {v_, nullptr, kHead, kKv, 0.f, 0}, {rel_, fp(b.rclip), kRelative, kHeads, r_clip_, floor}}};
        if (n == 1 && q8()) {   // attention() finds K and V stored
            Cache& c = caches_[visit_];
            const KvStore to{(int8_t*) c.planes[0].data, (int8_t*) c.planes[2].data, (__half*) c.planes[1].data,
                             (__half*) c.planes[3].data, swa ? pos_ % swa_plan_.ring_rows : pos_,
                             v4_ && !swa ? pos_ % hot_rows_ : -1};
            const int blocks = 2 * kHeads + 2 * kKv;
            if (v4_ && !swa)
                heads_kv_kernel<true><<<blocks, kThreads, 0, cs(st_)>>>(ck, cv, h, to, rms_eps_, pos_, alpha_, rec_n_);
            else heads_kv_kernel<><<<blocks, kThreads, 0, cs(st_)>>>(ck, cv, h, to, rms_eps_, pos_, alpha_, rec_n_);
            kv_stored_ = true;
        } else {
            conv2_kernel<<<div_up(2 * kKey, kThreads), kThreads, 0, cs(st_)>>>(ck, cv, kKey, n, rec_n_);
            head_norms_kernel<<<dim3(2 * kHeads + 2 * kKv, n), kThreads, 0, cs(st_)>>>(h, rms_eps_, pos_, alpha_);
        }
    } else {
        kv_conv(k_, hist, b.kconv, b.kproj, xk);
        kv_conv(v_, hist + 3 * kKey, b.vconv, b.vproj, xv);
    }
    const auto heads = [&](float* x, const float* w, int width, int count, float clip, int log_floor) {
        head_norm_kernel<<<dim3(count, n), kThreads, 0, cs(st_)>>>(x, w, width, count, clip, rms_eps_, pos_, log_floor,
                                                                  alpha_);
    };
    if (!fused(n)) {
        heads(q_, fp(b.qclip), kHead, kHeads, qk_clip_, floor);
        heads(k_, nullptr, kHead, kKv, qk_clip_, 0);
        heads(v_, nullptr, kHead, kKv, 0.f, 0);
        heads(rel_, fp(b.rclip), kRelative, kHeads, r_clip_, floor);
    }
    dbg("Qcur", visit_, q_, kQuery);
    dbg("Kcur", visit_, k_, kKey);
    attention(b, n);
    lin(b.o, att_, ao_, n, fused(n) ? attq_ : nullptr);   // attend_decode() quantized it
    if (fused(n))
        conv_add_kernel<<<div_up(kWidth, kThreads), kThreads, 0, cs(st_)>>>(
            ao_, nullptr, hist + 6 * kKey, fp(b.aconv), r_, il % kBlock == 0 ? depth_[depth_n_++] : nullptr, kWidth, n,
            false, TailSum{}, snap_of(hist + 6 * kKey), rec_n_);
    else conv(ao_, hist + 6 * kKey, fp(b.aconv), nullptr, kWidth, n);
    if (fused(n)) {   // conv_add_kernel() did the rest
    } else if (il % kBlock == 0) {
        axpy(r_, 1.f, depth_[depth_n_++], n * kWidth, false, st_);
        axpy(ao_, 1.f, r_, n * kWidth, false, st_);
    } else axpy(ao_, 1.f, r_, n * kWidth, true, st_);

    depth_mix(fp(b.fquery), cur_, 0, n);
    if (loop) control(b, il, 3, cur_, n);
    kernels::native_add_rms_norm_q8_1(cur_, nullptr, fp(L.ffn_norm), xn_, xq_, kWidth, n, rms_eps_, 128, st_);
    // with STRATA_INKLING_ROUTE_DUAL and one token, the router's gemv below also writes the host h_rl_ and h_x_,
    // and moe_router() launches no copy2 for them
    if (!batched(L, n)) moe_router(L, n);
}

bool Inkling2::fused(int n) const { return decode_ && n < kStageRows; }

// A window's states after its tokens (Engine::snap_at_, a token's rec_n_ floats after the one before), at the place
// `state` has in state_; null outside a window.  The window takes every token's (snap_tokens(): a place for each).
float* Inkling2::snap_of(float* state) const {
    if (!windowed_ || !snap_bits_) return nullptr;
    return snap_at_ + (state - state_);
}

// A token's q, gate and relative terms of input_[0] (xq_, quantized), and its K and V of the same or of their own
// inputs: one launch a weight format (kernels::native_mmvq_segments(), the rows bit for bit lin()'s), lin() for what
// that does not take.
void Inkling2::project(const Block& b, const float* xq, const float* xk, const float* xv, bool shared_kv,
                       const void* q8, const void* k8, const void* v8, int n) {
    if (!shared_kv && !k8) {
        // The W1 buffers have one row. If heads() did not produce batched K/V, its three-stream
        // quant scratch is unused here (q8 points to the separate xq_ buffer).
        void* k_dst = n == 1 ? kq8_ : s3q8_;
        void* v_dst = n == 1 ? vq8_ : static_cast<uint8_t*>(s3q8_) + n * kernels::native_q8_1_bytes(kWidth);
        kernels::native_quantize_q8_1(xk, k_dst, kWidth * n, 1, st_);
        kernels::native_quantize_q8_1(xv, v_dst, kWidth * n, 1, st_);
        k8 = k_dst;
        v8 = v_dst;
    }
    struct Part {
        const Dev* w;
        const float* x;
        const void* xq;
        float* y;
        bool done;
    } parts[5] = {{&b.q, xq, q8, q_, false},
                  {&b.gate, xq, q8, gate_, false},
                  {&b.rel, xq, q8, rel_, false},
                  {&b.k, xk, shared_kv ? q8 : k8, k_, false},
                  {&b.v, xv, shared_kv ? q8 : v8, v_, false}};
    const auto fits = [](const Dev& w) { return w.n_in == kWidth && w.scale == 1.f; };
    for (int i = 0; i < 5; ++i) {
        if (parts[i].done || !fits(*parts[i].w)) continue;
        kernels::MmvqSegments s;
        const uint32_t type = parts[i].w->type;
        if (n > 1 && type != GGML_TYPE_Q8_0) continue;
        for (int j = i; j < 5; ++j)
            if (!parts[j].done && parts[j].w->type == type && fits(*parts[j].w)) {
                s.w[s.count] = parts[j].w->p;
                s.x[s.count] = parts[j].xq;
                s.y[s.count] = parts[j].y;
                s.rows[s.count++] = parts[j].w->n_out;
            }
        const bool launched = n > 1 ? kernels::native_rdna3_q8_0_segments_cols(s, kWidth, n, st_) :
            ((dense_q4_0_ && !block_pass_ && type == GGML_TYPE_Q4_0 &&
              kernels::native_inkling_q4_0_segments(s, kWidth, st_)) ||
             kernels::native_mmvq_segments((int) type, s, kWidth, st_));
        if (!launched) continue;
        for (int j = i; j < 5; ++j)
            if (parts[j].w->type == type && fits(*parts[j].w)) parts[j].done = true;
    }
    for (const Part& p : parts)
        if (!p.done) lin(*p.w, p.x, p.y, n, p.xq);
}

void Inkling2::moe_add(int n) {
    if (fused(n)) cpu_sum_ = true;   // layer_tail() adds it
    else Engine::moe_add(n);
}

void Inkling2::layer_tail(Layer&, int il, int n) {
    float* hist = state_ + (size_t) visit_ * kConvFloats + 6 * kKey + 3 * kWidth;
    if (fused(n)) {
        // with the record's experts summed here (STRATA_INKLING_TAIL_MOE), moe() launched nothing for them
        conv_add_kernel<<<div_up(kWidth, kThreads), kThreads, 0, cs(st_)>>>(
            fo_, cpu_sum_ ? h_cpu_ : nullptr, hist, fp(blocks_[il].fconv), r_, nullptr, kWidth, n, true,
            tail_record_ ? tail_sum_ : TailSum{}, snap_of(hist), rec_n_);
        cpu_sum_ = false;
        fo_clean_ = true;
        tail_record_ = false;   // one record's life: layer_head() fills the next visit's
        dbg("l_out", visit_, r_, kWidth);
        return;
    }
    conv(fo_, hist, fp(blocks_[il].fconv), nullptr, kWidth, n);
    axpy(fo_, 1.f, r_, n * kWidth, true, st_);
    dbg("l_out", visit_, r_, kWidth);
}

void Inkling2::route(int il, const float* logits, int32_t, int* ids, float* w, float* tmp) const {
    float* pick = tmp + n_expert_;
    for (int i = 0; i < n_expert_; ++i) {
        tmp[i] = 1.f / (1.f + std::exp(-logits[i]));
        pick[i] = tmp[i] + blocks_[il].bias[i];
    }
    float sum = 0.f;
    for (int i = 0; i < n_used_; ++i) {
        const int id = (int) (std::max_element(pick, pick + n_expert_) - pick);
        pick[id] = -INFINITY;
        ids[i] = id;
        sum += (w[i] = tmp[id]);
    }
    for (int i = 0; i < n_used_; ++i) w[i] *= expert_scale_ / (sum + 1.e-20f);
    if (route_tape_) {   // diagnostic
        std::fprintf(route_tape_, "%d %lld", visit_, (long long) pos_);
        for (int i = 0; i < n_used_; ++i) std::fprintf(route_tape_, " %d", ids[i]);
        std::fputc('\n', route_tape_);
    }
}

void Inkling2::moe_shared(const Layer&, int, int n) {
    // the previous layer's fused tail left fo_ 0 for the same rows
    if (!(fused(n) && fo_clean_)) zero_vram(fo_, (size_t) n * kWidth * sizeof(float));
    fo_clean_ = false;
}

// The kept tokens' rows into the drafter's K/V, at pos() on: each layer's mix of the four taps, normed, through its
// context projections (keys normed and turned, as graph_inkling2's injection does), as Q8_0; then the recurrent
// head's mix of the last token's taps into hn_'s first row.  The call's scratch (input_, q_, k_, v_) is free by now.
void Inkling2::drafter_kept(int n) {
    if (n <= 0) return;
    const size_t plane = (size_t) rows_ * kWidth;
    dspark::Taps t{{ds_taps_, ds_taps_ + plane, ds_taps_ + 2 * plane, hn_ + n_embd_}, {}};
    float* x = input_[0];
    for (int l = 0; l < kDsLayers; ++l) {
        const DsLayer& L = ds_[(size_t) l];
        std::copy(ds_mix_[l], ds_mix_[l] + 4, t.w);
        dspark::mix_taps(t, fp(L.ctx_norm), x, 0, n, ds_eps_, cs(st_));
        lin(L.k_ctx, x, k_, n);
        lin(L.v_ctx, x, v_, n);
        head_norm_rope(k_, kHead, fp(L.k_ctx_norm), q_, kHead, kKv, kHead, ds_theta_, pos_, n, ds_eps_, st_);
        Cache& c = ds_cache_[(size_t) l];
        const bool ring = ds_swa(l);
        int64_t at = ring ? pos_ % kWindow : pos_;
        for (int done = 0; done < n;) {
            const int m = ring ? (int) std::min<int64_t>(n - done, kWindow - at) : n - done;
            store_q8(q_ + (size_t) done * kKey, (int8_t*) c.planes[0].data, (uint16_t*) c.planes[1].data, kKey, at, m,
                     st_);
            store_q8(v_ + (size_t) done * kKey, (int8_t*) c.planes[2].data, (uint16_t*) c.planes[3].data, kKey, at, m,
                     st_);
            done += m;
            at = ring ? 0 : at + m;
        }
    }
    std::copy(ds_mix_[kDsLayers], ds_mix_[kDsLayers] + 4, t.w);
    dspark::mix_taps(t, fp(ds_rnn_norm_), hn_, n - 1, 1, ds_eps_, cs(st_));
}

// W' = W_head W_hidden_out and b' = W_head b_hidden_out, so that a step scores the vocabulary from its 256 latents
// and not from a 2304-wide correction (ninfer-3090 does the same).  Once, at the first guess: the head's rows a few
// columns of hidden_out at a time, through wlogits_.
void Inkling2::prepare_head() {
    const int rows = std::min(kDsBlock, opt_.window);
    for (int j0 = 0; j0 < kDsRank; j0 += rows) {
        const int m = std::min(rows, kDsRank - j0);
        for (int r = 0; r < m; ++r)
            for (int i = 0; i < kWidth; ++i)
                ds_host_[(size_t) r * kWidth + i] = ds_hidden_[(size_t) i * kDsRank + (size_t) (j0 + r)];
        ck(cudaMemcpyAsync(ds_xa_, ds_host_, (size_t) m * kWidth * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "DSpark head");
        lin(output_, ds_xa_, wlogits_, m);
        dspark::to_half(wlogits_, ds_w2_ + (size_t) j0 * n_vocab_, n_vocab_, m, n_vocab_, cs(st_));
        ck(cudaStreamSynchronize(cs(st_)), "DSpark head");
    }
    std::copy(ds_hidden_b_.begin(), ds_hidden_b_.end(), ds_host_);
    ck(cudaMemcpyAsync(ds_xa_, ds_host_, kWidth * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "DSpark head");
    lin(output_, ds_xa_, ds_b2_, 1);
    ck(cudaStreamSynchronize(cs(st_)), "DSpark head");
    ds_head_ready_ = true;
}

// The block at the anchor `token`, the token at pos() that is picked and not fed: its embedding as the model takes it
// and seven masks, through the three layers (each query sees the drafter's rows before pos() and the block), the
// output norm, and the head's logits of the rows that guess.  The recurrent state starts at zero.
void Inkling2::ds_block(int32_t token) {
    const int64_t a = pos_;
    input(token, a, ds_host_);
    ck(cudaMemcpyAsync(ds_out_, ds_host_, kWidth * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "DSpark");
    rms_norm(ds_out_, fp(token_norm_), ds_x_, kWidth, 1, rms_eps_, st_);
    dspark::fill_rows(fp(ds_mask_), ds_x_ + kWidth, kWidth, kDsBlock - 1, cs(st_));
    for (int l = 0; l < kDsLayers; ++l) {
        const DsLayer& L = ds_[(size_t) l];
        rms_norm(ds_x_, fp(L.attn_norm), ds_xa_, kWidth, kDsBlock, ds_eps_, st_);
        lin(L.q, ds_xa_, ds_q_, kDsBlock);
        lin(L.k, ds_xa_, ds_k_, kDsBlock);
        lin(L.v, ds_xa_, ds_v_, kDsBlock);
        head_norm_rope(ds_q_, kHead, fp(L.q_norm), ds_qr_, kHead, kHeads, kHead, ds_theta_, a, kDsBlock, ds_eps_, st_);
        head_norm_rope(ds_k_, kHead, fp(L.k_norm), ds_kr_, kHead, kKv, kHead, ds_theta_, a, kDsBlock, ds_eps_, st_);
        const Cache& c = ds_cache_[(size_t) l];
        const bool ring = ds_swa(l);
        dspark::attend(ds_qr_, ds_kr_, ds_v_, {(int8_t*) c.planes[0].data, (uint16_t*) c.planes[1].data},
                       {(int8_t*) c.planes[2].data, (uint16_t*) c.planes[3].data},
                       ring ? std::max<int64_t>(0, a - kWindow) : 0, a, ring ? kWindow : 0, ds_att_, ds_ao_, cs(st_),
                       ds_reuse_v_);
        lin(L.o, ds_ao_, ds_out_, kDsBlock);
        axpy(ds_out_, 1.f, ds_x_, kDsBlock * kWidth, true, st_);
        rms_norm(ds_x_, fp(L.ffn_norm), ds_xa_, kWidth, kDsBlock, ds_eps_, st_);
        lin(L.gate, ds_xa_, ds_g_, kDsBlock);
        lin(L.up, ds_xa_, ds_u_, kDsBlock);
        swiglu_clamp(ds_g_, ds_u_, ds_h_, kDsBlock * kDsFfn, INFINITY, st_);
        lin(L.down, ds_h_, ds_out_, kDsBlock);
        axpy(ds_out_, 1.f, ds_x_, kDsBlock * kWidth, true, st_);
    }
    rms_norm(ds_x_, fp(ds_out_norm_), ds_cur_, kWidth, kDsBlock, ds_eps_, st_);
    ck(cudaMemsetAsync(ds_state_, 0, kDsRank * sizeof(float), cs(st_)), "DSpark");
    ds_based_ = 0;
}

// The head's logits of the block's rows 1 .. to (before the recurrent bias): the first three at once (a round
// mostly asks that many, --draft-max), the rest together when a round asks for a fourth.
void Inkling2::ds_base(int to) {
    if (to <= ds_based_) return;
    const int first = ds_based_, n = (first ? ds_rows_ : std::max(to, std::min(ds_rows_, 3))) - first;
    lin(output_, ds_cur_ + (size_t) (first + 1) * kWidth, ds_base_ + (size_t) first * n_vocab_, n);
    ds_based_ = first + n;
}

// Guess i + 1 of the block (Engine::draft()): the recurrent head's step from the token before it, the anchor for the
// first guess and guess i after it; its logits into logits_.
void Inkling2::draft_step(int32_t token, int i) {
    if (!ds_head_ready_) prepare_head();
    if (i < 0 || i >= ds_rows_) throw std::logic_error("draft: the DSpark block has no more guesses");
    if (i == 0) ds_block(token);
    float* row = ds_host_ + kWidth;   // past the anchor's embedding, which may still be on its way
    const uint16_t* w1 = (const uint16_t*) ds_w1_ + (size_t) token * kDsRank;
    for (int j = 0; j < kDsRank; ++j) row[j] = ggml_fp16_to_fp32(w1[j]);
    ck(cudaMemcpyAsync(ds_w1row_, row, kDsRank * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "DSpark");
    dspark::joint(ds_state_, ds_w1row_, ds_cur_ + (size_t) (i + 1) * kWidth, hn_, ds_jx_, cs(st_));
    lin(ds_joint_, ds_jx_, ds_jo_, 1);
    dspark::recur(ds_jo_, fp(ds_joint_b_), ds_state_, ds_lat_, cs(st_));
    ds_base(i + 1);
    dspark::head(ds_base_ + (size_t) i * n_vocab_, ds_b2_, ds_w2_, ds_lat_, logits_, n_vocab_, ds_cap_, cs(st_));
}

void Inkling2::output_rows(int first, int rows, float* h) {
    depth_mix(fp(output_query_), cur_, first, rows);
    rms_norm(cur_, fp(out_norm_), h, kWidth, rows, rms_eps_, st_);
}

void Inkling2::finish_logits(float* logits, int rows) { softcap(logits, (size_t) rows * n_vocab_, cap_, st_); }

}  // namespace strata::poly
