#include <cstdio>
// Qualified gfx1103 / LLVM 24 only. Keep the candidate in its own HIP TU:
// stock split, RMS, RoPE and FWHT device compilation is untouched.
#include "strata/prefill/qsa_qprep.hpp"
#include "strata/core/geometry.hpp"
#include <hip/hip_runtime.h>
#include <cmath>

namespace strata::prefill {
namespace {
constexpr int NH = 16, HD = 256;
constexpr float EPS = 1e-6f;
static_assert(core::kCompiledGeometry.n_head == NH && core::kCompiledGeometry.head_dim == HD &&
              core::kCompiledGeometry.n_rot == 64);
struct Rope {
    int64_t pos0;
    float theta_scale;
    kernels::RopeKernelArgs args;
    const int32_t* mtab;
    kernels::RopeTab rt;
};

// Identical lane exchange to a wave32 XOR shuffle, using the gfx11 register
// path (same row_xmask/permlanex16 mapping as qsa_decode_attn.cu:shfl_x).
template <int H>
__device__ __forceinline__ float xor_peer(float v) {
    const int bits = __float_as_int(v);
    if constexpr (H == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210, 0xfedcba98, false, false));
    else
        return __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x160 | H, 0xf, 0xf, false));
}

template <int H>
__device__ __forceinline__ void butterfly(float (&v)[8], int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = v[j];
        const float peer = xor_peer<H>(val);
        v[j] = (lane & H) == 0 ? val + peer : peer - val;
    }
}

// Stock rms_rows(256,256): reduce each 32-wide contiguous stripe with XOR
// offsets 16,8,4,2,1. Only each stripe's lane 0 leaves the first reduction.
__device__ __forceinline__ float square_partial(float x) {
#pragma clang fp contract(off)
    // The incumbent's v_fmac starts from +0 and completes each square
    // *before* shuffling. HIP __fmul_rn alone did not prevent LLVM 24 from
    // recomputing our own x*x fused with the peer in this first XOR add.
    float v = x * x;
    v += xor_peer<16>(v);
    v += xor_peer<8>(v);
    v += xor_peer<4>(v);
    v += xor_peer<2>(v);
    return v + xor_peer<1>(v);
}

__device__ __forceinline__ float rms_factor(float ss) {
#pragma clang fp contract(off)
    // Match div_fixup then add in the incumbent. /256 is a power-of-two scale.
    const float mean = ss * (1.0f / HD);
    return rsqrtf(mean + EPS);
}

template <int Waves, bool Tab, bool Rotate>
__global__ __launch_bounds__(32 * Waves) void qprep_fused(
    const float* __restrict__ qf, float* __restrict__ out, const float* __restrict__ w, int T, Rope rp) {
    const int row = blockIdx.x * Waves + threadIdx.y;
    if (row >= T * NH) return;                       // only whole waves can be inactive
    const int lane = threadIdx.x;
    const float* src = qf + row * (2 * HD) + lane;    // each head is [query 256][gate 256]
    float* dst = out + row * HD + lane;
    float v[8], p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = src[i * 32];
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = square_partial(v[i]);
    // Stock block_sum folds the 8 partials with a SECOND xor tree (not a
    // serial fold). With zero for lanes >= 8, lane 0 gets this 4,2,1 tree.
    const float a = (p[0] + p[4]) + (p[2] + p[6]);
    const float b = (p[1] + p[5]) + (p[3] + p[7]);
    const float ss = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(a + b)));
    const float rms = rms_factor(ss);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = rms * v[i] * w[i * 32 + lane];

    const int pos = strata::kernels::mrope_pos(rp.mtab, int(rp.pos0 + row / NH), lane);
    float c, s;
    if (!(Tab && strata::kernels::rope_tab_cs(rp.rt, pos, lane, c, s))) {
        const float theta_extrap = (float) pos * powf(rp.theta_scale, (float) lane);
        strata::kernels::rope_scaled_angle(theta_extrap, rp.args.freq_scale, rp.args.corr_low, rp.args.corr_high,
                                           rp.args.ext_factor, rp.args.attn_factor, lane, c, s);
    }
    const float x = v[0], y = v[1];
    // Actual incumbent gfx1103 ISA, LLVM 24: both variants round y*s for
    // the low channel. The high channel rounds y*c in the table template
    // (even on lookup miss), but x*s in the analytic-only template.
    v[0] = __fmaf_rn(x, c, -__fmul_rn(y, s));
    if constexpr (Tab) v[1] = __fmaf_rn(x, s, __fmul_rn(y, c));
    else               v[1] = __fmaf_rn(y, c, __fmul_rn(x, s));
    if constexpr (Rotate) {
        // Same initial scale and butterfly ordering/sign as fwht256_kernel.
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= 1.0f / 16.0f;
        butterfly<1>(v, lane); butterfly<2>(v, lane); butterfly<4>(v, lane);
        butterfly<8>(v, lane); butterfly<16>(v, lane);
#pragma unroll
        for (int step = 1; step < 8; step *= 2) {
#pragma unroll
            for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
                for (int k = 0; k < step; ++k) {
                    const float u = v[j + k], z = v[j + k + step];
                    v[j + k] = u + z;
                    v[j + k + step] = u - z;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 32] = v[i];
}

} // namespace

QsaQprepResult try_qsa_qprep(const float* qf, float* q, const float* norm, QsaQprepShape shape,
                           const kernels::RopeScaling& rope, void* stream) {
    if (!qf || !q || !norm || qf == q || q == norm) return QsaQprepResult::Fallback;
    const kernels::RopeTab table = kernels::rope_table_for(rope);
    const QsaQprepPlan plan = qsa_qprep_plan(shape, rope, table);
    if (plan == QsaQprepPlan::Fallback) return QsaQprepResult::Fallback;

    const Rope r{shape.pos0, powf((float) rope.freq_base, -2.0f / 64.0f), rope.kernel_args(64),
                 kernels::mrope_table(), table};
    const int T = int(shape.tokens);
    const int blocks = T * NH;
    const dim3 threads(32, 1);
    const auto s = (hipStream_t) stream;
    switch (plan) {
        case QsaQprepPlan::Analytic:     qprep_fused<1, false, false><<<blocks, threads, 0, s>>>(qf, q, norm, T, r); break;
        case QsaQprepPlan::AnalyticFwht: qprep_fused<1, false, true> <<<blocks, threads, 0, s>>>(qf, q, norm, T, r); break;
        case QsaQprepPlan::Table:        qprep_fused<1, true, false> <<<blocks, threads, 0, s>>>(qf, q, norm, T, r); break;
        case QsaQprepPlan::TableFwht:    qprep_fused<1, true, true>  <<<blocks, threads, 0, s>>>(qf, q, norm, T, r); break;
        case QsaQprepPlan::Fallback:    return QsaQprepResult::Fallback;
    }
    if (const hipError_t error = hipGetLastError(); error != hipSuccess) {
        std::fprintf(stderr, "strata prefill QSA qprep W1: %s\n", hipGetErrorString(error));
        std::printf("ERR Phoenix QSA query preparation launch\n");
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(1); // Do not unwind a potentially poisoned HIP context.
    }
    if (const char* flag = std::getenv("STRATA_PHOENIX_STACK_TRACE"); flag && flag[0] == '1') {
        static thread_local unsigned seen = 0;
        const unsigned bit = 1u << unsigned(plan);
        if (!(seen & bit)) {
            seen |= bit;
            std::fprintf(stderr, "Phoenix stack dispatch qsa-qprep-w1 T=%d N=%d K=%d mode=%u\n", T, 4096, 256, unsigned(plan));
        }
    }
    return QsaQprepResult::Launched;
}
} // namespace strata::prefill
