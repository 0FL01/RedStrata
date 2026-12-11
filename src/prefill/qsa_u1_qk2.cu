// Row-depth Q4 attention: two signed query digits, FP32 scores and conditional stock retry.
#include "strata/kernels/qsa_u1_qk2_policy.hpp"
#include <atomic>
#include <string_view>
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>
#include <cstdlib>

#if !defined(STRATA_WMMA_GFX11) || !defined(__HIPCC__)
#error qk2 leaf requires the pinned gfx11 HIP compile recipe
#endif
namespace strata::kernels {
namespace {
constexpr int HD = strata::core::kCompiledGeometry.head_dim;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
typedef _Float16 qsa_h16 __attribute__((ext_vector_type(16)));
typedef float qsa_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ qsa_f8 qsa_wmma_f16(qsa_h16 a, qsa_h16 b, qsa_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();
#endif
}

using qsa_i4 = int __attribute__((ext_vector_type(4)));
using qsa_i8 = int __attribute__((ext_vector_type(8)));
// Reserved quiet NaN payloads, impossible on the admitted finite path.
constexpr uint32_t kR4RetryQ = 0x7fc14931u;
constexpr uint32_t kR4RetryKV = 0x7fc14932u;
constexpr uint32_t kR4RetryDepth = 0x7fc14933u;
__device__ __forceinline__ uint32_t qsa_i8qk_nib(uint32_t u) {
    // Bias before subtraction prevents cross-byte borrow, then undo the sign-bit bias.
    return (((u & 0x0f0f0f0fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}
__device__ __forceinline__ int qsa_i8qk_x16(int u) {
    return __builtin_amdgcn_permlanex16(u, u, 0x76543210, 0xfedcba98, false, false);
}
__global__ void __launch_bounds__(128) qk2_lds_skew_candidate(
        const float* __restrict__ q, QsaAttnPools p,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
        int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int kvh = blockIdx.x;
    const int z = blockIdx.y;
    const int t = threadIdx.x;        // 0..127
    const int wave = t >> 5;          // 0..3
    const int lane = t & 31;          // 0..31
    const int lane_lo = lane & 15;    // 0..15
    const int lane_hi = lane >> 4;    // 0..1

    const size_t q_off = ((size_t) z * n_kv_heads + kvh) * G * HD;
    const float* q_ptr = q + q_off;
    float* out_ptr = attn + q_off;
    ids += (size_t) z * (size_t) cap;
    step += (size_t) z * kStepCount;
    const int n_ids = min(cap, __ldg(step + kStepWidth));
    const int n_kv = __ldg(step + kStepNKv);
    const int abs_pos = __ldg(step + kStepPos);
    // Depth is a property of the query, not of its panel, launch z, or peer queries.
    if (abs_pos < kU1Qk2MinPos || abs_pos >= kU1Qk2EndPos || n_kv != abs_pos + 1) {
        if (!t) out_ptr[0] = __uint_as_float(kR4RetryDepth);
        return;
    }

    static_assert(G == 8 && HD == 256);
    alignas(16) __shared__ uint32_t sq_i[G][HD / 4 + 4];
    // 4-dword skew per low-digit head, as in the existing high-digit plane.
    alignas(16) __shared__ uint32_t sq_low[G][HD / 4 + 4];
    alignas(16) __shared__ float sq_d[HD / 32][G]; // h parity-major for one b128 output-lane load
    // Only 65 rows per wave (including one skew row); leave room
    // for a fourth 128-thread CTA per 64 KiB of LDS.
    constexpr int kVWaveHalf = 65 * 16;
    constexpr int kVSlabHalf = 4 * kVWaveHalf;
    static_assert(3 * kVWaveHalf + (63 + 1) * 16 + 15 < kVSlabHalf);
    alignas(16) __shared__ _Float16 sv_w[kVSlabHalf];
    alignas(16) __shared__ _Float16 sp_all[G][64 + 8];
    __shared__ long long srow[64];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ unsigned bad_wave[4];
    bool bad_q = false;
    bool bad_kv = false;
    float (*s_scores)[64] = reinterpret_cast<float (*)[64]>(&sv_w[0]);
    uint32_t (*sk_raw)[16][12] = reinterpret_cast<uint32_t (*)[16][12]>(&sv_w[G * 64 * 2]);

    // Four floats per lane; eight contiguous lanes own exactly one (head, 32-dim) group.
    for (int i = t; i < G * (HD / 4); i += 128) {
        const int h = i / (HD / 4);
        const int j = i % (HD / 4);
        float4 qv = *reinterpret_cast<const float4*>(q_ptr + i * 4);
        // Bit test covers NaN/Inf as well as over-range finite values, even if FP compares
        // ignore NaNs. A rejected CTA will not write a candidate attention vector.
        const auto inadmissible = [](float x) {
            return (__float_as_uint(x) & 0x7fffffffu) > 0x49000000u; // 2^19 before /16
        };
        const bool invalid_q = inadmissible(qv.x) | inadmissible(qv.y) | inadmissible(qv.z) | inadmissible(qv.w);
        bad_q |= invalid_q;
        if (invalid_q) qv = make_float4(0.f, 0.f, 0.f, 0.f); // no invalid floating-to-integer conversions
        float m = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(m), 0x161, 15, 15, false)));
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(m), 0x162, 15, 15, false)));
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(m), 0x164, 15, 15, false)));
        // Frozen CPU-v1 operation order. Direct x/d or v_rcp_f32 can change a midpoint code.
        constexpr float scale_recip = 0x1.020408p-15f; // float32(1 / 32512)
        const float d = __fmul_rn(fmaxf(m, 0x1p-100f), scale_recip);
        const float inv = __fdiv_rn(1.0f, d);
        uint32_t high = 0, low = 0;
        const float x[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float norm = __fmul_rn(x[k], inv);
            const int n = __float2int_rn(fminf(32512.f, fmaxf(-32512.f, norm)));
            // floor((n + 128) / 256) by shifting a nonnegative value.
            const int hi = ((n + 32896) >> 8) - 128;
            const int lo = n - 256 * hi;
            high |= uint32_t(uint8_t(hi)) << (8 * k);
            low  |= uint32_t(uint8_t(lo)) << (8 * k);
        }
        sq_i[h][j] = high;
        sq_low[h][j] = low;
        if ((j & 7) == 0) sq_d[j / 8][(h & 1) * 4 + h / 2] = d * scale;
    }
    if (t < 16) {
        s_m[t] = -FLT_MAX;
        s_l[t] = 0.0f;
        s_alpha[t] = 1.0f;
    }
    const auto q_vote = __ballot(bad_q);
    if (!lane) bad_wave[wave] = q_vote != 0;
    __syncthreads();
    if (bad_wave[0] | bad_wave[1] | bad_wave[2] | bad_wave[3]) {
        if (!t) out_ptr[0] = __uint_as_float(kR4RetryQ);
        return;
    }

    qsa_f8 o_acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o_acc[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);

    for (int c0 = 0; c0 < n_ids; c0 += 64) {
        const int n_here = min(64, n_ids - c0);
        if (t < 64) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                if ((unsigned) cell < (unsigned) n_kv) {
                    const long long page = (long long) p.page_table[cell / page_size];
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            srow[t] = r;
        }
        __syncthreads();

        // IU8 QK only. Both K16 halves accumulate signed digits in exact i32.
        qsa_f8 s_acc = {};
        const int wc0 = wave * 16;
        if (n_here > wc0) {
            const long long r_my = srow[wc0 + lane_lo];
            const block_q4_0* k_base = (r_my >= 0)
                ? reinterpret_cast<const block_q4_0*>(p.k_q4 + r_my * bytes_per_head) : nullptr;
            // Issue all four independent K reads together before the first LDS exchange.
            qsa_i4 raw_bank[4] = {};
            uint32_t scales[4] = {};
            if (k_base) {
#pragma unroll
                for (int b = 0; b < 8; b += 2) {
                    const auto* blk = k_base + b + lane_hi;
                    __builtin_memcpy(&raw_bank[b/2], blk->qs, 16);
                    scales[b/2] = blk->d;
                }
            }
#pragma unroll
            for (int b = 0; b < 8; b += 2) {
                const auto raw_pair = raw_bank[b/2];
                uint32_t d_pair = scales[b/2];
                if ((d_pair & 0x7fffu) > 0x6fffu) { bad_kv = true; d_pair = 0; }
                __builtin_memcpy(&sk_raw[wave][lane_lo][lane_hi * 4], &raw_pair, 16);
                sk_raw[wave][lane_lo][8 + lane_hi] = d_pair;
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    qsa_i4 raw = {};
                    uint32_t dk = 0;
                    __builtin_memcpy(&raw, &sk_raw[wave][lane_lo][n * 4], 16);
                    dk = sk_raw[wave][lane_lo][8 + n];
                    qsa_i4 q_lo, q_hi, k_lo, k_hi;
                    // A row = lane & 15, with identical A fragments across lane ^ 16.
                    // Rows 0..7 carry HI and rows 8..15 carry LO of the same head.
                    const int h = lane_lo & 7;
                    const uint32_t* q_frag = (lane_lo & 8) ? sq_low[h] : sq_i[h];
                    __builtin_memcpy(&q_lo, q_frag + (b + n) * 8, 16);
                    __builtin_memcpy(&q_hi, q_frag + (b + n) * 8 + 4, 16);
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        k_lo[w] = qsa_i8qk_nib(uint32_t(raw[w]));
                        k_hi[w] = qsa_i8qk_nib(uint32_t(raw[w]) >> 4);
                    }
                    const auto lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, q_lo, true, k_lo, qsa_i8{}, false);
                    const auto dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, q_hi, true, k_hi, lo, false);
                    const float ds_k = __half2float(__ushort_as_half(uint16_t(dk)));
                    float4 ds_q;
                    __builtin_memcpy(&ds_q, &sq_d[b + n][lane_hi * 4], 16);
                    // D element i is row 2*i+lane_hi, column lane_lo. Therefore
                    // dot[i+4] is the LO for the same head and key, not another lane.
                    // |sum n*k| <= 32*32512*8 = 8,323,072; exact in i32 and float.
                    const float q_scale[4] = {ds_q.x, ds_q.y, ds_q.z, ds_q.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int d32 = 256 * dot[i] + dot[i + 4];
                        s_acc[i] = fmaf(float(d32), q_scale[i] * ds_k, s_acc[i]);
                    }
                }
            }
        }
        // Disjoint K exchange and score planes, both dead before V uses the slab.
        static_assert(G * 64 * sizeof(float) + 4 * sizeof(*sk_raw) <= sizeof(sv_w));
        // Lay out ranks contiguously for the two 32-lane softmax reads.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_scores[2 * i + lane_hi][wave * 16 + lane_lo] = s_acc[i];
        }
        __syncthreads();

        const int n_sub = (n_here + 15) >> 4;
        const int b_my = wave * 2 + lane_hi;
        const int d_local = lane_hi * 32;
        // Logical [d, rank]: row d+(d>>5), rank ^ (((d>>2)&1)<<3).
        // One 16-half gap between the two producer dimension halves. Within
        // each row the two aligned K8 spans either stay in place or swap.
        const int sv_store_base = wave * kVWaveHalf + (d_local + lane_hi) * 16;
        const int sv_read_base = wave * kVWaveHalf + lane_lo * 16;
        const int sv_read_xor = (lane_lo & 4) << 1;
        // Fetch all four independent V fragments together. Invalid rows
        // must still write positive zero rather than scale a negative nibble.
        uint32_t values[4][4] = {};
        bool present[4];
        uint16_t vd[4] = {};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const long long r = srow[s * 16 + lane_lo];
            present[s] = r >= 0;
            if (present[s]) {
                const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * bytes_per_head) + b_my;
                __builtin_memcpy(values[s], blk->qs, 16);
                vd[s] = blk->d;
            }
        }
        // Step C: Online softmax across ALL 64 cells at once!
        // Two heads per wave, each lane owning ranks i and i+32. Replicate
        // the eight probability rows for WMMA's unused upper half.
        {
            const int c_a = lane;
            const int c_b = lane + 32;
            const bool ok_a = (c_a < n_here) && (srow[c_a] >= 0);
            const bool ok_b = (c_b < n_here) && (srow[c_b] >= 0);
            const int h_start = wave * 2;
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
                const int h = h_start + dh;
                const float sa = ok_a ? s_scores[h][c_a] : -FLT_MAX;
                const float sb = ok_b ? s_scores[h][c_b] : -FLT_MAX;
                float mt = fmaxf(sa, sb);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
                const float m_old = s_m[h];
                if (mt == -FLT_MAX) {
                    sp_all[h][c_a] = (_Float16) 0.0f;
                    sp_all[h][c_b] = (_Float16) 0.0f;
                    if (lane == 0) s_alpha[h] = 1.0f;
                } else {
                    const float m_new = fmaxf(m_old, mt);
                    const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
                    const float pa = ok_a ? expf(sa - m_new) : 0.0f;
                    const float pb = ok_b ? expf(sb - m_new) : 0.0f;
                    float ls = pa + pb;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        ls += __shfl_xor_sync(0xffffffffu, ls, off);
                    sp_all[h][c_a] = (_Float16) pa;
                    sp_all[h][c_b] = (_Float16) pb;
                    if (lane == 0) {
                        s_m[h] = m_new;
                        s_l[h] = s_l[h] * alpha + ls;
                        s_alpha[h] = alpha;
                    }
                }
            }
        }
        __syncthreads();

        // Rescale O ONCE per 64 cells!
        {
            float a_row[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a_row[i] = s_alpha[2 * (i & 3) + lane_hi];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[j][i] *= a_row[i];
            }
        }

        // Step D+E: Wave-independent P @ V across 4 sub-steps of 16 cells (ZERO __syncthreads()!)
        // Wave `wave` owns dims [wave*64 .. wave*64 + 63] (2 Q4_0 blocks per cell).
        // 32 lanes of wave = 16 cells (lane_lo) x 2 Q4_0 blocks (lane_hi) -> 1 Q4_0 block per lane!
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s >= n_sub) break;
            if (present[s]) {
                const bool bad_v = (vd[s] & 0x7fffu) > 0x6fffu;
                bad_kv |= bad_v;
                const float d = __half2float(__ushort_as_half(bad_v ? uint16_t(0) : vd[s]));
                const __half2 d2 = __floats2half2_rn(d, d);
                const __half2 magic = __floats2half2_rn(-1032.0f, -1032.0f);
                constexpr uint32_t HALF_MAGIC = 0x64646464u;
                const uint32_t* qw = values[s];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t nlo = qw[w] & 0x0F0F0F0Fu;
                    const uint32_t nhi = (qw[w] >> 4) & 0x0F0F0F0Fu;
                    const __half2 l0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nlo, HALF_MAGIC, 0x01050004u)), magic), d2);
                    const __half2 l1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nlo, HALF_MAGIC, 0x03070206u)), magic), d2);
                    const __half2 h0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nhi, HALF_MAGIC, 0x01050004u)), magic), d2);
                    const __half2 h1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nhi, HALF_MAGIC, 0x03070206u)), magic), d2);
                    const int v_dst = sv_store_base + w * 64 + (lane_lo ^ ((w & 1) << 3));
                    sv_w[v_dst + 0 * 16]      = (_Float16) l0.x;
                    sv_w[v_dst + 1 * 16]      = (_Float16) l0.y;
                    sv_w[v_dst + 2 * 16]      = (_Float16) l1.x;
                    sv_w[v_dst + 3 * 16]      = (_Float16) l1.y;
                    sv_w[v_dst + 16 * 16] = (_Float16) h0.x;
                    sv_w[v_dst + 17 * 16] = (_Float16) h0.y;
                    sv_w[v_dst + 18 * 16] = (_Float16) h1.x;
                    sv_w[v_dst + 19 * 16] = (_Float16) h1.y;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j)
                    sv_w[sv_store_base + j * 16 + (lane_lo ^ (((j >> 2) & 1) << 3))] = (_Float16) 0.0f;
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            qsa_h16 p_frag;
            __builtin_memcpy(&p_frag, &sp_all[lane_lo & 7][s * 16], sizeof(p_frag));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qsa_h16 v_frag;
                static_assert(sizeof(v_frag) == 32);
                const int v_src = sv_read_base + (j * 16 + (j >> 1)) * 16;
                auto* bytes = reinterpret_cast<unsigned char*>(&v_frag);
                __builtin_memcpy(bytes, &sv_w[v_src + sv_read_xor], 16);
                __builtin_memcpy(bytes + 16, &sv_w[v_src + (sv_read_xor ^ 8)], 16);
                o_acc[j] = qsa_wmma_f16(p_frag, v_frag, o_acc[j]);
            }
        }
        // All srow reads precede the softmax barrier. The next row-map
        // barrier protects the V slab before the following K exchange.
    }

    const auto kv_vote = __ballot(bad_kv);
    // Do not reuse bad_wave: a slow wave could still be reading the earlier vote.
    __shared__ unsigned bad_kv_wave[4];
    if (!lane) bad_kv_wave[wave] = kv_vote != 0;
    __syncthreads();
    if (bad_kv_wave[0] | bad_kv_wave[1] | bad_kv_wave[2] | bad_kv_wave[3]) {
        if (!t) out_ptr[0] = __uint_as_float(kR4RetryKV);
        return;
    }

    // Final epilogue: normalize by s_l and write out_ptr[h * HD + d]
    float inv_l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = 2 * i + lane_hi;
        const float lv = (h < G) ? s_l[h] : 0.0f;
        inv_l[i] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    }
    const int d_wave = wave * 64;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = d_wave + j * 16 + lane_lo;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = 2 * i + lane_hi;
            if (h < G) out_ptr[h * HD + d] = o_acc[j][i] * inv_l[i];
        }
    }
}


__global__ void __launch_bounds__(128) qk2_lds_skew_stock_retry(
        const float* __restrict__ q, QsaAttnPools p,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
        int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int kvh = blockIdx.x;
    const int z = blockIdx.y;
    const int t = threadIdx.x;        // 0..127
    const int wave = t >> 5;          // 0..3
    const int lane = t & 31;          // 0..31
    const int lane_lo = lane & 15;    // 0..15
    const int lane_hi = lane >> 4;    // 0..1

    const size_t q_off = ((size_t) z * n_kv_heads + kvh) * G * HD;
    // Kernel-stream ordering, not a same-kernel inter-CTA dependency. All threads in
    // this CTA see one marker; the stock writer can only run after every lane reads it.
    __shared__ unsigned redo;
    if (!t) {
        const unsigned bits = __float_as_uint(attn[q_off]);
        redo = bits == kR4RetryQ || bits == kR4RetryKV || bits == kR4RetryDepth;
    }
    __syncthreads();
    if (!redo) return;
    const float* q_ptr = q + q_off;
    float* out_ptr = attn + q_off;
    ids += (size_t) z * (size_t) cap;
    step += (size_t) z * kStepCount;
    const int n_ids = min(cap, __ldg(step + kStepWidth));
    const int n_kv = __ldg(step + kStepNKv);

    // LDS (padded strides to eliminate 16-way bank conflicts; sk_w aliases sv_w):
    //   sq_h[16][HD + 8]       = 8,448 B (stride 528B = 132 banks == 4 mod 32)
    //   sv_w[4][64][20]        = 10,240 B (stride 40B = 10 banks; aliases sk_w[4][16][72] = 9,216 B and s_scores = 4,096 B)
    //   sp_all[16][64 + 8]     = 2,304 B (stride 144B = 36 banks == 4 mod 32)
    // Total LDS: ~21.6 KiB -> higher occupancy + zero 16-way bank conflicts!
    alignas(16) __shared__ _Float16 sq_h[16][HD + 8];
    alignas(16) __shared__ _Float16 sv_w[4][64][20];
    alignas(16) __shared__ _Float16 sp_all[16][64 + 8];
    __shared__ long long srow[64];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    _Float16 (*sk_w)[16][72] = reinterpret_cast<_Float16 (*)[16][72]>(&sv_w[0][0][0]);
    float (*s_scores)[16][16] = reinterpret_cast<float (*)[16][16]>(&sv_w[0][0][0]);

    // Load Q * scale into sq_h[0..G-1][0..HD-1] (vectorized float4 loads)
    for (int i = t; i < 16 * (HD / 4); i += 128) {
        const int h = i / (HD / 4);
        const int d4 = (i % (HD / 4)) * 4;
        if (h < G) {
            const float4 qv = *reinterpret_cast<const float4*>(q_ptr + h * HD + d4);
            sq_h[h][d4 + 0] = (_Float16) (qv.x * scale);
            sq_h[h][d4 + 1] = (_Float16) (qv.y * scale);
            sq_h[h][d4 + 2] = (_Float16) (qv.z * scale);
            sq_h[h][d4 + 3] = (_Float16) (qv.w * scale);
        } else {
            *reinterpret_cast<uint2*>(&sq_h[h][d4]) = make_uint2(0u, 0u);
        }
    }
    if (t < 16) {
        s_m[t] = -FLT_MAX;
        s_l[t] = 0.0f;
        s_alpha[t] = 1.0f;
    }
    __syncthreads();

    qsa_f8 o_acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o_acc[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);

    for (int c0 = 0; c0 < n_ids; c0 += 64) {
        const int n_here = min(64, n_ids - c0);
        if (t < 64) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                if ((unsigned) cell < (unsigned) n_kv) {
                    const long long page = (long long) p.page_table[cell / page_size];
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            srow[t] = r;
        }
        __syncthreads();

        // Step A+B: Each wave independently computes S[16, 16] for its own 16 cells (wave*16 .. wave*16+15)!
        // 2 Q4_0 blocks (64 dims) per iter: lane_hi=0 decodes block b (all 32 elems), lane_hi=1 decodes block b+1.
        // Halves K global loads (zero duplicate block reads!), halves lgkmcnt stalls, cuts VGPRs via nounroll!
        qsa_f8 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int wc0 = wave * 16;
        const int wc_valid = n_here - wc0;
        if (wc_valid > 0) {
            const long long r_my = srow[wc0 + lane_lo];
            const uint8_t* k_base = (r_my >= 0) ? (p.k_q4 + r_my * bytes_per_head) : nullptr;
#pragma nounroll
            for (int b = 0; b < 8; b += 2) {
                _Float16* dst = &sk_w[wave][lane_lo][lane_hi * 32];
                uint4* dst4 = reinterpret_cast<uint4*>(dst);
                if (k_base) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(k_base) + (b + lane_hi);
                    const float d = __half2float(__ushort_as_half(blk->d));
                    const __half2 d2 = __floats2half2_rn(d, d);
                    const __half2 magic = __floats2half2_rn(-1032.0f, -1032.0f);
                    constexpr uint32_t HALF_MAGIC = 0x64646464u;
                    uint32_t qw[4];
                    __builtin_memcpy(qw, blk->qs, 16);
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t lo0 = qw[2 * w] & 0x0F0F0F0Fu;
                        const uint32_t lo1 = qw[2 * w + 1] & 0x0F0F0F0Fu;
                        const __half2 l0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(lo0, HALF_MAGIC, 0x01050004u)), magic), d2);
                        const __half2 l1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(lo0, HALF_MAGIC, 0x03070206u)), magic), d2);
                        const __half2 l2 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(lo1, HALF_MAGIC, 0x01050004u)), magic), d2);
                        const __half2 l3 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(lo1, HALF_MAGIC, 0x03070206u)), magic), d2);
                        dst4[w] = make_uint4(__builtin_bit_cast(uint32_t, l0), __builtin_bit_cast(uint32_t, l1),
                                             __builtin_bit_cast(uint32_t, l2), __builtin_bit_cast(uint32_t, l3));
                        const uint32_t hi0 = (qw[2 * w] >> 4) & 0x0F0F0F0Fu;
                        const uint32_t hi1 = (qw[2 * w + 1] >> 4) & 0x0F0F0F0Fu;
                        const __half2 h0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(hi0, HALF_MAGIC, 0x01050004u)), magic), d2);
                        const __half2 h1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(hi0, HALF_MAGIC, 0x03070206u)), magic), d2);
                        const __half2 h2 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(hi1, HALF_MAGIC, 0x01050004u)), magic), d2);
                        const __half2 h3 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(hi1, HALF_MAGIC, 0x03070206u)), magic), d2);
                        dst4[2 + w] = make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                                                 __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
                    }
                } else {
                    dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[2] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[3] = make_uint4(0u, 0u, 0u, 0u);
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    qsa_h16 af, bf;
                    __builtin_memcpy(&af, &sq_h[lane_lo][b * 32 + ks * 16], sizeof(af));
                    __builtin_memcpy(&bf, &sk_w[wave][lane_lo][ks * 16], sizeof(bf));
                    s_acc = qsa_wmma_f16(af, bf, s_acc);
                }
            }
        }
        // Barrier before aliasing s_scores onto sv_w (same storage as sk_w!)
        __syncthreads();
        // Write wave's S[16, 16] to s_scores[wave]
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_scores[wave][2 * i + lane_hi][lane_lo] = s_acc[i];
        }
        __syncthreads();

        // Step C: Online softmax across ALL 64 cells at once!
        // 4 waves x 3 heads/wave (G=12 -> wave 0..3 handles heads 3*wave + 0..2); 32 lanes handle 2 cells/lane (lane, lane+32)
        {
            const int c_a = lane;
            const int c_b = lane + 32;
            const bool ok_a = (c_a < n_here) && (srow[c_a] >= 0);
            const bool ok_b = (c_b < n_here) && (srow[c_b] >= 0);
            const int h_start = wave * 4;
#pragma unroll
            for (int dh = 0; dh < 4; ++dh) {
                const int h = h_start + dh;
                if (h < G) {
                    const float sa = ok_a ? s_scores[c_a >> 4][h][c_a & 15] : -FLT_MAX;
                    const float sb = ok_b ? s_scores[c_b >> 4][h][c_b & 15] : -FLT_MAX;
                    float mt = fmaxf(sa, sb);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
                    const float m_old = s_m[h];
                    if (mt == -FLT_MAX) {
                        sp_all[h][c_a] = (_Float16) 0.0f;
                        sp_all[h][c_b] = (_Float16) 0.0f;
                        if (lane == 0) s_alpha[h] = 1.0f;
                    } else {
                        const float m_new = fmaxf(m_old, mt);
                        const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
                        const float pa = ok_a ? expf(sa - m_new) : 0.0f;
                        const float pb = ok_b ? expf(sb - m_new) : 0.0f;
                        float ls = pa + pb;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            ls += __shfl_xor_sync(0xffffffffu, ls, off);
                        sp_all[h][c_a] = (_Float16) pa;
                        sp_all[h][c_b] = (_Float16) pb;
                        if (lane == 0) {
                            s_m[h] = m_new;
                            s_l[h] = s_l[h] * alpha + ls;
                            s_alpha[h] = alpha;
                        }
                    }
                } else {
                    sp_all[h][c_a] = (_Float16) 0.0f;
                    sp_all[h][c_b] = (_Float16) 0.0f;
                }
            }
        }
        __syncthreads();

        // Rescale O ONCE per 64 cells!
        {
            float a_row[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a_row[i] = s_alpha[2 * i + lane_hi];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[j][i] *= a_row[i];
            }
        }

        // Step D+E: Wave-independent P @ V across 4 sub-steps of 16 cells (ZERO __syncthreads()!)
        // Wave `wave` owns dims [wave*64 .. wave*64 + 63] (2 Q4_0 blocks per cell).
        // 32 lanes of wave = 16 cells (lane_lo) x 2 Q4_0 blocks (lane_hi) -> 1 Q4_0 block per lane!
        const int n_sub = (n_here + 15) >> 4;
        const int b_my = wave * 2 + lane_hi;
        const int d_local = lane_hi * 32;
#pragma nounroll
        for (int s = 0; s < n_sub; ++s) {
            const long long r = srow[s * 16 + lane_lo];
            if (r >= 0) {
                const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * bytes_per_head) + b_my;
                const float d = __half2float(__ushort_as_half(blk->d));
                const __half2 d2 = __floats2half2_rn(d, d);
                const __half2 magic = __floats2half2_rn(-1032.0f, -1032.0f);
                constexpr uint32_t HALF_MAGIC = 0x64646464u;
                uint32_t qw[4];
                __builtin_memcpy(qw, blk->qs, 16);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t nlo = qw[w] & 0x0F0F0F0Fu;
                    const uint32_t nhi = (qw[w] >> 4) & 0x0F0F0F0Fu;
                    const __half2 l0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nlo, HALF_MAGIC, 0x01050004u)), magic), d2);
                    const __half2 l1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nlo, HALF_MAGIC, 0x03070206u)), magic), d2);
                    const __half2 h0 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nhi, HALF_MAGIC, 0x01050004u)), magic), d2);
                    const __half2 h1 = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(nhi, HALF_MAGIC, 0x03070206u)), magic), d2);
                    sv_w[wave][d_local + w * 4 + 0][lane_lo]      = (_Float16) l0.x;
                    sv_w[wave][d_local + w * 4 + 1][lane_lo]      = (_Float16) l0.y;
                    sv_w[wave][d_local + w * 4 + 2][lane_lo]      = (_Float16) l1.x;
                    sv_w[wave][d_local + w * 4 + 3][lane_lo]      = (_Float16) l1.y;
                    sv_w[wave][d_local + 16 + w * 4 + 0][lane_lo] = (_Float16) h0.x;
                    sv_w[wave][d_local + 16 + w * 4 + 1][lane_lo] = (_Float16) h0.y;
                    sv_w[wave][d_local + 16 + w * 4 + 2][lane_lo] = (_Float16) h1.x;
                    sv_w[wave][d_local + 16 + w * 4 + 3][lane_lo] = (_Float16) h1.y;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) sv_w[wave][d_local + j][lane_lo] = (_Float16) 0.0f;
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            qsa_h16 p_frag;
            __builtin_memcpy(&p_frag, &sp_all[lane_lo][s * 16], sizeof(p_frag));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qsa_h16 v_frag;
                __builtin_memcpy(&v_frag, &sv_w[wave][j * 16 + lane_lo][0], sizeof(v_frag));
                o_acc[j] = qsa_wmma_f16(p_frag, v_frag, o_acc[j]);
            }
        }
        __syncthreads();
    }

    // Final epilogue: normalize by s_l and write out_ptr[h * HD + d]
    float inv_l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = 2 * i + lane_hi;
        const float lv = (h < G) ? s_l[h] : 0.0f;
        inv_l[i] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    }
    const int d_wave = wave * 64;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = d_wave + j * 16 + lane_lo;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = 2 * i + lane_hi;
            if (h < G) out_ptr[h * HD + d] = o_acc[j][i] * inv_l[i];
        }
    }
}

} // namespace

bool try_u1_qk2(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                     int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (!u1_qk2_effective()) return false;
    if (n_q < 16) return false;
    if (!(G == 8 && HD == 256 && s.n_head == 16 && s.n_head_kv == 2 && s.head_dim == 256 &&
          s.page_size == 4 && s.idx_block == 4 && s.idx_top_k == 2048) || cap != 2051 || n_q > 65535 ||
        !q || !ids || !steps || !attn || !pools.page_table || !pools.k_q4 || !pools.v_q4 ||
        ((uintptr_t) q & 15u) || ((uintptr_t) attn & 3u) ||
        ((uintptr_t) pools.k_q4 & 1u) || ((uintptr_t) pools.v_q4 & 1u)) {
        return false;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || !arm_u1_qk2(dev, s)) {
        (void)cudaGetLastError();
        return false;
    }
    // In particular no query-count 4095 or panel-start-depth gate. Each CTA gets its actual step.
    const dim3 grid(2u, unsigned(n_q));
    auto st = (cudaStream_t) stream;
    qk2_lds_skew_candidate<<<grid, 128, 0, st>>>(q, pools, ids, steps, 2, 4, 0.0625f, attn, 2051);
    auto e = cudaGetLastError();
    if (e == cudaSuccess) {
        qk2_lds_skew_stock_retry<<<grid, 128, 0, st>>>(
            q, pools, ids, steps, 2, 4, 0.0625f, attn, 2051);
        e = cudaGetLastError();
    }
    if (e != cudaSuccess) {
        std::fprintf(stderr, "u1_qk2 fatal launch: %s\n", cudaGetErrorString(e));
        std::exit(1); // The candidate may already be queued; do not use partial attention.
    }
    return true;
}

namespace { std::atomic<int> u1_qk2_device{-1}; }

bool arm_u1_qk2(int device, const QsaShapes& s) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (!u1_qk2_requested() || device < 0 || s.n_head != 16 || s.n_head_kv != 2 || s.head_dim != 256 ||
        s.page_size != 4 || s.idx_block != 4 || s.idx_top_k != 2048) return false;
    int current = -1;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&current) != hipSuccess || current != device ||
        hipGetDeviceProperties(&prop, device) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    const std::string_view arch(prop.gcnArchName);
    bool known = false;
    const auto& policy = strata::core::phoenix_prefill_policy();
    if (!prop.integrated || prop.warpSize != 32 || arch.substr(0, arch.find(':')) != "gfx1103" ||
        !policy.mixed || !policy.q4_wmma || !qsa_prefill_phoenix_exact_policy(device, &known) || !known) return false;
    int unarmed = -1;
    return u1_qk2_device.compare_exchange_strong(unarmed, device) || unarmed == device;
#else
    (void)device; (void)s;
    return false;
#endif
}

bool u1_qk2_effective() { return u1_qk2_device.load() >= 0; }
} // namespace strata::kernels
