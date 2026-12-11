// Shared dense WMMA body: 0 = stock projection, 1 = QKV/conv/L2, 2 = Z projection and retire, 3 = GDN out.
// Register-held quantized weight FP16 WMMA kernel:
//   - Large geometry: BM=128, BN=128, WM=8, WN=1, BK=2 (256 threads, 16.9 KB shared, 0 weight LDS)
//   - Narrow geometry: BM=64, BN=64, WM=4, WN=2, BK=2 (256 threads, 8.7 KB shared, 0 weight LDS)
#if defined(STRATA_PHOENIX_Q5_RESIDENT)
template<int QT, int BM, int BN, int WM, int WN, bool Q5Resident = false>
#else
template<int QT, int BM, int BN, int WM, int WN>
#endif
#if STRATA_DENSE_GDN_EPILOGUE == 1 || STRATA_DENSE_GDN_EPILOGUE == 3
// Six waves/EU preserves the stock wide kernel's static occupancy target.
__attribute__((amdgpu_waves_per_eu(6)))
#endif
__launch_bounds__(256)
#if STRATA_DENSE_GDN_EPILOGUE == 1
__global__ void dense_qkv_fused_kernel(
    const uint8_t* __restrict__ w, const __half* __restrict__ x, float* __restrict__ y,
    int T, const float* __restrict__ conv_w, float* __restrict__ scratch) {
    constexpr int N = kC, K = kK, ldx = kK;
    static_assert(QT == QT_Q5_K && BM == 128 && (BN == kBN || BN == 2 * kBN) && WN == 1);
#elif STRATA_DENSE_GDN_EPILOGUE == 2
__global__ void dense_z_retire_kernel(
    const uint8_t* __restrict__ w, const __half* __restrict__ x, uint16_t* __restrict__ y,
    int T, int ldy, const float* __restrict__ raw, float eps, const float* __restrict__ gamma) {
    constexpr int N = kGdnZWidth, K = kK, ldx = kK;
    static_assert(QT == QT_Q5_K && BM == kGdnZHeadWidth && BN == kBN && WM == 8 && WN == 1 && Q5Resident);
#elif STRATA_DENSE_GDN_EPILOGUE == 3
__global__ void dense_gdn_out_kernel(
    const uint8_t* __restrict__ w, const __half* __restrict__ x, float* __restrict__ y, int T) {
    constexpr int N = 2048, K = 4096, ldx = K, ldy = N;
    constexpr float beta = 0.0f;
    static_assert(QT == QT_Q5_K && BM == 128 && BN == 128 && WM == 8 && WN == 1 && Q5Resident);
#else
__global__ void dense_quant_f16_wmma_kernel(
    const uint8_t* __restrict__ w, const __half* __restrict__ x, float* __restrict__ y,
    int T, int N, int K, int ldx, int ldy, float beta) {
#endif
    static_assert(WM * WN == 8, "8 waves = 256 threads");
    static_assert(BM == WM * 16, "1 row tile per wave");
    static_assert(BN % (WN * 16) == 0, "whole token tiles per wave");
    constexpr int BK = 2;
    constexpr int kTokTilesW = (BN / 16) / WN;
    constexpr int kActStride = BN + 1;
    constexpr int kActBytes = BK * 4 * kActStride * 16;
    constexpr int kFlushToks = 32;  // 2 token tiles for WN=1 (128x128) or WN*16 for WN=2 (64x64)
    constexpr int kOutStride = BM + 4;  // multiple of 4 floats for 16-byte float4 alignment
    union SharedBuf {
        uint4 act[kActBytes / 16];
        float out[(kFlushToks + ((STRATA_DENSE_GDN_EPILOGUE == 1 || STRATA_DENSE_GDN_EPILOGUE == 2) ? 3 : 0)) * kOutStride];
    };
    __shared__ __attribute__((aligned(16))) SharedBuf smem;

    const RasterTile rt = raster_x_l2(BN, T, K);
    const int r_block = int(rt.row_tile) * BM;
    const int t_block = int(rt.token_tile) * BN;
    const int num_kb = K / 32;
    const size_t row_bytes = (QT == QT_Q5_K) ? size_t(K / 256) * 176u
                           : (QT == QT_Q6_K) ? size_t(K / 256) * 210u
                                             : size_t(K / 32) * 34u;

    const int tid = int(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int wave_row = wave_id / WN;
    const int wave_tok = wave_id % WN;
    const int f_c = half_id ^ (sub_lane & 1);
    const int row = r_block + wave_row * 16 + sub_lane;
    const bool row_live = STRATA_DENSE_GDN_EPILOGUE == 3 || row < N;
    const uint8_t* w_row = w + size_t(row_live ? row : (N - 1)) * row_bytes;

    constexpr int kActFetch = (BN * BK * 4) / 256;
    const __half* a_src[kActFetch];
    int a_slot[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int chunk = tid + i * 256;
        const int t = chunk / (BK * 4);
        const int sub = chunk % (BK * 4);
        const int t_abs = t_block + t;
#if STRATA_DENSE_GDN_EPILOGUE == 3
        // Only the aligned contiguous output role. The last tile's inactive
        // columns can duplicate the final row; their stores are predicated.
        a_src[i] = x + size_t(min(t_abs, T - 1)) * size_t(ldx) + sub * 8;
#else
        a_src[i] = (t_abs < T) ? (x + size_t(t_abs) * size_t(ldx) + sub * 8) : nullptr;
#endif
        a_slot[i] = sub * kActStride + t;
    }

    v8f acc[kTokTilesW];
#pragma unroll
    for (int ti = 0; ti < kTokTilesW; ++ti)
        acc[ti] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#if defined(STRATA_PHOENIX_Q5_RESIDENT)
    if constexpr (Q5Resident) {
        static_assert(QT == QT_Q5_K && BM == 128 && (BN == 64 || BN == 128) && WM == 8 && WN == 1);
        q5k_resident_accumulate<BK, kActFetch, kActStride, kTokTilesW>(
            w_row, f_c, row_live, num_kb, wave_tok, sub_lane, a_src, a_slot, smem.act, acc);
    } else
#endif
    {
    struct StageBuf {
        uint4 w_codes[BK];
        uint32_t w_head[BK];
        uint4 q5k_h;
        uint4 q5k_qh;
        uint4 q5k_c;
    };
    StageBuf sb0, sb1;
    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);

    auto fetch_stage = [&](StageBuf& dst, int kb0) {
        if constexpr (QT == QT_Q5_K) {
            const int sb32 = kb0 & 7;
            const auto* sb = reinterpret_cast<const uint4*>(w_row + size_t(kb0 >> 3) * 176u);
            dst.q5k_h = sb[0];
            dst.q5k_qh = sb[1 + f_c];
            dst.q5k_c = sb[3 + (sb32 >> 1) * 2 + f_c];
        } else if constexpr (QT == QT_Q6_K) {
#pragma unroll
            for (int b = 0; b < BK; ++b) {
                const int blk = kb0 + b;
                const uint8_t* sb = w_row + size_t(blk >> 3) * 210u;
                uint32_t codes[4];
                q6k_codes(sb, blk & 7, f_c, codes);
                dst.w_codes[b] = make_uint4(codes[0], codes[1], codes[2], codes[3]);
                const float scale = q6k_scale(sb, 8 * ((blk & 7) >> 2) + 2 * (blk & 3) + f_c);
                dst.w_head[b] = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, 0.0f));
            }
        } else {
#pragma unroll
            for (int b = 0; b < BK; ++b) {
                const uint8_t* blk = w_row + size_t(kb0 + b) * 34u;
                uint16_t dh;
                __builtin_memcpy(&dh, blk, 2);
                dst.w_head[b] = uint32_t(dh);
                __builtin_memcpy(&dst.w_codes[b], blk + 2 + 16 * f_c, 16);
            }
        }
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i] != nullptr)
                a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32);
        }
    };

    constexpr float kMagic = (QT == QT_Q5_K) ? -1024.0f : (QT == QT_Q6_K ? -1056.0f : -1152.0f);
    const __half2 magic = __floats2half2_rn(kMagic, kMagic);

    auto compute_stage = [&](const StageBuf& src, int kb0) {
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            uint32_t scale_bias;
            uint32_t q5k_high = 0u;
            uint4 c;
            if constexpr (QT == QT_Q5_K) {
                const int sb32 = (kb0 & 7) + kb;
                const uint4 h = src.q5k_h;
                const uint4 qh = src.q5k_qh;
                const unsigned shift = 8u * (unsigned(sb32) & 3u);
                const uint32_t scale_byte = h.y >> shift;
                const uint32_t min_byte = h.z >> shift;
                uint32_t sc, mn;
                if (sb32 < 4) {
                    sc = scale_byte & 0x3fu;
                    mn = min_byte & 0x3fu;
                } else {
                    const uint32_t packed = h.w >> shift;
                    sc = (packed & 0x0fu) | ((scale_byte & 0xc0u) >> 2u);
                    mn = ((packed >> 4u) & 0x0fu) | ((min_byte & 0xc0u) >> 2u);
                }
                const __half2 dm = __builtin_bit_cast(__half2, h.x);
                const float scale = row_live ? __low2float(dm) * float(sc) : 0.0f;
                const float offset = row_live ? __high2float(dm) * float(mn) : 0.0f;
                scale_bias = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
                const uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) q5k_high |= gather_bit(qhw[i], sb32) << (4 * i);
                const unsigned nib_shift = 4u * unsigned(kb);
                const uint4 codes = src.q5k_c;
                c = make_uint4((codes.x >> nib_shift) & 0x0f0f0f0fu,
                               (codes.y >> nib_shift) & 0x0f0f0f0fu,
                               (codes.z >> nib_shift) & 0x0f0f0f0fu,
                               (codes.w >> nib_shift) & 0x0f0f0f0fu);
            } else {
                scale_bias = row_live ? src.w_head[kb] : 0u;
                c = src.w_codes[kb];
            }
            const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
            const __half2 scale2 = __low2half2(sb);
            const __half2 bias2 = __high2half2(sb);
            const uint32_t words[4] = {c.x, c.y, c.z, c.w};
            __half2 hh[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t nib;
                if constexpr (QT == QT_Q5_K) {
                    nib = words[i] | spread_high_bits((q5k_high >> (4 * i)) & 0xfu);
                } else if constexpr (QT == QT_Q6_K) {
                    nib = words[i];
                } else {
                    nib = words[i] ^ 0x80808080u;
                }
                codes_to_halves(nib, magic, scale2, bias2, hh[2 * i], hh[2 * i + 1]);
            }
            v8u own, peer;
            __builtin_memcpy(&own, &hh[0], 32);
#pragma unroll
            for (int i = 0; i < 8; ++i) peer[i] = swap_halves(own[i]);
            const v16h a_lo = __builtin_bit_cast(v16h, own);
            const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
            for (int ti = 0; ti < kTokTilesW; ++ti) {
                asm volatile("" ::: "memory");
                const int j = wave_tok * kTokTilesW + ti;
                const uint4* frag = smem.act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
                uint4 b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) b[q] = frag[q * kActStride];
                v16h b_lo, b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[ti] = wmma_f16(a_lo, b_lo, acc[ti]);
                acc[ti] = wmma_f16(a_hi, b_hi, acc[ti]);
            }
        }
    };

    auto run_stage = [&](const StageBuf& cur, StageBuf& nxt, int kb0) {
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) smem.act[a_slot[i]] = a_data[i];
        sync_lds();
        if (kb0 + BK < num_kb) fetch_stage(nxt, kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage(cur, kb0);
        sync_lds();
    };

    fetch_stage(sb0, 0);
#if STRATA_DENSE_GDN_EPILOGUE == 1
#pragma clang loop unroll(disable)
#endif
    for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
        run_stage(sb0, sb1, kb0);
        if (kb0 + BK < num_kb) run_stage(sb1, sb0, kb0 + BK);
    }
    }

#if STRATA_DENSE_GDN_EPILOGUE == 1
#include "dense_gdn_epilogue.inc"
#elif STRATA_DENSE_GDN_EPILOGUE == 2
#include "dense_gdn_z_retire.inc"
#else
    // Coalesced float4 LDS epilogue (reusing smem.out): eliminates 32 KB strided stores on wide N.
    const bool vec4_ok = STRATA_DENSE_GDN_EPILOGUE == 3 ||
                         ((r_block + BM <= N) && ((ldy & 3) == 0) && !(uintptr_t(y) & 15u));
    constexpr int kVecPerRow = BM / 4;
    constexpr int kVecIters = (kFlushToks * kVecPerRow) / 256;

    auto flush_batch = [&](int t_batch0) {
        sync_lds();
        if (vec4_ok) {
#pragma unroll
            for (int v = 0; v < kVecIters; ++v) {
                const int idx = tid + v * 256;
                const int lt = idx / kVecPerRow;
                const int lr4 = (idx % kVecPerRow) * 4;
                const int t_abs = t_batch0 + lt;
                if (t_abs < T) {
                    const float4 val = *reinterpret_cast<const float4*>(&smem.out[lt * kOutStride + lr4]);
                    float4* dst = reinterpret_cast<float4*>(y + size_t(t_abs) * size_t(ldy) + r_block + lr4);
                    if (beta == 0.0f) {
                        *dst = val;
                    } else {
                        const float4 old = *dst;
                        *dst = make_float4(old.x * beta + val.x, old.y * beta + val.y,
                                           old.z * beta + val.z, old.w * beta + val.w);
                    }
                }
            }
        } else {
            for (int idx = tid; idx < kFlushToks * BM; idx += 256) {
                const int lt = idx / BM;
                const int lr = idx % BM;
                const int t_abs = t_batch0 + lt;
                const int r_abs = r_block + lr;
                if (t_abs < T && r_abs < N) {
                    float* dst = y + size_t(t_abs) * size_t(ldy) + r_abs;
                    const float val = smem.out[lt * kOutStride + lr];
                    *dst = (beta == 0.0f) ? val : (*dst * beta + val);
                }
            }
        }
        sync_lds();
    };

    if constexpr (WN == 1) {
        // 128x128: kTokTilesW = 8; flush 2 token tiles (32 tokens) at a time -> 4 flushes.
#pragma unroll
        for (int b = 0; b < kTokTilesW; b += 2) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lt = p * 16 + sub_lane;
                float* row_out = &smem.out[lt * kOutStride + wave_row * 16];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    row_out[2 * i + half_id] = acc[b + p][i];
                }
            }
            flush_batch(t_block + b * 16);
        }
    } else {
        // 64x64 (WN=2): wave_tok 0 holds tiles 0..kTokTilesW-1, wave_tok 1 holds kTokTilesW..2*kTokTilesW-1.
        // Flush wave_tok=0's tile `ti` together with wave_tok=1's tile `ti` -> contiguous if we map:
        // Actually wave_tok=0 owns t_block + ti*16, wave_tok=1 owns t_block + (kTokTilesW + ti)*16!
        // Flush each wave_tok's 16 tokens in separate slots (lt = wave_tok * 16 + sub_lane) and map t_abs per half.
#pragma unroll
        for (int ti = 0; ti < kTokTilesW; ++ti) {
            const int lt = wave_tok * 16 + sub_lane;
            float* row_out = &smem.out[lt * kOutStride + wave_row * 16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                row_out[2 * i + half_id] = acc[ti][i];
            }
            sync_lds();
            if (vec4_ok) {
#pragma unroll
                for (int v = 0; v < kVecIters; ++v) {
                    const int idx = tid + v * 256;
                    const int ltok = idx / kVecPerRow;
                    const int lr4 = (idx % kVecPerRow) * 4;
                    const int wt = ltok >> 4;
                    const int t_abs = t_block + (wt * kTokTilesW + ti) * 16 + (ltok & 15);
                    if (t_abs < T) {
                        const float4 val = *reinterpret_cast<const float4*>(&smem.out[ltok * kOutStride + lr4]);
                        float4* dst = reinterpret_cast<float4*>(y + size_t(t_abs) * size_t(ldy) + r_block + lr4);
                        if (beta == 0.0f) {
                            *dst = val;
                        } else {
                            const float4 old = *dst;
                            *dst = make_float4(old.x * beta + val.x, old.y * beta + val.y,
                                               old.z * beta + val.z, old.w * beta + val.w);
                        }
                    }
                }
            } else {
                for (int idx = tid; idx < kFlushToks * BM; idx += 256) {
                    const int ltok = idx / BM;
                    const int lr = idx % BM;
                    const int wt = ltok >> 4;
                    const int t_abs = t_block + (wt * kTokTilesW + ti) * 16 + (ltok & 15);
                    const int r_abs = r_block + lr;
                    if (t_abs < T && r_abs < N) {
                        float* dst = y + size_t(t_abs) * size_t(ldy) + r_abs;
                        const float val = smem.out[ltok * kOutStride + lr];
                        *dst = (beta == 0.0f) ? val : (*dst * beta + val);
                    }
                }
            }
            sync_lds();
        }
    }
#endif
}
