// Private to dense_quant_wmma.cu, after the stock K1 helpers. Keep the
// original K1 kernel unchanged while this variant is qualified end to end.
// Same activation LDS exchange, packed FP16 dequant and FP32 WMMA order.
template<int BN>
__attribute__((amdgpu_waves_per_eu(6))) __launch_bounds__(256)
__global__ void dense_q6k_k128_f16_wmma_kernel(
    const uint8_t* __restrict__ w, const __half* __restrict__ x, float* __restrict__ y,
    int T) {
    constexpr int N = BN == 64 ? 8192 : 2048, K = BN == 64 ? 2048 : 4096;
    constexpr int ldx = K, ldy = N;
    constexpr float beta = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1103__)
    __builtin_trap();  // Ineligible: the host policy admits only qualified gfx1103.
#else
    static_assert(BN == 64 || BN == 128);
    constexpr int BM = 128;
    constexpr int WN = 1;
    constexpr int BK = 2;
    constexpr int kTokTilesW = (BN / 16) / WN;
    constexpr int kActStride = BN + 1;
    constexpr int kActBytes = BK * 4 * kActStride * 16;
    constexpr int kFlushToks = 32;  // 2 token tiles for WN=1 (128x128) or WN*16 for WN=2 (64x64)
    constexpr int kOutStride = BM + 4;  // multiple of 4 floats for 16-byte float4 alignment
    union SharedBuf {
        uint4 act[kActBytes / 16];
        float out[kFlushToks * kOutStride];
    };
    __shared__ __attribute__((aligned(16))) SharedBuf smem;

    const RasterTile rt = raster_x_l2(BN, T, K);
    const int r_block = int(rt.row_tile) * BM;
    const int t_block = int(rt.token_tile) * BN;
    const int num_kb = K / 32;
    const size_t row_bytes = size_t(K / 256) * 210u;

    const int tid = int(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int wave_row = wave_id / WN;
    const int wave_tok = wave_id % WN;
    const int f_c = half_id ^ (sub_lane & 1);
    const int row = r_block + wave_row * 16 + sub_lane;
    constexpr bool row_live = true;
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
        a_src[i] = x + size_t(min(t_abs, T - 1)) * size_t(ldx) + sub * 8;  // Inactive stores stay masked.
        a_slot[i] = sub * kActStride + t;
    }

    // One lane owns 16 bytes of each low-nibble plane and of the 2-bit plane.
    // These are raw original 210-byte Q6_K blocks, not u32-aligned blocks.
    struct Group128 {
        uint32_t lo[2][4];
        uint32_t hi[4];
        uint32_t sc;
        uint16_t d;
    };
    auto fetch_weight = [&](int kb0) {
        Group128 g;
        const unsigned n = unsigned(kb0 >> 2) & 1u;
        const uint8_t* sb = w_row + size_t(kb0 >> 3) * 210u;
        const uint8_t* l = sb + 64 * n + 16 * f_c;
        __builtin_memcpy(g.lo[0], l, 16);
        __builtin_memcpy(g.lo[1], l + 32, 16);
        __builtin_memcpy(g.hi, sb + 128 + 32 * n + 16 * f_c, 16);
        uint32_t s0, s1;
        __builtin_memcpy(&s0, sb + 192 + 8 * n, 4);
        __builtin_memcpy(&s1, sb + 196 + 8 * n, 4);
        g.sc = __builtin_amdgcn_perm(s1, s0, 0x06040200u + unsigned(f_c) * 0x01010101u);
        __builtin_memcpy(&g.d, sb + 208, 2);
        return g;
    };
    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);
    auto fetch_act = [&](int kb0) {
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i] != nullptr)
                a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32);
        }
    };

    v8f acc[kTokTilesW];
#pragma unroll
    for (int ti = 0; ti < kTokTilesW; ++ti)
        acc[ti] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const __half2 magic = __floats2half2_rn(-1056.0f, -1056.0f);

    auto compute_stage = [&]<int phase>(const Group128& src) {
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            const int q = phase + kb;
            const auto sc = static_cast<int8_t>(src.sc >> (8u * unsigned(q)));
            const float scale = __half2float(__ushort_as_half(src.d)) * float(sc);
            const uint32_t scale_bias = row_live ? __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, 0.0f)) : 0u;
            const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
            const __half2 scale2 = __low2half2(sb);
            const __half2 bias2 = __high2half2(sb);
            __half2 hh[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lo = (src.lo[q & 1][i] >> (4u * unsigned(q >> 1))) & 0x0f0f0f0fu;
                const uint32_t shift_hi = q < 2 ? src.hi[i] << (4 - 2 * q) : src.hi[i] >> (2 * q - 4);
                const uint32_t nib = lo | (shift_hi & 0x30303030u);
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

    auto stage_act = [&] {
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) smem.act[a_slot[i]] = a_data[i];
        sync_lds();
    };

    fetch_act(0);
    Group128 group = fetch_weight(0);
    // Q6_K is always K256-divisible. Both stages in each K128 are live;
    // prefetch activation as before, independent of the weight subgroup.
    for (int kb0 = 0; kb0 < num_kb; kb0 += 4) {
        stage_act();
        fetch_act(kb0 + 2);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage.template operator()<0>(group);
        sync_lds();

        stage_act();
        Group128 next = group;
        if (kb0 + 4 < num_kb) {
            fetch_act(kb0 + 4);
            next = fetch_weight(kb0 + 4);
        }
        __builtin_amdgcn_sched_barrier(0);
        compute_stage.template operator()<2>(group);
        sync_lds();
        group = next;
    }

    // Coalesced float4 LDS epilogue (reusing smem.out): eliminates 32 KB strided stores on wide N.
    const bool vec4_ok = (r_block + BM <= N) && ((ldy & 3) == 0) && !(uintptr_t(y) & 15u);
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
#endif
}

// These are the paid original layer-3 Q and QSA out geometries. Require
// contiguous operands, overwrite semantics and the original block stride.
constexpr bool q6k_k128_shape(int64_t T, int64_t N, int64_t K, int ldx, int ldy, float beta) {
    return T >= 1792 && K % 256 == 0 && ldx == K && ldy == N && beta == 0.0f &&
           ((N == 8192 && K == 2048) || (N == 2048 && K == 4096));
}

// Called only after dense_quant_wmma_handles, which in turn requires the
// qualified gfx1103 Wave32 policy and the enabled native K1 FP16 route.
bool try_launch_q6k_k128(const uint8_t* w, const __half* x, float* y,
                         int T, int N, int K, int ldx, int ldy, float beta, hipStream_t stream) {
    if (!q6k_k128_shape(T, N, K, ldx, ldy, beta)) return false;
    if (!strata::core::phoenix_prefill_policy().q6_k128_wmma) return false;
    if (K > N) {
        const dim3 grid(unsigned((T + 127) / 128), unsigned((N + 127) / 128));
        dense_q6k_k128_f16_wmma_kernel<128><<<grid, 256, 0, stream>>>(w, x, y, T);
    } else {
        const dim3 grid(unsigned((T + 63) / 64), unsigned((N + 127) / 128));
        dense_q6k_k128_f16_wmma_kernel<64><<<grid, 256, 0, stream>>>(w, x, y, T);
    }
    static unsigned seen_wide, seen_tall;
    trace_dense_recipe(K > N ? "q6-k128-out" : "q6-k128-q", T, N, K, K > N ? seen_tall : seen_wide);
    return true;
}
