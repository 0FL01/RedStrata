// Q5_K-only K1 core. Keep a lane's K256 header and qh half live while
// the existing K64 pipeline fetches low-nibble words and activation panels.
// This helper shares the caller's tile and accumulators; it owns no LDS.
template<int BK, int kActFetch, int kActStride, int kTokTilesW>
__device__ __forceinline__ void q5k_resident_accumulate(
    const uint8_t* w_row, int f_c, bool row_live, int num_kb, int wave_tok, int sub_lane,
    const __half* const (&a_src)[kActFetch], const int (&a_slot)[kActFetch],
    uint4* shared_act, v8f (&acc)[kTokTilesW]) {
    static_assert(BK == 2);
    uint4 c0, c1;
    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);

    auto fetch_stage = [&](uint4& codes, int kb0) {
        const int sb32 = kb0 & 7;
        const auto* sb = reinterpret_cast<const uint4*>(w_row + size_t(kb0 >> 3) * 176u);
        codes = sb[3 + (sb32 >> 1) * 2 + f_c];
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i] != nullptr)
                a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32);
        }
    };

    const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);
    uint4 carried_h{}, carried_qh{};
    uint32_t cur_sc = 0, cur_mn = 0;
    auto compute_stage = [&](const uint4& codes, int hi_base) {
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            const unsigned high_shift = unsigned(hi_base + kb);
            const unsigned shift = 8u * high_shift;
            const uint32_t sc = (cur_sc >> shift) & 0x3fu;
            const uint32_t mn = (cur_mn >> shift) & 0x3fu;
            const __half2 dm = __builtin_bit_cast(__half2, carried_h.x);
            const float scale = row_live ? __low2float(dm) * float(sc) : 0.0f;
            const float offset = row_live ? __high2float(dm) * float(mn) : 0.0f;
            const __half2 sb = __floats2half2_rn(scale, -offset);
            const __half2 scale2 = __low2half2(sb);
            const __half2 bias2 = __high2half2(sb);
            const unsigned nib_shift = 4u * unsigned(kb);
            const uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
            const uint32_t qhw[4] = {carried_qh.x, carried_qh.y, carried_qh.z, carried_qh.w};
            __half2 hh[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t low = (words[i] >> nib_shift) & 0x0f0f0f0fu;
                const uint32_t high = ((qhw[i] >> high_shift) & 0x01010101u) << 4u;
                codes_to_halves(low | high, magic, scale2, bias2, hh[2 * i], hh[2 * i + 1]);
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
                const uint4* frag = shared_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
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

    auto run_stage = [&](const uint4& cur, uint4& nxt, int kb0, int hi_base) {
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) shared_act[a_slot[i]] = a_data[i];
        sync_lds();
        if (kb0 + BK < num_kb) fetch_stage(nxt, kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage(cur, hi_base);
        sync_lds();
    };

    fetch_stage(c0, 0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
        if ((kb0 & 7) == 0) {
            const auto* sb = reinterpret_cast<const uint4*>(w_row + size_t(kb0 >> 3) * 176u);
            carried_h = sb[0];
            carried_qh = sb[1 + f_c];
            cur_sc = carried_h.y & 0x3f3f3f3fu;
            cur_mn = carried_h.z & 0x3f3f3f3fu;
        } else {
            // High scale/min bytes combine the nibble plane and two low-header bits.
            cur_sc = (carried_h.w & 0x0f0f0f0fu) | ((carried_h.y >> 2u) & 0x30303030u);
            cur_mn = ((carried_h.w >> 4u) & 0x0f0f0f0fu) | ((carried_h.z >> 2u) & 0x30303030u);
            carried_qh = make_uint4(carried_qh.x >> 4, carried_qh.y >> 4,
                                   carried_qh.z >> 4, carried_qh.w >> 4);
        }
        run_stage(c0, c1, kb0, 0);
        if (kb0 + BK < num_kb) run_stage(c1, c0, kb0 + BK, 2);
    }
}
