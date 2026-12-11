// Same stock WMMA body and launch bounds, only residual pointer/widening changed.
__launch_bounds__(256)
__global__ void q6k_hc_upmix_f16_bf16_bridge_kernel(
    const __half* __restrict__ lo16, const uint8_t* __restrict__ w_q6k,
    const uint16_t* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w_norm,
    float* __restrict__ mixed, uint16_t* __restrict__ mixed_bf,
    uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed_bf_lo,
    int T, int N_embd) {
    constexpr int HC = 4;
    constexpr int LR = 256;
    constexpr int UM_T = 128;
    constexpr int UM_D = 16;
    constexpr int kSBLd = 128 + 8;  // 17,408 B total -> >= 2 blocks/CU
    __shared__ __attribute__((aligned(16))) __half sB[HC * UM_D][kSBLd];

    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;

    const int d0 = int(blockIdx.x) * UM_D;
    const int t0 = int(blockIdx.y) * UM_T + 16 * wave;
    const int ta = min(t0 + sub_lane, T - 1);
    const __half* lo_row = lo16 + size_t(ta) * LR;

    // 256 threads decode 64 rows x 128 K per half_k: rr=0..63, q=0..3 (32 weights/thread).
    const int rr = tid >> 2;
    const int q = tid & 3;
    const int rr_c = rr >> 4;
    const int rr_d = rr & 15;
    const uint8_t* sb = w_q6k + size_t(rr_c * N_embd + d0 + rr_d) * 210u;

    const __half2 magic = __floats2half2_rn(-1056.0f, -1056.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);

    v8f acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) acc[c] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int half_k = 0; half_k < 2; ++half_k) {
        // Cooperatively decode 64 Q6_K rows x 128 weights into sB.
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            uint32_t codes[4];
            q6k_codes(sb, 4 * half_k + q, part, codes);
            const float sc = q6k_scale(sb, 8 * half_k + 2 * q + part);
            const __half2 scale2 = __floats2half2_rn(sc, sc);
            __half2 hh[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                codes_to_halves(codes[i], magic, scale2, zero2, hh[2 * i], hh[2 * i + 1]);
            }
            uint4 u0, u1;
            __builtin_memcpy(&u0, &hh[0], 16);
            __builtin_memcpy(&u1, &hh[4], 16);
            __half* dst = &sB[rr][32 * q + 16 * part];
            *reinterpret_cast<uint4*>(dst) = u0;
            *reinterpret_cast<uint4*>(dst + 8) = u1;
        }
        sync_lds();

        // Each wave streams its 16 tokens' lo16[ta, half_k*128 + ks .. +15] from L2 and
        // multiplies against all 4 streams' 16 columns.
#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const __half* ap = lo_row + half_k * 128 + ks;
            const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
            const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 8);
            uint32_t aw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const v16h a_frag = __builtin_bit_cast(v16h, aw);

#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const __half* bp = &sB[c * UM_D + sub_lane][ks];
                const uint4 b0 = *reinterpret_cast<const uint4*>(bp);
                const uint4 b1 = *reinterpret_cast<const uint4*>(bp + 8);
                uint32_t bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                const v16h b_frag = __builtin_bit_cast(v16h, bw);
                acc[c] = wmma_f16(a_frag, b_frag, acc[c]);
            }
        }
        if (half_k == 0) sync_lds();
    }

    const int d = d0 + sub_lane;
    const size_t D = size_t(HC) * size_t(N_embd);
    float wn[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) wn[c] = w_norm[size_t(c) * size_t(N_embd) + d];

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + 2 * i + half_id;
        if (t >= T) continue;
        float s = 0.0f;
        const uint16_t* R_t = R + size_t(t) * D + d;
        const float* rs_t = rs + size_t(t) * HC;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float x = __uint_as_float(uint32_t(R_t[size_t(c) * size_t(N_embd)]) << 16) * rs_t[c] * wn[c];
            s = fmaf(x, sigm_fast(acc[c][i]), s);
        }
        s *= 0.25f;
        const size_t out_idx = size_t(t) * size_t(N_embd) + d;
        if (mixed) mixed[out_idx] = s;
        if (mixed_bf) {
            const uint16_t h = to_bf16(s);
            mixed_bf[out_idx] = h;
            if (mixed_bf_lo) mixed_bf_lo[out_idx] = to_bf16_lo(s, h);
        }
        if (mixed_h) mixed_h[out_idx] = __half_as_ushort(__float2half_rn(s));
    }
}

