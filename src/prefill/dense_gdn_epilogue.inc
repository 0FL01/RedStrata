    // Amortize Q5 unpack over two token tiles, but keep the seam ABI at 64.
    // The second tile reuses the same 35-row flush buffer after all readers finish.
#pragma unroll
    for (int segment = 0; segment < BN / kBN; ++segment) {
        const int first = t_block + segment * kBN;
        if (first >= T) break;
        if (segment) sync_lds();
    // R3 epilogue: FP32 causal tap window + exact Q/K L2, one head per BM=128 tile.
        const int lr4 = (tid & 31) * 4;
        const int live = min(kBN, T - first);
        float* edge = scratch + size_t(first / kBN) * 6 * kC + r_block + lr4;
        auto read4 = [&](int slot) -> float4 {
            return *reinterpret_cast<const float4*>(&smem.out[slot * kOutStride + lr4]);
        };
#pragma unroll
        for (int batch = 0; batch < 2; ++batch) {
            // Flush 32 tokens at once. The first batch's last three raw rows (slots
            // 32..34) survive in LDS across the second batch, without extra barriers.
            const int bias = batch == 0 ? 3 : 0;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int slot = bias + p * 16 + sub_lane;
                float* row_out = &smem.out[slot * kOutStride + wave_row * 16];
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    row_out[2 * i + half_id] = acc[segment * 4 + batch * 2 + p][i];
            }
            sync_lds();

            const int batch_t = batch * kFlushToks;
            const int band = tid >> 5;
            if (band < 6) {
                // Planes [0..2]: first 3 input rows. Planes [3..5]: right-aligned
                // last 3 live rows. For live < 3, some prefix planes are absent.
                const int t_edge = band < 3 ? band : live - 6 + band;
                const int lt = t_edge - batch_t;
                if (lt >= 0 && lt < kFlushToks && t_edge < live)
                    *reinterpret_cast<float4*>(edge + band * kC) = read4(bias + lt);
            }

            // One wave per run of 4 consecutive tokens, 4 quarters per lane.
            // Keep each token's L2 entirely in this wave, no extra LDS barrier.
            const int start = wave_id * 4;
            const int begin = batch == 0 && start == 0 ? 3 : start;
            const int end = min(start + 4, live - batch_t);
            const int lc = tid & 31;
            if (begin < end) {
                auto prev = [&](int t, int c) -> float {
                    const int slot = bias + t;
                    return smem.out[(batch == 1 && slot < 0 ? slot + 35 : slot) * kOutStride + c];
                };
                float a[4], b[4], d[4];
                float4 taps[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int cc = lc + k*32;
                    a[k] = prev(begin-3, cc); b[k] = prev(begin-2, cc); d[k] = prev(begin-1, cc);
                    taps[k] = reinterpret_cast<const float4*>(conv_w)[r_block+cc];
                }
#pragma unroll 1
                for (int j = begin; j < end; ++j) {
                    float v[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float x = prev(j,lc+k*32);
                        v[k] = conv_silu(a[k],b[k],d[k],x,taps[k]);
                        a[k] = b[k]; b[k] = d[k]; d[k] = x;
                    }
                    if (r_block < 4096) head_l2(v);
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        y[size_t(first+batch_t+j)*kC+r_block+lc+k*32] = v[k];
                }
            }
            if (batch == 0) sync_lds();
        }
    }
