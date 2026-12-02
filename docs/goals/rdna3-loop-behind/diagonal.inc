// Included in the private run_visits loop, after all six prelude layers. Rows 1..3
// in the ordinary prompt scratch are free during serial decode. Never SAVE/reuse
// this pending state. Cold GEN only; short no-wrap oracle, not a serving ABI.
if (lb_width && visit_ == kStart && serial_decode_) {
    const int64_t newest = pos_;
    if (n != 1 || rows_ < 32 || pos_ >= swa_plan_.ring_rows - 1 || !q8() || v4_ || k256_ ||
        opt_.expert_swaps || draft_ || dflash2_ || exact_window_ || prefetch_k_ || !fused(1) ||
        (lb_group && std::getenv("LB_TRACE_ROUTE")))
        throw std::logic_error("outside short diagonal pilot geometry");
    if (lb_fill && lb_next != pos_) throw std::logic_error("discontinuous LB queue");
    lb_next = pos_ + 1;
    lb_fill = std::min(lb_fill + 1, lb_width);
    const int m = lb_fill;
    const auto slot = [](int64_t pos) { return 1 + int(pos % 3); };
    const auto move = [&](float* dst, const float* src) {
        ck(cudaMemcpyAsync(dst, src, kWidth * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "LB row");
    };
    const auto base_r = r_, base_b0 = bank0_, base_b1 = bank1_;
    const auto base_depth = depth_;
    const int fresh = slot(newest) * kWidth;
    move(prelude_ + fresh, r_);
    move(base_depth[0] + fresh, base_depth[0]);
    const auto input_ids = tok_;
    lb_ids[slot(newest) - 1] = *tok_;
    int32_t tokens[3];
    int live_depth[3];
    const auto bind = [&](int row, int il) {
        const int age = m - row - 1;
        pos_ = newest - age;
        const int at = slot(pos_) * kWidth;
        visit_ = il + age * kCore;
        r_ = base_r + at;
        bank0_ = base_b0 + at; bank1_ = base_b1 + at;
        for (int j = 0; j < 4; ++j) depth_[j] = base_depth[j] + at;
        depth_n_ = live_depth[row]; tok_ = tokens + row;
    };
    for (int row = 0; row < m; ++row) {
        live_depth[row] = 1;
        bind(row, kStart);
        tokens[row] = lb_ids[slot(pos_) - 1];
        if (row != m - 1) { move(bank0_, depth_[2]); move(bank1_, r_); }
        move(r_, prelude_ + slot(pos_) * kWidth);
    }
    const size_t xs = kernels::native_q8_1_bytes(kWidth);
    auto* const xbase = static_cast<uint8_t*>(xq_);
    auto* const rlbase = h_rl_; auto* const hxbase = h_x_; auto* const fbase = fo_;
    for (int il = kStart; il < kStart + kCore; ++il) {
        auto& L = layers_[il];
        for (int row = 0; row < m; ++row) {
            bind(row, il);
            auto& cache = caches_[visit_];
            const auto saved = cache.planes;
            // Prompt history starts from the actual full-depth prefill; on the
            // wavefront, old rows publish before younger readers of this layer.
            for (int j = 0; j < 4; ++j) if (lb_planes & (1 << (j / 2)))
                cache.planes[j] = caches_[il + 2 * kCore].planes[j];
            if (!lb_group || m == 1) layer(il, 1);
            else {
                xq_ = xbase + row * xs; h_rl_ = rlbase + row * n_expert_; h_x_ = hxbase + row * kWidth;
                layer_head(L, il, 1);
            }
            cache.planes = saved;
            live_depth[row] = depth_n_;
        }
        if (lb_group && m > 1) {
            xq_ = xbase; h_rl_ = rlbase; h_x_ = hxbase; tok_ = tokens;
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "LB routers");
            // moe() consumes the distinct W1 routing/Q8 rows, but issues one
            // physical gate/up/down launch group. It must not use a W1 tail record.
            tail_record_ = false; zero_vram(fo_, m * kWidth * sizeof(float));
            if (moe(L, il, m)) throw std::logic_error("LB grouped pilot requires full GPU/UMA routing");
            for (int row = 0; row < m; ++row) {
                bind(row, il); fo_ = fbase + row * kWidth; layer_tail(L, il, 1);
            }
            fo_ = fbase;
        }
    }
    // Coda consumes *only* today's pass 1. Its residual cannot overwrite the
    // saved pass-1 input to tomorrow's controller. An EOS drops pending rows.
    pos_ = newest; tok_ = input_ids; r_ = base_r; depth_ = base_depth; bank0_ = base_b0; bank1_ = base_b1;
    depth_n_ = live_depth[m - 1]; move(r_, base_r + fresh);
    for (int j = 0; j < depth_n_; ++j) move(depth_[j], base_depth[j] + fresh);
    visit_ = kCoda;
}
