// Private W1 ablations. The set of skipped visits is fixed throughout a cold
// generation, so no later pass reads an unwritten row of a skipped visit.
static const int fold_selection = std::atoi(std::getenv("LB_FOLD") ?: "0");
// Compute 30 visits instead of 48. Interleave the second half of pass 2
// between the two native halves of the final pass, or compute it first.
if (serial_decode_ && (fold_selection == 13 || fold_selection == 14)) {
    if (visit_ == 6) {
        axpy(r_,1.f,prelude_,kWidth,false,st_);
        zero_vram(bank0_,kWidth*sizeof(float)); zero_vram(bank1_,kWidth*sizeof(float));
        if (fold_selection == 13) {
            visit_ = 30; layer(physical(visit_),1); continue;
        }
        // Proxy the missing first block with prelude. The second block still
        // gets [embedding, prelude] before pushing its entering residual.
        axpy(prelude_,1.f,depth_[1],kWidth,false,st_); depth_n_=2; visit_=24;
    } else if (fold_selection == 13 && visit_ == 36 && !lb_second_done) {
        axpy(r_,1.f,bank0_,kWidth,false,st_); visit_=24; lb_second_done=true;
    } else if (visit_==30) {
        axpy(r_,1.f,bank1_,kWidth,false,st_);
        if(fold_selection==13) { axpy(bank0_,1.f,r_,kWidth,false,st_); depth_n_=2; visit_=36; }
        else { axpy(prelude_,1.f,r_,kWidth,false,st_); depth_n_=1; }
    }
    layer(physical(visit_),1); continue;
}
if (serial_decode_ || fold_selection == 12) {
    const int policy = fold_selection == 12 ? 2 : fold_selection;
    // At the start of this W1 the host still holds the exact logits that
    // selected its INPUT (not the as-yet unknown next distribution).
    int fold = policy;
    if (policy >= 8) {
        if (visit_ == 6) {
            if (*tok_ == 200004 || *tok_ == 200049) lb_emitting = true;
            if (policy == 10) lb_light = lb_emitting;
            else if (policy == 9) lb_light = (pos_ % 2 == 0);
            else {
                float a = -INFINITY, b = -INFINITY;
                for (int j = 0; j < n_vocab_; ++j) {
                    float x = h_logits_[j]; if (x > a) { b = a; a = x; } else if (x > b) b = x;
                }
                lb_light = a-b >= lb_margin && *tok_ < 200000;
            }
            ++lb_decoded; lb_cheap += lb_light;
        }
        fold = lb_light ? (policy == 11 ? 2 : 5) : 0;
        if (lb_light && visit_ == 42 && policy != 10) {
            // Advance each skipped visit's state once; use an actual current
            // row from the same physical layer, not a stale or future slot.
            // Preserve its two older raw conv inputs; only the newest is proxied.
            const int first = policy == 11 ? 18 : 6, end = policy == 11 ? 24 : 30;
            for (int v = first; v < end; ++v) {
                const int src = physical(v) + (policy == 11 ? 0 : 24);
                const int64_t row = local(v) ? pos_ % swa_plan_.ring_rows : pos_;
                for (int j=0; j<4; ++j) {
                    const auto& d = caches_[v].planes[j]; const auto& s = caches_[src].planes[j];
                    ck(cudaMemcpyAsync(d.data + row*d.stride, s.data + row*s.stride, d.stride,
                        cudaMemcpyDeviceToDevice, cs(st_)), "fold proxy KV");
                }
                lb_conv_shift<<<(kConvFloats/3+255)/256,256,0,cs(st_)>>>(state_+v*kConvFloats,
                    state_+src*kConvFloats, kConvFloats/3);
            }
        }
    }
    if ((serial_decode_ && n != 1) || probe_depth != 3 || policy < 0 || policy > 11)
        throw std::logic_error("unexpected fold geometry");
    if (visit_ == 6 && fold >= 5) {
        // Make the last pass be the only pass. Keep all four trained conv
        // histories and the native K/V of visits 30..41 from full prefill.
        // We are before the normal save-prelude operation and bank restart;
        // replacing that restart is intentional. The live stack is [embedding].
        if (depth_n_ != 1) throw std::logic_error("expected finished prelude");
        if (fold == 7) { axpy(r_, 1.f, bank0_, kWidth, false, st_); axpy(r_, 1.f, bank1_, kWidth, false, st_); }
        else { zero_vram(bank0_, kWidth*sizeof(float)); zero_vram(bank1_, kWidth*sizeof(float)); }
        visit_ = 30;
        layer(physical(visit_), n); continue; // don't overwrite our inputs in the normal 29->30 restart
    }
    if (visit_ == 18 && fold == 1) visit_ = 30; // publish pass 1 directly to 3
    if (visit_ == 18 && fold == 2) {
        // Pass 2 skips physical 6..11. At entry to its second block it normally
        // owns [embedding, prelude], a middle residual and both pass-1 banks.
        axpy(depth_[2], 1.f, bank0_, n*kWidth, false, st_);
        axpy(r_, 1.f, bank1_, n*kWidth, false, st_);
        axpy(bank0_, 1.f, r_, n*kWidth, false, st_);
        depth_n_ = 2; visit_ = 24;
    }
    if (visit_ == 24 && fold == 3) {
        // Pass 2 computed physical 6..11. Publish its finished first block;
        // use pass 1's finished second block already held in bank1_.
        axpy(r_, 1.f, depth_[2], kWidth, false, st_);
        axpy(bank1_, 1.f, r_, kWidth, false, st_);
        visit_ = 30;
    }
    if (visit_ == 30 && fold == 4) visit_ = kCoda; // P2 readout, native prompt
}
