// Private W1 ablations. The set of skipped visits is fixed throughout a cold
// generation, so no later pass reads an unwritten row of a skipped visit.
if (serial_decode_) {
    static const int fold = std::atoi(std::getenv("LB_FOLD") ?: "0");
    if (n != 1 || probe_depth != 3 || fold < 0 || fold > 7)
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
        axpy(depth_[2], 1.f, bank0_, kWidth, false, st_);
        axpy(r_, 1.f, bank1_, kWidth, false, st_);
        axpy(bank0_, 1.f, r_, kWidth, false, st_);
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
