// Derived from recycle.inc: preserve the paid anchor before its provisional Coda,
// run only candidate visits 0..17 at W1, then join the native W2 suffix at 18.
if (sf.phase != spec_fast::Phase::Idle) {
    static_assert(kStart + kCore == 18 && kCoda == 42 && kVisits == 48);
    const auto copy = [&](float* dst, const float* src, size_t count) {
        ck(cudaMemcpyAsync(dst, src, count * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "spec-fast recycle");
    };
    constexpr int saved = 4 * kWidth;
    constexpr size_t prefix_conv = 18 * kConvFloats;
    constexpr size_t coda_conv = kCoda * kConvFloats;
    if (sf.phase == spec_fast::Phase::Proposal && visit_ == 18) {
        if (n != 1 || depth_n_ != 3 || sf.saved || windowed_) throw std::logic_error("bad spec-fast proposal");
        // [0,18) is the post-anchor W2 rejection snapshot. [42,48) holds
        // pre-anchor Coda until phase Resume or Verify restores it on st_.
        copy(snap_, state_, prefix_conv);
        copy(snap_ + coda_conv, state_ + coda_conv, rec_n_ - coda_conv);
        copy(r_ + saved, r_, kWidth);
        copy(prelude_ + saved, prelude_, kWidth);
        for (int j = 0; j < 3; ++j) copy(depth_[j] + saved, depth_[j], kWidth);
        sf.saved = true;
        visit_ = kCoda;
    } else if (sf.phase == spec_fast::Phase::Resume && visit_ == 18) {
        if (n != 1 || windowed_ || exact_window_ || !sf.saved || sf.finished)
            throw std::logic_error("bad spec-fast W1 resume");
        copy(state_ + coda_conv, snap_ + coda_conv, rec_n_ - coda_conv);
        copy(r_, r_ + saved, kWidth);
        copy(prelude_, prelude_ + saved, kWidth);
        for (int j = 0; j < 3; ++j) copy(depth_[j], depth_[j] + saved, kWidth);
        depth_n_ = 3;
        sf.finished = true;
    } else if (sf.phase == spec_fast::Phase::Verify && visit_ == 0) {
        if (!exact_window_ || n != sf.rows || !sf.saved || sf.finished || snap_at_ != snap_ || snap_bits_ != ((1u<<(n-1))-1))
            throw std::logic_error("bad spec-fast W2 entry");
        // The paid prefix already left post-anchor conv in state_[0,18).
        copy(state_ + coda_conv, snap_ + coda_conv, rec_n_ - coda_conv);
        ++pos_; ++tok_; --n; snap_at_+=rec_n_; snap_bits_>>=1;
        r_ += kWidth; prelude_ += kWidth;
        for (auto& d : depth_) d += kWidth;
    } else if (sf.phase == spec_fast::Phase::Verify && visit_ == 18) {
        if (n+1 != sf.rows || pos_ != sf.pos + 1 || depth_n_ != 3 || !verify_routes_[n].empty())
            throw std::logic_error("bad spec-fast W2 join");
        for(int j=n;j>0;--j) verify_routes_[j].swap(verify_routes_[j-1]);
        --pos_; --tok_; ++n; snap_at_=snap_; snap_bits_=(1u<<(n-1))-1;
        r_ -= kWidth; prelude_ -= kWidth;
        for (auto& d : depth_) d -= kWidth;
        copy(r_, r_ + saved, kWidth);
        copy(prelude_, prelude_ + saved, kWidth);
        for (int j = 0; j < 3; ++j) copy(depth_[j], depth_[j] + saved, kWidth);
        fo_clean_ = false;
        sf.finished = true;
    }
}
