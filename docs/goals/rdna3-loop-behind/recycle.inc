// Frozen placement, only one paid draft eval. An optional known suffix widens
// the W2 verification window to W3/W4 without another shallow eval. Keep the anchor's
// prompt-normalized prelude, live depth and completed first core pass on card.
if (std::getenv("LB_RECYCLE")) {
    const auto copy = [&](float* dst, const float* src, size_t count) {
        ck(cudaMemcpyAsync(dst,src,count*sizeof(float),cudaMemcpyDeviceToDevice,cs(st_)),"LB recycle");
    };
    constexpr int saved = 4*kWidth;
    constexpr size_t prefix_conv = 18 * kConvFloats;
    static int64_t anchor_pos = -1;
    static int join_width = 0;
    static unsigned join_bits = 0;
    if (visit_ == 18 && probe_depth == 1) {
        if (n!=1 || !serial_decode_ || !snap_ || rows_<=5 || depth_n_!=3) throw std::logic_error("bad anchor");
        anchor_pos=pos_; copy(snap_,state_,prefix_conv);
        copy(r_+saved,r_,kWidth); copy(prelude_+saved,prelude_,kWidth);
        for(int j=0;j<3;++j) copy(depth_[j]+saved,depth_[j],kWidth);
    }
    if (exact_window_ && visit_ == 0) {
        if (n<2 || n>4 || anchor_pos!=pos_ || snap_at_!=snap_ || snap_bits_!=((1u<<(n-1))-1)) throw std::logic_error("bad recycle window");
        join_width=n; join_bits=snap_bits_; snap_bits_>>=1; snap_at_+=rec_n_;
        copy(state_,snap_,prefix_conv); ++pos_; ++tok_; --n;
        r_+=kWidth; prelude_+=kWidth; for(auto& d:depth_) d+=kWidth;
    }
    if (exact_window_ && visit_ == 18) {
        if(n+1!=join_width || pos_!=anchor_pos+1 || depth_n_!=3 || !verify_routes_[n].empty()) throw std::logic_error("bad join");
        for(int j=n;j>0;--j) verify_routes_[j].swap(verify_routes_[j-1]); // early visits belong to the candidate rows
        --pos_; --tok_; ++n; snap_at_=snap_; snap_bits_=join_bits;
        r_-=kWidth; prelude_-=kWidth; for(auto& d:depth_) d-=kWidth;
        copy(r_,r_+saved,kWidth); copy(prelude_,prelude_+saved,kWidth);
        for(int j=0;j<3;++j) copy(depth_[j],depth_[j]+saved,kWidth);
        fo_clean_=false; anchor_pos=-1;
    }
}
