// Strictly W2, frozen placement, only one paid draft eval. Keep the anchor's
// prompt-normalized prelude, live depth and completed first core pass on card.
if (std::getenv("LB_RECYCLE")) {
    const auto copy = [&](float* dst, const float* src, size_t count) {
        ck(cudaMemcpyAsync(dst,src,count*sizeof(float),cudaMemcpyDeviceToDevice,cs(st_)),"LB recycle");
    };
    constexpr int saved = 4*kWidth;
    constexpr size_t prefix_conv = 18 * kConvFloats;
    static int64_t anchor_pos = -1;
    if (visit_ == 18 && probe_depth == 1) {
        if (n!=1 || !serial_decode_ || !snap_ || rows_<=5 || depth_n_!=3) throw std::logic_error("bad anchor");
        anchor_pos=pos_; copy(snap_,state_,prefix_conv);
        copy(r_+saved,r_,kWidth); copy(prelude_+saved,prelude_,kWidth);
        for(int j=0;j<3;++j) copy(depth_[j]+saved,depth_[j],kWidth);
    }
    if (exact_window_ && visit_ == 0) {
        if (n!=2 || anchor_pos!=pos_ || snap_at_!=snap_ || snap_bits_!=1) throw std::logic_error("bad recycle window");
        copy(state_,snap_,prefix_conv); ++pos_; ++tok_; n=1;
        r_+=kWidth; prelude_+=kWidth; for(auto& d:depth_) d+=kWidth;
    }
    if (exact_window_ && visit_ == 18) {
        if(n!=1 || pos_!=anchor_pos+1 || depth_n_!=3 || !verify_routes_[1].empty()) throw std::logic_error("bad join");
        verify_routes_[1].swap(verify_routes_[0]); // these 18 newly evaluated visits belong to the candidate
        --pos_; --tok_; n=2; r_-=kWidth; prelude_-=kWidth; for(auto& d:depth_) d-=kWidth;
        copy(r_,r_+saved,kWidth); copy(prelude_,prelude_+saved,kWidth);
        for(int j=0;j<3;++j) copy(depth_[j],depth_[j]+saved,kWidth);
        fo_clean_=false; anchor_pos=-1;
    }
}
