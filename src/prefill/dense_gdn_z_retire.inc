    // One output tile covers one complete 128-column head. Lane i reads
    // i+32*j just like standalone B2, from Z LDS and the unchanged raw Y.
    auto flush_batch = [&](int t_batch0) {
        sync_lds();
#pragma unroll
        for (int v=0; v<4; ++v) {
            const int lt = (tid>>5)+8*v, lane=tid&31;
            const int t_abs = t_batch0 + lt;
            if (t_abs >= T) continue;
            const float* p=raw+size_t(t_abs)*N+r_block+lane;
            const float* zp=&smem.out[lt * kOutStride + lane];
            const float d[4]={p[0],p[32],p[64],p[96]};
            const float p0=gdn_norm_wave_partial(d[0]), p1=gdn_norm_wave_partial(d[1]),
                        p2=gdn_norm_wave_partial(d[2]), p3=gdn_norm_wave_partial(d[3]);
            const float total=__shfl(__fadd_rn(__fadd_rn(__fadd_rn(p0,p1),p2),p3),0);
            const float r=rsqrtf(total/128.0f+eps);
            uint16_t* out=y+size_t(t_abs)*ldy+r_block+lane;
#pragma unroll
            for (int i=0;i<4;++i) {
                const float bp=d[i]*r*gamma[32*i+lane],sg=1.0f/(1.0f+__expf(-zp[32*i]));
                uint32_t f;
                asm("v_fma_mixlo_f16 %0, %1, %2, neg(0)" : "=v"(f) : "v"(sg), "v"(bp));
                out[32*i]=uint16_t(f);
            }
        }
        sync_lds();
    };
#pragma unroll
    for (int b=0;b<kTokTilesW;b+=2) {
#pragma unroll
        for (int p=0;p<2;++p) {
            float* dst=&smem.out[(p*16+sub_lane)*kOutStride+wave_row*16];
#pragma unroll
            for (int i=0;i<8;++i) dst[2*i+half_id]=acc[b+p][i];
        }
        flush_batch(t_block+b*16);
    }
