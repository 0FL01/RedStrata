// Real release attend_decode() with the micro flag on, against the former ordinary batched launches.
int experiment(){
    if(!phoenix_micro_q8()) throw std::runtime_error("shared append dispatch not enabled on device");
    Data in(198032); Result ref, got;
    for (int pos:{8192,8255,63488,131072,198000}) for(int rows:{2,3,4,7,8,16,17,24,29,31}) {
        const auto a=in.args(pos,0,rows,ref.out.p); const int span=pos+rows;
        int c=q8_chunk(span,kDecodeBlocks/(kKv*rows)),nc=div_up(span,c);
        decode_q8_kernel<><<<dim3(nc,rows),kAttThreads>>>(a.q,a.rel,a.table,a.k,a.v,a.pos,0,0,c,ref.part.p);
        decode_combine_kernel<<<dim3(kHeads,rows),kHead>>>(ref.part.p,nc,a.sink,a.gate,a.out,ref.q8.p);
        const auto b=in.args(pos,0,rows,got.out.p); got.part.fill(0xba,nullptr);
        got.q8.fill(0xba,nullptr); got.out.fill(0xba,nullptr); attend_decode(b,got.part.p,nullptr,got.q8.p);
        hip_check(hipDeviceSynchronize()); size_t nf=size_t(rows)*kQuery, np=size_t(rows)*kKv*nc*kChunkFloats;
        if(std::memcmp(ref.part.get().data(),got.part.get().data(),np*4) ||
           std::memcmp(ref.out.get().data(),got.out.get().data(),nf*4) ||
           std::memcmp(ref.q8.get().data(),got.q8.get().data(),nf/32*sizeof(Q81)))
            throw std::runtime_error("ordinary batch partial/output mismatch at "+std::to_string(pos)+"/"+std::to_string(rows));
    }
    puts("PASS 50 actual dispatch vs ordinary M-row partial/float/packed comparisons");return 0;
}
}}
int main() try {return strata::poly::inkling::experiment();} catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
