// Same 12 independent splits as the installed W1; vary how many of the 8 KV heads travel together.
template<int Waves> void split_group(const Attend& a,float* part,int chunk,int chunks) {
    decode_q8_kernel<Waves><<<dim3(kKv/Waves,1,chunks),32*Waves>>>(a.q,a.rel,a.table,a.k,a.v,a.pos,0,0,chunk,part);
}
int experiment(){
    Data in(198032); Result ref, got; hipEvent_t start,end;
    hip_check(hipEventCreate(&start)); hip_check(hipEventCreate(&end));
    for(int pos:{8192,65536,131072,198000}) {
        int chunk=q8_chunk(pos+1,kDecodeBlocks/kKv), chunks=div_up(pos+1,chunk);
        auto run=[&](int arm,Result& dst){auto a=in.args(pos,0,1,dst.out.p);
            if(!arm) {attend_decode(a,dst.part.p,nullptr,dst.q8.p);return;}
            if(arm==1) split_group<4>(a,dst.part.p,chunk,chunks);
            if(arm==2) split_group<2>(a,dst.part.p,chunk,chunks);
            if(arm==3) split_group<1>(a,dst.part.p,chunk,chunks);
            decode_combine_kernel<<<kHeads,kHead>>>(dst.part.p,chunks,a.sink,a.gate,a.out,dst.q8.p); hip_check(hipGetLastError());};
        run(0,ref); hip_check(hipDeviceSynchronize()); auto p=ref.part.get(), f=ref.out.get(); auto q=ref.q8.get();
        std::vector<float> times[4];
        for(int pass=0;pass<=15;++pass) for(int j=0;j<4;++j){int a=(pass+(pass%2?3-j:j))%4;
            hip_check(hipEventRecord(start)); run(a,got); hip_check(hipEventRecord(end)); hip_check(hipEventSynchronize(end));
            float ms; hip_check(hipEventElapsedTime(&ms,start,end)); if(pass) times[a].push_back(ms);
            else if(std::memcmp(p.data(),got.part.get().data(),chunks*kKv*kChunkFloats*4) ||
                    std::memcmp(f.data(),got.out.get().data(),kQuery*4) || std::memcmp(q.data(),got.q8.get().data(),kQuery/32*sizeof(Q81)))
                throw std::runtime_error("W1 mismatch");
        }
        for(int a=0;a<4;++a){auto &t=times[a]; std::sort(t.begin(),t.end()); printf("%d,%d,%.5f,%.5f\n",pos,8>>a,t[7],t[13]);}
    } hip_check(hipEventDestroy(start));hip_check(hipEventDestroy(end));return 0;
}
}}
int main() try {return strata::poly::inkling::experiment();} catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
