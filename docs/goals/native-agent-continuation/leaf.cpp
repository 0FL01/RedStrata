// Included after the multiq bench's Device/Data/Result definitions, in inkling's private namespace.
template<int Rows, int Groups, int Steps>
void tiled(const Attend& a, int chunk, int chunks, float* part, hipStream_t st) {
    int r = 0;
    if (a.n >= Rows) {
        decode_q8_tiled<Rows, Groups, Steps><<<dim3(kKv/Groups, chunks, a.n/Rows), 32*Rows*Groups, 0, st>>>(
            a.q, a.rel, a.table, a.k, a.v, int(a.pos), chunk, part);
        r = a.n / Rows * Rows;
    }
    if (r < a.n)
        decode_q8_kernel<><<<dim3(chunks, a.n-r), kAttThreads, 0, st>>>(
            a.q + r*kQuery, a.rel + r*kHeads*kRelative, a.table, a.k, a.v, a.pos+r, 0, 0, chunk,
            part + size_t(r)*kKv*chunks*kChunkFloats);
}

int experiment() {
    Data in(198032); Result ref, got;
    hipStream_t st{}; hipEvent_t begin, end;
    hip_check(hipEventCreate(&begin)); hip_check(hipEventCreate(&end));
    for (int pos : {31, 8192, 63488, 131072, 198000}) for (int rows : {2,3,4,7,8,16,24,31}) {
        const int span = pos + rows, chunk = q8_chunk(span, kDecodeBlocks/(kKv*rows)), chunks = div_up(span,chunk);
        auto run = [&](int arm, Result& dst) {
            const auto a = in.args(pos, 0, rows, dst.out.p);
            if (!arm) { attend_decode(a, dst.part.p, st, dst.q8.p); return; }
#define TILE(id, R, G, S) case id: tiled<R,G,S>(a, chunk, chunks, dst.part.p, st); break
            switch (arm) { TILE(1,2,2,8); TILE(2,3,2,8); TILE(3,4,2,8); TILE(4,8,1,16); TILE(5,16,1,8); TILE(6,4,1,8); }
#undef TILE
            decode_combine_kernel<<<dim3(kHeads,rows),kHead,0,st>>>(dst.part.p,chunks,a.sink,a.gate,a.out,dst.q8.p);
            hip_check(hipGetLastError());
        };
        run(0,ref); hip_check(hipDeviceSynchronize());
        auto p=ref.part.get(), f=ref.out.get(); auto q=ref.q8.get();
        const size_t np=size_t(rows)*kKv*chunks*kChunkFloats, nf=rows*kQuery;
        constexpr int tiles[]{1,2,3,4,8,16,4}; std::vector<float> times[7];
        for (int pass=0; pass<6; ++pass) for (int j=0; j<7; ++j) {
            const int arm = (pass + ((pass&1) ? 6-j : j))%7;
            if (tiles[arm]>rows) continue;
            hip_check(hipEventRecord(begin,st)); run(arm,got); hip_check(hipEventRecord(end,st));
            hip_check(hipEventSynchronize(end)); float ms; hip_check(hipEventElapsedTime(&ms,begin,end));
            if (pass) times[arm].push_back(ms);
            else if (std::memcmp(p.data(),got.part.get().data(),np*sizeof(float)) ||
                     std::memcmp(f.data(),got.out.get().data(),nf*sizeof(float)) ||
                     std::memcmp(q.data(),got.q8.get().data(),nf/32*sizeof(Q81)))
                throw std::runtime_error("ordinary batch partials / FP32 / Q8_1 differ");
        }
        for (int arm=0;arm<7;++arm) if (!times[arm].empty()) {
            auto& t=times[arm]; std::sort(t.begin(),t.end());
            printf("%d,%d,%d,%d,%d,%d,%.5f\n",pos,rows,chunk,chunks,arm,tiles[arm],t[t.size()/2]);
        }
    }
    hip_check(hipEventDestroy(begin)); hip_check(hipEventDestroy(end)); return 0;
}
}}
int main() try { std::setvbuf(stdout,nullptr,_IOLBF,0); return strata::poly::inkling::experiment(); }
catch(const std::exception& e){ fprintf(stderr,"leaf: %s\n",e.what()); return 1; }
