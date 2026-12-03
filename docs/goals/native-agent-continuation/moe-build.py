"""Make a private micro-prefill MoE/route probe; same release objects, placement and slot order."""
from pathlib import Path
import shlex
import subprocess
import sys

build,out=map(lambda s:Path(s).resolve(),sys.argv[1:3]); out.mkdir()
obj='CMakeFiles/strata-poly.dir/src/poly/engine.cpp.o'
lines=subprocess.check_output(['ninja','-t','commands','strata-poly'],cwd=build,text=True).splitlines()
cmd,=map(shlex.split,(s for s in lines if f' -o {obj} ' in s and ' -c ' in s)); orig=Path(cmd[cmd.index('-c')+1]); s=orig.read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('        if (pool_) pool_take(L, il, host, n_host);', '''        if (n > 1 && n < kStageRows && std::getenv("PHX_CAPTURE_ROUTES")) {
            std::fprintf(stderr,"ROUTE %lld %d %d %d %d %d",(long long)pos_,moe_visit(),il,n,n_cached,n_host);
            for (int j=0;j<n_cached;++j) std::fprintf(stderr," %d:%d",cached[j].row,cached[j].e);
            std::fputc('\\n',stderr);
        }
        if (pool_) pool_take(L, il, host, n_host);''')
if len(sys.argv)==3:
    change('                    if (ragged && exact_window_ && n > 1 &&', '''                    static const int micro = [] { const char* v=std::getenv("PHX_MICRO_GROUP"); return v ? std::atoi(v) : 0; }();
                    const bool small = micro && !exact_window_ && !block_pass_ && looped_ && n < kStageRows &&
                        ((ni == 1152 && (micro & 1)) || (ni == 2304 && (micro & 2)));
                    if (((ragged && exact_window_) || small) && n > 1 &&''')
change('void Engine::trim() {','void Engine::trim() {\n    const auto trim_start=Clock::now();')
change('    for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il]', '''    const auto drop_start=Clock::now();
    for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il]''')
change('    else drop_images();   // once, by the last card\'s engine', '''    else drop_images();
    if (std::getenv("PHX_TRACE_TRIM")) std::fprintf(stderr,"TRIM %zu %.3f %.3f\\n", n,ms_since(trim_start),ms_since(drop_start));''')
if len(sys.argv)>3 and sys.argv[3]=='present':
    change('    for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il], held[i].e, held[i].e + 1, drop_pages);', '''    const int pm=std::getenv("PHX_PRESENT_TRIM") && uma_lifecycle_ ? ::open("/proc/self/pagemap",O_RDONLY|O_CLOEXEC) : -1;
    int total=0, empty=0;
    const auto drop = [&](const uint8_t* p, size_t bytes) {
        ++total;
        if (pm>=0 && p) {
            const size_t page=page_bytes(), first=(uintptr_t(p)+page-1)/page, stop=(uintptr_t(p)+bytes)/page;
            size_t i=first;
            while(i<stop) {
                uint64_t bits[512]; size_t k=std::min<size_t>(stop-i,512);
                if(pread(pm,bits,8*k,off_t(i)*8)!=ssize_t(8*k) ||
                   std::any_of(bits,bits+k,[](uint64_t w){return (w>>62)!=0;})) break;
                i+=k;
            }
            if (i>=stop) { ++empty; return; }
        }
        drop_pages(p,bytes);
    };
    for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il], held[i].e, held[i].e + 1, drop);
    if(pm>=0) {close(pm); std::fprintf(stderr,"EMPTY %d/%d\\n",empty,total);}''')
elif len(sys.argv)>3 and sys.argv[3]=='merge':
    change('    for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il], held[i].e, held[i].e + 1, drop_pages);', '''    if (std::getenv("PHX_MERGE_TRIM") && uma_lifecycle_) {
        const size_t page=page_bytes();
        std::vector<std::pair<uintptr_t,uintptr_t>> spans;
        for (size_t i=0;i<n;++i) expert_bytes(layers_[(size_t)held[i].il],held[i].e,held[i].e+1,[&](const uint8_t* p,size_t bytes) {
            const uintptr_t a=(uintptr_t(p)+page-1)/page*page,b=(uintptr_t(p)+bytes)/page*page;
            if(p && a<b) spans.emplace_back(a,b);
        });
        std::sort(spans.begin(),spans.end());
        size_t calls=0;
        for(size_t i=0;i<spans.size();) {
            auto [a,b]=spans[i++];
            // Merge overlap only, not adjacent VMAs: each original call can succeed independently.
            while(i<spans.size() && spans[i].first<b) b=std::max(b,spans[i++].second);
            drop_pages(reinterpret_cast<const uint8_t*>(a),b-a);++calls;
        }
        std::fprintf(stderr,"MERGE %zu/%zu\\n",calls,spans.size());
    } else for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il], held[i].e, held[i].e + 1, drop_pages);''')
elif len(sys.argv)>3 and sys.argv[3]=='headroom':
    change('    for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il], held[i].e, held[i].e + 1, drop_pages);', '''    // Private screen: defer only the unpinned clean file mappings of resident experts, not h_res_,
    // decode leases, cache spill, or any of the pressure/fault accounting.
    const size_t avail = uma_lifecycle_ ? ram_available() : 0;
    const bool defer = std::getenv("PHX_TRIM_HEADROOM") && answered && uma_lifecycle_ && !pool_ &&
                       opt_.ram_experts_mib < 0 && !opt_.lock_experts &&
                       avail >= (size_t{12} << 30);
    std::fprintf(stderr,"HEADROOM %zu defer=%d\\n",avail>>20,defer);
    if (!defer) for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il], held[i].e, held[i].e + 1, drop_pages);''')
elif len(sys.argv)>3 and sys.argv[3]=='cohort':
    change('        d_ = fbuf((size_t) card_rows() * n_embd_);', '''        d_ = fbuf((size_t) std::max(card_rows(), phoenix_micro_moe_ ? kCpuRows * kMaxUsed : 0) * n_embd_);''')
    change('''            ScaledRows sum{};
            for (int i0 = 0; i0 < n_cached; i0 += per) {''', '''            const char* mode=std::getenv("PHX_EXPERT_COHORT");
            bool cohort=mode && (*mode=='1' || *mode=='2') && phoenix_micro_moe_ && !block_pass_ && !exact_window_ &&
                n>=16 && n<kStageRows && n_cached>per && per==kSlots;
            int order[kCpuRows*kMaxUsed];
            if (cohort) {
                std::iota(order,order+n_cached,0);
                std::stable_sort(order,order+n_cached,[&](int a,int b){return cached[a].e<cached[b].e;});
                if (*mode=='2') {
                    int lo=0, hi=0;
                    const auto end_of = [&](int start) {
                        int end=start+1;
                        while(end<n_cached && cached[order[end]].e==cached[order[start]].e) ++end;
                        return end;
                    };
                    for(int i=0;i<n_cached;) {
                        const int end=end_of(i), count=end-i;
                        lo+=std::max(0,count-4); hi+=std::min(count,4); i=end;
                    }
                    // For the 780M's M16–31, an 8-row cohort of top-8 routes fits in at most two launches.
                    // Fall back if four per expert cannot fill the first launch with this exact routing.
                    if (n_cached > 2*per || lo>per || hi<per) cohort=false;
                    else {
                        int packed[kCpuRows*kMaxUsed], early=0, late=per, slack=per-lo;
                        for(int i=0;i<n_cached;) {
                            const int end=end_of(i), count=end-i, minimum=std::max(0,count-4);
                            const int extra=std::min(slack,std::min(count,4)-minimum);
                            slack-=extra;
                            for(int j=i;j<end;++j) packed[j-i<minimum+extra ? early++ : late++]=order[j];
                            i=end;
                        }
                        if(early!=per || late!=n_cached) throw std::logic_error("cohort packing size");
                        std::copy_n(packed,n_cached,order);
                    }
                }
            }
            const auto idx = [&](int j) { return cohort ? order[j] : j; };
            ScaledRows sum{};
            for (int i0 = 0; i0 < n_cached; i0 += per) {''')
    change('''                    const Cached& c = cached[i0 + j];
                    gate_up.w[j] = c.gu;''','''                    const Cached& c = cached[idx(i0 + j)];
                    gate_up.w[j] = c.gu;''')
    change('''((i0 + j) % kSumRows) * e_row;''','''(cohort ? idx(i0 + j) : (i0 + j) % kSumRows) * e_row;''')
    change('''es.e[j] = cached[i0 + j].e;''','''es.e[j] = cached[idx(i0 + j)].e;''')
    change('''                    const Cached& c = cached[i0 + j];
                    const int k = (i0 + j) % kSumRows;''','''                    if (cohort) break;
                    const Cached& c = cached[i0 + j];
                    const int k = (i0 + j) % kSumRows;''')
    change('''#if defined(STRATA_GPU_METAL)
            if (opt_.metal_optimize && n_host > 0)''','''            if (cohort) for(int j=0;j<n_cached;++j) {
                const int k=j % kSumRows;
                sum.x[k]=d_+size_t(j)*e_row;
                sum.acc[k]=fo_+size_t(cached[j].row)*e_row;
                sum.w[k]=cached[j].w;
                if(k==kSumRows-1 || j==n_cached-1) add_scaled(sum,k+1,n_embd_,st_);
            }
#if defined(STRATA_GPU_METAL)
            if (opt_.metal_optimize && n_host > 0)''')
src=out/'engine.cpp'; src.write_text(s); dest=out/'engine.cpp.o'
for k,v in [('-c',src),('-o',dest),('-MT',dest),('-MF',out/'engine.d')]: cmd[cmd.index(k)+1]=str(v)
cmd+=['-I',str(orig.parent)]; subprocess.run(cmd,cwd=build,check=True)
link,=(shlex.split(s)[2:-2] for s in lines if ' -o strata-poly ' in s)
link[link.index(obj)]=str(dest); link[link.index('-o')+1]=str(out/'strata-poly')
for i,arg in enumerate(link):
    if arg.startswith('--dependency-file='): link[i]='--dependency-file='+str(out/'link.d')
subprocess.run(link,cwd=build,check=True)
