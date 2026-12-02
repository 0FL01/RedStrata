"""Price the prior int8 Wave32 WMMA fragment on actual diagonal expert multiplicities."""
import shlex
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
build, donor, out = (Path(s).resolve() for s in sys.argv[1:]); out.mkdir()
source = (here / 'leaf.cpp').read_text()
old = donor.read_text().split('constexpr int K =',1)[1].split('void ck(hipError_t',1)[0]
old = 'constexpr int K =' + old
old = old.replace('template <bool Q2, int TG, int WARPS=4>', '''struct WGroups {
    const W18* w[24]; int start[25], slot[24];
};
template <bool Q2, int TG, int WARPS=4>''')
old = old.replace('const W18* const* w, const Q81* x,','WGroups g, const Q81* x,').replace('const int* offsets, float* out','float* out')
old = old.replace('offsets[','g.start[').replace('weight = w[e]', 'weight = g.w[e]').replace('(beg + min(j, n - 1)) * Q','g.slot[beg + min(j, n - 1)] * Q').replace('out[(beg + j) * N', 'out[g.slot[beg + j] * N')
source = '#include <hip/hip_fp16.h>\n' + source.replace('struct Window {',old+'\nstruct Window {')
source = source.replace('const int type = tensor->type;', 'const int type = tensor->type; if(!down || (type!=20 && type!=42)) return;')
anchor = '        // ABCCBA when the grouped kernel is eligible, otherwise ABBA.'
source = source.replace(anchor, '''        WGroups meta{}; int idx=0, g=0;
        for(const auto& [id,count]:counts) {
            meta.start[g]=idx; meta.w[g++]=(W18*)(weights.data+stride*weight_index.at(id));
            for(int j=0;j<slots;++j) if(w.ids[j]==id) meta.slot[idx++]=j;
        }
        meta.start[g]=idx;
        auto wmma=[&] {
            const dim3 grid((no+63)/64,1,g);
            if(type==42) group_down<true,1><<<grid,128,0,time.stream>>>(meta,(Q81*)dq.data,dy.data);
            else group_down<false,1><<<grid,128,0,time.stream>>>(meta,(Q81*)dq.data,dy.data);
        };
        poison(); wmma(); read(actual);
        double diff=0, norm=0;
        for(int i=0;i<values;++i) { double d=double(actual[i])-baseline[i]; diff+=d*d; norm+=double(baseline[i])*baseline[i]; }
        if(!std::isfinite(diff)||!(norm>0)) throw std::runtime_error("invalid WMMA output");
        const auto wt=time.measure(repeats,wmma);
''' + anchor)
source = source.replace('if (grouped) std::cout << c;', 'if (grouped) std::cout << c; std::cout << \',\' << wt << \',\' << std::scientific << std::sqrt(diff/norm) << std::fixed;')
source = source.replace('grouped_used,grouped_us\\n','grouped_used,grouped_us,wmma_us,wmma_rel_l2\\n')
src=out/'wmma.hip'; src.write_text(source)
commands=subprocess.check_output(['ninja','-t','commands','strata-poly'],cwd=build,text=True).splitlines()
obj='CMakeFiles/strata-poly.dir/src/poly/inkling2.cu.o'; target=out/'wmma.o'
cmd,=(shlex.split(s) for s in commands if ' -c ' in s and f'-o {obj} ' in s)
for flag, value in [('-c',src),('-MT',target),('-o',target),('-MF',out/'wmma.d')]: cmd[cmd.index(flag)+1]=str(value)
subprocess.run(cmd,cwd=build,check=True)
link,=(s for s in commands if ' -o strata-poly ' in s)
link=link.replace(' CMakeFiles/strata-poly.dir/src/poly/main.cpp.o ',f' {shlex.quote(str(target))} ').replace(' -o strata-poly ',f' -o {shlex.quote(str(out/"wmma"))} ').replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d',f'--dependency-file={shlex.quote(str(out/"link.d"))}')
subprocess.run(link,cwd=build,shell=True,check=True)
