"""Private route pilot: one stable top-eight scan in the existing CPU Inkling router."""
from pathlib import Path
import shlex
import subprocess
import sys

build,out=map(lambda s:Path(s).resolve(),sys.argv[1:]); out.mkdir()
obj='CMakeFiles/strata-poly.dir/src/poly/inkling2.cu.o'
lines=subprocess.check_output(['ninja','-t','commands','strata-poly'],cwd=build,text=True).splitlines()
cmd,=map(shlex.split,(s for s in lines if f' -o {obj} ' in s and ' -c ' in s)); orig=Path(cmd[cmd.index('-c')+1]); s=orig.read_text()
anchor='''    float sum = 0.f;
    for (int i = 0; i < n_used_; ++i) {
        const int id = (int) (std::max_element(pick, pick + n_expert_) - pick);'''
assert s.count(anchor)==1
s=s.replace(anchor, '''    static const bool active = [] {
        const char* v=std::getenv("STRATA_PHOENIX_TOP8_SCAN"); return v && v[0]=='1' && v[1]=='\\0';
    }();
    if (active && n_used_ == 8 && n_expert_ == 128) {
        // Biases/sigmoids and their order are unchanged. Strict comparison gives ties to lower expert ID.
        float score[8]; int best[8]{};
        std::fill_n(score,8,-INFINITY);
        bool finite=true;
        for (int id=0;id<128;++id) {
            const float p=pick[id];
            finite=finite && std::isfinite(p);
            if (!(p>score[7])) continue;
            int j=7;
            while(j>0 && p>score[j-1]) { score[j]=score[j-1]; best[j]=best[j-1]; --j; }
            score[j]=p; best[j]=id;
        }
        if (finite) {
            float sum=0.f;
            for(int i=0;i<8;++i) {ids[i]=best[i]; sum+=(w[i]=tmp[best[i]]);}
            for(int i=0;i<8;++i) w[i]*=expert_scale_/(sum+1.e-20f);
            return;
        }
    }
''' + anchor)
src=out/'inkling2.cu'; src.write_text(s); dest=out/'inkling2.cu.o'
for k,v in [('-c',src),('-o',dest),('-MT',dest),('-MF',out/'inkling2.d')]: cmd[cmd.index(k)+1]=str(v)
cmd+=['-I',str(orig.parent)]; subprocess.run(cmd,cwd=build,check=True)
link,=(shlex.split(s)[2:-2] for s in lines if ' -o strata-poly ' in s)
link[link.index(obj)]=str(dest); link[link.index('-o')+1]=str(out/'strata-poly')
for i,arg in enumerate(link):
    if arg.startswith('--dependency-file='): link[i]='--dependency-file='+str(out/'link.d')
subprocess.run(link,cwd=build,check=True)
