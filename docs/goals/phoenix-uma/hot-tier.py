"""Private host-only overlay on the pinned whole-file build: price bounded hot W1 slots separately from MMQ."""
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys

base,out=map(lambda s:Path(s).resolve(),sys.argv[1:]); out.mkdir(); build=base/'build'
p=base/'source/src/poly/engine.cpp'; assert hashlib.sha256(p.read_bytes()).hexdigest()=='91c818b7f841d150aba3131db1a9283a724a14749b5fb6bf242e005940d434ba'
s=p.read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('// Reuse the P1 registry', '''size_t hot_tier_bytes() {
    if (uma_prefill_mode() != UmaPrefill::direct) return 0;
    const char* v = std::getenv("PHOENIX_W1_HOT_MIB");
    return v && std::strcmp(v, "1024") == 0 ? size_t(1024) << 20 :
           v && std::strcmp(v, "2048") == 0 ? size_t(2048) << 20 : 0;
}

// Reuse the P1 registry''')
change('if (uma_prefill_mode() != UmaPrefill::off) return;', 'if (uma_prefill_mode() != UmaPrefill::off && !hot_tier_bytes()) return;')
anchor='size_t arena = std::min({all, free_b - reserve, arena_.base ? arena_.reserved - 256 : most});'
change(anchor,anchor+'\n    if (hot_tier_bytes()) arena = std::min(arena, hot_tier_bytes());')
change('if (!L.slot[e] && (L.uma_gu.empty() || !L.uma_gu[e])) outside.emplace_back',
       'if ((!L.slot[e] || (!growing && hot_tier_bytes())) && (L.uma_gu.empty() || !L.uma_gu[e])) outside.emplace_back')
# Only a complete file run can replace the resident group in the hybrid. Otherwise use stock MMQ for that layer.
change('const int mapped = L.uma_mmq_channels;', 'const int mapped = !exp_ || L.uma_mmq_channels == n_expert_ ? L.uma_mmq_channels : 0;')
change('const bool spare = !ahead && opt_.cpu_share != 0 && !all_cached();',
       'const bool spare = mapped < n_expert_ && !ahead && opt_.cpu_share != 0 && !all_cached();')
change('if (uma_lifecycle_) {\n        size_t end = exp_at_ + kTail;',
       'if (hot_tier_bytes()) bytes = std::min(bytes, hot_tier_bytes() > arena_.mapped ? hot_tier_bytes() - arena_.mapped : 0);\n    if (uma_lifecycle_) {\n        size_t end = exp_at_ + kTail;')
(out/'engine.cpp').write_text(s)
cmds=subprocess.check_output(['ninja','-t','commands','strata-poly'],cwd=build,text=True).splitlines();obj='CMakeFiles/strata-poly.dir/src/poly/engine.cpp.o'
c=shlex.split(next(x for x in cmds if f'-o {obj} -c ' in x));c+=['-I',str(p.parent)]
for flag,path in [('-o',out/'engine.o'),('-c',out/'engine.cpp'),('-MT',out/'engine.o'),('-MF',out/'engine.d')]:c[c.index(flag)+1]=str(path)
subprocess.run(c,cwd=build,check=True)
link=next(x for x in cmds if ' -o strata-poly ' in x);link=link.replace(obj,shlex.quote(str(out/'engine.o'))).replace(' -o strata-poly ',' -o '+shlex.quote(str(out/'strata-poly'))+' ')
subprocess.run(link,cwd=build,shell=True,check=True)
