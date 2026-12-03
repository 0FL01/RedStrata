"""Private gfx1103 leaf build on Phoenix, from the exact D2 build's source and HIP options."""
import os
from pathlib import Path
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
r = Path(os.environ['R']); src = r/'phoenix-uma-native/source'; build = r/'phoenix-uma-native/build'
mode = sys.argv[2] if len(sys.argv)>2 else 'tiles'
if mode == 'dispatch':
    src = r/'native-agent-continuation/release-src'; build = r/'native-agent-continuation/release'
out = Path(sys.argv[1]).resolve(); out.mkdir()
base = (src/'rdna2-rnd/dflash2/multiq/bench.cu').read_text().split('struct Geometry {')[0]
base = base.replace('../../../src/poly/inkling_attend.cu', str(src/'src/poly/inkling_attend.cu'))
base = base.replace('kMaxRows = 4', 'kMaxRows = 32').replace('(size_t) kMaxRows * kMaxChunks * kKv * kChunkFloats', '(size_t) kDecodeBlocks * kChunkFloats')
shader = (src/'src/poly/inkling_attend_shared.cuh').read_text().replace('decode_q8_shared(', 'decode_q8_tiled(')
mark = '    const int wave ='; assert shader.count(mark)==1
shader = shader.replace(mark, '''    const int offset = blockIdx.z * Rows;
    q += size_t(offset)*kQuery; rel += size_t(offset)*kHeads*kRelative; pos += offset;
    part += size_t(offset)*kKv*gridDim.y*kChunkFloats;
''' + mark)
body = (here / {'tiles':'leaf.cpp','w1':'w1.cpp','dispatch':'dispatch.cpp'}[mode]).read_text()
(out/'bench.cu').write_text(base.replace('#include "shared.cuh"',shader)+body)
commands = [shlex.split(c) for c in subprocess.check_output(['ninja','-t','commands','poly_inkling_attend_test'],cwd=build,text=True).splitlines()]
cmd, = (c for c in commands if c[-1].endswith('/inkling_attend.cu'))
old = cmd[cmd.index('-o')+1]; assert '--offload-arch=gfx1103' in cmd
for opt in ('-MT','-MF'):
    i=cmd.index(opt); del cmd[i:i+2]
cmd.remove('-MD'); cmd[-1]=str(out/'bench.cu'); cmd[cmd.index('-o')+1]=str(out/'bench.o')
link=commands[-1][2:-2]; link.remove(next(x for x in link if x.endswith('/inkling_attend_test.cu.o')))
link[link.index(old)]=str(out/'bench.o'); link[link.index('-o')+1]=str(out/'bench')
for i, arg in enumerate(link):
    if arg.endswith(('/inkling_attend_lean.cu.o', '/inkling_attend_h2.cu.o')):
        link[i]=arg.replace('poly_inkling_attend_test.dir','strata-poly.dir')
    if arg.startswith('--dependency-file='): link[i]='--dependency-file='+str(out/'link.d')
for c in [cmd,link]:
    print(shlex.join(c), flush=True); subprocess.run(c,cwd=build,check=True)
