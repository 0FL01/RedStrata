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
if mode == 'w1-far':
    code = (src/'src/poly/inkling_attend.cu').read_text()
    start = code.index('template <int Waves = kAttWaves, bool Paged = false, Values Backing = Values::native>')
    end = code.index('// Build two centroids',start)
    pilot = code[start:end].replace('Values Backing = Values::native>', 'Values Backing = Values::native, bool Dpp = false, bool Far = false>')
    pilot = pilot.replace('''            for (int r = 0; r < kGroup; ++r)
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) sc[r] += __shfl_xor(sc[r], o, 32);''', '''            for (int r = 0; r < kGroup; ++r) {
                if constexpr (Dpp) {
                    float v = sc[r], a, b;
                    asm("v_add_f32_dpp %0, %1, %1 dpp8:[4,5,6,7,0,1,2,3]" : "=v"(a) : "v"(v));
                    asm("v_add_f32_dpp %0, %1, %1 dpp8:[2,3,0,1,6,7,4,5]" : "=v"(b) : "v"(a));
                    asm("v_add_f32_dpp %0, %1, %1 dpp8:[1,0,3,2,5,4,7,6]" : "=v"(v) : "v"(b));
                    sc[r] = v;
                } else {
#pragma unroll
                    for (int o = 4; o > 0; o >>= 1) sc[r] += __shfl_xor(sc[r], o, 32);
                }
            }''')
    shader += pilot.replace('decode_q8_kernel(', 'decode_q8_w1_dpp(')
    pilot = pilot.replace('decode_q8_kernel(', 'decode_q8_w1_pilot(')
    pilot = pilot.replace('for (int i0 = first; i0 < last; i0 += 4 * kAttUnroll) {', 'auto batch = [&]<bool Near>(int i0) {')
    pilot = pilot.replace('            if (i < last) {', '            if (!Near || i < last) {')
    pilot = pilot.replace('            if (i >= last) continue;', '            if (Near && i >= last) continue;')
    pilot = pilot.replace('            if (delta < kExtent) {', '            if (Near && delta < kExtent) {')
    pilot = pilot.replace("    }\n    // the wave's four groups", '''    };
    int i0=first;
    constexpr int stride=4*kAttUnroll;
    if constexpr (Far) {
        const int stop=min(last,count-kExtent);
        for (; i0+stride<=stop; i0+=stride) batch.template operator()<false>(i0);
    }
    for (; i0<last; i0+=stride) batch.template operator()<true>(i0);
    // the wave's four groups''')
    shader += pilot
body = (here / {'tiles':'leaf.cpp','w1':'w1.cpp','w1-far':'w1.cpp','dispatch':'dispatch.cpp'}[mode]).read_text()
if mode == 'w1-far':
    body = body.replace('template<int Waves>', 'template<bool Dpp, bool Far>').replace('decode_q8_kernel<Waves><<<dim3(kKv/Waves,1,chunks),32*Waves>>>',
        '''if constexpr (Dpp && !Far)
        decode_q8_w1_dpp<kKv,false,Values::native,true,false><<<chunks,kAttThreads>>>(a.q,a.rel,a.table,a.k,a.v,a.pos,0,0,chunk,part);
    else decode_q8_w1_pilot<kKv,false,Values::native,Dpp,Far><<<chunks,kAttThreads>>>''')
    body = body.replace('split_group<4>', 'split_group<true,false>').replace('split_group<2>', 'split_group<false,true>').replace('split_group<1>', 'split_group<true,true>').replace('8>>a', 'a')
    body = body.replace('        std::vector<float> times[4];', '        std::vector<float> times[4]; bool exact[4]={true,true,true,true};')
    body = body.replace('                throw std::runtime_error("W1 mismatch");', '                exact[a]=false;')
    body = body.replace('%.5f,%.5f\\n",pos,a,t[7],t[13]', '%.5f,%.5f,exact=%d\\n",pos,a,t[7],t[13],exact[a]')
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
