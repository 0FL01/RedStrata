"""Private gfx1103 release relink for observing/qualifying KV trim. Never edits the base build."""
import argparse
import shlex
import subprocess
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('build', type=Path)
p.add_argument('out', type=Path)
p.add_argument('--trace', action='store_true')
p.add_argument('--source', type=Path, help='build the actual integrated engine.cpp instead of the private gate')
a = p.parse_args()
build, out = a.build.resolve(), a.out.resolve()
out.mkdir()
cmds = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=build, text=True).splitlines()
obj = 'CMakeFiles/strata-poly.dir/src/poly/engine.cpp.o'
cmd, = (shlex.split(s) for s in cmds if f'-o {obj} -c ' in s)
src = Path(cmd[cmd.index('-c') + 1]); text = src.read_text()

def change(old, new):
    global text
    assert text.count(old) == 1, old
    text = text.replace(old, new)

if a.source:
    text = a.source.read_text()
else:
    change('kernels::gfx_arch_is_rdna2(prop.gcnArchName))\n                batch',
           '(kernels::gfx_arch_is_rdna2(prop.gcnArchName) || kernels::gfx_arch_is(prop.gcnArchName, "gfx1103")))\n                batch')
if a.trace:
    change('    for (int i = 0; wait && i < 100', '    int polls = 0;\n    for (int i = 0; wait && i < 100')
    change('        (void) cudaMemGetInfo(&free_b, &total_b);\n    }\n#else',
           '        ++polls; (void) cudaMemGetInfo(&free_b, &total_b);\n    }\n    std::fprintf(stderr,"PORT_RELEASE bytes=%zu polls=%d\\n",had-m.mapped,polls);\n#else')
    change('    size_t want = free_before;', '    const auto trim_end = std::chrono::steady_clock::now();\n    size_t want = free_before;')
    change('    size_t free_before = 0,', '    const auto trim_start = std::chrono::steady_clock::now();\n    size_t free_before = 0,')
    change('    kv_rows_ = rows;\n    return freed;',
           '    std::fprintf(stderr,"PORT_TRIM batch=%d bytes=%zu unmap_ms=%.3f total_ms=%.3f\\n",int(batch),freed,std::chrono::duration<double,std::milli>(trim_end-trim_start).count(),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-trim_start).count());\n    kv_rows_ = rows;\n    return freed;')
(out/src.name).write_text(text)
for flag, value in [('-c', out/src.name), ('-MT', out/'engine.o'), ('-MF', out/'engine.d'), ('-o', out/'engine.o')]:
    cmd[cmd.index(flag) + 1] = str(value)
subprocess.run(cmd + ['-I', str(src.parent)], cwd=build, check=True)
link, = (s for s in cmds if ' -o strata-poly ' in s)
subprocess.run(link.replace(obj, shlex.quote(str(out/'engine.o'))).replace(' -o strata-poly ', ' -o '+shlex.quote(str(out/'strata-poly'))+' '), shell=True, cwd=build, check=True)
