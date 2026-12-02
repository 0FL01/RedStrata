"""Relink private diagnostic ELFs, without modifying a release tree or its objects."""
import shlex
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
build, out = (Path(s).resolve() for s in sys.argv[1:3])
diagonal = sys.argv[3:] == ['diagonal']
out.mkdir()
commands = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=build, text=True).splitlines()
link, = (s for s in commands if ' -o strata-poly ' in s)


def compile_obj(filename, make_source):
    obj = f'CMakeFiles/strata-poly.dir/src/poly/{filename}.o'
    cmd, = (shlex.split(s) for s in commands if ' -c ' in s and f'-o {obj} ' in s)
    source = Path(cmd[cmd.index('-c') + 1])
    target = out / (filename + '.o')
    cmd[cmd.index('-c') + 1] = str(make_source(source))
    cmd += ['-I', str(source.parent)]
    for flag, path in [('-o', target), ('-MT', target), ('-MF', str(target) + '.d')]:
        cmd[cmd.index(flag) + 1] = str(path)
    subprocess.run(cmd, cwd=build, check=True)
    return obj, shlex.quote(str(target))


def overlay(src):
    text = src.read_text()
    anchor = '        if (visit_ == kStart) axpy('
    assert text.count(anchor) == 1
    begin = '''        if (visit_ == kStart + probe_depth * kCore && probe_depth < 3) visit_ = kCoda;
'''
    text = text.replace(anchor, begin + anchor)
    if diagonal:
        text = text.replace(anchor, (here / 'diagonal.inc').read_text() + '\n' + anchor)
    loop = '    for (visit_ = 0; visit_ < kVisits; ++visit_) {'
    assert text.count(loop) == 1
    text = text.replace(loop, '''    const char* setting = std::getenv("LB_PROBE_DEPTH");
    const int probe_depth = setting ? std::atoi(setting) : 3;
    if (probe_depth < 1 || probe_depth > 3 || draft_ || dflash2_ || exact_window_)
        throw std::logic_error("private depth probe: use W1, no draft");
''' + loop)
    if diagonal:
        text = text.replace(loop, '''    static int lb_fill = 0;
    static int64_t lb_next = -1;
    static int32_t lb_ids[3];
    static const int lb_width = std::atoi(std::getenv("LB_WIDTH") ?: "0");
    static const int lb_planes = std::atoi(std::getenv("LB_PLANES") ?: "0");
    static const int lb_group = std::atoi(std::getenv("LB_GROUP") ?: "0");
    if (!serial_decode_) lb_fill = 0;
    if (lb_width && (lb_width < 1 || lb_width > 3 || lb_planes < 0 || lb_planes > 3 || probe_depth != 3))
        throw std::logic_error("invalid LB pilot configuration");
''' + loop)
    anchor = '    for (int i = 0; i < n_used_; ++i) w[i] *= expert_scale_ / (sum + 1.e-20f);'
    assert text.count(anchor) == 1
    text = text.replace(anchor, anchor + '''
    if (serial_decode_ && std::getenv("LB_TRACE_ROUTE")) {
        std::fprintf(stderr, "ROUTE %lld %d", (long long) pos_, visit_);
        for (int j = 0; j < n_used_; ++j) std::fprintf(stderr, " %d", ids[j]);
        std::fputc('\\n', stderr);
    }''')
    dest = out / src.name
    dest.write_text(text)
    return dest


ink, repl = compile_obj('inkling2.cu', overlay)
main, probe = compile_obj('main.cpp', lambda _: here / 'paired.cpp')
targets = [('stock-probe', {main: probe}), ('paired', {ink: repl, main: probe}), ('depth-worker', {ink: repl})]
if diagonal:
    def cold(src):
        text = src.read_text()
        anchor = '            from_slot(ids);'
        assert text.count(anchor) == 1
        dest = out / 'cold.cpp'
        dest.write_text(text.replace(anchor, '            ss.kept.drop(); engine.reset();\n' + anchor))
        return dest
    _, coldmain = compile_obj('main.cpp', cold)
    targets = [('cold-worker', {main: coldmain, ink: repl})]
for name, changed in targets:
    line = link.replace(' -o strata-poly ', f' -o {shlex.quote(str(out/name))} ')
    line = line.replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d', f'--dependency-file={shlex.quote(str(out/name))}.d')
    for old, new in changed.items():
        assert line.count(' ' + old + ' ') == 1
        line = line.replace(' ' + old + ' ', ' ' + new + ' ')
    subprocess.run(line, cwd=build, shell=True, check=True)
