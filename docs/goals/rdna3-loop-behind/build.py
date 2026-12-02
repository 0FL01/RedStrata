"""Relink private diagnostic ELFs, without modifying a release tree or its objects."""
import shlex
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
build, out = (Path(s).resolve() for s in sys.argv[1:3])
diagonal = sys.argv[3:] == ['diagonal']
cross = sys.argv[3:] == ['cross']
fold = sys.argv[3:] == ['fold']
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
    if fold:
        # Always complete the real prompt; preserve pass 3 and coda as the last
        # trained path. This tests where intermediate banks pay for themselves.
        text = text.replace(anchor, (here / 'fold.inc').read_text() + '\n' + anchor)
        old = 'const bool swa = local(visit_), loop = messages();'
        assert text.count(old) == 1
        text = text.replace(old, '''static const int fold_mode = std::atoi(std::getenv("LB_FOLD") ?: "0");
    const bool swa = local(visit_), loop = messages() && !(serial_decode_ && fold_mode == 6);''')
    if cross:
        anchor = '            axpy(prelude_, 1.f, r_, n * kWidth, false, st_);'
        assert text.count(anchor) == 1
        text = text.replace(anchor, '''            if (const char* s = std::getenv("LB_ZERO_BANKS"); s && std::atoi(s) == 1+(visit_-kStart)/kCore) {
                ck(cudaMemsetAsync(bank0_, 0, n*kWidth*sizeof(float), cs(st_)), "ablate bank0");
                ck(cudaMemsetAsync(bank1_, 0, n*kWidth*sizeof(float), cs(st_)), "ablate bank1");
            }
''' + anchor)
        old = 'const bool swa = local(visit_), loop = messages();'
        assert text.count(old) == 1
        # Preserve the three controlled streams on SWA. Bypass only the learned
        # control in heads() and the unfused/FFN fallbacks, not the norm/query choice.
        text = text.replace(old, old + '''
    const char* skip = std::getenv("LB_NO_CONTROLLER");
    const bool controlled = loop && !(skip && std::atoi(skip) == 1+(visit_-kStart)/kCore);''')
        text = text.replace('heads(b, il, swa, loop, n, norm)', 'heads(b, il, swa, controlled, n, norm)').replace('if (loop) control(b, il,', 'if (controlled) control(b, il,')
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
    text = text.replace(loop, '''    static bool layout_logged = false;
    if (!layout_logged) {
        uint64_t hash = 14695981039346656037ull;
        for (const auto& layer : layers_) for (size_t j=0; j<layer.slot.size(); ++j) {
            const int where = layer.slot[j] ? 1 : (!layer.uma_gu.empty() && layer.uma_gu[j] ? 2 : 0);
            hash = (hash ^ where) * 1099511628211ull;
        }
        std::fprintf(stderr,"LB placement=%016llx\\n",(unsigned long long)hash); layout_logged = true;
    }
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
if cross:
    _, crossmain = compile_obj('main.cpp', lambda _: here / 'crossover.cpp')
    targets = [('cross', {main: crossmain, ink: repl})]
if diagonal or fold:
    def cold(src):
        text = src.read_text()
        anchor = '            from_slot(ids);'
        assert text.count(anchor) == 1
        dest = out / 'cold.cpp'
        flags = '    std::unique_ptr<Engine> loaded;'
        fail = '            if (failed) return 1;'
        assert text.count(flags) == text.count(fail) == 1
        text = text.replace(flags, '''    if (!want_serve || want_disk_sessions || o.batch || o.window != 1 || o.draft || lookup || cache.park_auto ||
        cache.o.park_mib || cache.o.checkpoints || cache.hot.value_or(false) || o.expert_swaps || !o.dflash2_model.empty()) {
        std::fputs("private probe requires cold text GEN only, no snapshots/parking/draft/lookup\\n",stderr); return 2;
    }
''' + flags).replace(fail, '''            std::fprintf(stderr,"fatal cold probe: %s\\n", e.what()); return 1;
''' + fail)
        dest.write_text(text.replace(anchor, '''            if (!file.empty() || max_new > 1023 || (int64_t)ids.size() + max_new > 1023)
                throw std::logic_error("short cold text requests only");
            ss.kept.drop(); engine.reset();
''' + anchor))
        return dest
    _, coldmain = compile_obj('main.cpp', cold)
    targets = [('cold-worker', {main: coldmain, ink: repl})]
    if diagonal:
        def ragged(src):
            s = src.read_text()
            old = 'if (ragged && exact_window_ && n > 1 &&'
            assert s.count(old) == 1
            # Only serial_decode_ issues mixed visits to moe() in this private
            # worker. Keep the prefill and W1 dispatch unmodified.
            dest = out / 'grouped-engine.cpp'
            dest.write_text(s.replace(old, 'if (ragged && (exact_window_ || serial_decode_) && n > 1 &&'))
            return dest
        eng, rag = compile_obj('engine.cpp', ragged)
        targets[0][1][eng] = rag
for name, changed in targets:
    line = link.replace(' -o strata-poly ', f' -o {shlex.quote(str(out/name))} ')
    line = line.replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d', f'--dependency-file={shlex.quote(str(out/name))}.d')
    for old, new in changed.items():
        assert line.count(' ' + old + ' ') == 1
        line = line.replace(' ' + old + ' ', ' ' + new + ' ')
    subprocess.run(line, cwd=build, shell=True, check=True)
