"""Relink a private cold GEN worker with the paid P1 / recycled W2 probe."""

import argparse
import shlex
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
HEADER = '#include "spec-fast.hpp"\n'


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected one source anchor: {old!r}')
    return text.replace(old, new)


def inkling_overlay(text):
    # The private verifier allocation from build.py spec, narrowed to Phoenix.
    start = text.index('    if (uses_lookup_epoch()) {')
    end = text.index('    if (drafter) {', start)
    text = text[:start] + '''    if (uses_lookup_epoch()) {
        const char* frozen = std::getenv("STRATA_FREEZE_EXPERTS");
        if (!kernels::gfx_arch_is(p.gcnArchName, "gfx1103") || !rdna3_exact_multi_ || !q8() || !decode_ ||
            v4_ || k256_ || drafter || opt_.expert_swaps || !frozen || std::strcmp(frozen, "1") != 0 ||
            window != 4 || opt_.kv_grow || device != 0)
            throw std::logic_error("spec-fast requires frozen dense Q8 gfx1103 with the exact W4 allocation");
        opt_.window = 4;
    }
''' + text[end:]
    at = 'void Inkling2::run_visits(int n) {\n'
    text = replace(text, at, at + '''    static bool sf_layout_logged = false;
    if (serial_decode_ && !sf_layout_logged) {
        uint64_t hash = 14695981039346656037ull;
        for (const auto& layer : layers_) for (size_t j = 0; j < layer.slot.size(); ++j) {
            const int where = layer.slot[j] ? 1 : (!layer.uma_gu.empty() && layer.uma_gu[j] ? 2 : 0);
            hash = (hash ^ where) * 1099511628211ull;
        }
        std::fprintf(stderr, "LB placement=%016llx\\n", (unsigned long long) hash);
        sf_layout_logged = true;
    }
    auto& sf = spec_fast::anchor;
    const bool sf_resume = sf.phase == spec_fast::Phase::Resume;
    if (sf.phase != spec_fast::Phase::Idle &&
        (!uses_lookup_epoch() || !freeze_experts_ || n_swap_ || !snap_ || rows_ <= 5 || !fused(n) ||
         rec_n_ != size_t(kVisits) * kConvFloats || !tok_ || sf.token != *tok_ || pos_ != sf.pos ||
         pos_ + 2 > swa_plan_.ring_rows || prefetch_k_ ||
         (sf.phase == spec_fast::Phase::Verify ? (!exact_window_ || n != sf.rows) : (!serial_decode_ || n != 1))))
        throw std::logic_error("invalid spec-fast anchor geometry or phase");
''')
    first = text.index('    const auto norm_text =', text.index(at))
    past = '    if (first < n) norm_text(first, n - first);\n'
    last = text.index(past, first) + len(past)
    text = text[:first] + '    if (!sf_resume) {\n' + ''.join('    ' + line for line in
                                                           text[first:last].splitlines(keepends=True)) + '    }\n' + text[last:]
    marker = '    for (visit_ = 0; visit_ < kVisits; ++visit_) {\n'
    text = replace(text, marker, '''    for (visit_ = sf_resume ? kStart + kCore : 0; visit_ < kVisits; ++visit_) {
''' + ''.join('        ' + line if line.strip() else line for line in
              (HERE / 'spec-fast-recycle.inc').read_text().splitlines(keepends=True)))
    marker = '    const int64_t new_hw = std::max(prev_hw, pos_ + n);'
    text = replace(text, marker, '''    if (sf.phase != spec_fast::Phase::Idle &&
        (n != (sf.phase == spec_fast::Phase::Verify ? sf.rows : 1) || pos_ != sf.pos || *tok_ != sf.token))
        throw std::logic_error("spec-fast failed to restore the anchor views");
    if (sf.phase == spec_fast::Phase::Proposal) {
        // A provisional Coda must not expand the published SWA frontier.
        ring_valid_lo_ = prev_lo;
        ring_valid_hi_ = std::min(prev_hi, pos_);
        return;
    }
''' + marker)
    marker = '    clamp_exp_.assign(kPhysical + 1, INFINITY);'
    text = replace(text, marker, '''    if (uses_lookup_epoch() && (prefetch_k_ || cold_skip_.on))
        throw std::logic_error("spec-fast requires serial prefill staging and no cold expert skip");
''' + marker)
    return HEADER + text


def engine_overlay(text):
    one = text.index('void Engine::run(const int32_t* tokens, int n) try {')
    begin = text.index('    tok_ = tokens;\n', one) + len('    tok_ = tokens;\n')
    text = text[:begin] + '''    if (spec_fast::anchor.phase == spec_fast::Phase::Resume) {
        if (!looped_ || expert_join_layers_) throw std::logic_error("spec-fast resume requires plain Inkling");
        // The prelude and pass 1 are already paid. Do not copy or normalize the embedding again.
        run_visits(n);
        return;
    }
''' + text[begin:]
    start = text.index('void Engine::eval_rows(')
    end = text.index('void Engine::layer(', start)
    text = text[:start] + replace(text[start:end], '    pos_ += n;\n    stats_.tokens += n;\n}', '''    if (spec_fast::anchor.phase == spec_fast::Phase::Proposal) {
        if (!spec_fast::anchor.saved || !want_logits || n != 1)
            throw std::logic_error("unsettled spec-fast proposal");
        return; // the shallow output is private; position and token totals are not committed
    }
    pos_ += n;
    stats_.tokens += n;
}''') + text[end:]
    marker = '''                // a block's guesses are not the answer's tokens: the cache is not filled by them
                if (!block_pass_) {'''
    text = replace(text, marker, '''                // Account paid native prefix and committed suffix, never the temporary shallow Coda.
                if (!block_pass_ && !(spec_fast::anchor.phase == spec_fast::Phase::Proposal && moe_visit() >= 42)) {''')
    marker = '''        if (!exact_window_) {
            stats_.gpu_experts += n_cached;
            stats_.cpu_experts += n_host;'''
    text = replace(text, marker, '''        if (!exact_window_ && !(spec_fast::anchor.phase == spec_fast::Phase::Proposal && moe_visit() >= 42)) {
            stats_.gpu_experts += n_cached;
            stats_.cpu_experts += n_host;''')
    return HEADER + text


def main_overlay(text):
    # Only ordinary single-sequence GEN/STOP/QUIT. No disk state, prompt reuse, or live placement edits.
    marker = '        if (line == "QUIT") break;\n        if (line.empty()) continue;'
    text = replace(text, marker, marker + '''
        if (line.rfind("GEN ", 0) != 0) {
            std::puts("ERR private spec-fast only accepts text GEN or QUIT");
            std::fflush(stdout);
            continue;
        }''')
    start = text.index('        if (!parse_gen(line, max_new, s, pad, turn_at, pin_at,')
    end = text.index('        const long long n = (long long) ids.size();', start)
    text = text[:end] + '''        if (s.temperature != 0.f || s.penalty_last_n || s.penalty_repeat != 1.f ||
            s.penalty_freq != 0.f || s.penalty_present != 0.f || !file.empty() ||
            std::any_of(ids.begin(), ids.end(), [](int32_t id) { return id < 0; })) {
            std::puts("ERR private spec-fast requires unpenalized greedy text GEN");
            std::fflush(stdout);
            continue;
        }
''' + text[end:]
    text = replace(text, '            from_slot(ids);\n', '''            ss.kept.drop();
            engine.reset();
            from_slot(ids);
''')
    marker = '            if (failed) return 1;   // step() said ERR: the slots\' sequences are in no known state'
    start = text.index(marker)
    end = text.index('        // STRATA_REQUEST_LINES=1:', start)
    text = text[:start] + '''            std::fprintf(stderr, "spec-fast fatal GEN: %s\\n", e.what());
            std::printf("ERR %s\\n", e.what());
            std::fflush(stdout);
            return 1;
        }
''' + text[end:]

    marker = '        const auto show = [&](int32_t t) {\n            on_token(t);'
    text = replace(text, marker, '''        bool sf_inside_tool = false;
        const auto show = [&](int32_t t) {
            sf_inside_tool = sf::tool_span(sf_inside_tool, t);
            on_token(t);''')
    marker = '            int32_t t = pick(engine.logits());   // picked, and not shown yet'
    text = replace(text, marker, '''            const auto sf_mode = sf::mode();
            const auto sf_margin = sf::threshold();
            int sf_paid = 0, sf_w2 = 0, sf_resume = 0;
            double sf_paid_ms = 0, sf_resume_ms = 0, sf_w2_ms = 0;
''' + marker)
    marker = '                const int64_t ctx_left = engine.max_context() - engine.pos();\n'
    text = replace(text, marker, marker + (HERE / 'spec-fast-gen.inc').read_text())
    marker = '            if (engine.uses_dflash2())\n                std::fprintf(stderr, "strata-poly: DFlash2 rounds'
    text = replace(text, marker, '''            std::fprintf(stderr, "SPEC_FAST turn paid=%d w2=%d resume=%d plain=%d accepted=%lld "
                         "paid_ms=%.2f resume_ms=%.2f w2_ms=%.2f\\n", sf_paid, sf_w2, sf_resume, df_serial - sf_resume,
                         (long long) r.guessed_right, sf_paid_ms, sf_resume_ms, sf_w2_ms);
''' + marker)
    marker = '    std::unique_ptr<Engine> loaded;\n    try {'
    text = replace(text, marker, '''    if (!want_serve || want_disk_sessions || o.batch || o.batch_mtp || o.draft || !o.draft_model.empty() ||
        !o.dflash2_model.empty() || draft_max >= 0 || o.expert_swaps || lookup || !o.layer_split.empty() ||
        !o.profile.empty() || o.vram_pool || o.dump || !o.gpu_experts || o.cpu_share != 0.f || o.cache_bias ||
        o.tail_skip || o.skip_weight || !follow.empty() || (o.window != 1 && o.window != 4)) {
        std::fputs("spec-fast: private --serve, --no-draft --lookup 0 --expert-swaps 0 --cpu-share 0 --window 1/4\\n", stderr);
        return 2;
    }
    // Both arms have the same W4 allocation. tasks.py's --window 1 selects
    // this private worker entry point; SPEC_FAST_MODE selects actual decode work.
    o.lookup_epoch = true;
    o.window = 4;
    o.kv_grow = false;
    cache.hot = false;
    cache.park_auto = false;
    cache.o.park_mib = 0;
    cache.o.checkpoints = 0;
    cache.o.swa_delta_every = 0;
    if (::setenv("STRATA_FREEZE_EXPERTS", "1", 1) || ::setenv("STRATA_RDNA3_EXACT_MULTI", "1", 1)) return 2;
    std::unique_ptr<Engine> loaded;
    try {
        (void)sf::mode();
        (void)sf::threshold();''')
    marker = '        Engine& engine = *loaded;\n'
    text = replace(text, marker, marker + '''        if (!engine.has_swa_delta() || engine.max_window() != 4 || engine.n_vocab() != 200058 ||
            engine.verified_width(2) != 2)
            throw std::logic_error("spec-fast requires all experts GPU-accessible on the frozen RDNA3 W4 allocation");
''')
    return HEADER + 'namespace sf = strata::poly::spec_fast;\n' + text


def build(build_path, out, warm=False):
    commands = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=build_path, text=True).splitlines()
    link, = (line for line in commands if ' -o strata-poly ' in line)
    out.mkdir()
    for name, overlay in (('inkling2.cu', inkling_overlay), ('engine.cpp', engine_overlay), ('main.cpp', main_overlay)):
        original = f'CMakeFiles/strata-poly.dir/src/poly/{name}.o'
        cmd, = (shlex.split(line) for line in commands if ' -c ' in line and f'-o {original} ' in line)
        if '-DSTRATA_USE_HIP=1' not in cmd:
            raise ValueError('expected a HIP Ninja build')
        source = Path(cmd[cmd.index('-c') + 1])
        revised, obj = out / name, out / (name + '.o')
        text=overlay(source.read_text())
        if warm and name=='main.cpp':
            text=replace(text,'            ss.kept.drop();\n            engine.reset();\n            from_slot(ids);','            from_slot(ids);')
            start=text.index('    cache.hot = false;\n',text.index('    // Both arms have the same W4 allocation.'))
            end=text.index('    if (::setenv("STRATA_FREEZE_EXPERTS"',start)
            text=text[:start]+text[end:]
            text=replace(text,'engine.pos() + 2 <= engine.swa_ring_rows()', 'engine.swa_ring_rows() >= 1023 + engine.max_window()')
        if warm and name=='inkling2.cu':
            text=replace(text,'pos_ + 2 > swa_plan_.ring_rows','swa_plan_.ring_rows < kWindow - 1 + opt_.window')
        revised.write_text(text)
        for flag, value in (('-c', revised), ('-o', obj), ('-MT', obj), ('-MF', out / (name + '.d'))):
            cmd[cmd.index(flag) + 1] = str(value)
        subprocess.run(cmd + ['-I', str(source.parent), '-I', str(HERE)], cwd=build_path, check=True)
        link = replace(link, f' {original} ', f' {shlex.quote(str(obj))} ')
    link = replace(link, ' -o strata-poly ', f' -o {shlex.quote(str(out / "spec-fast-worker"))} ')
    link = link.replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d',
                        f'--dependency-file={shlex.quote(str(out / "spec-fast-link.d"))}')
    subprocess.run(link, cwd=build_path, shell=True, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path, help='existing built HIP Ninja tree')
    parser.add_argument('output', type=Path, help='new private relink output directory')
    parser.add_argument('--warm', action='store_true', help='allow real prompt reuse and the verified W4 SWA halo; still private/frozen')
    args = parser.parse_args()
    build(args.build.resolve(), args.output.resolve(), args.warm)


if __name__ == '__main__':
    main()
