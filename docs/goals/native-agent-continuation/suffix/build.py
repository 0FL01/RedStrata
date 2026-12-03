"""Generate private overlays and relink against the existing D2 gfx1103 build."""

import argparse
import shlex
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADER = '#include "pilot.hpp"'


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected one D2 source anchor: {old!r}')
    return text.replace(old, new)


def inkling_overlay(text):
    text = replace(text, '#include "runtime.hpp"', '#include "runtime.hpp"\n' + HEADER)
    text = replace(text, '    if (uses_lookup_epoch()) {', '''    if (uses_lookup_epoch() && suffix_pilot::config().mode != suffix_pilot::Mode::off) {
        if (!rdna3_exact_multi_ || !p.integrated || !kernels::gfx_arch_is(p.gcnArchName, "gfx1103") ||
            !decode_ || !q8() || k256_ || v4_ || drafter || opt_.expert_swaps || device != 0 ||
            window != 4 || opt_.prompt_batch < 4 || expert_epoch_ || cold_skip_.on)
            throw std::runtime_error("P2 needs unmodified dense Q8 gfx1103 D2 with no swaps, skip, epoch or draft");
        opt_.window = window;
    } else if (uses_lookup_epoch()) {''')
    marker = 'void Inkling2::run_visits(int n) {\n'
    return replace(text, marker, marker + '''    if (std::exchange(suffix_pilot::placement_pending, false)) {
        uint64_t hash = 14695981039346656037ull;
        int resident = 0, mapped = 0, cpu = 0;
        for (const auto& layer : layers_) for (size_t j = 0; j < layer.slot.size(); ++j) {
            const bool alias = !layer.uma_gu.empty() && layer.uma_gu[j];
            hash = (hash ^ (layer.slot[j] ? 1u : alias ? 2u : 0u)) * 1099511628211ull;
            if (layer.slot[j]) ++resident;
            else if (alias) ++mapped;
            else ++cpu;
        }
        std::fprintf(stderr, "P2 placement hash=%016llx resident=%d mapped=%d cpu=%d pos=%lld\\n",
                     (unsigned long long) hash, resident, mapped, cpu, (long long) pos_);
    }
''')


def main_overlay(text):
    text = replace(text, '#include "engine.hpp"', '#include "engine.hpp"\n' + HEADER)
    text = replace(text, '    strata::spec::SuffixDrafter repeats;',
                   '    strata::spec::SuffixDrafter repeats;\n    suffix_pilot::Completed completed;')
    text = replace(text, '        const bool use_lookup = look && (!lookup_epoch || !pictures_any);', '''        using P2 = suffix_pilot::Mode;
        const auto& pilot = suffix_pilot::config();
        const bool p2 = pilot.mode != P2::off;
        if (p2 && has_vision) throw std::invalid_argument("P2 accepts text-only requests");
        if (p2) std::fputs("P2 request\\n", stderr);
        suffix_pilot::Metrics p2_metrics;
        const size_t answer_start = history.size();
        const bool use_lookup = p2 ? pilot.mode == P2::local : look && (!lookup_epoch || !pictures_any);''')
    text = replace(text, '            engine.begin_decode_turn();', '''            engine.begin_decode_turn();
            suffix_pilot::placement_pending = p2;''')
    text = replace(text, '                    const int capacity = (ready || use_lookup) ? engine.verified_width(desired) - 1 : 0;\n'
                         '                    const int lookup_k = use_lookup && capacity > 0 ? repeats.propose(capacity, w + 1) : 0;', '''                    const bool variable = pilot.mode == P2::adaptive;
                    const bool eligible = p2 && pilot.width > 1 && max_new - r.produced >= (variable ? 2 : pilot.width);
                    const int capacity = p2 ? (eligible && !variable ? engine.verified_width(pilot.width) - 1 : 0)
                                            : (ready || use_lookup) ? engine.verified_width(desired) - 1 : 0;
                    const auto lookup_start = Clock::now();
                    const int lookup_k = use_lookup && capacity > 0 && (!p2 || capacity == pilot.width - 1)
                                         ? repeats.propose(capacity, w + 1) : 0;
                    if (p2 && use_lookup && capacity == pilot.width - 1)
                        p2_metrics.proposal_ms += ms_since(lookup_start);''')
    text = replace(text, '                    if (lookup_epoch) {\n                        // Verify three known suffix', '''                    if (p2) {
                        if (eligible) {
                            ++p2_metrics.eligible;
                            if (variable) {
                                const auto began = Clock::now();
                                const int w_pick = completed.choose(history, answer_start,
                                    (int) std::min<int64_t>(4, max_new - r.produced), w + 1);
                                p2_metrics.proposal_ms += ms_since(began);
                                if (w_pick == 1) ++p2_metrics.missed;
                                else if (engine.verified_width(w_pick) != w_pick) ++p2_metrics.denied;
                                else use = {DFSource::Lookup, w_pick - 1};
                            } else if (capacity != pilot.width - 1) ++p2_metrics.denied;
                            else {
                                const auto began = Clock::now();
                                const int k = pilot.width - 1;
                                bool offered = false;
                                if (pilot.mode == P2::price) {
                                    const size_t at = size_t(r.produced);
                                    if (at + k <= pilot.reference.size() && pilot.reference[at - 1] == t) {
                                        std::copy_n(pilot.reference.begin() + at, k, w + 1);
                                        // Exercise rejection/rollback separately from natural acceptance.
                                        if ((p2_metrics.rows[pilot.width].calls % 4) == 3)
                                            w[1] = (w[1] + 1) % engine.n_vocab();
                                        offered = true;
                                    }
                                } else if (pilot.mode == P2::local) {
                                    offered = lookup_k >= k && match >= 6;
                                } else if (pilot.mode == P2::consensus) {
                                    offered = completed.propose(history, answer_start, k, w + 1);
                                }
                                p2_metrics.proposal_ms += ms_since(began);
                                if (offered) use = {DFSource::Lookup, k};
                                else ++p2_metrics.missed;
                            }
                        }
                    } else if (lookup_epoch) {
                        // Verify three known suffix''')
    text = replace(text, '                        ++df_serial;\n',
                   '                        if (p2) p2_metrics.add(1, 1, false, 0., ms_since(round));\n                        ++df_serial;\n')
    text = replace(text, '                    engine.verified_window(w, width);', '''                    const auto verify_start = Clock::now();
                    engine.verified_window(w, width);
                    const double verify_ms = p2 ? ms_since(verify_start) : 0.;''')
    text = replace(text, '                    if (adaptive) df_policy.observe(use, accepted,', '''                    if (p2) p2_metrics.add(width, fed, replay, verify_ms, ms_since(round));
                    if (adaptive) df_policy.observe(use, accepted,''')
    text = replace(text, '                    policy.observe(false, 1, 0, 0, count(1, 1));', '''                    if (p2) p2_metrics.add(1, 1, false, 0., ms_since(round));
                    policy.observe(false, 1, 0, 0, count(1, 1));''')
    text = replace(text, '        r.decode_ms = ms_since(t0);', '''        suffix_pilot::placement_pending = false;
        if ((pilot.mode == P2::consensus || pilot.mode == P2::adaptive) && std::strcmp(r.finish, "cancel") != 0)
            completed.add(history, answer_start);
        r.decode_ms = ms_since(t0);
        if (p2) p2_metrics.print();''')
    marker = '    std::unique_ptr<Engine> loaded;\n    try {\n'
    return replace(text, marker, marker + '''        const auto mode = suffix_pilot::config().mode;
        if (mode != suffix_pilot::Mode::off &&
            (!want_serve || !want_disk_sessions || o.batch || o.draft || !o.draft_model.empty() ||
             !o.dflash2_model.empty() || o.expert_swaps || lookup ||
             (o.lookup_epoch != (mode != suffix_pilot::Mode::bare))))
            throw std::invalid_argument("P2 needs text disk-session serving, --no-draft --lookup 0 and matching mode");
''')


OVERLAYS = {'main.cpp': main_overlay, 'inkling2.cu': inkling_overlay}


def build(ninja, out):
    out.mkdir()
    commands = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=ninja, text=True).splitlines()
    link, = (s for s in commands if ' -o strata-poly ' in s)
    for name, overlay in OVERLAYS.items():
        old = f'CMakeFiles/strata-poly.dir/src/poly/{name}.o'
        argv, = (shlex.split(s) for s in commands if ' -c ' in s and f'-o {old} ' in s)
        orig = (ninja / argv[argv.index('-c') + 1]).resolve()
        source = out / name
        source.write_text(overlay(orig.read_text()))
        target = out / (name + '.o')
        argv[argv.index('-c') + 1] = str(source)
        argv.extend(['-I', str(orig.parent), '-I', str(HERE)])
        for flag, value in [('-o', str(target)), ('-MT', str(target)), ('-MF', str(target) + '.d')]:
            argv[argv.index(flag) + 1] = value
        if name.endswith('.cu') and '--offload-arch=gfx1103' not in argv:
            raise ValueError('expected concrete gfx1103 build')
        print(shlex.join(argv), flush=True)
        subprocess.run(argv, cwd=ninja, check=True)
        link = replace(link, f' {old} ', ' ' + shlex.quote(str(target)) + ' ')
    dest = shlex.quote(str(out / 'strata-poly'))
    link = replace(link, ' -o strata-poly ', f' -o {dest} ')
    link = link.replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d', f'--dependency-file={dest}.d')
    print(link, flush=True)
    subprocess.run(link, cwd=ninja, shell=True, check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source_or_build', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--check-source', action='store_true')
    a = p.parse_args()
    if a.check_source:
        a.out.mkdir()
        for name, overlay in OVERLAYS.items():
            (a.out / name).write_text(overlay((a.source_or_build / 'src/poly' / name).read_text()))
    else:
        build(a.source_or_build.resolve(), a.out.resolve())
