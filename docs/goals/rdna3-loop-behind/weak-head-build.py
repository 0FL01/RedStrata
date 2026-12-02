"""Relink spec-fast, then add a compact head only to its paid proposal path."""

import argparse
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected one weak-head source anchor: {old!r}')
    return text.replace(old, new)


def inkling_overlay(text):
    include = '#include "ggml.h"'
    text = replace(text, include, include + '\n#include "weak-head-gpu.inc"')
    marker = '    const bool sf_resume = sf.phase == spec_fast::Phase::Resume;'
    return replace(text, marker, marker + '''
    if (sf.phase == spec_fast::Phase::Proposal && weak_head::active)
        weak_head::pack(output_, cap_, st_);
''')


def engine_overlay(text):
    start = text.index('void Engine::eval_rows(')
    stop = text.index('void Engine::layer(', start)
    marker = '    // The model\'s output: the last token\'s for the logits, and every token\'s for the draft block.'
    patched = replace(text[start:stop], marker, '''    if (spec_fast::anchor.phase == spec_fast::Phase::Proposal && weak_head::active) {
        auto& wh = *weak_head::active;
        if (n != 1 || !want_logits || !spec_fast::anchor.saved || !wh.buffer || !serial_decode_ || exact_window_)
            throw std::logic_error("unsettled packed spec-fast proposal");
        const auto began = weak_head::Clock::now();
        output_rows(0, 1, xn_);
        Dev head = output_;
        head.p = wh.buffer;
        head.n_out = int(wh.ids.size());
        lin(head, xn_, wh.device_scores, 1);
        softcap(wh.device_scores, wh.ids.size(), wh.cap, st_);
        ck(cudaMemcpyAsync(wh.scores.data(), wh.device_scores, wh.scores.size() * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "weak head scores");
        if (wh.mode == weak_head::Mode::Audit) {
            lin(output_, xn_, logits_, 1);
            finish_logits(logits_, 1);
            ck(cudaMemcpyAsync(wh.full.data(), logits_, wh.full.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)), "audit full weak scores");
        }
        ck(cudaStreamSynchronize(cs(st_)), "weak head proposal fence");
        ++wh.heads;
        wh.head_ms += std::chrono::duration<double, std::milli>(weak_head::Clock::now() - began).count();
        return; // the paid anchor is still private; do not touch canonical host logits or position
    }
''' + marker)
    return '#include "weak-head.hpp"\n' + text[:start] + patched + text[stop:]


def main_overlay(text):
    marker = '        if (max_new > 0) {\n            engine.begin_decode_turn();'
    text = replace(text, marker, '''        wh::Scope weak(ids, max_new > 2 && sf::mode() != sf::Mode::Stock);
''' + marker)
    marker = '                    const auto proposal = sf::top2(engine.logits(), engine.n_vocab());'
    text = replace(text, marker, '''                    const auto proposal = wh::proposal(engine.logits(), engine.n_vocab(), sf_margin);''')
    marker = '                        t = pick(engine.logits());\n                        ++sf_resume;'
    text = replace(text, marker, '''                        t = pick(engine.logits());
                        wh::canonical(t);
                        ++sf_resume;''')
    marker = '                    t = pick(engine.logits_of(0));\n                    int fed = 1;'
    text = replace(text, marker, '''                    t = pick(engine.logits_of(0));
                    wh::canonical(t, proposal.token);
                    int fed = 1;''')
    marker = '        r.decode_ms = ms_since(t0);'
    text = replace(text, marker, '        weak.finish();\n' + marker)
    return '#include "weak-head.hpp"\nnamespace wh = strata::poly::weak_head;\n' + text


def transforms():
    base = runpy.run_path(str(HERE / 'spec-fast-build.py'))
    symbols = base['build'].__globals__
    for name in ('inkling_overlay', 'engine_overlay', 'main_overlay'):
        original, weak = symbols[name], globals()[name]
        symbols[name] = lambda text, o=original, w=weak: w(o(text))
    return symbols


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--warm', action='store_true')
    a = parser.parse_args()
    transforms()['build'](a.build.resolve(), a.output.resolve(), a.warm)
