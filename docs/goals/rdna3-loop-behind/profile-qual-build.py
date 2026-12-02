"""Relink a private, production-profile-compatible Inkling W4 worker."""

import argparse
import runpy
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE / 'spec-fast-build.py'))
WEAK = runpy.run_path(str(HERE / 'weak-head-build.py'))
replace = BASE['replace']
HEADER = '#include "profile-qual.hpp"\n'


def inkling_overlay(source):
    # Keep the native lookup-epoch option's original geometry checks. Private
    # allocation is independent of that scheduling policy and has no CLI flag.
    lookup = '    if (uses_lookup_epoch()) {'
    drafter = '    if (drafter) {'
    begin = source.index(lookup)
    native = source[begin:source.index(drafter, begin)]
    text = BASE['inkling_overlay'](source)
    begin = text.index(lookup)
    text = text[:begin] + native + text[text.index(drafter, begin):]
    marker = '    clamp_exp_.assign(kPhysical + 1, INFINITY);'
    text = replace(text, '''    if (uses_lookup_epoch() && (prefetch_k_ || cold_skip_.on))
        throw std::logic_error("spec-fast requires serial prefill staging and no cold expert skip");
''' + marker, marker)
    marker = '\n}\n\n// The drafter\'s shape must be'
    text = replace(text, marker, '''
    if (profile_qual::request_w4 && !drafter && !uses_exact_verifier() &&
        kernels::gfx_arch_is(p.gcnArchName, "gfx1103") && p.warpSize == 32 && device == 0 &&
        !split_ && !next_ && !v4_ && !k256_ && !cold_skip_.on && !prefetch_k_ && decode_ && q8() &&
        (!mmvq || std::strcmp(mmvq, "0") != 0) && n_vocab_ == 200058) {
        const TensorInfo* head = gg_->find("output.weight");
        if (!head) head = gg_->find("token_embd.weight");
        if (head && head->type == GGML_TYPE_Q5_K) {
            profile_qual::target = this;
            opt_.window = 4;
        }
    }''' + marker)
    # The allocated ring must retain 1023 old rows after any provisional W4 write.
    text = replace(text, '!uses_lookup_epoch() || !freeze_experts_ || n_swap_ || !snap_',
                   '!profile_qual::allocated(this) || n_swap_ || !snap_')
    text = replace(text, 'pos_ + 2 > swa_plan_.ring_rows', 'swa_plan_.ring_rows < kWindow - 1 + opt_.window')
    text = replace(text, 'if (serial_decode_ && !sf_layout_logged)',
                   'if (profile_qual::allocated(this) && serial_decode_ && !sf_layout_logged)')
    text = replace(text, 'uses_exact_verifier() ? inkling::verifier_group4_floats() : inkling::decode_floats()',
                   '(uses_exact_verifier() || profile_qual::allocated(this))\n'
                   '                       ? inkling::verifier_group4_floats() : inkling::decode_floats()')
    marker = '        if (exact_window_ && n > 1)\n            inkling::attend_verifier('
    text = replace(text, marker, '''        const bool verifier_scratch = uses_exact_verifier() || profile_qual::allocated(this);
        if (exact_window_ && n > 1)
            inkling::attend_verifier(''')
    text = replace(text, 'inkling::attend_verifier(a, chunks_, uses_exact_verifier() ?',
                   'inkling::attend_verifier(a, chunks_, verifier_scratch ?')
    text = replace(text, 'cs(st_), attq_, uses_exact_verifier());', 'cs(st_), attq_, verifier_scratch);')
    text = WEAK['inkling_overlay'](text)
    packed = (HERE / 'weak-head-gpu.inc').read_text()
    packed = replace(packed, '    ck(cudaMalloc(&t.buffer, t.bytes), "allocate weak head");', '''    const auto status = cudaMalloc(&t.buffer, t.bytes);
    if (status == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        t.buffer = nullptr;
        active = nullptr;  // the existing full weak head finishes this round
        std::fputs("PROFILE_QUAL compact head allocation declined; using full head\\n", stderr);
        return;
    }
    ck(status, "allocate weak head");''')
    return HEADER + replace(text, '#include "weak-head-gpu.inc"', packed)


def engine_overlay(source):
    text = WEAK['engine_overlay'](BASE['engine_overlay'](source))
    marker = '    pool_on_ = opt_.vram_pool && vmm_ && opt_.kv_grow && !split_;'
    text = replace(text, marker, '''    if (profile_qual::allocated(this)) {
        if (vmm_ && opt_.kv_grow) rdna3_exact_multi_ = true;
        else {
            profile_qual::target = nullptr;
            opt_.window = 1;
        }
    }
''' + marker)
    text = replace(text, '''int64_t Engine::kv_rows_for(int64_t end) const {
    return std::min<int64_t>(opt_.max_context, (end + kKvAhead + kKvGrow - 1) / kKvGrow * kKvGrow);
}''', '''int64_t Engine::kv_rows_for(int64_t end) const {
    const int64_t grown = (end + kKvAhead + kKvGrow - 1) / kKvGrow * kKvGrow;
    const int floor = profile_qual::allocated(this) && opt_.kv_grow ? profile_qual::kv_floor() : 0;
    return std::min<int64_t>(opt_.max_context, std::max<int64_t>(grown, floor));
}''')
    marker = '    kv_rows_ = rows;\n    if (expert_kv_cap_) {'
    text = replace(text, marker, '''    if (profile_qual::allocated(this))
        std::fprintf(stderr, "PROFILE_QUAL kv_grow from=%lld to=%lld\\n", (long long) kv_rows_, (long long) rows);
''' + marker)
    text = replace(text, 'if (rdna3_exact_multi_ && uses_exact_verifier() && output_.type == GGML_TYPE_Q5_K',
                   'if (rdna3_exact_multi_ && (uses_exact_verifier() || profile_qual::allocated(this)) &&\n'
                   '        output_.type == GGML_TYPE_Q5_K')
    text = replace(text, '    if (uses_exact_verifier()) {\n        verified_ = win_ = counted_routes_ = 0;',
                   '    if (uses_exact_verifier() || profile_qual::allocated(this)) {\n'
                   '        verified_ = win_ = counted_routes_ = 0;')
    text = replace(text, '    if (!uses_exact_verifier() || win_ || pool_ || prepared_decode_ >= 0) return 1;',
                   '''    const bool private_window = profile_qual::allocated(this);
    // The width check below must see existing global backing and GPU/UMA
    // access for every expert. With no pending trades or stage lease, neither
    // run() nor window() may change placement during the paid round.
    if ((!uses_exact_verifier() && !private_window) || win_ || pool_ || prepared_decode_ >= 0 ||
        (private_window && (n_swap_ || expert_epoch_ || decode_stage_ || stage_lent_ || expert_join_layers_ ||
                            prefetch_k_ || cold_skip_.on || swa_ring_rows() < 1023 + opt_.window))) {
        if (private_window) ++profile_qual::declines.geometry;
        return 1;
    }''')
    text = replace(text, '    if (!kv_.empty()) width = std::min(width, kv_rows_ - pos_);',
                   '''    if (!kv_.empty()) width = std::min(width, kv_rows_ - pos_);
    if (private_window && width < 2) ++profile_qual::declines.backing;''')
    text = replace(text, '                if (!l.slot[e] && (l.uma_gu.empty() || !l.uma_gu[e])) return 1;',
                   '''                if (!l.slot[e] && (l.uma_gu.empty() || !l.uma_gu[e])) {
                    if (private_window) ++profile_qual::declines.experts;
                    return 1;
                }''')
    return HEADER + text


def main_overlay(source):
    # Reuse the proposal/recycle/weak-head hooks, without inheriting the
    # diagnostic main's altered startup, request parser, or dropped sessions.
    overlaid = WEAK['main_overlay'](BASE['main_overlay'](source))
    first = '        const auto show = [&](int32_t t) {'
    last = '        r.decode_ms = ms_since(t0);'
    decode = overlaid[overlaid.index('        bool sf_inside_tool = false;'):overlaid.index(last)]
    marker = '        bool sf_inside_tool = false;'
    decode = replace(decode, marker, '''        const bool sf_greedy = !has_vision && !pictures_any && !follow && !look && s.temperature == 0.f &&
            !s.penalty_last_n && s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f;
        const auto sf_mode = sf_greedy ? pq::policy(&engine) : sf::Mode::Stock;
''' + marker)
    decode = replace(decode, '        wh::Scope weak(ids, max_new > 2 && sf::mode() != sf::Mode::Stock);', '''        std::optional<wh::Scope> weak;
        if (pq::allocated(&engine)) pq::declines = {};
        if (max_new > 2 && sf_mode != sf::Mode::Stock && engine.verified_width(2) == 2)
            weak.emplace(ids, true);''')
    decode = replace(decode, '        weak.finish();', '        if (weak) weak->finish();')
    decode = replace(decode, '            const auto sf_mode = sf::mode();\n', '')
    decode = replace(decode, 'sf_inside_tool = sf::tool_span(sf_inside_tool, t);',
                     'if (sf_mode == sf::Mode::Tool) sf_inside_tool = sf::tool_span(sf_inside_tool, t);')
    decode = replace(decode, 'const auto sf_margin = sf::threshold();',
                     'const auto sf_margin = sf_mode == sf::Mode::Stock ? 0.f : sf::threshold();')
    decode = replace(decode, 'max_new - r.produced >= 2 && engine.pos() + 2 <= engine.swa_ring_rows() &&',
                     'max_new - r.produced >= 2 &&')
    decode = replace(decode, '                    sf::PaidRound paid(at, t);',
                     '                    const pq::RoundGuard guard;\n                    sf::PaidRound paid(at, t);')
    decode = replace(decode, 'if (std::getenv("LB_FREE_EXTEND"))', 'if (pq::extend())')
    decode = replace(decode, '            int sf_paid = 0, sf_w2 = 0, sf_resume = 0;',
                     '            int sf_paid = 0, sf_w2 = 0, sf_resume = 0, sf_plain = 0;')
    decode = replace(decode, '                if (use.t == 1) {\n                    engine.eval_decode(t);',
                     '                if (use.t == 1) {\n                    ++sf_plain;\n                    engine.eval_decode(t);')
    decode = replace(decode, '            std::fprintf(stderr, "SPEC_FAST turn',
                     '            if (pq::allocated(&engine)) std::fprintf(stderr, "SPEC_FAST turn')
    decode = replace(decode, 'sf_resume, df_serial - sf_resume,', 'sf_resume, sf_plain,')
    marker = '            if (engine.uses_dflash2())\n                std::fprintf(stderr, "strata-poly: DFlash2 rounds'
    decode = replace(decode, marker, '''            if (pq::allocated(&engine))
                std::fprintf(stderr, "PROFILE_QUAL turn greedy=%d geometry=%d backing_or_context=%d expert_access=%d\\n",
                             sf_greedy, pq::declines.geometry, pq::declines.backing, pq::declines.experts);
''' + marker)
    text = source[:source.index(first)] + decode + source[source.index(last):]
    marker = '    std::unique_ptr<Engine> loaded;\n    try {\n'
    text = replace(text, marker, marker + '''        const auto profile_mode = pq::mode();
        pq::request_w4 = profile_mode != pq::Mode::Off && want_serve && !o.batch && !o.batch_mtp &&
            !o.draft && o.draft_model.empty() && o.dflash2_model.empty() && draft_max < 0 && !lookup &&
            !o.lookup_epoch && o.window <= 1 && o.window >= 0 && o.prompt_batch > 5 && !o.expert_swaps &&
            o.kv_grow && o.max_context >= 1027 &&
            o.layer_split.empty() && !o.dump && o.gpu_experts && !o.vram_pool &&
            !o.cache_bias && !o.tail_skip && !o.skip_weight;
        if (pq::request_w4) (void) pq::kv_floor();
''')
    marker = '        Engine& engine = *loaded;\n'
    text = replace(text, marker, marker + '''        if (profile_mode != pq::Mode::Off)
            std::fprintf(stderr, "PROFILE_QUAL allocated=%d window=%d swa_rows=%lld context=%d kv_grow_requested=%d kv_floor=%d\\n",
                         pq::allocated(&engine), engine.max_window(), (long long) engine.swa_ring_rows(),
                         engine.max_context(), o.kv_grow, pq::allocated(&engine) && o.kv_grow ? pq::kv_floor() : 0);
        if (pq::policy(&engine) != sf::Mode::Stock) {
            (void) sf::threshold();
            if (wh::mode() != wh::Mode::Full) {
                (void) wh::limit();
                (void) wh::load_ranked();
            }
        }
''')
    marker = '            if (failed) return 1;   // step() said ERR: the slots\' sequences are in no known state'
    text = replace(text, marker, '''            if (pq::failed_round) {
                std::fprintf(stderr, "PROFILE_QUAL unsettled verifier: %s\\n", e.what());
                std::puts("FATAL private verifier state may have changed; restart the worker");
                std::fflush(stdout);
                return 1;
            }
''' + marker)
    return HEADER + '#include "weak-head.hpp"\nnamespace sf = strata::poly::spec_fast;\n' \
        'namespace wh = strata::poly::weak_head;\nnamespace pq = strata::poly::profile_qual;\n' + text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('build', type=Path, help='existing built HIP Ninja tree')
    ap.add_argument('output', type=Path, help='new private relink output directory')
    args = ap.parse_args()
    build = BASE['build']
    build.__globals__.update(inkling_overlay=inkling_overlay, engine_overlay=engine_overlay, main_overlay=main_overlay)
    out = args.output.resolve()
    build(args.build.resolve(), out)
    (out / 'spec-fast-worker').rename(out / 'profile-qual-worker')


if __name__ == '__main__':
    main()
