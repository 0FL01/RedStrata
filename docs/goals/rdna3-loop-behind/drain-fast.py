"""Transform generated Inkling fold and eager replay-worker sources, in private."""

import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'fast drain expected one source anchor: {old}')
    return text.replace(old, new)


def inkling_overlay(text):
    include = '#include "runtime.hpp"'
    text = replace_one(text, include, include + '\n#include ' + json.dumps(str(HERE / 'drain-fast.inc')))
    loop = '    for (visit_ = 0; visit_ < kVisits; ++visit_) {\n'
    text = replace_one(text, loop, loop + '''        auto& fd = fast_drain;
        if (visit_ == 0 && fd.phase == FastDrain::replay) {
            if (serial_decode_ || !has_swa_delta() || opt_.kv_grow || fd.stream != st_ || fd.live_conv != state_)
                throw std::logic_error("invalid fast drain replay engine");
            // Same pre-restart stack as normal entry to visit 18. depth_[1]
            // is not read after the restart and is overwritten in physical 6.
            float* dst[] = {r_, prelude_, depth_[0], depth_[2]};
            fd.restore_rows(pos_, n, dst);
            depth_n_ = 3;
            visit_ = kStart + kCore;
        } else if (visit_ == kStart + kCore && fd.phase == FastDrain::capture) {
            if (!serial_decode_ || n != 1 || depth_n_ != 3 || !has_swa_delta() || opt_.kv_grow)
                throw std::logic_error("invalid fast drain capture engine");
            const float* src[] = {r_, prelude_, depth_[0], depth_[2]};
            fd.record(pos_, kWidth, (kStart + kCore) * kConvFloats, st_, state_, src);
        }
''')
    finish = '    // Free after the last ordered reader, before the next batch can grow KV or reconsider expert placement.'
    return replace_one(text, finish, '''    auto& fd = fast_drain;
    // The early K/V suffix was never overwritten: absolute positions do not
    // wrap and replay started at visit 18. Only restore early convolution.
    fd.finish_rows();
''' + finish)


def replay_overlay(text):
    unpublished = '                    if (!drain) { kept.read(&t, 1); kept.on_decode_commit(); }'
    if text.count(unpublished) != 1:
        raise ValueError('fast drain requires eager replay to withhold folded decode rows')
    include = '#include "engine.hpp"'
    text = replace_one(text, include, include + '''
namespace strata::poly {
bool lb_drain_fast_enabled();
bool lb_drain_fast_begin(int64_t, int64_t, int64_t);
void lb_drain_fast_rewind(int64_t);
void lb_drain_fast_end(int64_t);
}''')
    loaded = '    std::unique_ptr<Engine> loaded;\n    try {\n'
    text = replace_one(text, loaded, loaded + '''        if (strata::poly::lb_drain_fast_enabled() && o.kv_grow)
            throw std::invalid_argument("fast drain requires --kv-whole");
''')
    boundary = '        if (drain) { boundary.resize(engine.state_bytes()); engine.save_state(boundary.data()); }'
    text = replace_one(text, boundary, boundary + '''
        const bool fast = drain && strata::poly::lb_drain_fast_enabled() &&
            strata::poly::lb_drain_fast_begin(n, max_new - 1, engine.swa_ring_rows());''')
    rewind = '            engine.load_state(boundary.data(),n);'
    text = replace_one(text, rewind, '            if (fast) strata::poly::lb_drain_fast_rewind(tip);\n' + rewind)
    record = '                kept.read(history.data()+at,m); at+=m; kept.on_decode_commit();'
    text = replace_one(text, record, '''                if (!fast) { kept.read(history.data()+at,m); kept.on_decode_commit(); }
                at+=m;''')
    finish = '            engine.end_read(); std::fprintf(stderr,"DRAIN rows=%lld ms=%.2f\\n", (long long)(tip-n),ms_since(dt));'
    text = replace_one(text, finish, '''            if (fast) {
                strata::poly::lb_drain_fast_end(engine.pos());
                kept.read(history.data()+n,tip-n);
                kept.on_decode_commit();
            }
''' + finish)
    decode_end = '        r.decode_ms = ms_since(t0);'
    return replace_one(text, decode_end, '''        if (fast && engine.pos() == n) strata::poly::lb_drain_fast_end(n);
''' + decode_end)


if __name__ == '__main__':
    inkling, replay, output = (Path(arg) for arg in sys.argv[1:])
    output.mkdir()
    (output / inkling.name).write_text(inkling_overlay(inkling.read_text()))
    (output / replay.name).write_text(replay_overlay(replay.read_text()))
