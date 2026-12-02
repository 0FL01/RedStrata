#!/usr/bin/env python3
"""Relink a private checkpoint-inventory probe from a pristine Phoenix Release tree."""

import subprocess
import sys
from pathlib import Path

release, out = (Path(s).resolve() for s in sys.argv[1:])
out.mkdir()
source = release / 'source/src/poly'
header = (source / 'conversations.hpp').read_text()


def insert(original, replacement):
    global header
    assert header.count(original) == 1, original
    header = header.replace(original, replacement)


insert('            if (r > at || (r == at && i == cur_)) best = i, at = r, same = c;\n        }\n        ++clock_;\n        if (at == 0) {\n            if (!cur().seq.empty() && !cur().has_vision && park_hot', '''            if (o_.log) {
                const Slot& s = slots_[i];
                std::fprintf(o_.log, "hot-probe: candidate slot=%zu cur=%d n=%lld tip=%lld lcp=%lld reach=%lld global=%lld checkpoints=",
                             i, int(i == cur_), (long long)n, (long long)len(s), (long long)c, (long long)r, (long long)saved(s));
                if constexpr (HasSwaDelta<E>) {
                    for (const ConvSnap& sn : s.snaps)
                        std::fprintf(o_.log, "%lld/%c/%d,", (long long)sn.pos, sn.pinned ? 'p' : sn.is_delta ? 'd' : 'c',
                                     int(swa_covers(sn, e_.swa_history_rows())));
                }
                std::fputc('\\n', o_.log);
            }
            if (r > at || (r == at && i == cur_)) best = i, at = r, same = c;
        }
        if (o_.log) std::fprintf(o_.log, "hot-probe: selected slot=%zu reach=%lld\\n", best, (long long)at);
        ++clock_;
        if (at == 0) {
            if (!cur().seq.empty() && !cur().has_vision && park_hot''')
insert('            const int64_t victim = coarse[drop_of_hot(coarse, pinned_at)];', '''            const int64_t victim = coarse[drop_of_hot(coarse, pinned_at)];
            if (o_.log) std::fprintf(o_.log, "hot-probe: coarse-prune pos=%lld tip=%lld\\n", (long long)victim, (long long)tip);''')
insert('            if (o_.admit && !o_.admit(swa_bytes + conv_bytes)) return false;', '''            if (o_.admit && !o_.admit(swa_bytes + conv_bytes)) {
                if (o_.log) std::fprintf(o_.log, "hot-probe: denied host pos=%lld bytes=%zu\\n", (long long)pos, swa_bytes + conv_bytes);
                return false;
            }''')
insert('                if (covered < live.lo || pos > live.hi || pos - covered > e_.swa_ring_rows()) return false;', '''                if (covered < live.lo || pos > live.hi || pos - covered > e_.swa_ring_rows()) {
                    if (o_.log) std::fprintf(o_.log, "hot-probe: denied coverage pos=%lld covered=%lld live=%lld..%lld\\n",
                                             (long long)pos, (long long)covered, (long long)live.lo, (long long)live.hi);
                    return false;
                }''')
insert('            if (!swa_covers(sn, hist)) return false;\n            insert_snap_hot(target, std::move(sn));', '''            if (!swa_covers(sn, hist)) return false;
            if (o_.log) std::fprintf(o_.log, "hot-probe: capture pos=%lld type=%c bytes=%zu\\n",
                                     (long long)pos, pinned ? 'p' : is_delta ? 'd' : 'c', swa_bytes + conv_bytes);
            insert_snap_hot(target, std::move(sn));''')
(out / 'conversations.hpp').write_text(header)
(out / 'main.cpp').write_bytes((source / 'main.cpp').read_bytes())
subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('relink-probe.py')), str(release / 'build'),
                str(out / 'main.cpp'), str(out / 'strata-poly')], check=True)
