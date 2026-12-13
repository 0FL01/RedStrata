"""Join Phoenix SPEC traces to physical HTTP output, not API token counts.

One untraced W1 primer per engine call. Never count that ID as a speculative
hit or include its unmeasured cost in the per-width prices. Use compare_http.py
for full timing, grades and ID comparison, including the primers.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from compare_http import load


SPEC = re.compile(r'SPEC p=(\d+) T=(\d+) .*? a=(\d+) prop=([.0-9]+) round=([.0-9]+)')
TOTAL = re.compile(r'strata decode timing: (\d+) windows')


def windows(lines, calls):
    index = 0
    emitted = rounds = 1
    for line in lines:
        event = SPEC.match(line)
        total = TOTAL.match(line)
        if not (event or total):
            continue
        if index >= len(calls):
            raise ValueError('extra engine call')
        call = calls[index]
        if total:
            if rounds != int(total[1]) or emitted != len(call['output']):
                raise ValueError(f'call {index}: window count or delivered length mismatch')
            index += 1
            emitted = rounds = 1
            continue
        p, width, kept = map(int, event.groups()[:3])
        proposal, elapsed = map(float, event.groups()[3:])
        if p != call['n'] - 1 + emitted or not 0 <= kept < width or not 0 <= proposal <= elapsed or elapsed <= 0:
            raise ValueError(f'call {index}, window {rounds}: inconsistent trace')
        yield emitted, width, kept, proposal, elapsed
        emitted += 1 + kept
        rounds += 1
    if index != len(calls):
        raise ValueError('missing engine call or timing summary')


def report(root, split):
    calls = [call for _, segments in load(root).values() for call in segments]
    buckets = defaultdict(list)
    with (root / 'worker.log').open(encoding='utf-8') as stream:
        for offset, width, kept, proposal, elapsed in windows(stream, calls):
            buckets[offset >= split, width].append((kept, proposal, elapsed))
    for (late, width), rows in sorted(buckets.items()):
        n = len(rows)
        hits = [sum(a >= j for a, _, _ in rows) for j in range(1, width)]
        ids = n + sum(hits)
        elapsed = sum(t for _, _, t in rows)
        yield dict(arm=root.name, min_offset=split if late else 0, width=width,
                   reached_then_accepted=[n, *hits], ids=ids, ids_per_window=round(ids / n, 3),
                   proposal_ms=round(sum(p for _, p, _ in rows) / n, 3), round_ms=round(elapsed / n, 3),
                   subset_tg_s=round(ids * 1000 / elapsed, 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', type=Path, nargs='+')
    parser.add_argument('--split', type=int, default=0, help='split by previously emitted IDs in this GEN')
    args = parser.parse_args()
    if args.split < 0:
        parser.error('expected a nonnegative split')
    for arm in args.arms:
        for result in report(arm, args.split):
            print(json.dumps(result))
