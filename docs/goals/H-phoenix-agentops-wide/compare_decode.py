"""Check paired native GEN traces, then pool physical IDs, windows and delivery gaps.

Each argument is one complete arm (a directory with run.jsonl and engine.log).
Only the declared prefix of warmup requests is excluded from timing, not parity.
Example: python compare_decode.py --warmup 2 pa1 pb1 pb2 pa2 pdefault
"""

import argparse
from collections import defaultdict
import json
from math import ceil, isfinite
from pathlib import Path
import re


def read(root):
    with (root / 'run.jsonl').open(encoding='utf8') as stream:
        calls = [json.loads(line) for line in stream]
    log = (root / 'engine.log').read_text(encoding='utf8')
    windows = list(map(int, re.findall(r'decode timing: (\d+) windows', log)))
    if not calls or len(calls) != len(windows):
        raise ValueError(f'{root}: missing requests or window counts')
    for i, (row, w) in enumerate(zip(calls, windows)):
        ts = row['t_ms']
        if (w <= 0 or not ts or len(ts) != len(row['ids']) or len(ts) != int(row['done'][1]) or
                not isfinite(row['dec_ms']) or row['dec_ms'] <= 0 or not all(map(isfinite, ts)) or
                any(y < x for x, y in zip(ts, ts[1:])) or not 0 <= row['accept'] <= row['offer']):
            raise ValueError(f'{root} request {i}: invalid delivery or window records')
        row['windows'] = w
    return calls


def compare(control, arm, root):
    if len(arm) != len(control):
        raise ValueError(f'{root}: different request count')
    for i, (a, b) in enumerate(zip(control, arm)):
        for field in ('label', 'prompt', 'prompt_sha', 'mode', 'seed', 'read', 'reuse'):
            if a[field] != b[field]:
                raise ValueError(f'{root} request {i}: different {field}')
        x, y = a['ids'], b['ids']
        if x != y:
            first = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            raise ValueError(f'{root} request {i}: first different ID at {first}')
        if a['done'][5] != b['done'][5]:
            raise ValueError(f'{root} request {i}: different finish reason')


def summary(rows):
    gaps = sorted(y - x for r in rows for x, y in zip(r['t_ms'], r['t_ms'][1:]))
    n = sum(len(r['ids']) for r in rows)
    t = sum(r['dec_ms'] for r in rows)
    w = sum(r['windows'] for r in rows)
    return dict(ids=n, tg_s=round(1000 * n / t, 3), decode_ms=round(t, 3), windows=w,
                accepted=sum(r['accept'] for r in rows), offered=sum(r['offer'] for r in rows),
                ids_per_window=round(n / w, 3), ms_per_window=round(t / w, 3),
                gap_p90_ms=round(gaps[ceil(.9 * len(gaps)) - 1], 3) if gaps else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup', type=int, required=True)
    parser.add_argument('arms', nargs='+', type=Path)
    args = parser.parse_args()
    reference = None
    for root in args.arms:
        calls = read(root)
        if reference is None:
            reference = calls
        else:
            compare(reference, calls, root)
        if not 0 <= args.warmup < len(calls):
            parser.error('expected a nonnegative warmup and at least one measured request')
        groups = defaultdict(list)
        for call in calls[args.warmup:]:
            groups[call['mode'], call['prompt'] >= 100000].append(call)
        for (mode, deep), rows in groups.items():
            print(json.dumps(dict(arm=root.name, mode=mode, deep=deep, **summary(rows))))
