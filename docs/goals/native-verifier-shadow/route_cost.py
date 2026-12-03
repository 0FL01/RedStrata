"""Compare width, prior kept-row misses and future-route labels on guarded LAB_TRACE receipts."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(root):
    guard = root.parent / ('g-' + root.name) / 'stop-reasons.json'
    if json.loads(guard.read_text()):
        raise ValueError(f'guard stopped {root}')
    request = json.loads((root / 'request.json').read_text())
    prompt = len(request['wire'].rsplit(' ', 1)[-1].split(','))
    routes = defaultdict(list)
    rounds = []
    for line in (root / 'engine.log').open():
        if line.startswith('LAB_VIS '):
            pos, visit, width, host, _, _, _ = map(int, line.split()[1:8])
            entries = [tuple(map(int, x.split(':'))) for x in line.split()[8:]]
            if len(entries) != host:
                raise ValueError('incomplete host route')
            routes[pos - prompt].append((visit, width, entries))
        elif line.startswith('LAB_COST '):
            at, width, keep = map(int, line.split()[1:4])
            rounds.append((at, width, keep, float(line.split()[4])))
    history = None
    rows = []
    for at, width, keep, ms in rounds:
        visits = routes.pop(at)
        if sorted(v for v, _, _ in visits) != list(range(48)) or any(w != width for _, w, _ in visits):
            raise ValueError(f'incomplete visit trace: {root}, {at}')
        host = sum(len(e) for _, _, e in visits)
        unique = sum(len(set(e for _, e in entries)) for _, _, entries in visits)
        multi = sum(sum(len(entries) >= 2 for entries in by_row(records, width)) for _, _, records in visits)
        multi_kept = sum(sum(len(entries) >= 2 for entries in by_row(records, keep)) for _, _, records in visits)
        kept_host = sum(sum(t < keep for t, _ in e) for _, _, e in visits)
        if history is not None:
            rows.append(dict(at=at, width=width, ms=ms, committed=keep, prev_misses=history[0], prev_multi=history[1],
                             host=host, unique=unique, multi=multi))
        history = (kept_host / keep, multi_kept / keep)
    if routes:
        raise ValueError(f'unmatched routes in {root}')
    return request['case'], rows


def by_row(route, kept):
    rows = [[] for _ in range(kept)]
    for t, e in route:
        if t < kept:
            rows[t].append(e)
    return rows


def features(rows, mode):
    x = []
    for r in rows:
        w = r['width']
        f = [1., w, w*w]
        if mode == 'history':
            f.extend((w * r['prev_misses'], w * r['prev_multi']))
        if mode == 'future':
            f.extend(r[k] for k in ('host', 'unique', 'multi'))
        x.append(f)
    return np.array(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths', type=Path, nargs='+')
    ap.add_argument('--serial-root', type=Path, help='also simulate admission against full-serial-CASE at fixed anchors')
    args = ap.parse_args()
    cases = dict(load(path) for path in args.paths)
    if len(cases) < 3:
        raise ValueError('provide at least three independent request traces')
    serial = {}
    if args.serial_root:
        for name in cases:
            serial[name] = {}
            for line in (args.serial_root / f'full-serial-{name}' / 'engine.log').open():
                if line.startswith('LAB_COST '):
                    at, width, kept, target, commit, *_ = line.split()[1:]
                    serial[name][int(at)] = (int(width), int(kept), float(target) + float(commit))
    for name, test in cases.items():
        train = [r for key, rows in cases.items() if key != name for r in rows]
        y = np.array([r['ms'] for r in test])
        costs = dict(case=name, test_rounds=len(test))
        for mode in ('width', 'history', 'future'):
            beta = np.linalg.lstsq(features(train, mode), np.array([r['ms'] for r in train]), rcond=None)[0]
            guess = features(test, mode) @ beta
            delta = guess - y
            costs[mode + '_mae_ms'] = float(np.mean(abs(delta)))
            if not serial or mode == 'future':
                continue  # paid batch routes cannot drive a causal gate
            # Width is known because the donor already proposed the row IDs. The next accepted
            # length is unknown; use only other requests' prefixes and W1 timings as priors.
            sw = [v for k, s in serial.items() if k != name for v in s.values()]
            ms_per_w1 = sum(r[2] for r in sw) / sum(r[1] for r in sw)
            observed = defaultdict(list)
            for r in train:
                observed[r['width']].append(r['committed'])
            verified = ms = w1 = 0
            for r, estimate in zip(test, guess, strict=True):
                width, kept, wall = serial[name][r['at']]
                if (width, kept) != (r['width'], r['committed']):
                    raise ValueError(f'not a matched schedule: {name}')
                # With no width prior, fall back. Do not select using the known kept count.
                samples = observed[width]
                admit = width > 1 and samples and 0 < estimate < ms_per_w1 * np.mean(samples)
                if admit:
                    verified += 1
                w1 += wall
                ms += r['ms'] if admit else wall
            costs[mode + '_sim'] = dict(admitted=verified, target_ms=round(ms, 2), serial_ms=round(w1, 2))
        by_width = {w:[r['ms'] for r in test if r['width'] == w] for w in range(1,9)}
        costs['W4_cheaper_than_W2'] = sum(a < b for a in by_width[4] for b in by_width[2])
        costs['W4_vs_W2_pairs'] = len(by_width[4]) * len(by_width[2])
        print(json.dumps(costs))


if __name__ == '__main__':
    main()
