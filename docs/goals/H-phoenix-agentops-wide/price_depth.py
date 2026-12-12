"""Price non-overlapping speculative windows on a committed suffix, not HTTP wall.

Input: JSON map from tape names to one digit per anchor (including the last).
Each digit is consecutive correct depth in [0,3], truncated at the last known ID.
Do not use the labels to select an action except in the oracle calculations.
"""

import argparse
import json
from math import isfinite
from pathlib import Path


def price(hits, ms, extra, widths=None):
    """With no widths, minimize time over *all* suffix partitions, knowing hits."""
    n = len(hits)
    if n == 0 or any(type(h) is not int or not 0 <= h <= min(3, n - i - 1) for i, h in enumerate(hits)):
        raise ValueError('expected one bounded prefix length per anchor')
    if len(ms) != 3 or not all(isfinite(x) and x > 0 for x in ms) or not isfinite(extra) or extra < 0:
        raise ValueError('expected positive W2/3/4 prices and non-negative fallback charge')
    if widths is not None and (len(widths) != n or any(w not in (2, 3, 4) for w in widths)):
        raise ValueError('invalid width policy')
    costs = (ms[0] + extra, ms[1], ms[2])
    suffix = [0.] * (n + 1)
    chosen = [0] * n
    for i in reversed(range(n)):
        choices = (2, 3, 4) if widths is None else (widths[i],)
        suffix[i], chosen[i] = min((costs[w - 2] + suffix[i + min(w, 1 + hits[i])], w) for w in choices)
    windows = [0, 0, 0]
    i = 0
    while i < n:
        w = chosen[i]
        windows[w - 2] += 1
        i += min(w, 1 + hits[i])
    return dict(model_tg_s=round(n * 1000 / suffix[0], 2), windows=windows, ms=round(suffix[0], 2))


def gap_budget(hits, ms):
    """Keep at most floor(n/10) slow windows. Each round delivers one batch.

    This is a suffix, so count the gap from the preceding ID as well. Assume
    W2 is always fast, W3/W4 always slow and deciding before draft is free.
    """
    n = len(hits)
    fast = price(hits, ms, 0, [2] * n)
    if not ms[0] < ms[1] <= ms[2]:
        raise ValueError('expected W2 < W3 <= W4 prices for the gap model')
    # Each tuple records minimum cost, then fewest W4 and W3 to break ties.
    suffix = [(0., 0, 0)] * (n + 1)
    for available in range(n // 10 + 1):
        prev, suffix = suffix, [(0., 0, 0)] * (n + 1)
        for i in reversed(range(n)):
            choices = []
            for w in ((2, 3, 4) if available else (2,)):
                tail = suffix if w == 2 else prev
                cost, w4, w3 = tail[i + min(w, 1 + hits[i])]
                choices.append((ms[w - 2] + cost, w4 + (w == 4), w3 + (w == 3)))
            suffix[i] = min(choices)
    cost, w4, w3 = suffix[0]
    return dict(model_tg_s=round(n * 1000 / cost, 2), w3=w3, w4=w4, w2_only=fast['model_tg_s'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tape', type=Path)
    parser.add_argument('name')
    parser.add_argument('--ms', type=float, required=True, nargs=3, metavar=('W2', 'W3', 'W4'))
    parser.add_argument('--extra', type=float, required=True, help='proposal ms already paid on fallback to W2')
    args = parser.parse_args()
    with args.tape.open(encoding='utf-8') as stream:
        hits = list(map(int, json.load(stream)[args.name]))
    for w in (2, 3, 4):
        print(f'fixed W{w}', price(hits, args.ms, 0, [w] * len(hits)))
    print('oracle before proposal', price(hits, args.ms, 0))
    print('oracle after proposal', price(hits, args.ms, args.extra))
    if args.ms[0] < args.ms[1] <= args.ms[2]:
        print('gap budget, measured hits', gap_budget(hits, args.ms))
        perfect = [min(3, len(hits) - 1 - i) if h else 0 for i, h in enumerate(hits)]
        print('gap budget, perfect after D1', gap_budget(perfect, args.ms))
