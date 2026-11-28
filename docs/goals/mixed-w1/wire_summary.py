"""Compare private bench.py worker outputs. Pass run directories in execution order.

E.g. python docs/goals/mixed-w1/wire_summary.py "$run"/mix-{A,B,C,C2,B2,A2}
This reports arrival gaps, not SSE timings or causal speedup estimates.
"""
import json
import math
from pathlib import Path
import sys


def load(path):
    rows = [json.loads(line) for line in (path / 'metrics.jsonl').read_text().splitlines()]
    if not rows:
        raise ValueError(f'empty run: {path}')
    return rows


def main(paths):
    runs = [load(p) for p in paths]
    print('request\tarm\tIDs\tfirst_diff_0based\tresume\tfresh\tGPU/all*\tTTFT_ms\tmean_gap_ms\tp90_gap_ms\tmax_gap_ms')
    for reference, *others in zip(*runs, strict=True):
        for path, row in zip(paths, (reference, *others), strict=True):
            if (row['name'], row['sha256']) != (reference['name'], reference['sha256']):
                raise ValueError(f'incomparable requests: {path}: {row["name"]}')
            ids, base, times = row['ids'], reference['ids'], row['arrivals_ms']
            if len(ids) != len(times) or not ids:
                raise ValueError(f'incomplete ID timings: {path}: {row["name"]}')
            first = next((i for i, (a, b) in enumerate(zip(ids, base)) if a != b),
                         '-' if len(ids) == len(base) else min(len(ids), len(base)))
            gaps = sorted(b - a for a, b in zip(times, times[1:]))
            summary = ([sum(gaps) / len(gaps), gaps[math.ceil(.9 * len(gaps)) - 1], gaps[-1]]
                       if gaps else [float('nan')] * 3)
            print(row['name'], path.name, len(ids), first, row['resume'], row['fresh'],
                  f'{row["recorded_gpu_rows"]}/{row["recorded_rows"]}',
                  *(f'{t:.3f}' for t in (times[0], *summary)), sep='\t')
    print('* DONE counts include the last prompt forward; equal totals do not prove identical placement.')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(f'usage: {sys.argv[0]} CONTROL_DIR OTHER_DIR ...')
    main([Path(arg) for arg in sys.argv[1:]])
