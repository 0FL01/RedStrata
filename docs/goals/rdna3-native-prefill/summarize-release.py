#!/usr/bin/env python3
"""Summarize same-day fresh and restored A/B results from the Phoenix drivers."""

import json
from pathlib import Path
import re
from statistics import mean
import sys


def vram_floor(leg):
    samples = (leg / 'vram.jsonl').read_text().splitlines()
    return min(json.loads(s)['free_mib'] for s in samples)


def cli_run(root, leg):
    stderr = (root / f'{leg}.stderr').read_text()
    resources = (root / f'{leg}.time').read_text()
    result = re.search(r'^prompt (\d+) tokens ([0-9.]+) tok/s, generated (\d+) tokens ([0-9.]+) tok/s', stderr, re.M)
    tokens, prefill, emitted, decode = map(float, result.groups())
    ttft = float(re.search(r'^token timing: first ([0-9.]+) ms', stderr, re.M)[1])
    rss = int(re.search(r'Maximum resident set size \(kbytes\): (\d+)', resources)[1])
    return dict(tokens=int(tokens), emitted=int(emitted), prefill_tps=prefill, decode_tps=decode, ttft_ms=ttft,
                maxrss_kib=rss, min_vram_mib=vram_floor(root / f'{leg}.guard'))


def compare(name, a, b):
    print(name)
    for metric in ('prefill_tps', 'decode_tps', 'ttft_ms', 'maxrss_kib', 'min_vram_mib'):
        left, right = [row[metric] for row in a], [row[metric] for row in b]
        gain = 100 * (mean(right) / mean(left) - 1)
        print(f'  {metric}: {left} -> {right}; {gain:+.3f}%')


def main():
    fresh, long, restored = map(Path, sys.argv[1:])
    for count, root in ((4096, fresh), (8192, fresh), (32768, long)):
        legs = ['1', '2'] if (root / f'{count}-A2.stderr').exists() else ['1']
        a = [cli_run(root, f'{count}-A{i}') for i in legs]
        b = [cli_run(root, f'{count}-B{i}') for i in legs]
        print(f'{count}: outputs A {[r["emitted"] for r in a]}, B {[r["emitted"] for r in b]}')
        compare('Fresh', a, b)
    arms = ('control', 'control2', 'candidate', 'candidate2')
    rows = [json.loads((restored / n / 'result.json').read_text()) | {
        'min_vram_mib': vram_floor(restored / f'{n}.guard')} for n in arms]
    outputs = [len((restored / n / 'ids').read_text().split(',')) for n in arms]
    print(f'Restored tokens {rows[0]["reused"]}, fresh {rows[0]["fresh"]}, outputs {outputs}')
    compare('Restore append', rows[:2], rows[2:])


if __name__ == '__main__':
    main()
