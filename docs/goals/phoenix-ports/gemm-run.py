#!/usr/bin/env python3
"""Run the current Phoenix model inside the shared rdna3-loop-behind guard."""

import argparse
import csv
import itertools
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean


def eligible(n_in, n_out, rows, groups):
    return groups == 1 and rows >= 512 and (n_in, n_out) in {(2304, 24), (2304, 32), (2304, 64), (4608, 64)}


def require(pattern, text):
    match = re.search(pattern, text, re.MULTILINE)
    if not match:
        raise ValueError(f'missing result: {pattern}')
    return match.groups()


def profile_summary(directory):
    count, duration = Counter(), Counter()
    for path in directory.rglob('*kernel_trace.csv'):
        with path.open(newline='') as file:
            for row in csv.DictReader(file):
                for name in ('gemm_small_kernel', 'gemm_small_2x2_kernel'):
                    if name in row['Kernel_Name']:
                        count[name] += 1
                        duration[name] += int(row['End_Timestamp']) - int(row['Start_Timestamp'])
    if not count:
        raise ValueError('no small FP32 kernels in rocprofv3 trace')
    for name in sorted(count):
        print(f'{name}: {count[name]} launches, {duration[name] / 1e6:.3f} ms summed GPU time')
    return count


def run(out, model, engine, prompt, outputs, label, mode, trace, integrated):
    command = [str(engine), '--model', model, '--max-context', '200000', '--vram-reserve-mib', '3072',
               '--expert-swaps', '0', '--threads', '8', '--kv', 'q8_0', '--temperature', '0', '--lookup', '0',
               '--tokens', '-', '--no-draft', '--max-new', str(outputs), '--prompt-batch', '2048']
    if trace:
        rocprof = Path(os.environ['POLYSTRATA_HIPCC']).with_name('rocprofv3')
        command = [str(rocprof), '--kernel-trace', '--output-format', 'csv', '--output-directory',
                   str(out / label), '--output-file', 'run', '--', *command]
    env = dict(os.environ, STRATA_TOKEN_TIMING='1', PHOENIX_GEMM_2X2=mode,
               STRATA_HIP_SMALL_GEMM_2X2=str(int(integrated and mode != 'off')))
    with prompt.open() as inp, (out / f'{label}.ids').open('w') as ids, (out / f'{label}.stderr').open('w') as log:
        subprocess.run(command, env=env, stdin=inp, stdout=ids, stderr=log, check=True)
    log = (out / f'{label}.stderr').read_text()
    prefill, decode = require(r'^prompt \d+ tokens ([.\d]+) tok/s, generated \d+ tokens ([.\d]+) tok/s', log)
    ttft, = require(r'^token timing: first ([.\d]+) ms,', log)
    resident, total = require(r'(\d+) of (\d+) routed experts in VRAM', log)
    mapped, = require(r'(\d+)/\d+ uncached experts .* mapped zero-copy', log)
    require(r"the experts' split is frozen", log)
    ids = tuple(map(int, (out / f'{label}.ids').read_text().strip().split(',')))
    placement = (resident, mapped, total)
    print(f'{label}: {prefill} prefill tok/s; {ttft} ms TTFT; {decode} decode tok/s; '
          f'{resident} resident + {mapped} UMA / {total} experts; {len(ids)} output IDs', flush=True)
    if len(ids) != outputs:
        raise ValueError(f'{label}: expected {outputs} output IDs, got {len(ids)}')
    return float(prefill), float(ttft), ids, placement, log


def match(reference, comparison, label):
    for index, (a, b) in enumerate(itertools.zip_longest(reference[2], comparison[2]), 1):
        if a != b:
            raise ValueError(f'{label}: first different greedy ID {index}: {a} -> {b}')
    if reference[3] != comparison[3]:
        raise ValueError(f'{label}: placement counts differ: {reference[3]} vs {comparison[3]}')
    print(f'{label}: {len(reference[2])} identical greedy IDs; same frozen residency counts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('trace', 'verify', 'ab', 'profile'))
    parser.add_argument('engine', type=Path)
    parser.add_argument('prompt', type=Path)
    parser.add_argument('--mode', choices=('all', 'sink', 'kv', 'control'), default='all')
    parser.add_argument('--outputs', type=int, default=32)
    parser.add_argument('--integrated', action='store_true', help='toggle the actual HIP small GEMM switch')
    parser.add_argument('--stock', type=Path, help='unmodified live-build executable for an A/B control witness')
    args = parser.parse_args()
    out = Path(os.environ['out']).resolve()
    model = os.environ['model']
    if args.outputs < 2 or not (out / 'guard' / 'command.log').is_file():
        raise ValueError('run under rdna3-loop-behind/src/run.sh with at least two generated IDs')
    paths = [args.engine, args.prompt] + ([args.stock] if args.stock else [])
    with (out / 'input-sha256').open('w') as file:
        subprocess.run(['sha256sum', *paths], stdout=file, check=True)
    (out / 'model-path').write_text(model + '\n')
    (out / 'setting').write_text(args.mode + '\n')

    def leg(label, mode='off', engine=args.engine):
        return run(out, model, engine, args.prompt, args.outputs, label, mode, args.stage == 'profile', args.integrated)

    if args.stage in ('trace', 'verify'):
        log = leg(args.stage)[4]
        line = 'GEMM_TRACE' if args.stage == 'trace' else 'GEMM_BITS'
        groups = Counter(tuple(map(int, row)) for row in re.findall(rf'^{line} (\d+) (\d+) (\d+) (\d+)$', log, re.M))
        for shape, calls in sorted(groups.items()):
            state = ('eligible' if eligible(*shape) else 'skip') if args.stage == 'trace' else 'equal'
            print(f'{line} {shape}: {calls} calls ({state})')
        if args.stage == 'trace':
            print(f'donor-eligible calls: {sum(count for shape, count in groups.items() if eligible(*shape))}')
        else:
            words = sum(shape[3] * count for shape, count in groups.items())
            if not words:
                raise ValueError('no bit comparisons; candidate did not run')
            print(f'{words} FP32 output words bit-identical against the current kernel')
        return

    a1 = leg('A1')
    b1 = leg('B1', args.mode)
    match(a1, b1, 'B1')
    if args.stage == 'profile':
        stock = profile_summary(out / 'A1')
        candidate = profile_summary(out / 'B1')
        replaced = candidate['gemm_small_2x2_kernel']
        if not replaced or stock['gemm_small_2x2_kernel'] or stock['gemm_small_kernel'] != candidate['gemm_small_kernel'] + replaced:
            raise ValueError('trace did not witness a one-for-one kernel substitution')
        return

    b2 = leg('B2', args.mode)
    a2 = leg('A2')
    for label, result in [('B2', b2), ('A2', a2)]:
        match(a1, result, label)
    if args.stock:
        match(a1, leg('stock', engine=args.stock), 'stock')
    for index, unit in enumerate(('prefill tok/s', 'TTFT ms')):
        a = (a1[index], a2[index])
        b = (b1[index], b2[index])
        print(f'{unit}: {mean(a):.3f} -> {mean(b):.3f}; '
              f'pairs {100 * (b[0] / a[0] - 1):+.2f}% / {100 * (b[1] / a[1] - 1):+.2f}%; '
              f'A/A drift {100 * abs(a[1] - a[0]) / mean(a):.2f}%')


if __name__ == '__main__':
    main()
