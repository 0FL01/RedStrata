"""Compare cold ordinary GEN turns on the private W4 worker."""

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path


ARMS = {'stock': ('stock', 3), 'resume': ('all', 1e30), 'all': ('all', 3),
        'all0': ('all', 0), 'tool': ('tool', 3)}


def read_frame(worker):
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f'worker closed stdout (exit={worker.poll()})')
    frame = line.split()
    if not frame or frame[0] in ('ERR', 'FATAL'):
        raise RuntimeError(f'unexpected worker frame: {line.rstrip()}')
    return frame


def turn(worker, prompt, cap):
    sampling = 'temperature=0 top_p=1 top_k=0 min_p=0'
    worker.stdin.write(f'GEN {cap} {sampling} {",".join(map(str, prompt))}\n')
    worker.stdin.flush()
    tokens = []
    saw_resume = False
    while True:
        frame = read_frame(worker)
        if frame == ['RESUME', '0'] and not saw_resume:
            saw_resume = True
        elif frame[0] == 'PP' and saw_resume:
            continue
        elif frame[0] == 'T' and len(frame) == 2 and saw_resume:
            tokens.append(int(frame[1]))
        elif frame[0] == 'DONE' and len(frame) >= 9 and saw_resume:
            produced, given = map(int, frame[1:3])
            accepted, offered, reused = map(int, frame[6:9])
            if not (produced == len(tokens) <= cap and given == len(prompt) and reused == 0):
                raise RuntimeError(f'invalid cold GEN summary: {frame}')
            return dict(tokens=tokens, finish=frame[5], prompt_ms=float(frame[3]), decode_ms=float(frame[4]),
                        accepted=accepted, offered=offered)
        else:
            raise RuntimeError(f'unexpected worker frame: {frame}')


def run_arm(args, arm, prompts):
    mode, threshold = ARMS[arm]
    if arm in ('all', 'tool'):
        threshold = args.margin
    cmd = [str(args.worker.resolve()), '--model', str(args.model.resolve()), '--kv', 'q8_0', '--serve',
           '--window', '4', '--lookup', '0', '--no-draft', '--temperature', '0', '--eos-ids', '200006',
           '--max-context', '2048', '--prompt-batch', '256', '--vram-reserve-mib', str(args.reserve_mib),
           '--expert-swaps', '0', '--cpu-share', '0', '--threads', '8', '--kv-whole']
    env = dict(os.environ, STRATA_RDNA3_UMA_EXPERTS='1', STRATA_INKLING_COLD_SKIP='0',
               SPEC_FAST_MODE=mode, SPEC_FAST_MARGIN=str(threshold))
    stderr = args.output / f'{arm}.stderr'
    with stderr.open('x') as log:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                              text=True, env=env) as worker:
            try:
                ready = read_frame(worker)
                while ready[0] == 'INFO':
                    ready = read_frame(worker)
                if ready != ['READY', '2048', 'stop']:
                    raise RuntimeError(f'unexpected startup frame: {ready}')
                turns = [turn(worker, ids, args.max_new) for ids in prompts]
                worker.stdin.write('QUIT\n')
                worker.stdin.flush()
                worker.stdin.close()  # release the protocol reader blocked on the next line
                if worker.wait(timeout=90):
                    raise RuntimeError(f'{arm} worker exited {worker.returncode}')
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()
    log = stderr.read_text()
    placements = set(re.findall(r'^LB placement=([0-9a-f]{16})$', log, re.M))
    counts = re.findall(r'^SPEC_FAST turn (.*)$', log, re.M)
    if len(placements) != 1 or len(counts) != len(turns):
        raise RuntimeError(f'{arm}: missing private placement/turn evidence: {stderr}')
    for row, text in zip(turns, counts):
        counters = dict(field.split('=', 1) for field in text.split())
        paid, w2, resume, plain, accepted = (int(counters[name]) for name in ('paid', 'w2', 'resume', 'plain', 'accepted'))
        if (min(paid, w2, resume, plain, accepted) < 0 or paid != w2 + resume or
                accepted != row['accepted'] or w2 != row['offered'] or accepted > w2 or
                (arm == 'stock' and paid) or (arm == 'resume' and w2)):
            raise RuntimeError(f'{arm}: inconsistent decode counters: {text}')
        row['work'] = {name: float(value) if name.endswith('_ms') else int(value) for name, value in counters.items()}
    return dict(mode=mode, margin=threshold, placement=placements.pop(), turns=turns)


def compare(stock, other):
    for row, candidate in zip(stock['turns'], other['turns']):
        a, b = row['tokens'], candidate['tokens']
        mismatch = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
        candidate['matches_stock'] = (a == b and row['finish'] == candidate['finish'])
        if a != b:
            candidate['first_difference'] = dict(index=mismatch, stock=a[mismatch:mismatch + 1],
                                                 candidate=b[mismatch:mismatch + 1])
        if row['finish'] != candidate['finish']:
            candidate['stock_finish'] = row['finish']
    return stock['placement'] == other['placement'] and all(row['matches_stock'] for row in other['turns'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('worker', type=Path)
    ap.add_argument('model', type=Path)
    ap.add_argument('output', type=Path, help='new output directory')
    ap.add_argument('inputs', type=Path, nargs='+', help='whitespace-separated prompt token files')
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=['stock', 'resume', 'all'])
    ap.add_argument('--max-new', type=int, default=64)
    ap.add_argument('--margin', type=float, default=3)
    ap.add_argument('--reserve-mib', type=int, default=3474)
    args = ap.parse_args()
    if args.arms[0] != 'stock' or len(set(args.arms)) != len(args.arms):
        ap.error('arms must start with stock and be unique')
    if args.max_new < 3 or args.reserve_mib < 0:
        ap.error('max-new must be at least 3 and reserve-mib nonnegative')
    if not math.isfinite(args.margin) or args.margin < 0:
        ap.error('margin must be finite and nonnegative')
    prompts = [[int(token) for token in path.read_text().split()] for path in args.inputs]
    if any(not ids or len(ids) + args.max_new > 2048 or any(not 0 <= t < 200058 for t in ids) for ids in prompts):
        ap.error('expected nonempty Inkling token IDs and prompt plus max-new within 2048')
    args.output.mkdir()
    report = dict(inputs=[str(path) for path in args.inputs], max_new=args.max_new, arms={})
    passed = True
    for arm in args.arms:
        try:
            result = run_arm(args, arm, prompts)
        except RuntimeError as err:
            raise SystemExit(f'{arm}: {err}; see {args.output / (arm + ".stderr")}') from err
        report['arms'][arm] = result
        exact = compare(report['arms']['stock'], result)
        totals = {key: sum(row['work'][key] for row in result['turns']) for key in ('paid', 'resume', 'w2', 'accepted')}
        ms = sum(row['decode_ms'] for row in result['turns'])
        print(f'{arm}: same placement/tokens/finish={exact}; {ms:.1f} decode ms; {totals}', flush=True)
        passed &= exact and (arm != 'resume' or totals['resume'] > 0) and (arm != 'all0' or totals['w2'] > 0)
    (args.output / 'parity.json').write_text(json.dumps(report, indent=2) + '\n')
    if not passed:
        raise SystemExit('parity, placement or forced branch check failed')


if __name__ == '__main__':
    main()
