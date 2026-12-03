"""Run inside ../guard.sh. Keep ID tapes, private profiles and receipts outside Git."""

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

MARK = re.compile(r'(?:turn_at|sys_at|pin|public_end)=\d+')
SAMPLING = {'greedy': 'temperature=0 top_k=0 top_p=1 min_p=0 seed=17',
            'sampled': 'temperature=0.8 top_k=40 top_p=0.95 min_p=0 seed=17'}


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def csv(ids):
    return ','.join(map(str, ids))


def requests(a):
    if a.capture:
        captures = [json.loads(s) for s in a.capture.read_text().splitlines() if s.strip()]
        result = []
        for i, row in enumerate(captures):
            ids, marks = row['prompt'], row.get('marks', '').split()
            n = row['done']['generated']
            if not all(MARK.fullmatch(mark) for mark in marks) or not ids or not n or any(
                    type(t) is not int or t < 0 for t in ids):
                raise ValueError(f'not a completed text GEN in capture line {i + 1}')
            result.append((ids, marks, n))
        if len(result) < 3:
            raise ValueError('use a chronological capture with at least three completed requests')
        return result
    if not (a.prompt and a.restore and 0 < a.prefix < a.limit):
        raise ValueError('price fixture needs --prompt, --restore, --prefix and --limit')
    ids = list(map(int, a.prompt.read_text().strip().split(',')))
    if len(ids) < a.limit or a.outputs < 16:
        raise ValueError('incomplete price fixture')
    return [(ids[:a.limit], [], a.outputs)]


def argv(live, binary, mode, folder, profile_snapshot):
    if mode == 'installed':
        if '--expert-profile' in live:
            raise ValueError('installed arm would write the live expert profile')
        return live.copy()
    cmd = [str(binary)]
    i = 1
    while i < len(live):
        flag = live[i]
        if flag in ('--draft-model', '--dflash2-model', '--lookup-epoch', '--draft-max', '--kv-whole', '--cpu-share'):
            raise ValueError(f'expected native adaptive D2 argv, found {flag}')
        if flag == '--expert-profile':
            path = folder / 'expert-profile'
            if profile_snapshot.exists():
                shutil.copyfile(profile_snapshot, path)
            cmd.extend((flag, str(path)))
            i += 2
        elif flag == '--lookup':
            i += 2
        elif mode != 'bare' and flag == '--window':
            i += 2
        else:
            cmd.append(flag)
            i += 1
    if '--disk-sessions' not in cmd or '--serve' not in cmd:
        raise ValueError('expected D2 --disk-sessions --serve')
    if '--no-draft' not in cmd:
        cmd += ['--no-draft']
    cmd += ['--lookup', '0']
    if mode != 'bare':
        cmd += ['--lookup-epoch', '--window', '4']
    return cmd


def parse(stderr):
    reports = []
    for line in stderr.read_text().splitlines():
        if not line.startswith('P2 '):
            continue
        fields = dict(word.split('=', 1) for word in line.split()[1:] if '=' in word)
        if line == 'P2 request':
            reports.append({'placement': None, 'rounds': {}})
        elif 'hash' in fields:
            if not reports or 'admission' in reports[-1]:
                reports.append({'placement': None, 'rounds': {}})  # initial overlay omitted the request marker
            reports[-1]['placement'] = fields
        elif 'width' in fields:
            if not reports or 'admission' in reports[-1]:
                reports.append({'placement': None, 'rounds': {}})
            w = fields.pop('width')
            reports[-1]['rounds'][w] = {k: (float(v) if k.endswith('_ms') else int(v)) for k, v in fields.items()}
        elif 'eligible' in fields:
            reports[-1]['admission'] = {k: (float(v) if k.endswith('_ms') else int(v)) for k, v in fields.items()}
    return reports


def run(a, mode, tape, live, profile_snapshot, reference):
    folder = a.out / mode
    folder.mkdir()
    cmd = argv(live, a.binary, mode, folder, profile_snapshot)
    env = os.environ.copy()
    env.pop('POLY_P2_MODE', None)
    env.pop('POLY_P2_REFERENCE', None)
    if mode != 'installed':
        env['POLY_P2_MODE'] = mode
    if mode.startswith('price'):
        env['POLY_P2_REFERENCE'] = str(reference)
    if mode not in ('installed', 'bare'):
        env.update(STRATA_RDNA3_EXACT_MULTI='1', STRATA_RDNA3_RAGGED_MOE='1', STRATA_RDNA3_MULTI_QUERY='1')
    write(folder / 'argv.json', cmd)
    stderr = folder / 'stderr'
    records = []
    with stderr.open('w') as err, (folder / 'wire.jsonl').open('w', buffering=1) as log, subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1) as p:
        def send(s):
            p.stdin.write(s + '\n')
            p.stdin.flush()

        def receive(tag):
            times, tokens = [], []
            for line in p.stdout:
                now = time.monotonic()
                fields = line.split()
                if not fields:
                    continue
                if fields[0] in ('ERR', 'SERR', 'FATAL'):
                    raise RuntimeError(f'{mode}: {line.strip()}')
                if fields[0] == 'T':
                    tokens.append(int(fields[1]))
                    times.append(now)
                if fields[0] == tag:
                    return fields, tokens, times
            raise RuntimeError(f'{mode}: worker exited before {tag}; see {stderr}')

        try:
            ready, _, _ = receive('READY')
            write(folder / 'ready.json', ready)
            if a.restore:
                send(f'RESTORE {a.restore}')
                restored, _, _ = receive('RESTORED')
                if int(restored[1]) != a.prefix:
                    raise RuntimeError(f'{mode}: wrong restore: {restored}')
            for ids, marks, n in tape:
                command = f'GEN {n} {SAMPLING[a.sampling]} ' + ' '.join([*marks, csv(ids)])
                start = time.monotonic()
                send(command)
                done, tokens, times = receive('DONE')
                completed = time.monotonic()
                if not tokens or len(tokens) != int(done[1]) or int(done[2]) != len(ids):
                    raise RuntimeError(f'{mode}: incomplete text request: {done}')
                gaps = [(b - a) * 1000 for a, b in zip(times, times[1:])]
                record = dict(ids=tokens, requested=n, prompt=len(ids), finish=done[5], prefill_ms=float(done[3]),
                              decode_ms=float(done[4]), offered=int(done[7]), accepted=int(done[6]), reused=int(done[8]),
                              gpu_routes=int(done[9]), all_routes=int(done[10]), fresh=int(done[14]),
                              ttft_ms=(times[0] - start) * 1000, wall_ms=(completed - start) * 1000,
                              p50_ms=statistics.median(gaps) if gaps else None,
                              p90_ms=sorted(gaps)[math.ceil(.9 * len(gaps)) - 1] if gaps else None)
                log.write(json.dumps(record) + '\n')
                records.append(record)
            send('QUIT')
            p.stdin.close()
            if p.wait(timeout=45):
                raise RuntimeError(f'{mode}: nonzero worker exit')
        finally:
            if p.poll() is None:
                p.terminate()
    if mode != 'installed':
        reports = parse(stderr)
        if len(reports) != len(records) or any(set(r['rounds']) != set('1234') for r in reports):
            raise RuntimeError(f'{mode}: missing placement/round receipts; see {stderr}')
        for row, report in zip(records, reports):
            if bool(report['placement']) != any(w['calls'] for w in report['rounds'].values()):
                raise RuntimeError(f'{mode}: placement observation inconsistent with actual rounds')
            row.update(report)
    write(folder / 'receipt.json', records)
    return records


def difference(a, b):
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return [i, x, y]
    if len(a) != len(b):
        return [min(len(a), len(b)) + 1, 'lengths', [len(a), len(b)]]


def compare(mode, bare, records):
    fields = ('prompt', 'reused', 'fresh', 'gpu_routes', 'all_routes')
    result = []
    for ref, row in zip(bare, records):
        r = {'first_id_difference': difference(ref['ids'], row['ids']),
             'work_difference': {k: (ref[k], row[k]) for k in fields if ref[k] != row[k]}}
        if mode != 'installed':
            r['same_placement'] = ref['placement'] == row['placement']
            r['paid_rounds'] = sum(row['rounds'][w]['calls'] for w in '234')
            r['paid_committed'] = sum(row['rounds'][w]['committed'] for w in '234')
            r['placement_replays'] = sum(row['rounds'][w]['replay'] for w in '234')
        result.append(r)
    return result


def totals(rows):
    metrics = ('wall_ms', 'decode_ms', 'prefill_ms', 'offered', 'accepted')
    result = {k: sum(row[k] for row in rows) for k in metrics}
    result['tokens'] = sum(len(row['ids']) for row in rows)
    if 'rounds' in rows[0]:
        result['rounds'] = {w: {k: sum(row['rounds'][w][k] for row in rows) for k in rows[0]['rounds'][w]}
                            for w in '1234'}
        result['admission'] = {k: sum(row['admission'][k] for row in rows) for k in rows[0]['admission']}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path, help='guard receipt directory')
    p.add_argument('binary', type=Path, help='overlaid strata-poly')
    p.add_argument('--capture', type=Path, help='chronological original native-ids.jsonl; no synthetic repeats')
    p.add_argument('--prompt', type=Path)
    p.add_argument('--restore', type=Path)
    p.add_argument('--prefix', type=int, default=0)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--outputs', type=int, default=96)
    p.add_argument('--sampling', choices=SAMPLING, default='greedy')
    p.add_argument('--widths', choices=('2', '3', '4', '234', '432'), default='234')
    p.add_argument('--installed', action='store_true', help='also run original installed D2')
    p.add_argument('--matched-only', action='store_true', help='diagnostic: price against loaded W1, even if allocation changes bare W1')
    p.add_argument('--adaptive', action='store_true', help='use cost-based W2–W4 consensus instead of the fixed-width natural arms')
    a = p.parse_args()
    if a.adaptive and not a.capture:
        p.error('--adaptive requires --capture')
    a.out, a.binary = a.out.resolve(), a.binary.resolve(strict=True)
    if a.restore:
        a.restore = a.restore.resolve(strict=True)
        if not a.prefix:
            p.error('--restore needs --prefix')
    tape = requests(a)
    live = json.loads(os.environ['PHX_ARGV'])
    snapshot = a.out / 'starting-profile'
    if '--expert-profile' in live:
        profile = Path(live[live.index('--expert-profile') + 1])
        if profile.exists():
            shutil.copyfile(profile, snapshot)
    if a.capture:
        arms = ['adaptive'] if a.adaptive else [f'{src}{w}' for w in a.widths for src in ('local', 'consensus')]
    else:
        arms = [f'price{w}' for w in a.widths]
    reference = a.out / 'w1-reference.ids'
    bare = run(a, 'bare', tape, live, snapshot, reference)
    w1 = run(a, 'w1', tape, live, snapshot, reference)
    results = {'w1': compare('w1', bare, w1)}
    summary = {'bare': totals(bare), 'w1': totals(w1)}
    if a.installed:
        installed = run(a, 'installed', tape, live, snapshot, reference)
        results['installed'] = compare('installed', bare, installed)
        summary['installed'] = totals(installed)
    write(a.out / 'comparison.json', results)
    write(a.out / 'totals.json', summary)

    def equal(rows):
        # W1 credits resident and UMA slots to GPU; commit_routes() credits only resident slots.
        # Preserve both counters in the receipt. Do not equate that accounting delta to CPU work.
        return all(r['first_id_difference'] is None and
                   not (r['work_difference'].keys() - ({'gpu_routes'} if r.get('paid_rounds') else set())) and
                   r.get('same_placement', True) and r.get('placement_replays', 0) == 0 for r in rows)

    control_equal = all(map(equal, results.values()))
    if not control_equal and not a.matched_only:
        raise SystemExit('bare/loaded control mismatch; placement or parity not preserved')
    if not a.capture:
        reference.write_text('\n'.join(map(str, w1[0]['ids'])) + '\n')
    for mode in arms:
        rows = run(a, mode, tape, live, snapshot, reference)
        results[mode] = compare(mode, w1 if a.matched_only else bare, rows)
        paid = sum(r['paid_rounds'] for r in results[mode])
        summary[mode] = totals(rows)
        status = 'paid' if paid else 'no-admission'
        print(f'{a.sampling} {mode}: {paid} paid rounds ({status}); parity+placement={equal(results[mode])}', flush=True)
        write(a.out / 'comparison.json', results)
        write(a.out / 'totals.json', summary)
    qualified = all(equal(results[arm]) for arm in arms) and (a.matched_only or control_equal)
    if not a.capture:
        qualified &= all(sum(r['paid_rounds'] for r in results[arm]) >= 4 for arm in arms)
    if not qualified:
        raise SystemExit('parity, placement or minimum paid rounds failed; see comparison.json')


if __name__ == '__main__':
    main()
