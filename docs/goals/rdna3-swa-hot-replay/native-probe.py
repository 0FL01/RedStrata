#!/usr/bin/env python3
"""Guarded native GEN and canonical state checks; run one engine per leg."""

import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time


def metrics(pid):
    root = Path('/proc') / str(pid)
    result = {'t': time.monotonic()}
    for fn, fields in [('/proc/meminfo', 'MemTotal MemAvailable Cached Shmem Dirty Writeback SwapFree'),
                       (root / 'status', 'VmRSS RssAnon RssFile RssShmem VmSwap VmPin'),
                       (root / 'io', 'read_bytes write_bytes rchar wchar')]:
        for line in Path(fn).read_text().splitlines():
            key, _, val = line.partition(':')
            if key in fields.split():
                result[key] = int(val.split()[0])
    stat = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    result['minor_faults'], result['major_faults'] = int(stat[7]), int(stat[9])
    clients = {}
    for fd in (root / 'fdinfo').iterdir():
        try:
            rows = dict(line.split(':', 1) for line in fd.read_text().splitlines() if ':' in line)
        except FileNotFoundError:
            continue
        if rows.get('drm-driver', '').strip() != 'amdgpu' or 'drm-client-id' not in rows:
            continue
        key = (rows.get('drm-pdev'), rows['drm-client-id'])
        clients[key] = {k: v.strip() for k, v in rows.items()
                        if k.startswith(('drm-memory-', 'drm-resident-', 'drm-shared-'))}
    result['drm'] = list(clients.values())
    stats = {}
    for pci in {p.strip() for p, _ in clients if p}:
        device = Path('/sys/bus/pci/devices') / pci
        stats[pci] = {k: int((device / f'mem_info_{k}').read_text())
                      for k in ('vram_used', 'vram_total', 'gtt_used', 'gtt_total')
                      if (device / f'mem_info_{k}').is_file()}
    result['card_bytes'] = stats
    system_pressure = Path('/proc/pressure/memory')
    if system_pressure.is_file():
        result['memory_psi'] = system_pressure.read_text().splitlines()
    result['swap_pages'] = {key: int(value) for key, value in map(str.split, Path('/proc/vmstat').read_text().splitlines())
                            if key in ('pswpin', 'pswpout')}
    group = next((line[3:] for line in (root / 'cgroup').read_text().splitlines() if line.startswith('0::')), None)
    if group is not None:
        path = Path('/sys/fs/cgroup') / group.lstrip('/')
        result['cgroup_memory'] = {field: (path / f'memory.{field}').read_text().splitlines()
                                   for field in ('current', 'high', 'max', 'events', 'pressure')
                                   if (path / f'memory.{field}').is_file()}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('engine', 'model', 'prompt', 'out'):
        p.add_argument(key, type=Path)
    p.add_argument('--restore', type=Path)
    p.add_argument('--prefix', type=int)
    p.add_argument('--context', type=int, default=200000, help='must match the SAVE geometry')
    p.add_argument('--outputs', type=int, default=64)
    p.add_argument('--limit', type=int)
    p.add_argument('--resave', action='store_true')
    p.add_argument('--save', action='store_true')
    p.add_argument('--branch', action='store_true')
    p.add_argument('--park-cycle', action='store_true', help='two short turns, then return to the committed tip')
    p.add_argument('--sample-ms', type=int, default=0)
    p.add_argument('--rocprof', type=Path)
    p.add_argument('--engine-extra', nargs=argparse.REMAINDER, default=[])
    a = p.parse_args()
    a.out.mkdir()
    ids = list(map(int, re.findall(r'\d+', a.prompt.read_text())))[:a.limit]
    cmd = [str(a.engine), '--model', str(a.model), '--serve', '--disk-sessions', '--max-context', str(a.context),
           '--prompt-batch', '2048', '--vram-reserve-mib', '3072', '--expert-swaps', '0', '--threads', '8',
           '--kv', 'q8_0', '--temperature', '0', '--lookup', '0', '--conversation-cache-mib', '0',
           '--no-draft', *a.engine_extra]
    if a.rocprof:
        # rocprofv3 execs the target. Refuse to take memory receipts for a wrapper instead of the worker.
        cmd = [str(a.rocprof), '--output-directory', str(a.out / 'trace'), '--output-format', 'csv',
               '--output-file', 'run', '--kernel-trace', '--memory-copy-trace', '--hip-runtime-trace', '--'] + cmd
    result = {}
    (a.out / 'argv.json').write_text(json.dumps(cmd) + '\n')
    with (a.out / 'stderr').open('w') as err, (a.out / 'wire').open('w') as wire, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1) as proc:
        stop = threading.Event()
        samples = []

        def sample():
            while not stop.wait(a.sample_ms / 1000):
                try:
                    samples.append(metrics(proc.pid))
                except FileNotFoundError:
                    return

        def send(s):
            proc.stdin.write(s + '\n')
            proc.stdin.flush()

        info = {}

        def until(tag):
            emitted, times = [], []
            for line in proc.stdout:
                now = time.monotonic()
                wire.write(line)
                row = line.split()
                if not row:
                    continue
                if row[0] in ('ERR', 'SERR', 'FATAL'):
                    raise RuntimeError(line.strip())
                if row[0] in ('SWAIT', 'SESSION'):
                    phases.append([now, *row])
                if row[0] == 'INFO':
                    info.update(s.split('=', 1) for s in row[1:] if '=' in s)
                if row[0] == 'T':
                    emitted.append(int(row[1]))
                    times.append(now)
                if row[0] == tag:
                    return row, emitted, times
            raise RuntimeError(f'engine exited before {tag}')

        def checkpoint(name, command, path, expected=None):
            phases.clear()
            before = metrics(proc.pid)
            send(f'{command} {path}')
            row, _, _ = until('RESTORED' if command == 'RESTORE' else 'SAVED')
            pos = int(row[1])
            assert expected is None or expected == pos, (expected, row)
            after = metrics(proc.pid)
            result[name] = dict(pos=pos, bytes=int(row[2]), engine_ms=float(row[3]),
                                observed_ms=(after['t'] - before['t']) * 1000,
                                before=before, after=after,
                                phases=[[1000 * (when - before['t']), *event] for when, *event in phases])
            return pos

        def generate(name, tape, outputs, turn=None):
            settings = '' if turn is None else f'turn_at={turn} '
            t0 = time.monotonic()
            send(f'GEN {outputs} temperature=0 top_p=1 top_k=0 min_p=0 seed=17 {settings}' +
                 ','.join(map(str, tape)))
            done, actual, times = until('DONE')
            assert len(actual) == int(done[1]) == outputs and done[5] == 'length', done
            assert len(tape) == int(done[2]), done
            gaps = [(y-x)*1000 for x, y in zip(times, times[1:])]
            result[name] = dict(requested=outputs, outputs=len(actual), finish=done[5],
                                accepted=int(done[6]), offered=int(done[7]), reused=int(done[8]),
                                expert_hits=int(done[9]), expert_lookups=int(done[10]), fresh=int(done[14]),
                                prefill_ms=float(done[3]), decode_ms=float(done[4]), ttft_ms=(times[0]-t0)*1000,
                                decode_p50_ms=statistics.median(gaps) if gaps else None,
                                wire_decode_tps=(len(actual)-1)/(times[-1]-times[0]) if gaps else None,
                                end=metrics(proc.pid))
            (a.out / f'{name}.ids').write_text(','.join(map(str, actual)) + '\n')
            return actual

        sampler = None
        phases = []
        try:
            until('READY')
            assert (Path('/proc') / str(proc.pid) / 'exe').resolve() == a.engine.resolve()
            result['ready'] = metrics(proc.pid)
            result['info'] = info
            if a.sample_ms > 0:
                sampler = threading.Thread(target=sample, daemon=True)
                sampler.start()
            if a.restore:
                checkpoint('restore', 'RESTORE', a.restore, a.prefix)
                if a.resave:
                    checkpoint('resave', 'SAVE', a.out / 'resave.sve', a.prefix)
            if a.outputs:
                turn = len(ids) - 96 if a.branch else None
                actual = generate('gen', ids, a.outputs, turn)
                if a.restore:
                    assert result['gen']['reused'] == a.prefix, result['gen']
                if a.save:
                    checkpoint('save', 'SAVE', a.out / 'save.sve', len(ids) + len(actual) - 1)
                if a.branch:
                    i = len(ids) - 64
                    new_id = next(x for x in ids if x != ids[i])
                    branched = generate('branch', ids[:i] + [new_id] + ids[i + 1:], a.outputs, turn)
                    assert result['branch']['reused'] == turn, result['branch']
                    if a.save:
                        checkpoint('save_branch', 'SAVE', a.out / 'branch.sve', len(ids) + len(branched) - 1)
                if a.park_cycle:
                    # The unrelated 512/768-row prompts are below park_min, so only A needs a parked slot.
                    assert len(ids) >= 4096
                    beginnings = {ids[0]}
                    for index, n in enumerate((512, 768), 1):
                        short = ids[-2*n:-n]
                        if short[0] in beginnings:
                            short[0] = next(x for x in short if x not in beginnings)
                        beginnings.add(short[0])
                        generate(f'short{index}', short, 1)
                        assert result[f'short{index}']['reused'] == 0
                    returned = ids + actual + ids[-16:]
                    back = generate('return', returned, a.outputs)
                    assert result['return']['reused'] == len(ids) + len(actual) - 1, result['return']
                    if a.save:
                        checkpoint('save_return', 'SAVE', a.out / 'return.sve', len(returned) + len(back) - 1)
            send('QUIT')
            proc.stdin.close()
            assert proc.wait(timeout=45) == 0
        finally:
            stop.set()
            if sampler is not None:
                sampler.join()
                (a.out / 'samples.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in samples))
            (a.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            if proc.poll() is None:
                proc.terminate()


if __name__ == '__main__':
    main()
