"""One restored D2 tape, then real cumulative appends; first output is not in committed KV.

Run inside guard.sh. Keep raw tokens and large traces in the private run directory.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('out', type=Path)
p.add_argument('depth', choices=['64', '128', '198'])
p.add_argument('--widths', default='8,16,17,24,26,29,31,32,33,37,42,50,64,128,256')
p.add_argument('--last-outputs', type=int, default=32)
p.add_argument('--trace', action='store_true')
p.add_argument('--bin')
p.add_argument('--fixed', action='store_true', help='arithmetic witness only, not production placement')
p.add_argument('--save', action='store_true', help='canonical state after the last request, outside timings')
p.add_argument('--memory', action='store_true', help='snapshot worker and host memory after each request (untraced)')
args = p.parse_args()
if args.memory and args.trace:
    p.error('--memory needs the worker PID, not the trace wrapper')
r = Path(os.environ['R']); g = r / 'phoenix-uma-native'
base, folder = {'64': (65536, '64k'), '128': (131072, '128k'), '198': (198000, 'near198k')}[args.depth]
src = g / f'deep-{args.depth}-receipt' / 'A'
ids = [int(x) for x in (src / f'{folder}.ids').read_text().strip().split(',')]
assert len(ids) == base
widths = list(map(int, args.widths.split(',')))
assert min(widths) > 0 and base + sum(widths) + args.last_outputs < 200000
suffix = ids[-sum(widths):]; assert len(suffix) == sum(widths)
args.out.mkdir(); cmd = json.loads(os.environ['PHX_ARGV'])
if '--expert-profile' in cmd:
    i=cmd.index('--expert-profile')+1; original=Path(cmd[i]); private=args.out/'expert-profile'
    if original.is_file(): shutil.copyfile(original,private)
    cmd[i]=str(private.resolve())
if args.bin: cmd[0] = args.bin
if args.fixed: cmd += ['--cpu-share', '0']
if args.trace:
    cmd = [os.environ['rocm'] + '/bin/rocprofv3', '--output-directory', str(args.out/'trace'), '--output-format', 'csv', '--output-file', 'run', '--kernel-trace', '--memory-copy-trace', '--hip-runtime-trace', '--', *cmd]
with (args.out/'stderr').open('w') as err, (args.out/'rows.jsonl').open('w', buffering=1) as log, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1) as proc:
    def send(s):
        proc.stdin.write(s + '\n'); proc.stdin.flush()

    def until(tag):
        tokens, times = [], []
        for line in proc.stdout:
            t = time.monotonic(); row = line.split()
            if not row: continue
            if row[0] in ('ERR', 'SERR', 'FATAL'): raise RuntimeError(line.strip())
            if row[0] == 'T': tokens.append(int(row[1])); times.append(t)
            if row[0] == tag: return row, tokens, times
        raise RuntimeError(f'missing {tag}')

    try:
        until('READY'); send(f'RESTORE {src/folder/"save.sve"}'); row, _, _ = until('RESTORED'); assert int(row[1]) == base, row
        offset = 0
        for i, n in enumerate(widths):
            history = len(ids); ids.extend(suffix[offset:offset+n]); offset += n
            outputs = args.last_outputs if i == len(widths)-1 else 1
            wire = f'GEN {outputs} temperature=0 seed=17 ' + ','.join(map(str, ids))
            t0 = time.monotonic(); send(wire); done, tok, ts = until('DONE')
            assert len(tok) == outputs and int(done[8]) == history and int(done[14]) == n, done
            gaps = [(b-a)*1000 for a,b in zip(ts, ts[1:])]
            log.write(json.dumps(dict(history=history, fresh=n, ids=tok, start=t0, first=ts[0], last=ts[-1],
                        prefill_ms=float(done[3]), ttft_ms=(ts[0]-t0)*1000, decode_ms=float(done[4]),
                        p50_ms=statistics.median(gaps) if gaps else None,
                        p90_ms=sorted(gaps)[math.ceil(.9*len(gaps))-1] if gaps else None))+'\n')
            if args.memory:
                def sample(path, keys):
                    return {k:int(v.split()[0]) for k,v in (line.split(':',1) for line in Path(path).read_text().splitlines())
                            if k in keys}
                stat = Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')',1)[1].split()
                with (args.out/'memory.jsonl').open('a') as mem:
                    mem.write(json.dumps(dict(history=history,host_kib=sample('/proc/meminfo',{'MemAvailable','SwapFree'}),
                                  worker_kib=sample(f'/proc/{proc.pid}/status',{'RssAnon','RssFile','RssShmem','VmRSS','VmHWM'}),
                                  minor_faults=int(stat[7]),major_faults=int(stat[9])))+'\n')
        if args.save:
            send(f'SAVE {(args.out/"tip.sve").resolve()}'); saved, _, _ = until('SAVED')
            assert int(saved[1]) == len(ids) + args.last_outputs - 1, saved
        send('QUIT'); proc.stdin.close(); assert proc.wait(timeout=45) == 0
    finally:
        if proc.poll() is None: proc.terminate()
