#!/usr/bin/env python3
"""Profile a fresh append on a read-only (or reflinked) existing Phoenix SAVE."""

import argparse
import json
from pathlib import Path
import re
import resource
import statistics
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('engine', 'model', 'prompt', 'snapshot', 'out'):
        p.add_argument(k, type=Path)
    p.add_argument('--prefix', type=int, default=63488)
    p.add_argument('--outputs', type=int, default=32)
    p.add_argument('--rocprof', type=Path)
    a = p.parse_args()
    a.out.mkdir()
    tokens = list(map(int, re.findall(r'\d+', a.prompt.read_text())))
    assert 0 < a.prefix < len(tokens)
    profiler = [] if a.rocprof is None else [
        str(a.rocprof), '--output-directory', str(a.out / 'trace'), '--output-format', 'csv',
        '--output-file', 'run', '--kernel-trace', '--memory-copy-trace', '--hip-runtime-trace', '--']
    cmd = profiler + [str(a.engine), '--model', str(a.model), '--serve', '--disk-sessions',
                      '--max-context', str(len(tokens) + 2048), '--kv-whole', '--prompt-batch', '2048',
                      '--vram-reserve-mib', '3072', '--expert-swaps', '0', '--threads', '8', '--kv', 'q8_0',
                      '--temperature', '0', '--lookup', '0', '--conversation-cache-mib', '0', '--no-draft']
    emitted, at = [], []
    with (a.out / 'stderr').open('w') as err, (a.out / 'wire').open('w') as msg, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1) as proc:
        def send(s):
            proc.stdin.write(s + '\n')
            proc.stdin.flush()

        def until(tag):
            for line in proc.stdout:
                now = time.monotonic()
                msg.write(line)
                row = line.split()
                if not row:
                    continue
                if row[0] in ('ERR', 'SERR', 'FATAL'):
                    raise RuntimeError(line.strip())
                if row[0] == 'T':
                    emitted.append(int(row[1]))
                    at.append(now)
                if row[0] == tag:
                    return row
            raise RuntimeError(f'engine exited before {tag}')

        until('READY')
        send(f'RESTORE {a.snapshot}')
        assert int(until('RESTORED')[1]) == a.prefix
        t0 = time.monotonic()
        send(f'GEN {a.outputs} temperature=0 top_p=1 top_k=0 min_p=0 seed=17 ' + ','.join(map(str, tokens)))
        done = until('DONE')
        assert int(done[1]) == len(emitted) and len(emitted) == a.outputs
        assert int(done[8]) == a.prefix
        proc.stdin.close()
        assert proc.wait(timeout=45) == 0
    fresh = len(tokens) - int(done[8])
    gaps = sorted((y-x)*1000 for x, y in zip(at, at[1:]))
    result = dict(reused=int(done[8]), fresh=fresh, prefill_ms=float(done[3]),
                  prefill_tps=1000 * fresh / float(done[3]), ttft_ms=(at[0]-t0)*1000,
                  decode_tps=1000 * len(emitted) / float(done[4]), p50_ms=statistics.median(gaps),
                  p90_ms=gaps[min(len(gaps)-1, int(0.9*len(gaps)))],
                  maxrss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    (a.out / 'ids').write_text(','.join(map(str, emitted)) + '\n')
    (a.out / 'result.json').write_text(json.dumps(result) + '\n')
    print(result, flush=True)


if __name__ == '__main__':
    main()
