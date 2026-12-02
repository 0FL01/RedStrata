"""Private 64K -> short -> short native requests; report time to first emitted ID including trim."""
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
for arg in ('worker', 'snapshot', 'tape', 'out'): p.add_argument(arg, type=Path)
p.add_argument('--live', action='store_true', help='leave adaptive CPU placement enabled')
a = p.parse_args(); a.out.mkdir()
cfg = json.loads((Path.home()/'.config/strata/inkling2-mini/strata-inkling-2-mini.json').read_text())
env = {**os.environ, **cfg['env']}; env.pop('STRATA_FREEZE_EXPERTS', None)
cmd = [str(a.worker), '--serve', '--model', os.environ['model'], '--max-context', '67584', '--kv', 'q8_0',
       '--prompt-batch', '2048', '--expert-swaps', '0', '--threads', '8', '--vram-reserve-mib', '3474',
       '--disk-sessions', '--conversation-cache-mib', '4096', '--hot-cache', '--conversation-cache-slots', '6',
       '--conversation-cache-l2-mib', '1536', '--conversation-cache-min-free-mib', '6144', '--swa-delta-every', '256', '--prompt-cache', '8']
if not a.live: cmd.extend(['--cpu-share', '0'])
tape = list(map(int,re.findall(r'\d+',a.tape.read_text())))
assert len(tape) >= 63489
report = []
with (a.out/'stderr').open('w') as err, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=err, env=env, text=True, bufsize=1) as proc:
    def request(command, tag):
        start = time.monotonic(); ids = []; ttft = None
        if command: proc.stdin.write(command+'\n'); proc.stdin.flush()
        for line in proc.stdout:
            f = line.split()
            if not f: continue
            if f[0] in ('ERR','FATAL','SERR'): raise RuntimeError(line.strip())
            if f[0]=='T':
                if ttft is None: ttft=(time.monotonic()-start)*1000
                ids.append(int(f[1]))
            if f[0]==tag: return f, ids, ttft
        raise RuntimeError(f'missing {tag}')
    try:
        request(None,'READY')
        restored,_,_=request(f'RESTORE {a.snapshot}','RESTORED'); assert int(restored[1])==63488
        for name, ids in [('long',tape[:63489]), ('short1',tape[5000:5512]), ('short2',tape[7703:8471])]:
            done, actual, ttft=request('GEN 8 temperature=0 top_p=1 top_k=0 min_p=0 seed=17 '+','.join(map(str,ids)), 'DONE')
            assert len(actual)==8 and done[5]=='length'
            report.append(dict(turn=name,ids=actual,reused=int(done[8]),read=int(done[14]),ttft_ms=ttft))
        assert report[0]['reused']==63488 and not any(r['reused'] for r in report[1:])
        proc.stdin.write('QUIT\n'); proc.stdin.close(); assert proc.wait(timeout=45)==0
    finally:
        if proc.poll() is None: proc.terminate()
(a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
print([(r['turn'],round(r['ttft_ms'],2)) for r in report],flush=True)
