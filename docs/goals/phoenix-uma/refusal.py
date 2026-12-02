"""One private worker: fail part of a resize's mapping, recover on the next resize, check teardown."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

elf, model, home = map(Path, sys.argv[1:4]); home.mkdir()
initial = sys.argv[4] if len(sys.argv)>4 else '3474'
marker = home / 'refuse'; lib = Path(__file__).with_name('refusal.so')
env = dict(os.environ, LD_PRELOAD=str(lib), PHOENIX_REFUSE_FILE=str(marker), STRATA_POLY_DIRECT_STAGE='0')
cmd = [elf, '--serve', '--model', model, '--max-context', '8192', '--prompt-batch', '2048',
       '--kv', 'q8_0', '--threads', '8', '--expert-swaps', '0', '--vram-reserve-mib', initial, '--no-draft', '--lookup', '0']
with (home/'stderr').open('w') as err, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, stderr=err, env=env) as proc:
    def request(command, prefix):
        if command:
            print(command, file=proc.stdin, flush=True)
        for line in proc.stdout:
            if line.startswith(prefix): return line.strip()
            if line.startswith(('FATAL', 'ERR')): raise ValueError(line)
        raise ValueError('worker exited')
    try:
        request(None, 'READY'); marker.touch()
        slots = request('VRAM 6800', 'VRAM ')
        def gen(ids): return request(f'GEN 32 temperature=0 top_k=0 seed=17 {ids}', 'DONE ')
        partial = gen('1,2,3'); marker.unlink()
        refill = request('VRAM 3474', 'VRAM ')
        recovery = gen('4,5,6'); proc.stdin.write('QUIT\n'); proc.stdin.close(); assert proc.wait(timeout=45)==0
    finally:
        if proc.poll() is None: proc.kill()
log = (home/'stderr').read_text(); m = re.search(r'test-registry accepted=(\d+) released=(\d+) refused=(\d+) no_address=(\d+)',log)
assert m, log[-1000:]; ac, rel, rf, no = map(int,m.groups()); assert ac == rel and rf and no, m.groups()
if initial != '3474': assert '3072 of 3072 routed experts in VRAM' in log
assert '(some refused)' in log and int(partial.split()[9]) < int(partial.split()[10]), partial
assert int(recovery.split()[9]) == int(recovery.split()[10]), recovery
print(json.dumps(dict(slots=slots,partial=partial,refill=refill,recovery=recovery,handles=ac,refused=rf,no_address=no)))
