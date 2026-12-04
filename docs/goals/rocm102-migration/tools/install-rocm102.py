"""Install the qualified ROCm 10.2 Phoenix worker; roll back to the 7.13 config on any failed check.

install-rocm102.py RUN_DIR BINARY OUT  (RUN_DIR = the Phoenix rocm102-migration run dir with the q1-q4 receipts)
Run inside run_guarded.py while holding the common GPU lock (not inside guard-v2.sh: that restarts the old SHA).
The previous config is kept as OUT/original.json; `rollback-rocm102.sh OUT` restores it.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from urllib.request import Request, urlopen

os.umask(0o077)
run, binary, out = (Path(p).resolve() for p in sys.argv[1:4]); out.mkdir()
load = lambda p: json.loads(p.read_bytes())
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

home = Path.home()
cfg = home/'.config/strata/inkling2-mini/strata-inkling-2-mini.json'; old = load(cfg)
prod713 = '322a08ec5c2d2591b7a97cc51f15e6952a56ece7845c30a0cd2961ad5f0e8c93'
assert sha(Path(old['exe'])) == prod713, 'the installed worker is not the qualified 7.13 baseline'
assert all('rocm713' in d for d in old['lib_dirs'])
flags = {'STRATA_PHOENIX_BF16_EXACT': '1', 'STRATA_PHOENIX_KQ_UNIFORM': '1'}
assert not set(flags) & set(old['env'])
at = old['args'].index('--vram-reserve-mib'); assert old['args'][at + 1] == '3474'

# receipts: equal IDs in every W1 pair, byte-identical SAVE, near-cap IDs equal, client passed in both B arms
for f in ('q1-4k.txt', 'q1-8k.txt', 'q1-64k.txt'):
    rows = (run/'runs'/f).read_text().splitlines()
    assert len({r.split('IDs=')[1].split()[0] for r in rows if 'IDs=' in r}) == 1, f
save = [r.split()[1] for r in (run/'runs/q1-save.txt').read_text().splitlines() if r.startswith('save-')]
assert len(save) == 2 and save[0] == save[1]
nc = [r.split('IDs=')[1].split()[0] for r in (run/'runs/q4.txt').read_text().splitlines() if 'IDs=' in r]
assert len(nc) == 2 and nc[0] == nc[1]
for leg in ('B1', 'B2'):
    app = json.loads((run/'runs/q3b/c'/leg/'workload.jsonl').read_text().splitlines()[-1])
    assert app['passed'] and app['returned'], leg
    maps = (run/'runs/q3b/c'/f'{leg}.maps').read_text()
    assert 'rocm102' in maps and 'rocm713' not in maps, leg

lib102 = home/'ai/agent-frameworks/RedStrata/.venv-rocm102/lib/python3.13/site-packages/_rocm_sdk_devel/lib'
assert (lib102/'libamdhip64.so.7').is_file()
digest = sha(binary)
dst = Path(old['exe']).parent.parent/f'rocm102-{digest[:12]}-gfx1103'/'strata-poly'
dst.parent.mkdir(mode=0o700, exist_ok=True)
if not dst.exists(): shutil.copy2(binary, dst)
assert sha(dst) == digest
args = list(old['args']); args[at + 1] = '3462'   # same expert placement under the 10.2 runtime (+12 MiB)
new = dict(old, exe=str(dst), lib_dirs=[str(lib102)], env=dict(old['env'], **flags), args=args)
backup = out/'original.json'; shutil.copy2(cfg, backup)
tmp = cfg.with_name(cfg.name + '.rocm102-next'); assert not tmp.exists()
base = 'http://127.0.0.1:8080'
R = home/'.cache/opencode-tmp/opencode/polystrata-runs'

def restart():
    subprocess.run(['systemctl', '--user', 'restart', 'strata'], check=True)
    subprocess.run([sys.executable, str(R/'rdna3-uma-recon/ready.py')], check=True)

def interrupt(signum, _frame):
    raise SystemExit(128 + signum)

signal.signal(signal.SIGTERM, interrupt)
signal.signal(signal.SIGHUP, interrupt)
try:
    with tmp.open('x') as stream: stream.write(json.dumps(new, indent=2) + '\n')
    tmp.chmod(cfg.stat().st_mode); tmp.replace(cfg); restart()
    cg = subprocess.check_output(['systemctl', '--user', 'show', '-p', 'ControlGroup', '--value', 'strata'], text=True).strip()
    pids = (Path('/sys/fs/cgroup')/cg.lstrip('/')/'cgroup.procs').read_text().split()
    worker, = (Path('/proc')/p for p in pids if (Path('/proc')/p/'exe').resolve() == dst)
    assert sha(worker/'exe') == digest
    environ = (worker/'environ').read_bytes().split(b'\0')
    assert all(f'{k}={v}'.encode() in environ for k, v in flags.items())
    argv = (worker/'cmdline').read_bytes().split(b'\0'); assert argv[argv.index(b'--vram-reserve-mib') + 1] == b'3462'
    libs = sorted({l.split()[-1] for l in (worker/'maps').read_text().splitlines() if '.so' in l and ('rocm' in l or 'hip' in l)})
    assert any('libamdhip64' in l and 'rocm102' in l for l in libs) and not any('rocm713' in l for l in libs)
    assert json.load(urlopen(base + '/health', timeout=5))['max_context'] == 200000
    body = dict(model='inkling-2-mini', messages=[dict(role='user', content='Capital city of Peru? One word.')],
                reasoning_effort='low', reasoning_budget_tokens=16, temperature=0, max_tokens=128)
    headers = {'Content-Type': 'application/json'}
    if os.getenv('STRATA_API_KEY'): headers['Authorization'] = 'Bearer ' + os.environ['STRATA_API_KEY']
    res = json.load(urlopen(Request(base + '/v1/chat/completions', data=json.dumps(body).encode(), headers=headers), timeout=90))
    answer = res['choices'][0]['message']['content']; assert 'Lima' in answer
    (out/'live.json').write_text(json.dumps(dict(sha256=digest, pid=worker.name, elf=str(dst), lib_dirs=new['lib_dirs'],
                                                 flags=flags, reserve=3462, libs=libs, answer=answer), indent=1) + '\n')
except BaseException:
    shutil.copy2(backup, tmp); tmp.replace(cfg); restart(); raise
