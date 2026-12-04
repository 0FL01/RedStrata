"""Install the qualified ROCm 10.2 worker on phoenix-nxm; roll back to the 7.13 config on any failed check.

install-rocm102.py RUN_DIR OUT  (RUN_DIR = the Phoenix rocm102-migration run dir: release-manifest.json, r1/q3b receipts)
The ELF, lib_dirs, env and args come from the release manifest, and the ELF must have the qualified SHA below.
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
run, out = (Path(p).resolve() for p in sys.argv[1:3]); out.mkdir()
RELEASE = 'c95ed25b4d4480489496c5e1a073715b2ec664fb10de06147681598eba664489'
PROD713 = '322a08ec5c2d2591b7a97cc51f15e6952a56ece7845c30a0cd2961ad5f0e8c93'
load = lambda p: json.loads(p.read_bytes())
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

home = Path.home()
cfg = home/'.config/strata/inkling2-mini/strata-inkling-2-mini.json'; old = load(cfg)
assert sha(Path(old['exe'])) == PROD713, 'the installed worker is not the qualified 7.13 baseline'
assert all('rocm713' in d for d in old['lib_dirs'])
flags = {'STRATA_PHOENIX_BF16_EXACT': '1', 'STRATA_PHOENIX_KQ_UNIFORM': '1'}
assert not set(flags) & set(old['env']) and 'STRATA_PHOENIX_SLOTS2' not in old['env']
at = old['args'].index('--vram-reserve-mib'); assert old['args'][at + 1] == '3474'
assert Path('/sys/firmware/acpi/platform_profile').read_text().strip() == 'low-power'

man = load(run/'release-manifest.json')
assert man['elf']['sha256'] == RELEASE
binary = Path(man['elf']['path'])
assert sha(binary) == RELEASE, 'the release ELF is not the qualified artifact'

# Receipts of this exact ELF (SHA per leg): complete ABBA at 4K and 64K, equal IDs and placement, one SDK per arm,
# byte-identical canonical SAVE; the real OpenCode client passed in both candidate arms with 10.2-only workers.
for f in ('r1-4k.txt', 'r1-64k.txt'):
    rows = [r for r in (run/'runs'/f).read_text().splitlines() if 'IDs=' in r]
    assert [r.split()[0] for r in rows] == ['A1', 'B1', 'B2', 'A2'], f
    assert len({r.split('IDs=')[1].split()[0] for r in rows}) == 1, f
    assert len({r.split(' | ')[2] for r in rows}) == 1 and all('of 3072' in r.split(' | ')[2] for r in rows), f
    for r in rows:
        b = r.startswith('B')
        assert r.split('libs=')[1].split()[0] == ('rocm102,' if b else 'rocm713,'), (f, r)
        assert r.split('bin=')[1].strip() == (RELEASE if b else PROD713)[:16], (f, r)
save = [r.split() for r in (run/'runs/r1-save.txt').read_text().splitlines() if r.startswith('save-')]
assert len(save) == 2 and save[0][1] == save[1][1]
assert save[0][-1] == 'bin=' + PROD713[:16] and save[1][-1] == 'bin=' + RELEASE[:16]
for leg in ('B1', 'B2'):
    app = json.loads((run/'runs/q3b/c'/leg/'workload.jsonl').read_text().splitlines()[-1])
    assert app['passed'] and app['returned'], leg
    maps = (run/'runs/q3b/c'/f'{leg}.maps').read_text()
    assert 'rocm102' in maps and 'rocm713' not in maps, leg

lib102 = Path(man['runtime']['lib_dirs'][0]); assert (lib102/'libamdhip64.so.7').is_file()
args = list(old['args']); args[at + 1] = '3462'   # same expert placement under the 10.2 runtime (+12 MiB)
new = dict(old, exe=str(binary), lib_dirs=[str(lib102)], env=dict(old['env'], **flags), args=args)
assert new['env'] == man['runtime']['env'] and new['args'] == man['runtime']['args'], 'config differs from the manifest'
assert new['lib_dirs'] == man['runtime']['lib_dirs'] and args[args.index('--max-context') + 1] == '200000'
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
    worker, = (Path('/proc')/p for p in pids if (Path('/proc')/p/'exe').resolve() == binary)
    assert sha(worker/'exe') == RELEASE
    environ = (worker/'environ').read_bytes().split(b'\0')
    assert all(f'{k}={v}'.encode() in environ for k, v in flags.items())
    assert not any(e.startswith(b'STRATA_PHOENIX_SLOTS2=') for e in environ)
    argv = (worker/'cmdline').read_bytes().split(b'\0')
    assert argv[argv.index(b'--vram-reserve-mib') + 1] == b'3462' and argv[argv.index(b'--max-context') + 1] == b'200000'
    libs = sorted({l.split()[-1] for l in (worker/'maps').read_text().splitlines()
                   if '.so' in l and any(k in l for k in ('rocm', 'hip', 'hsa', 'amd_comgr'))})
    assert any('libamdhip64' in l and 'rocm102' in l for l in libs) and not any('rocm713' in l for l in libs)
    assert json.load(urlopen(base + '/health', timeout=5))['max_context'] == 200000
    body = dict(model='inkling-2-mini', messages=[dict(role='user', content='Capital city of Peru? One word.')],
                reasoning_effort='low', reasoning_budget_tokens=16, temperature=0, max_tokens=128)
    headers = {'Content-Type': 'application/json'}
    if os.getenv('STRATA_API_KEY'): headers['Authorization'] = 'Bearer ' + os.environ['STRATA_API_KEY']
    res = json.load(urlopen(Request(base + '/v1/chat/completions', data=json.dumps(body).encode(), headers=headers), timeout=90))
    answer = res['choices'][0]['message']['content']; assert 'Lima' in answer
    (out/'live.json').write_text(json.dumps(dict(sha256=RELEASE, pid=worker.name, elf=str(binary), lib_dirs=new['lib_dirs'],
                                                 flags=flags, reserve=3462, libs=libs, answer=answer), indent=1) + '\n')
except BaseException:
    shutil.copy2(backup, tmp); tmp.replace(cfg); restart(); raise
