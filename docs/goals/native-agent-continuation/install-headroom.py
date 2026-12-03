"""Install the exact qualified Phoenix trim ELF, preserving the deployed min982 and disk namespace.

Run inside run_guarded.py while holding the common GPU lock. The private root must contain the
native, grade and cumulative OpenCode receipts from the same release. Roll back on a failed smoke.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from urllib.request import Request, urlopen

os.umask(0o077)
root,binary,out=map(lambda p:Path(p).resolve(),sys.argv[1:]); out.mkdir()
load=lambda p: json.loads(p.read_bytes())
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

cfg=Path.home()/'.config/strata/inkling2-mini/strata-inkling-2-mini.json'; old=load(cfg)
d2='0984ac4b2a83dd6674c0ccf39cba82aed2d42f8ba110722b7f45f964e93da758'
assert sha(Path(old['exe']))==d2
at=old['args'].index('--conversation-cache-min-tokens'); assert old['args'][at+1]=='982'
flag='STRATA_PHOENIX_TRIM_HEADROOM'; assert flag not in old['env']
native,grade,e2e=(root/f'trim-release-{kind}-01' for kind in ('native','grade','e2e'))
for run in (native,grade,e2e):
    assert load(run/'guard/stop-reasons.json')==[]
    assert (run/'restored.sha').read_text().split()[0]==d2
digest=sha(binary); assert (native/'sha').read_text().split()[0]==digest
assert (native/'attend.log').read_text().splitlines()[-1]=='PASS'
for leg in ('B1','B2'):
    for mib,witness in ((2048,'deferred 6 clean expert trims'),(4096,'deferred 0 clean expert trims')):
        assert witness in (native/str(mib)/leg/'stderr').read_text()
    for depth,task in (('short','billing-repair'),('128','cpp-debug')):
        assert load(grade/f'{leg}-{depth}'/f'{task}.json')['success']
promo_env=dict(old['env'],**{flag:'1'})
tuned=dict(old,exe=str(binary),env=promo_env)
stock=dict(old,args=old['args'][:at]+old['args'][at+2:]); totals={}
for leg in ('A1','B1','B2','A2'):
    d=e2e/'pair'/leg
    b=leg.startswith('B')
    assert load(e2e/'pair'/f'{leg}.cfg')==(tuned if b else stock)
    app=json.loads((d/'workload.jsonl').read_text().splitlines()[-1]); assert app['passed'] and app['returned']
    totals[leg]=sum(x['seconds'] for x in app['results'].values())
    if b:
        info=re.findall(r'STRATA_PHOENIX_TRIM_HEADROOM=1 deferred (\d+) clean expert trims',(d/'engine.log').read_text())
        assert info and int(info[-1])>2, 'must expose trim deferral beyond the two warm-up requests'
assert totals['B1']<totals['A1'] and totals['B2']<totals['A2']

dst=Path(old['exe']).parent.parent/f'trim-{digest[:12]}-gfx1103'/'strata-poly'
dst.parent.mkdir(mode=0o700,exist_ok=True)
if not dst.exists(): shutil.copy2(binary,dst)
assert sha(dst)==digest
backup=out/'original.json'; shutil.copy2(cfg,backup)
tmp=cfg.with_name(cfg.name+'.trim-next'); assert not tmp.exists()
base='http://127.0.0.1:8080'
def restart():
    subprocess.run(['systemctl','--user','restart','strata'],check=True)
    subprocess.run([sys.executable,str(root.parent/'rdna3-uma-recon/ready.py')],check=True)

def interrupt(signum, _frame):
    raise SystemExit(128+signum)

signal.signal(signal.SIGTERM,interrupt)
signal.signal(signal.SIGHUP,interrupt)
try:
    with tmp.open('x') as stream: stream.write(json.dumps(dict(tuned,exe=str(dst)),indent=2)+'\n')
    tmp.chmod(cfg.stat().st_mode); tmp.replace(cfg); restart()
    cg=subprocess.check_output(['systemctl','--user','show','-p','ControlGroup','--value','strata'],text=True).strip()
    pids=(Path('/sys/fs/cgroup')/cg.lstrip('/')/'cgroup.procs').read_text().split()
    worker,=(Path('/proc')/p for p in pids if (Path('/proc')/p/'exe').resolve()==dst)
    assert sha(worker/'exe')==digest and f'{flag}=1'.encode() in (worker/'environ').read_bytes().split(b'\0')
    argv=(worker/'cmdline').read_bytes().split(b'\0'); assert argv[argv.index(b'--conversation-cache-min-tokens')+1]==b'982'
    assert json.load(urlopen(base+'/health',timeout=5))['max_context']==200000
    body=dict(model='inkling-2-mini',messages=[dict(role='user',content='Capital city of Peru? One word.')],reasoning_effort='low',reasoning_budget_tokens=16,temperature=0,max_tokens=128)
    headers={'Content-Type':'application/json'}
    if os.getenv('STRATA_API_KEY'): headers['Authorization']='Bearer '+os.environ['STRATA_API_KEY']
    res=json.load(urlopen(Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers=headers),timeout=90))
    assert 'Lima' in res['choices'][0]['message']['content']
    (out/'live.json').write_text(json.dumps(dict(sha256=digest,pid=worker.name,elf=str(dst),min_tokens=982,context=200000))+'\n')
except BaseException:
    shutil.copy2(backup,tmp); tmp.replace(cfg); restart(); raise
