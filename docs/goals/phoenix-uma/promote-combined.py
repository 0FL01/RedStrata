"""One-host promotion from verified D2; deploy.sh holds the GPU lock and restores original.json on failure."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

g, elf, out = map(Path, sys.argv[1:]); r = g.parent
cfg = Path.home()/'.config/strata/inkling2-mini/strata-inkling-2-mini.json'
load = lambda p: json.loads(p.read_bytes())
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

c = load(cfg); old = Path(c['exe']); digest = sha(elf)
regression = g/'installed-128-reverse-02'
if regression.exists() and digest == (regression/'binaries.sha').read_text().splitlines()[1].split()[0]:
    assert all(t['success'] for t in load(regression/'Helastic/receipts.json')), 'rejected at 128K; leave the combined profile opt-in'
assert sha(old) == '0984ac4b2a83dd6674c0ccf39cba82aed2d42f8ba110722b7f45f964e93da758'
assert c == load(old.with_name('profile.json')) and '--cpu-share' not in c['args']
for name, mode in [('elastic-live-03','grant'),('elastic-live-idle-04','grant'),('elastic-live-floor-03','zero')]:
    run = g/name
    assert (run/'binaries.sha').read_text().splitlines()[1].split()[0] == digest
    subprocess.run([sys.executable,g/'park-check.py',run,mode],check=True)
run = g/'elastic-deep-grades-03'
assert (run/'binaries.sha').read_text().splitlines()[1].split()[0] == digest
assert load(run/'Helastic.guard/stop-reasons.json') == []
grades = load(run/'Helastic/receipts.json'); assert len(grades)==2 and all(x['success'] for x in grades)
run = g/'combined-client-02'; totals=[]
for l in ('A','Q'):
    assert load(run/(l+'.guard')/'stop-reasons.json') == []
    worker=load(run/l/'worker.json')
    if l=='Q':
        assert sha(Path(worker['exe'])) == digest
        assert all(worker['env'][k]=='1' for k in ('STRATA_RDNA3_UMA_PACK','STRATA_INKLING_UMA_ELASTIC_L2','STRATA_RDNA3_UMA_LIFECYCLE'))
    else: assert sha(Path(worker['exe'])) == (r/'rdna3-uma-recon/production.sha').read_text().split()[0]
    res=json.loads((run/l/'workload.jsonl').read_text().splitlines()[-1]); assert res['passed'] and res['returned']
    totals.append(sum(x['seconds'] for x in res['results'].values()))
assert totals[1]<totals[0]

dst=old.parent.parent/f'uma-{digest[:12]}-gfx1103'/'strata-poly'; dst.parent.mkdir(exist_ok=True)
if not dst.exists(): shutil.copy2(elf,dst)
assert sha(dst)==digest
slots=Path(c['slot_save_path']); assert not any(slots.iterdir()), 'do not hide persisted conversations'
new_slots=slots.with_name('slots-uma-'+digest[:12]); new_slots.mkdir(mode=0o700,exist_ok=True); assert not any(new_slots.iterdir())
shutil.copy2(cfg,out/'original.json')
c.update(exe=str(dst),slot_save_path=str(new_slots)); c['env'].update(STRATA_RDNA3_UMA_PACK='1',STRATA_INKLING_UMA_ELASTIC_L2='1')
tmp=cfg.with_name(cfg.name+'.uma-next'); assert not tmp.exists(); tmp.write_text(json.dumps(c,indent=2)+'\n')
tmp.chmod(cfg.stat().st_mode); tmp.replace(cfg); shutil.copy2(cfg,dst.with_name('profile.json'))
subprocess.run(['systemctl','--user','restart','strata'],check=True)
subprocess.run([sys.executable,r/'rdna3-uma-recon/ready.py'],check=True)
workers=[]
for p in Path('/proc').glob('[0-9]*/exe'):
    try:
        if p.readlink()==dst: workers.append(p)
    except OSError: pass
worker,=workers; assert sha(worker)==digest
environment=(worker.parent/'environ').read_bytes().split(b'\0'); assert all(f'{k}={v}'.encode() in environment for k,v in c['env'].items())
base='http://127.0.0.1:8080'; health=json.load(urlopen(base+'/health',timeout=5)); assert health['loaded'] and health['max_context']==200000
body=dict(model='inkling-2-mini',messages=[dict(role='user',content='Capital city of Peru? One word.')],reasoning_effort='low',reasoning_budget_tokens=16,temperature=0,max_tokens=128)
req=Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
answer=json.load(urlopen(req,timeout=90))['choices'][0]['message']['content']; assert 'Lima' in answer and worker.readlink()==dst
print(json.dumps(dict(sha256=digest,elf=str(dst),context=health['max_context'],answer=answer)))
