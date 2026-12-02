"""Called under the Phoenix GPU lock and guard. Change only the worker path and qualified flag."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

g, elf, out = map(Path, sys.argv[1:]); r = g.parent
cfg = Path.home()/'.config/strata/inkling2-mini/strata-inkling-2-mini.json'
digest = lambda p: hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
load = lambda p: json.loads(p.read_bytes())
sha = digest(elf); c = load(cfg); old = Path(c['exe']); original = (r/'rdna3-uma-recon/production.sha').read_text().split()[0]
assert digest(old) == original and c['env']['STRATA_HIP_SMALL_GEMM_2X2'] == '1'
for name in ('final-switch-01', 'final-chat-01'):
    run = g/name
    assert (run/'service-restored').read_text().strip() == 'active'
    assert (run/'binaries.sha').read_text().splitlines()[1].split()[0] == sha
    assert all(load(p) == [] for p in run.glob('*.guard/stop-reasons.json'))
    if 'switch' in name:
        for leg in ('A1','O','D1','D2','A2'):
            assert load(run/(leg+'.guard')/'stop-reasons.json') == []
            for fn in ('gen.ids','short1.ids','short2.ids','return.ids'):
                assert (run/leg/fn).read_bytes() == (run/'A1'/fn).read_bytes(), (leg,fn)
        for a,b in [('A1','D1'),('A2','D2')]:
            x,y = (load(run/l/'result.json') for l in (a,b))
            wall = lambda z: z['return']['end']['t'] - z['restore']['before']['t']
            assert wall(y) < wall(x) and y['return']['ttft_ms'] < x['return']['ttft_ms']
    else:
        totals=[]
        for leg in ('A1','D1'):
            assert load(run/(leg+'.guard')/'stop-reasons.json') == []
            tasks = load(run/leg/'receipts.json'); assert len(tasks)==2 and all(t['success'] for t in tasks)
            totals.append(sum(t['task_s'] for t in tasks))
        assert totals[1] < totals[0]
dst = Path.home()/f'.local/libexec/strata/uma-{sha[:12]}-gfx1103/strata-poly'; dst.parent.mkdir(exist_ok=True)
if not dst.exists(): shutil.copy2(elf,dst)
assert digest(dst) == sha
backup = out/'original.json'; shutil.copy2(cfg,backup)
c['exe']=str(dst); c['env']['STRATA_RDNA3_UMA_LIFECYCLE']='1'
separate=dst.with_name('profile.json')
if separate.exists():
    # Post-198K qualification: only the measured adaptive split, with no cross-policy persisted state.
    assert '--cpu-share' not in c['args']
    for name in ('live-198-01','live-198-reverse-01'):
        run=g/name; assert load(run/'D.guard/stop-reasons.json')==[]
        assert (run/'binaries.sha').read_text().splitlines()[1].split()[0]==sha
        tasks=load(run/'D/receipts.json'); assert len(tasks)==2 and all(t['success'] for t in tasks)
    profile=load(separate); assert dict(profile,slot_save_path=c['slot_save_path'])==c
    assert profile['slot_save_path']!=c['slot_save_path'] and Path(profile['slot_save_path']).is_dir()
    c=profile
tmp=cfg.with_name(cfg.name+'.uma-next'); assert not tmp.exists()
tmp.write_text(json.dumps(c,indent=2)+'\n'); tmp.chmod(cfg.stat().st_mode); tmp.replace(cfg)

def restart():
    subprocess.run(['systemctl','--user','restart','strata'],check=True)
    subprocess.run([sys.executable,r/'rdna3-uma-recon/ready.py'],check=True)

try:
    restart(); workers=[]
    for p in Path('/proc').glob('[0-9]*/exe'):
        try:
            if p.readlink()==dst: workers.append(p)
        except OSError: pass
    worker,=workers; assert digest(worker)==sha
    env=(worker.parent/'environ').read_bytes().split(b'\0'); assert all(f'{k}={v}'.encode() in env for k,v in c['env'].items())
    root='http://127.0.0.1:8080'; h=json.load(urlopen(root+'/health',timeout=5)); assert h['max_context']==200000 and h['loaded']
    body=dict(model='inkling-2-mini',messages=[dict(role='user',content='Capital city of Peru? One word.')],reasoning_effort='low',reasoning_budget_tokens=16,temperature=0,max_tokens=128)
    reply=json.load(urlopen(Request(root+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=90))
    answer=reply['choices'][0]['message']['content']; assert 'Lima' in answer and worker.readlink()==dst
    print(json.dumps(dict(sha256=sha,elf=str(dst),pid=int(worker.parent.name),context=h['max_context'],answer=answer)))
except BaseException:
    shutil.copy2(backup,tmp); tmp.replace(cfg); restart(); raise
