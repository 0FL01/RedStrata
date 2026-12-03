"""Install the exact tested Phoenix cache-only profile, only after both real-client pairs qualify.

Run with the common GPU lock held. On any failure restore the original JSON and health-check D2.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

os.umask(0o077)
run,out=map(lambda p:Path(p).resolve(),sys.argv[1:]); out.mkdir()
load=lambda p: json.loads(p.read_bytes())
sha=lambda p: hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert load(run/'guard/stop-reasons.json')==[]
assert (run/'restored.sha').read_text().split()[0]==(run/'live.sha').read_text().split()[0]
cfg=Path.home()/'.config/strata/inkling2-mini/strata-inkling-2-mini.json'; old=load(cfg)
binary=Path(old['exe']); digest=sha(binary)
assert digest=='0984ac4b2a83dd6674c0ccf39cba82aed2d42f8ba110722b7f45f964e93da758'
assert '--conversation-cache-min-tokens' not in old['args']
desired=dict(old,args=old['args']+['--conversation-cache-min-tokens','982'])
receipts={}
for leg in ('A1','B1','B2','A2'):
    assert load(run/'pair'/f'{leg}.cfg')==(desired if leg.startswith('B') else old)
    app=json.loads((run/'pair'/leg/'workload.jsonl').read_text().splitlines()[-1]); assert app['passed'] and app['returned']
    receipts[leg]=app['results']
for a,b in (('A1','B1'),('A2','B2')):
    old_return,new_return=(receipts[l]['B']['steps'][-1] for l in (a,b))
    assert old_return['cache']['read']==0 and new_return['cache']['read']>=982
    assert receipts[b]['B']['seconds'] < receipts[a]['B']['seconds']
    assert sum(x['seconds'] for x in receipts[b].values()) < sum(x['seconds'] for x in receipts[a].values())

backup=out/'original.json'; shutil.copy2(cfg,backup)
tmp=cfg.with_name(cfg.name+'.cache-next'); assert not tmp.exists()
root='http://127.0.0.1:8080'
def restart():
    subprocess.run(['systemctl','--user','restart','strata'],check=True)
    subprocess.run([sys.executable,str(run.parent.parent/'rdna3-uma-recon/ready.py')],check=True)

try:
    with tmp.open('x') as stream: stream.write(json.dumps(desired,indent=2)+'\n')
    tmp.chmod(cfg.stat().st_mode); tmp.replace(cfg); restart()
    cgroup=subprocess.check_output(['systemctl','--user','show','-p','ControlGroup','--value','strata'],text=True).strip()
    pids=(Path('/sys/fs/cgroup')/cgroup.lstrip('/')/'cgroup.procs').read_text().split()
    worker,=(Path('/proc')/p for p in pids if (Path('/proc')/p/'exe').resolve()==binary)
    argv=(worker/'cmdline').read_bytes().split(b'\0'); at=argv.index(b'--conversation-cache-min-tokens'); assert argv[at+1]==b'982'
    assert sha(worker/'exe')==digest and json.load(urlopen(root+'/health',timeout=5))['max_context']==200000
    body=dict(model='inkling-2-mini',messages=[dict(role='user',content='Capital city of Peru? One word.')],reasoning_effort='low',reasoning_budget_tokens=16,temperature=0,max_tokens=128)
    headers={'Content-Type':'application/json'}
    if os.getenv('STRATA_API_KEY'): headers['Authorization']='Bearer '+os.environ['STRATA_API_KEY']
    res=json.load(urlopen(Request(root+'/v1/chat/completions',data=json.dumps(body).encode(),headers=headers),timeout=90))
    assert 'Lima' in res['choices'][0]['message']['content']
    (out/'live.json').write_text(json.dumps(dict(sha256=digest,pid=worker.name,elf=str(binary),min_tokens=982,context=200000))+'\n')
except BaseException:
    shutil.copy2(backup,tmp); tmp.replace(cfg); restart(); raise
