"""Restore the measured adaptive D2 configuration after the combined release lost the 128K grade twice."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

g, elf, out = map(Path, sys.argv[1:]); cfg=Path.home()/'.config/strata/inkling2-mini/strata-inkling-2-mini.json'
load=lambda p: json.loads(p.read_bytes())
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

current=load(cfg); saved=g/'combined-deploy-01/original.json'; prior=load(saved)
assert current==load(Path(current['exe']).with_name('profile.json'))
assert sha(Path(current['exe']))=='bd133ba1cb75409bd2b8fc71a1cc3971127a164e411d0b7c8665cd497b2b7cfa'
assert sha(elf)==sha(Path(prior['exe']))=='0984ac4b2a83dd6674c0ccf39cba82aed2d42f8ba110722b7f45f964e93da758'
assert prior==load(Path(prior['exe']).with_name('profile.json')) and current['slot_save_path']!=prior['slot_save_path']
for name,leg,grades in [('installed-128-01','A',[True,True]),('installed-128-01','Helastic',[False,True]),
                        ('installed-128-reverse-02','Helastic',[False,True]),('installed-128-reverse-02','A',[True,True]),
                        ('d2-adaptive-128-02','D1',[True,True]),('d2-adaptive-128-02','D2',[True,True])]:
    run=g/name; assert load(run/(leg+'.guard')/'stop-reasons.json')==[]
    assert [t['success'] for t in load(run/leg/'receipts.json')]==grades
    assert '--cpu-share' not in load(run/leg/'argv.json')
    assert (run/'binaries.sha').read_text().splitlines()[1].split()[0]==sha(Path((prior if name.startswith('d2-') else current)['exe']))
shutil.copy2(cfg,out/'original.json'); tmp=cfg.with_name(cfg.name+'.restore-d2'); assert not tmp.exists()
shutil.copy2(saved,tmp); tmp.replace(cfg); subprocess.run(['systemctl','--user','restart','strata'],check=True)
subprocess.run([sys.executable,g.parent/'rdna3-uma-recon/ready.py'],check=True)
# The enclosing deploy.sh checks the live /proc SHA/env, HTTP health, and a real OpenCode read/return under the lock.
