"""Capture final ELF identities, live service readiness and closed qualification runs."""
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

root=Path.cwd(); home=Path.home(); installed=home/'.local/libexec/strata'
release=installed/'48b48d298a16-gfx1103/strata-poly'; opt=installed/'loop-behind-8k-f5312f5fa2d3'
cfg=json.loads((home/'.config/strata/inkling2-mini/strata-inkling-2-mini.json').read_text())
proc=[]
for p in Path('/proc').glob('[0-9]*'):
    try:
        if os.readlink(p/'exe')==str(release) and b'--serve\0' in (p/'cmdline').read_bytes(): proc.append(p.name)
    except OSError: pass
with urlopen('http://127.0.0.1:8080/health',timeout=5) as f: health=json.load(f)
assert len(proc)==1 and cfg['exe']==str(release) and health['loaded'] and health['model']=='inkling-2-mini'
checks={name:sha(path) for name,path in [('production',release),('opt_in',opt/'worker'),('ranked_vocab',opt/'ranked.ids'),
        ('opt_in_launcher',opt/'run'),('profile_qual',root/'profile-trace/profile-qual-worker')]}
assert checks['production']=='f8dcfebc36a0888375d76f40a00a35ab92b2c543fedf7db5f1911cc8eb013cbf'
assert checks['opt_in']=='f5312f5fa2d37679d78f609944f062a830088bb0b70547dff62bc011d899b3d1'
guards={}
for run in ('warm-30','weak-31','joint-32','reprofile-33','prod-check-34','packed-grade-35','http-bare-36','pack-37',
            'profile-38','http-live-39','opt-in-40','explicit-41','http-explicit-42','disk-43'):
    d=root/run
    guards[run]={'stop_reasons':json.loads((d/'guard/stop-reasons.json').read_bytes())}
    if run!='prod-check-34':
        guards[run].update(recovery=json.loads((d/'recovery.guard/stop-reasons.json').read_bytes()),
                           service_restored=(d/'service-restored').read_text().strip())
print(json.dumps(dict(sha256=checks,production=dict(context=health.get('max_context'),loaded=health['loaded'],model=health['model'],
      host=cfg['host'],port=cfg['port'],native_worker_running=True),guards=guards),indent=2))
