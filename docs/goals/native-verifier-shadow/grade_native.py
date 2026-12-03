"""Run repository tool/coding/reasoning grades with one private native worker, under the GPU guard."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.inkling_weights import tideglass_quality as q

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('config', type=Path)
p.add_argument('output', type=Path)
p.add_argument('cases', nargs='+')
p.add_argument('--temperature', type=int, choices=(0, 1), default=0)
p.add_argument('--seed', type=int, default=17)
p.add_argument('--effort', choices=('none', 'low', 'high'), default='low')
a = p.parse_args()
cfg = json.loads(a.config.read_text())
tasks = {case['id']: case for case in [*json.loads(q.MANIFEST.read_text())['tasks'], *q.DEBUG, q.REPAIR]}
q.SAMPLING = f'temperature={a.temperature} top_p=1 top_k=0 min_p=0'
tok = q.Tokenizer.from_dir(Path(cfg['tokenizer']))
template = q.ChatTemplate(Path(cfg['tokenizer'])/'chat_template.jinja')
os.umask(0o077)
w = q.Worker.__new__(q.Worker)
w.home = a.output.resolve()
w.home.mkdir()
cmd = [cfg['exe'], *cfg['args'], '--serve', '--eos-ids', '200006']
i = cmd.index('--expert-profile') + 1
profile = w.home/'profile'
shutil.copyfile(cmd[i], profile)
cmd[i] = str(profile)
env = {k:v for k,v in os.environ.items() if not k.startswith(('STRATA_', 'LAB_'))}
env.update(cfg['env'], HOME=str(w.home), XDG_CACHE_HOME=str(w.home/'.cache'),
           XDG_STATE_HOME=str(w.home/'.state'), LD_LIBRARY_PATH=':'.join(cfg['lib_dirs']))
w.err = (w.home/'engine.err').open('w')
w.log = (w.home/'wire.jsonl').open('w')
w.p = subprocess.Popen(cmd, cwd=w.home, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=w.err, text=True, bufsize=1)
try:
    while not w._line().startswith('READY '):
        pass
    for key in a.cases:
        r = q.task(w, tasks[key], tok, template, a.seed, a.effort)
        (w.home/(key+'.json')).write_text(json.dumps(r)+'\n')
        print(key, r['success'], round(r['task_s'], 3), r['generated_tokens'], flush=True)
finally:
    rc = w.close()
    w.log.close()
    if rc:
        raise RuntimeError(f'worker exited {rc}')
