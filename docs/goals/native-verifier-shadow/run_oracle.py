"""One forced-history native oracle arm. Run under rdna2-rnd/scripts/run_guarded.py."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('binary', type=Path)
p.add_argument('schedule', type=Path)
p.add_argument('case')
p.add_argument('mode', choices=['serial', 'lease', 'policy'])
p.add_argument('output', type=Path)
p.add_argument('--prefix-only', action='store_true', help='truncate only windows with unknown suffix IDs')
p.add_argument('--score', action='store_true', help='record teacher-forced NLL; results are not timings')
p.add_argument('--freeze', action='store_true', help='freeze physical slot placement (not a production timing)')
p.add_argument('--poison-rejected', action='store_true', help='replace every rejected suffix ID; check causal isolation')
p.add_argument('--save', action='store_true', help='save the committed position/IDs/KV/recurrent state and report SHA-256')
p.add_argument('--logits', action='store_true', help='save FP32 logits from each committed row (not a timing)')
p.add_argument('--prepend', nargs=2, metavar=('INPUT_CSV', 'N'), help='prepend N recorded input IDs for a deeper isolation test')
p.add_argument('--cap', type=int, help='matched expert+KV budget (MiB); leave unset for natural placement')
p.add_argument('--config', type=Path, default=Path.home()/'.config/strata/inkling2-mini/strata-inkling-2-mini.json')
a = p.parse_args()
cfg = json.loads(a.config.read_text()); case = json.loads(a.schedule.read_text())['cases'][a.case]
out = a.output.resolve(); out.mkdir(mode=0o700)
args = cfg['args'].copy(); i = args.index('--expert-profile') + 1
shutil.copyfile(args[i], out/'profile'); args[i] = str(out/'profile')
with (out/'profile').open('rb') as f: profile_sha256 = hashlib.file_digest(f,'sha256').hexdigest()
env = dict(os.environ)
env.update(cfg['env'], HOME=str(out), XDG_CACHE_HOME=str(out/'.cache'), LD_LIBRARY_PATH=':'.join(cfg['lib_dirs']))
if a.cap: env['STRATA_INKLING_EXPERT_KV_MIB'] = str(a.cap)
for k in ('LAB_SERIAL', 'LAB_POLICY', 'LAB_SCORE', 'LAB_LOGITS', 'STRATA_FREEZE_EXPERTS', 'STRATA_EXPERT_EPOCH', 'STRATA_EXPERT_LAYER_JOIN'):
    env.pop(k, None)
if a.freeze:
    env['STRATA_FREEZE_EXPERTS'] = '1'
    args[args.index('--expert-swaps') + 1] = '0'
ids = case['output_ids']; prompt = case['prompt_ids']; rounds = []
if a.prepend:
    n = int(a.prepend[1]); extra = list(map(int, Path(a.prepend[0]).read_text().strip().split(',')))
    if not 0 < n <= len(extra): raise ValueError('bad input prefix size')
    prompt = extra[:n] + prompt
for r in case['windows']:
    x = r['verifier_input_ids']; keep = r['kept']
    if None in x:
        if not a.prefix_only: raise ValueError('unknown rejected input: repeat with a complete tape')
        x = x[:keep]
    elif a.poison_rejected:
        x = x[:keep] + [(j+1) % 200058 for j in x[keep:]]
    rounds.append((len(x), keep, *x))
assert sum(r[1] for r in rounds) == len(ids)-1
windows = out/'windows.txt'; windows.write_text(''.join(' '.join(map(str,r))+'\n' for r in rounds))
env.update(LAB_WINDOWS=str(windows), LAB_IDS=','.join(map(str,ids)))
if a.score: env['LAB_SCORE'] = '1'
if a.logits: env['LAB_LOGITS'] = str(out/'committed.logits')
cmd = [str(a.binary.resolve()), *args, '--no-draft', '--lookup','0','--ram-experts-mib','-1','--serve']
if a.mode == 'serial': env['LAB_SERIAL'] = '1'
else:
    cmd.extend(['--lookup-epoch','--window',str(max(2,max(r[0] for r in rounds)))])
    if a.mode == 'policy': env['LAB_POLICY'] = '1'
wire = f'GEN {len(ids)} temperature=0 top_k=0 top_p=1 min_p=0 seed=42 '+','.join(map(str,prompt))
(out/'request.json').write_text(json.dumps(dict(cmd=cmd,wire=wire,case=a.case,mode=a.mode,cap=a.cap,
                                               profile_sha256=profile_sha256, freeze=a.freeze,
                                               score=a.score, logit_io=a.logits, poison_rejected=a.poison_rejected,
                                               settings={k:v for k,v in env.items() if k.startswith(('LAB_','STRATA_'))
                                                         and k not in ('LAB_IDS',)})))
saved = out/'committed.save'
with (out/'engine.log').open('w') as err, (out/'wire.log').open('w') as log, subprocess.Popen(
        cmd,cwd=out,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True) as proc:
    for line in proc.stdout:
        log.write(line)
        if line.startswith('READY '):
            start = time.monotonic(); proc.stdin.write(wire+'\n'); proc.stdin.flush()
        elif line.startswith('T ') and 'ttft' not in locals(): ttft = time.monotonic()-start
        elif line.startswith('DONE '):
            done = line.split()
            if not a.save: break
            proc.stdin.write(f'SAVE {saved}\n'); proc.stdin.flush()
        elif line.startswith('SAVED '):
            assert int(line.split()[1]) == len(prompt)+len(ids)-1
            break
        elif line.startswith('SERR '): raise RuntimeError(line)
        elif line.startswith(('FATAL','ERR')): raise RuntimeError(line)
    proc.stdin.close()
    if proc.wait() or 'done' not in locals(): raise RuntimeError(f'worker failed; see {out}')
assert int(done[1]) == len(ids)
lines = (out/'engine.log').read_text().splitlines(); picks = [int(x.split()[2]) for x in lines if x.startswith('LAB_PICK ')]
assert len(picks) == len(ids)-1
bad = [i for i,(x,y) in enumerate(zip(picks,ids[1:]), 1) if x != y]
costs = [x.split()[1:] for x in lines if x.startswith('LAB_COST ')]
assert len(costs) == len(rounds)
summary = dict(steps=len(picks),paid_rows=len(picks) if a.mode=='serial' else sum(r[0] for r in rounds),
               tps=1000*len(picks)/float(done[4]),ttft=ttft,decode_ms=float(done[4]),
               different=len(bad),first_difference=bad[0] if bad else None,picks=picks,
               host_expert_ms=sum(float(x[5]) for x in costs), router_wait_ms=sum(float(x[6]) for x in costs),
               skips=sum(int(x[7]) for x in costs), swaps=sum(int(x[8]) for x in costs))
if a.score:
    nll = [float(x.split()[2]) for x in lines if x.startswith('LAB_NLL ')]
    assert len(nll) == len(picks)
    summary['mean_nll'] = sum(nll) / len(nll)
if a.save:
    with saved.open('rb') as f: summary['save_sha256'] = hashlib.file_digest(f,'sha256').hexdigest()
if a.logits:
    with (out/'committed.logits').open('rb') as f: summary['logits_sha256'] = hashlib.file_digest(f,'sha256').hexdigest()
(out/'result.json').write_text(json.dumps(summary)+'\n'); print({k:v for k,v in summary.items() if k!='picks'})
