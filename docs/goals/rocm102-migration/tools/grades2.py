"""Grade a worker under guard-v2.sh with the repository graders (copy of native-agent-continuation/grades.py).
ROCm 10.2 goal: mode 'plain' adds nothing; PHX_GRADE_EXTRA appends engine args (e.g. a matched reserve).
Run through sdkrun.sh so the worker sees one SDK; flags come through the environment."""
import json
import os
from pathlib import Path
import subprocess
import sys

from tools.inkling_weights import tideglass_quality as q

out=Path(sys.argv[1]).resolve(); out.mkdir(); exe,mode,depth=sys.argv[2:]; r=Path(os.environ['R'])
cfg=json.loads(q.CONFIG.read_text()); tok=q.Tokenizer.from_dir(Path(cfg['tokenizer']))
template=q.ChatTemplate(Path(cfg['tokenizer'])/'chat_template.jinja'); q.SAMPLING='temperature=0 top_p=1 top_k=0 min_p=0'
cmd=json.loads(os.environ['PHX_ARGV']); assert '--expert-profile' not in cmd
cmd[0]=str(Path(exe).resolve()); cmd+=['--eos-ids','200006']
if mode=='candidate': cmd+=['--conversation-cache-min-tokens','768']
elif mode not in ('baseline','plain'): raise ValueError(mode)
cmd+=os.environ.get('PHX_GRADE_EXTRA','').split()
if os.getenv('PHX_GRADE_CPU_SHARE') is not None: cmd+=['--cpu-share',os.environ['PHX_GRADE_CPU_SHARE']]
if depth=='short':
    tasks=json.loads(q.MANIFEST.read_text())['tasks']
    cases=[next(c for c in tasks if c['id']==key) for key in ('2k-logic-04','2k-py-05')]+[q.REPAIR]; prefix=[]
else:
    label={'64':'64k','128':'128k','198':'near198k'}[depth]
    src=r/f'phoenix-uma-native/deep-{depth}-receipt/A'; state=src/label/'save.sve'
    prefix=list(map(int,(src/f'{label}.ids').read_text().strip().split(','))); cases=q.DEBUG
if os.getenv('PHX_GRADE_ONLY'):
    cases=[c for c in cases if c['id']==os.environ['PHX_GRADE_ONLY']]; assert len(cases)==1
if os.getenv('PHX_B4_RECORD'):
    os.environ['STRATA_B4_PREFILL_RECORD']=str(out/'placement.tsv')
w=q.Worker.__new__(q.Worker); w.home=out; w.err=(out/'stderr').open('w'); w.log=(out/'wire.jsonl').open('w')
w.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=w.err,text=True,bufsize=1)
try:
    while not w._line().startswith('READY'): pass
    for c in cases:
        if prefix:
            assert w.restore(state)['pos']==len(prefix); c=dict(c,max_new_tokens=384)
        result=q.task(w,c,tok,template,17,'low',prefix=prefix)
        if c['id'] in ('cpp-debug','devops-debug') and result['dispatched']!=list(c['files']):
            result.update(success=False,time_to_correct_s=None)
        (out/(c['id']+'.json')).write_text(json.dumps(result)+'\n'); print(c['id'],result['success'],result['task_s'],flush=True)
finally:
    rc=w.close(); w.log.close(); assert rc==0
