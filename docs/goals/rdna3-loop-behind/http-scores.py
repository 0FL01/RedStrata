"""Compare a private loopback HTTP run to a preceding installed-ELF run."""
import json
import sys
from pathlib import Path
from itertools import zip_longest

def load(p): return [json.loads(s) for s in p.read_text().splitlines()]
def one(root):
    http=load(root/'workload.jsonl'); native=load(root/'native-ids.jsonl')
    steps=[r for r in http if r['type']=='request']
    # A reasoning-budget cut cancels native GEN and starts another GEN inside
    # the same HTTP response. Keep both tapes, don't drop the cancelled prefix.
    groups=[]; parts=[]
    for row in native:
        parts.append(row)
        if row['done']['finish']!='cancel':
            groups.append(parts); parts=[]
    assert not parts and len(steps)==len(groups) and http[-1]['type']=='summary'
    assert all(r['prompt_tokens']==len(n[0]['prompt']) for r,n in zip(steps,groups))
    return steps,groups,http[-1]
base,reference,summary=one(Path(sys.argv[1])); arms=[]
for path in map(Path,sys.argv[1:]):
    rows,native,summary=one(path)
    comp=[]
    for rr,r,old,new in zip(base,rows,reference,native,strict=True):
        assert rr['step']==r['step']
        emitted=lambda n:[t for g in n for t in g['emitted']]
        diff=next(([i,x,y] for i,(x,y) in enumerate(zip_longest(emitted(old),emitted(new))) if x!=y),None)
        comp.append(dict(step=r['step'],passed=r['passed'],prompt_equal=[g['prompt'] for g in old]==[g['prompt'] for g in new],first_diff=diff,
                         emitted=len(emitted(new)),finish=r['finish'],reused=r['reused_tokens'],
                         accepted=sum(g['done']['drafts_accepted'] for g in new),offered=sum(g['done']['drafts_offered'] for g in new)))
    arms.append(dict(arm=path.name,task_passed=summary['task_passed'],time_to_success_ms=summary['time_to_success_ms'],
                     elapsed_ms=summary['elapsed_ms'],rows=comp))
print(json.dumps(arms,indent=2))
