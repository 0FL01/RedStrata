"""First differing output ID per task, preserving GEN boundaries and stop reasons."""
from itertools import zip_longest
import json
from pathlib import Path
import sys

def load(root):
    raw=[json.loads(path.read_text()) for path in root.glob('*.json')]
    return {r['id']:r for r in raw if 'turns' in r and 'task_s' in r}

def difference(a,b):
    for j,(x,y) in enumerate(zip_longest(a['turns'],b['turns'])):
        if x is None or y is None: return dict(turn=j,reason='missing turn')
        if x['prompt_ids_sha256']!=y['prompt_ids_sha256']: return dict(turn=j,reason='prompt changed')
        for i,(l,r) in enumerate(zip_longest(x['generated_ids'],y['generated_ids'])):
            if l!=r: return dict(turn=j,offset=i,before=l,after=r)
        if x['finish']!=y['finish']: return dict(turn=j,reason='stop changed')
    return None

left,right=map(Path,sys.argv[1:]); a,b=load(left),load(right)
assert a and a.keys()==b.keys()
print(json.dumps({k:difference(a[k],b[k]) for k in sorted(a)},indent=2))
