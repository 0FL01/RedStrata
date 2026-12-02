"""How often can a real P1 proposal buy free W3/W4 extensions from the same prefix?

No future IDs in candidate construction; full greedy stream is used only for scoring.
Count opportunities over every eligible anchor, not additive speedup estimates.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

history, inputs = map(Path, sys.argv[1:]); summary = []
for path in sorted((history/'paired').glob('case*.ids')):
    c = int(path.stem.removeprefix('case'))
    target = np.loadtxt(path, dtype=int, ndmin=1).tolist()
    proposal = np.memmap(path.with_suffix('.f32'), dtype='<f4', mode='r', shape=(len(target),3,200058))[:,0].argmax(axis=1).tolist()
    seed = list(map(int,(inputs/f'{c}.ids').read_text().split()))
    # Row zero scores the prompt's final ID; real speculative GEN starts with
    # target[0] already shown and first pays for the predictor at row one.
    d=Counter()
    for row in range(1,len(target)-2):
        past=seed+target[:row]; probe=past+[proposal[row]]; extension=[]
        for n in range(min(16,len(past)),2,-1):
            at=next((i for i in range(len(past)-n-1,-1,-1) if past[i:i+n]==probe[-n:]),None)
            if at is not None:
                extension=past[at+n:at+n+2]; break
        d['anchors']+=1
        if not extension: continue
        d['extension_rounds']+=1; d['extra_offered']+=len(extension)
        if proposal[row]!=target[row]: continue
        for i,v in enumerate(extension,1):
            if v!=target[row+i]: break
            d['extra_correct']+=1
    summary.append(dict(case=c,**d))
print(json.dumps(summary,indent=2))
