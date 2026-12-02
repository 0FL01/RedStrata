"""Can the previous committed W1 margin predict agreement before paying for P1?

No look-ahead: for P1 predictor i, the preceding canonical logit row i-1
is already available. This static screen does not price two-row windows.
"""
import json
import sys
from pathlib import Path
import numpy as np

def rate(rows):
    n=len(rows)
    return [int(sum(r[1] for r in rows)), n]

cases=[]
for path in sorted(Path(sys.argv[1]).glob('case*.ids')):
    ids=np.loadtxt(path,dtype=int,ndmin=1)
    tape=np.memmap(path.with_suffix('.f32'), dtype='<f4', mode='r', shape=(len(ids),3,200058))
    rows=[]
    for i in range(1,len(ids)):
        pred=tape[i,0].argmax()
        prev=np.partition(tape[i-1,2],-2)[-2:]
        assert ids[i]==tape[i,2].argmax()
        rows.append((float(prev[1]-prev[0]), bool(pred==ids[i])))
    cases.append(dict(case=path.stem,agree_all=rate(rows),
                      bins=[dict(margin_lo=lo,margin_hi=hi,right_of=rate([r for r in rows if lo<=r[0] and (hi is None or r[0]<hi)]))
                            for lo,hi in ((0,1),(1,3),(3,6),(6,None))]))
print(json.dumps(cases,indent=2))
