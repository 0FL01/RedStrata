"""Summarize private native append artifacts; report the first greedy difference, not just speed."""
import argparse
import json
from pathlib import Path
from statistics import mean

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('baseline',nargs='+',type=Path)
p.add_argument('--candidate',nargs='+',type=Path,required=True)
a=p.parse_args()

def load(roots):
    result=[]
    for r in roots:
        rows=list(map(json.loads,(r/'rows.jsonl').open()))
        if not rows: raise ValueError(f'empty receipt {r}')
        result.append(rows)
    return result

def diff(x,y):
    at=next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),min(len(x),len(y)))
    return None if at==len(x)==len(y) else dict(id_1based=at+1,baseline=x[at:at+1],candidate=y[at:at+1])

left,right=load(a.baseline),load(a.candidate)
ref=left[0]; assert all([(s['fresh'],s['history']) for s in leg]==[(s['fresh'],s['history']) for s in ref] for leg in left+right)
for i,stock in enumerate(ref):
    def avg(group,k):
        vals=[row[i][k] for row in group if row[i][k] is not None]
        return round(mean(vals),2) if vals else None
    measures=('ttft_ms','prefill_ms','decode_ms','p50_ms','p90_ms')
    print(json.dumps(dict(fresh=stock['fresh'],history=stock['history'],
        baseline={k:avg(left,k) for k in measures},candidate={k:avg(right,k) for k in measures},
        control_diffs=[diff(stock['ids'],leg[i]['ids']) for leg in left[1:]],
        candidate_diffs=[diff(stock['ids'],leg[i]['ids']) for leg in right])))
