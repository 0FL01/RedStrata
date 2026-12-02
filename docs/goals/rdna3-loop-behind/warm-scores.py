"""Summarize warm-qual.py receipts. Keep differences, including failed qualifiers."""
import json
import sys
from itertools import zip_longest
from pathlib import Path

base = Path(sys.argv[1]); arms = [json.loads((base/k/'result.json').read_bytes()) for k in sys.argv[2:]]
assert arms[0]['label'] == 'bare'
report=[]
for directory,arm in zip(sys.argv[2:],arms,strict=True):
    diff=None
    for j,(a,b) in enumerate(zip_longest(arms[0]['wire'],arm['wire'])):
        if a is None or b is None or (a['tag'],a['pos']) != (b['tag'],b['pos']):
            diff={'turn': j,'reason':'turn or input length differs'}; break
        mismatch=next(((i,l,r) for i,(l,r) in enumerate(zip_longest(a['ids'],b['ids'])) if l!=r),None)
        if mismatch is not None:
            diff={'turn':j,'tag':a['tag'],'offset':mismatch[0],'bare_id':mismatch[1],'arm_id':mismatch[2]}; break
        if a['finish']!=b['finish']:
            diff={'turn':j,'reason':'finish differs'}; break
    wire=arm['wire']; accepted=sum(t['accepted'] for t in wire); offered=sum(t['offered'] for t in wire)
    report.append(dict(label=arm['label'],directory=directory,correct=arm['success'],actions=arm['dispatched'],
        ids=sum(len(t['ids']) for t in wire),task_s=round(arm['task_s'],3),p90_gap_ms=round(arm['p90_gap_ms'],3),
        positions=[t['pos'] for t in wire],reused=[t['reused'] for t in wire],accepted=accepted,rejected=offered-accepted,
        first_diff=diff,first_ttft_ms=round(wire[0]['ttft_ms'],2)))
print(json.dumps(report,indent=2))
