"""Offline cross-check of natural consensus coverage at the measured 64K verifier prices.

Replays emitted IDs, not generated values from the private worker. Recorded cancel responses
never enter the completed history. Output is W1-equivalent work, not an actual latency test.
"""
from collections import Counter
import json
from pathlib import Path
import sys

ratios={2:1.415,3:1.910,4:2.271}

def offer(answers, history, at, k):
    votes=Counter()
    for source in answers:
        longest=5
        choices=set()
        for end in range(6,len(source)-k+1):
            if source[end-6:end]!=history[at-6:at]: continue
            n=6
            while n<min(32,end,at) and source[end-n-1]==history[at-n-1]: n+=1
            if n<longest: continue
            if n>longest: longest=n; choices.clear()
            choices.add(tuple(source[end:end+k]))
        if len(choices)==1: votes.update(choices)
    ordered=votes.most_common()
    if not ordered or ordered[0][1]<2 or (len(ordered)>1 and ordered[0][1]==ordered[1][1]): return None
    seq,count=ordered[0]
    return seq,k*(count+1)/(votes.total()+2)

for path in map(Path,sys.argv[1:]):
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for cap in (2,3,4,0):
        answers=[]; paid=Counter(); accepted=Counter(); serial=0
        for row in rows:
            answer=row['emitted']; pos=1   # the first output comes from prefill
            while pos<len(answer):
                for w in ([cap] if cap else [4,3,2]):
                    if len(answer)-pos<w or pos<6: continue
                    guess=offer(answers,answer,pos,w-1)
                    if not guess or (not cap and guess[1]<ratios[w]-1+.1): continue
                    n=0
                    for a,b in zip(guess[0],answer[pos:]):
                        if a!=b: break
                        n+=1
                    paid[w]+=1; accepted[w]+=n; pos+=1+n
                    break
                else:
                    serial+=1; pos+=1
            if row['done']['finish']!='cancel' and 7<=len(answer)<=1024 and answer not in answers:
                answers=[*answers[-31:],answer]
        net=sum(accepted[w]-(ratios[w]-1)*n for w,n in paid.items())
        print(json.dumps(dict(path=str(path),width=cap or 'adaptive',paid=paid,accepted=accepted,
                              serial=serial,net_w1_rows=round(net,3))))
