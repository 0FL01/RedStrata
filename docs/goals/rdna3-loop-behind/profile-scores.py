"""Last eight whole decode intervals bounded by consecutive vocabulary softcaps."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

def score(path):
    rows = sorted((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Kernel_Name']) for r in csv.DictReader(path.open()))
    cuts=[i for i,(_,_,k) in enumerate(rows) if '::softcap_kernel(' in k][-9:]
    assert len(cuts)==9
    counts=Counter(); n=0; span=0; union=0
    for l,r in zip(cuts,cuts[1:]):
        span+=rows[r][1]-rows[l][1]; past=rows[l][1]
        for start,end,k in rows[l+1:r+1]:
            counts[k.split('(unsigned char const*')[0] if '(unsigned char const*' in k else k]+=end-start
            union+=max(0,end-max(past,start)); past=max(past,end); n+=1
    return dict(intervals=8,kernels_per_row=n/8,elapsed_ms=span/8e6,kernel_sum_ms=sum(counts.values())/8e6,
                kernel_union_ms=union/8e6,uncovered_ms=(span-union)/8e6,
                top_ms_per_row={k:round(v/8e6,3) for k,v in counts.most_common(12)})

print(json.dumps({Path(p).parent.name:score(Path(p)) for p in sys.argv[1:]},indent=2))
