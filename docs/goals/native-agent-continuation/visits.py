"""Per-visit GPU events for the 17-fresh trace. Stop at each second conv_add (the MoE tail).

Startup and checkpoint transfers before the first head are not part of visit 0. Kernel sums are
not wall time. One global visit every six, zero based. Run against append.py --widths 17,33 --trace.
An optional zero-based request index selects a later 17-fresh request from the same receipt.
"""
import csv
import json
from collections import Counter
from pathlib import Path
import sys

p=Path(sys.argv[1]); index=int(sys.argv[2]) if len(sys.argv)>2 else 0
req=json.loads((p/'rows.jsonl').read_text().splitlines()[index]); assert req['fresh']==17
c=Counter(); count=Counter(); i=0; conv=0; started=False
print('visit,attention_kind,attention_ms,experts_ms,projection_ms,other_ms,kernels')
for v in csv.DictReader((p/'trace/run_kernel_trace.csv').open()):
    t=int(v['Start_Timestamp'])*1e-9
    if not req['start']<t<req['first']: continue
    s=v['Kernel_Name'].replace('(anonymous namespace)::',''); ms=(int(v['End_Timestamp'])-int(v['Start_Timestamp']))*1e-6
    if not started and 'axpy_kernel' in s: started=True
    if not started: continue
    if 'decode_q8_' in s or 'decode_combine' in s: f='attention'
    elif any(x in s for x in ('slots','situ_rows','add_scaled')): f='experts'
    elif any(x in s for x in ('mmvq','gemv_','segments_kernel')): f='projection'
    else: f='other'
    c[f]+=ms;count[f]+=1
    if 'conv_add_kernel' not in s: continue
    conv+=1
    if conv%2==0:
        print(i,'global' if i%6==5 else 'swa',*(f'{c[k]:.4f}' for k in ('attention','experts','projection','other')),sum(count.values()),sep=',')
        i+=1;c.clear();count.clear()
        if i==48: break
assert i==48
