"""Summarize rocprofv3 intervals inside a RECON RESTORE+GEN. Times are not additive across engines."""
import collections
import csv
import json
from pathlib import Path
import sys

p=Path(sys.argv[1]); z=json.loads((p/'result.json').read_text()); gen=z['gen']
# The wire probe sampled the end immediately after DONE; the decode interval is first T to last T.
# This estimates the boundary to within DONE delivery / process stats overhead, not a kernel marker.
end=gen['end']['t']; first=end-(gen['outputs']-1)/gen['wire_decode_tps']; start=z['restore']['after']['t']
def family(name):
    n=name.lower()
    if any(s in n for s in ('flash','decode_q8','attend','attn_q8')): return 'attention'
    if any(s in n for s in ('mul_mat_q','mmq_kernel','mul_mat_vec_q')): return 'mmq'
    if any(s in n for s in ('slots','mmvq','segments_kernel')): return 'mmvq/slots'
    return 'other'
def measure(lo,hi):
    rows=[]; sums=collections.Counter(); counts=collections.Counter(); names=collections.Counter()
    for kind in ('kernel','memory_copy','hip_api'):
        fn={'kernel':'run_kernel_trace.csv','memory_copy':'run_memory_copy_trace.csv','hip_api':'run_hip_api_trace.csv'}[kind]
        with (p/'trace'/fn).open() as f:
            for r in csv.DictReader(f):
                a=max(lo,int(r['Start_Timestamp'])*1.e-9); b=min(hi,int(r['End_Timestamp'])*1.e-9)
                if b<=a: continue
                name=r.get('Kernel_Name') or r.get('Function') or r.get('Direction') or '?'
                key=kind+':'+(family(name) if kind=='kernel' else name)
                counts[key]+=1; sums[key]+=b-a
                if kind=='kernel': names[name.split('>(')[0][:150]]+=b-a
                if kind!='hip_api': rows.append((a,b))
    tip=lo; busy=0
    for a,b in sorted(rows): busy+=max(0,b-max(a,tip)); tip=max(tip,b)
    return dict(wall_s=hi-lo,device_union_s=busy,uncovered_s=hi-lo-busy,
                summed_s={k:round(v,5) for k,v in sums.most_common(15)},counts={k:counts[k] for k,v in sums.most_common(15)},
                kernels_s={k:round(v,5) for k,v in names.most_common(6)})
print(json.dumps(dict(prefill=measure(start,first),decode=measure(first,end)),indent=2))
