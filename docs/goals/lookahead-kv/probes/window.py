#!/usr/bin/env python3
"""H-lookahead-kv TRACE: for each global visit V (5,11,...,47) the window between the end of visit V-2's
attention (its post-attention / pre-MoE point) and the start of V's attention; what runs inside it."""
import csv, sys, collections, statistics as st
d=sys.argv[1]
K=sorted((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Kernel_Name']) for r in csv.DictReader(open(f'{d}/run_kernel_trace.csv')))
last=max(i for i,k in enumerate(K) if 'mul_mat_q' in k[2] or 'Cijk' in k[2]); dec=K[last+1:]
att=[k for k in dec if 'decode_q8_kernel' in k[2] or 'attend' in k[2].lower() and 'combine' not in k[2]]
att=[k for k in dec if 'decode_q8_kernel' in k[2]]
ntok=len(att)//48; att=att[:ntok*48]
rows=collections.defaultdict(list)
for t in range(1,ntok):   # skip decode-entry token
    a=att[t*48:(t+1)*48]
    for v in range(5,48,6):
        s=a[v-2][1]; e=a[v][0]
        inside=[k for k in dec if k[0]>=s and k[1]<=e]
        busy=sum(k[1]-k[0] for k in inside)
        rows[v].append(((e-s)/1e3, busy/1e3, (a[v][1]-a[v][0])/1e3, len(inside)))
print('visit  window_us  kernel_busy_us  consumer_attn_us  kernels_in_window')
for v in sorted(rows):
    w=[r[0] for r in rows[v]]; b=[r[1] for r in rows[v]]; c=[r[2] for r in rows[v]]; n=[r[3] for r in rows[v]]
    print(f'{v:5d} {st.median(w):10.1f} {st.median(b):14.1f} {st.median(c):16.1f} {st.median(n):8.0f}')
allw=[r[0] for v in rows for r in rows[v]]; allc=[r[2] for v in rows for r in rows[v]]
print(f'median window {st.median(allw):.1f} us, median global attention {st.median(allc):.1f} us, tokens {ntok-1}')
