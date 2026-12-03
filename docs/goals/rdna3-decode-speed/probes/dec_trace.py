#!/usr/bin/env python3
"""Decode-phase breakdown: window = after the last prefill MMQ kernel. Token count = count of a once-per-token marker kernel."""
import csv, sys, collections, re, statistics as st
d=sys.argv[1]; marker=sys.argv[2] if len(sys.argv)>2 else None
R=list(csv.DictReader(open(f'{d}/run_kernel_trace.csv')))
K=sorted((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Kernel_Name'],r) for r in R)
def short(n):
    n=n.replace('(anonymous namespace)::','').replace('void ','')
    # strip trailing arg list: last '(' at depth 0 of <>
    depth=0; cut=len(n)
    for i,c in enumerate(n):
        if c=='<': depth+=1
        elif c=='>': depth-=1
        elif c=='(' and depth==0: cut=i; break
    return n[:cut][:150]
last_mmq=max(i for i,k in enumerate(K) if 'mul_mat_q' in k[2] or 'Cijk' in k[2])
dec=K[last_mmq+1:]
# skip first ~ few ms (first token tail)
names=collections.Counter(short(k[2]) for k in dec)
if not marker:
    for n,c in names.most_common(80): print(c, n)
    sys.exit()
mk=[k for k in dec if marker in short(k[2])]
print('marker count', len(mk))
t0=mk[0][1]; t1=mk[-1][1]; ntok=len(mk)-1
sel=[k for k in dec if k[0]>=t0 and k[1]<=t1]
wall=(t1-t0)/ntok/1e6
u=0; cs=ce=None
for s,e,_,_ in sel:
    if ce is None or s>ce:
        if ce is not None: u+=ce-cs
        cs,ce=s,e
    else: ce=max(ce,e)
u+=ce-cs
tot=sum(e-s for s,e,_,_ in sel)
gaps=[sel[i+1][0]-sel[i][1] for i in range(len(sel)-1)]
gp=[g for g in gaps if g>0]
print(f'tokens={ntok} wall/token={wall:.3f} ms kernel-sum={tot/ntok/1e6:.3f} union={u/ntok/1e6:.3f} uncovered={wall-u/ntok/1e6:.3f} launches/token={len(sel)/ntok:.0f}')
print(f'gaps/token sum={sum(gp)/ntok/1e6:.3f} ms; median={st.median(gp)/1e3:.1f}us; >20us n={sum(1 for g in gp if g>2e4)/ntok:.1f} sum={sum(g for g in gp if g>2e4)/ntok/1e6:.3f} ms; >100us n={sum(1 for g in gp if g>1e5)/ntok:.1f} sum={sum(g for g in gp if g>1e5)/ntok/1e6:.3f}')
agg=collections.defaultdict(lambda:[0,0,collections.Counter()])
for s,e,n,r in sel:
    a=agg[short(n)]; a[0]+=e-s; a[1]+=1; a[2][(r['Grid_Size_X'],r['Grid_Size_Y'],r['Workgroup_Size_X'],r['Workgroup_Size_Y'],r['VGPR_Count'],r['LDS_Block_Size'])]+=1
out=[]
for n,(t,c,g) in sorted(agg.items(), key=lambda x:-x[1][0]):
    geo=g.most_common(1)[0][0]
    out.append(f'{t/ntok/1e6:7.3f} {100*t/tot:5.1f}% {c/ntok:6.1f}/tok {t/c/1e3:7.1f}us  {n}  geo={geo}{"+%d"%(len(g)-1) if len(g)>1 else ""}')
print('\n'.join(out[:int(sys.argv[3]) if len(sys.argv)>3 else 60]))
