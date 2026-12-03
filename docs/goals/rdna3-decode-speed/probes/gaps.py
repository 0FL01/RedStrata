import csv, sys, collections, re
d=sys.argv[1]
K=sorted((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Kernel_Name']) for r in csv.DictReader(open(f'{d}/run_kernel_trace.csv')))
def short(n):
    n=n.replace('(anonymous namespace)::','').replace('void ','')
    depth=0
    for i,c in enumerate(n):
        if c=='<': depth+=1
        elif c=='>': depth-=1
        elif c=='(' and depth==0: return n[:i].split('::')[-1][:40]
    return n[:40]
last=max(i for i,k in enumerate(K) if 'mul_mat_q' in k[2] or 'Cijk' in k[2]); dec=K[last+1:]
mk=[i for i,k in enumerate(dec) if 'softcap_kernel' in k[2]]; a,b=mk[0],mk[-1]; nt=len(mk)-1
sel=dec[a:b+1]
pairs=collections.defaultdict(lambda:[0,0])
for i in range(len(sel)-1):
    g=sel[i+1][0]-sel[i][1]
    if g>20000:
        key=(short(sel[i][2]),short(sel[i+1][2]))
        pairs[key][0]+=1; pairs[key][1]+=g
for k,(n,t) in sorted(pairs.items(), key=lambda x:-x[1][1])[:15]:
    print(f'{n/nt:5.1f}/tok {t/nt/1e6:6.3f} ms/tok avg {t/n/1e3:7.1f}us  {k[0]} -> {k[1]}')
# small gaps total by count
sm=[sel[i+1][0]-sel[i][1] for i in range(len(sel)-1)]
print('gaps<=20us sum/tok ms', sum(g for g in sm if 0<g<=20000)/nt/1e6, 'count/tok', sum(1 for g in sm if 0<g<=20000)/nt)
