import csv, sys, collections
d=sys.argv[1]; subs=sys.argv[2:]
K=sorted((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Kernel_Name'],r) for r in csv.DictReader(open(f'{d}/run_kernel_trace.csv')))
last=max(i for i,k in enumerate(K) if 'mul_mat_q' in k[2] or 'Cijk' in k[2]); dec=K[last+1:]
mk=[k for k in dec if 'softcap_kernel' in k[2]]; t0=mk[0][1]; t1=mk[-1][1]; nt=len(mk)-1
for sub in subs:
    c=collections.defaultdict(list)
    for s,e,n,r in dec:
        if s>=t0 and e<=t1 and sub in n: c[(r['Grid_Size_X'],r['Grid_Size_Y'],r['Workgroup_Size_X'],r['Workgroup_Size_Y'],r['VGPR_Count'])].append((e-s)/1e3)
    print('==',sub)
    for g,v in sorted(c.items(), key=lambda x:-sum(x[1])):
        v.sort(); print(f'  {g} n/tok={len(v)/nt:5.1f} med={v[len(v)//2]:7.1f}us min={v[0]:7.1f} max={v[-1]:7.1f} ms/tok={sum(v)/nt/1e3:.3f}')
