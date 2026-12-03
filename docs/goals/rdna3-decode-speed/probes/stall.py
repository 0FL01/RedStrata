import csv, sys
d=sys.argv[1]
K=sorted((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Kernel_Name'],r['Grid_Size_X']) for r in csv.DictReader(open(f'{d}/run_kernel_trace.csv')))
A=sorted((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Function']) for r in csv.DictReader(open(f'{d}/run_hip_api_trace.csv')))
last=max(i for i,k in enumerate(K) if 'mul_mat_q' in k[2] or 'Cijk' in k[2]); dec=K[last+1:]
mk=[k for k in dec if 'softcap_kernel' in k[2]]
toks=[k[0] for k in mk]
for i in range(len(dec)-1):
    g=dec[i+1][0]-dec[i][1]
    if g>2e6:
        t=dec[i][1]; ti=sum(1 for x in toks if x<t)
        print(f'gap {g/1e6:.1f} ms after token #{ti}: {dec[i][2][:50]} grid={dec[i][3]} -> {dec[i+1][2][:50]}')
        for s,e,f in A:
            if t-1e6<s<dec[i+1][0] and (e-s)>2e5: print(f'    api {f} {(e-s)/1e6:.2f} ms at +{(s-t)/1e6:.2f}')
cb=[k for k in dec if 'copyBuffer' in k[2] or 'fillBuffer' in k[2]]
print('copy/fill kernels in decode:', len(cb), 'max dur us', max((k[1]-k[0])/1e3 for k in cb))
