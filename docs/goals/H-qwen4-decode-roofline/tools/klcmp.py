import numpy as np,sys
V=248320
def load(p):
    raw=np.fromfile(p,dtype=np.uint8); rec=8+4*V; n=len(raw)//rec
    d={}
    for i in range(n):
        b=raw[i*rec:(i+1)*rec]; pos=int(b[:8].view(np.int64)[0]); d[pos]=b[8:].view(np.float32)
    return d
def lsm(x): x=x.astype(np.float64); m=x.max(); return x-m-np.log(np.exp(x-m).sum())
follow=[int(t) for t in open(sys.argv[1]).read().split(',')]
arms={a:load(f'{sys.argv[2]}/{a}.bin') for a in sys.argv[3:]}
pos=sorted(set.intersection(*[set(d) for d in arms.values()])); p0=pos[0]
print('positions',len(pos))
L={a:{p:lsm(arms[a][p]) for p in pos} for a in arms}
for a in arms:
    nll=np.array([-L[a][p][follow[p-p0]] for p in pos]); print(f'{a:4s} NLL/tok {nll.mean():.4f} +- {nll.std()/np.sqrt(len(nll)):.4f}')
ref=sys.argv[3]
for a in arms:
    if a==ref: continue
    kl=np.array([float((np.exp(L[ref][p])*(L[ref][p]-L[a][p])).sum()) for p in pos])
    top=np.mean([arms[ref][p].argmax()==arms[a][p].argmax() for p in pos])
    dn=np.array([-L[a][p][follow[p-p0]]+L[ref][p][follow[p-p0]] for p in pos])
    print(f'{ref}->{a}: KL mean {kl.mean():.2e} median {np.median(kl):.2e} max {kl.max():.2e}; top1 agree {top:.3f}; dNLL {dn.mean():+.4f} +- {dn.std()/np.sqrt(len(dn)):.4f}')
