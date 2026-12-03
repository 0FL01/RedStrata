#!/usr/bin/env python3
"""For F32 tensors: are they exactly BF16 / F16 representable (lossless narrowing)?"""
import sys, json, struct, numpy as np, collections
sys.path.insert(0, sys.argv[3]); import gguf_inv
p=sys.argv[1]
f=open(p,'rb'); data=np.memmap(p,dtype=np.uint8,mode='r')
# re-parse to get offsets
import struct
rd=lambda fmt: struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
magic,ver=rd('4sI'); nt,nkv=rd('QQ')
def rstr(): (n,)=rd('Q'); return f.read(n).decode('utf-8','replace')
def skip(t):
    sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t in sz: f.read(sz[t]); return
    if t==8: rstr(); return
    if t==9:
        (et,n)=rd('IQ')
        for _ in range(n): skip(et)
align=32
for _ in range(nkv):
    k=rstr(); (t,)=rd('I')
    if k=='general.alignment': (align,)=rd('I')
    else: skip(t)
infos=[]
for _ in range(nt):
    name=rstr(); (nd,)=rd('I'); dims=rd('Q'*nd); (tt,off)=rd('IQ'); infos.append((name,dims,tt,off))
base=(f.tell()+align-1)//align*align
agg=collections.defaultdict(lambda:[0,0,0,0])
for name,dims,tt,off in infos:
    if tt!=0: continue
    n=int(np.prod(dims)); a=np.frombuffer(data,dtype=np.uint32,count=n,offset=base+off)
    bf=(a&0xFFFF)==0
    x=a.view(np.float32); f16=(x.astype(np.float16).astype(np.float32)==x)
    key=name.split('.')[2] if name.startswith('blk') else name
    g=agg[key]; g[0]+=n; g[1]+=int(bf.sum()); g[2]+=int(f16.sum()); g[3]+=1
for k,(n,bf,f16,c) in sorted(agg.items(), key=lambda x:-x[1][0]):
    print(f'{k:28s} tensors={c:3d} elems={n:9d}  bf16-exact={bf/n*100:6.2f}%  f16-exact={f16/n*100:6.2f}%')
