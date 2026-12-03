#!/usr/bin/env python3
"""Lossless-representation audit of Inkling-2-Mini tensors read per W1 token.
For float tensors (BF16 and BF16-exact F32): sign/exponent/mantissa bits actually used.
For quantized blocks: the fp16 scale fields (distinct values, exponent span) and all-zero blocks.
Reports a fixed-rate exact repacking bound per tensor family."""
import sys, struct, collections, math
import numpy as np
p=sys.argv[1]
f=open(p,'rb'); rd=lambda fmt: struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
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
inf=[]
for _ in range(nt):
    name=rstr(); (nd,)=rd('I'); dims=rd('Q'*nd); (tt,off)=rd('IQ'); inf.append((name,dims,tt,off))
base=(f.tell()+align-1)//align*align
data=np.memmap(p,dtype=np.uint8,mode='r')
# block layouts: type -> (elems per block, bytes per block, [offsets of fp16 scale fields])
BL={21:(256,110,[0]),18:(256,98,[0]),16:(256,66,[0]),17:(256,74,[0]),22:(256,82,[0]),19:(256,50,[0]),20:(32,18,[0]),
    12:(256,144,[0,2]),13:(256,176,[0,2]),14:(256,210,[208]),23:(256,136,[0]),8:(32,34,[0]),42:(64,18,[0])}
fam=collections.defaultdict(lambda: collections.defaultdict(float))
def famname(n):
    s=n.split('.'); return s[2] if s[0]=='blk' else n
def float_stats(u16, key):
    e=(u16>>7)&0xFF; m=u16&0x7F
    nz=u16[(u16&0x7FFF)!=0]
    ev=np.unique(e[(u16&0x7FFF)!=0])
    tz=7
    if nz.size:
        mm=nz&0x7F
        for k in range(7):
            if np.any(mm & (1<<k)): tz=k; break
    F=fam[key]; F['n']+=u16.size; F['zeros']+=int(np.sum((u16&0x7FFF)==0))
    F['emin']=min(F.get('emin',255),int(ev.min()) if ev.size else 255); F['emax']=max(F.get('emax',0),int(ev.max()) if ev.size else 0)
    F['mant_tz']=min(F.get('mant_tz',7),tz)
    F['ndistinct_e']=max(F.get('ndistinct_e',0),ev.size)
for name,dims,tt,off in inf:
    n=int(np.prod(dims)); o=base+off; key=famname(name)
    if tt==30:   # BF16
        u=np.frombuffer(data,dtype=np.uint16,count=n,offset=o); float_stats(u,key+'[BF16]')
    elif tt==0:
        u=np.frombuffer(data,dtype=np.uint32,count=n,offset=o)
        if np.all((u&0xFFFF)==0): float_stats((u>>16).astype(np.uint16),key+'[F32=BF16]')
    elif tt in BL:
        qk,bb,soffs=BL[tt]; nb=n//qk
        blk=np.frombuffer(data,dtype=np.uint8,count=nb*bb,offset=o).reshape(nb,bb)
        for so in soffs:
            h=blk[:,so:so+2].copy().view(np.uint16).ravel()
            F=fam[f'{key}[{tt}].scale@{so}']; F['n']+=h.size
            F['distinct']=max(F.get('distinct',0),np.unique(h).size)
            e=(h>>10)&0x1F; F['emin']=min(F.get('emin',31),int(e.min())); F['emax']=max(F.get('emax',0),int(e.max()))
            F['zero_scale']+=int(np.sum((h&0x7FFF)==0)); F['neg']+=int(np.sum(h>>15))
        F=fam[f'{key}[{tt}]']; F['n']+=nb; F['bytes']+=nb*bb
        payload=blk[:, max(soffs)+2 if tt!=14 else 0: (bb if tt!=14 else 208)]
        F['allzero_payload']+=int(np.sum(~payload.any(axis=1)))
for k in sorted(fam):
    print(k, {a:(round(b,4) if isinstance(b,float) else b) for a,b in fam[k].items()})
