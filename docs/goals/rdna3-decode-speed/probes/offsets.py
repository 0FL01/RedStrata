import struct, sys
p=sys.argv[1]; want=sys.argv[2:]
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
inf={}
for _ in range(nt):
    name=rstr(); (nd,)=rd('I'); dims=rd('Q'*nd); (tt,off)=rd('IQ'); inf[name]=(dims,tt,off)
base=(f.tell()+align-1)//align*align
for w in want:
    dims,tt,off=inf[w]; print(w, base+off, tt, *dims)
