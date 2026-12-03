#!/usr/bin/env python3
"""Inventory GGUF tensors: name, type, shape, bytes. Minimal parser, no deps."""
import struct, sys, json, collections
# ggml type -> (block elems, block bytes)
T = {0:("F32",1,4),1:("F16",1,2),2:("Q4_0",32,18),3:("Q4_1",32,20),6:("Q5_0",32,22),7:("Q5_1",32,24),8:("Q8_0",32,34),
     10:("Q2_K",256,84),11:("Q3_K",256,110),12:("Q4_K",256,144),13:("Q5_K",256,176),14:("Q6_K",256,210),15:("Q8_K",256,292),
     16:("IQ2_XXS",256,66),17:("IQ2_XS",256,74),18:("IQ3_XXS",256,98),19:("IQ1_S",256,50),20:("IQ4_NL",32,18),21:("IQ3_S",256,110),
     22:("IQ2_S",256,82),23:("IQ4_XS",256,136),24:("I8",1,1),25:("I16",1,2),26:("I32",1,4),27:("I64",1,8),28:("F64",1,8),29:("IQ1_M",256,56),30:("BF16",1,2)}
def main(p):
    f=open(p,'rb'); rd=lambda fmt: struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
    magic,ver=rd('4sI'); nt,nkv=rd('QQ')
    def rstr(): (n,)=rd('Q'); return f.read(n).decode('utf-8','replace')
    def rval(t):
        sc={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
        if t in sc: return rd(sc[t])[0]
        if t==8: return rstr()
        if t==9:
            (et,n)=rd('IQ'); return [rval(et) for _ in range(n)]
        raise ValueError(t)
    kv={}
    for _ in range(nkv):
        k=rstr(); (t,)=rd('I'); v=rval(t); kv[k]=v if not isinstance(v,list) or len(v)<64 else f'<list {len(v)}>'
    out=[]
    for _ in range(nt):
        name=rstr(); (nd,)=rd('I'); dims=rd('Q'*nd); (tt,off)=rd('IQ')
        tn,be,bb=T.get(tt,(str(tt),1,0)); ne=1
        for d in dims: ne*=d
        out.append(dict(name=name,type=tn,dims=list(dims),bytes=ne//be*bb))
    return kv,out
if __name__=='__main__':
    kv,ts=main(sys.argv[1])
    json.dump(dict(kv={k:v for k,v in kv.items() if 'token' not in k},tensors=ts),open(sys.argv[2],'w'),indent=0)
    agg=collections.defaultdict(lambda:[0,0,set()])
    for t in ts:
        parts=t['name'].split('.')
        key=parts[2] if parts[0]=='blk' else t['name']
        if parts[0]=='blk': key='.'.join(parts[2:-1]) if len(parts)>3 else parts[2]
        a=agg[key]; a[0]+=1; a[1]+=t['bytes']; a[2].add(t['type'])
    for k,(n,b,ty) in sorted(agg.items(), key=lambda x:-x[1][1]):
        print(f"{k:40s} n={n:3d} {b/2**20:10.1f} MiB  {','.join(sorted(ty))}")
    print('total MiB', sum(t['bytes'] for t in ts)/2**20)
