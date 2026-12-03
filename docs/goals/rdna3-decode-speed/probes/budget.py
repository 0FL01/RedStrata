#!/usr/bin/env python3
"""Per-token weight bytes for one Inkling-2-Mini W1 decode token (48 visits), from inventory.json."""
import json, sys, collections, re
inv=json.load(open(sys.argv[1])); ts={t['name']:t for t in inv['tensors']}
def phys(v): return v if v<6 else (6+(v-6)%12 if v<42 else 18+(v-42))
Q2_0=(32,10)  # assumed: 32 x 2-bit + fp16 scale
for t in inv['tensors']:
    if t['type']=='42':
        ne=1
        for d in t['dims']: ne*=d
        t['bytes']=ne//32*10; t['type']='Q2_0?'
cat=collections.defaultdict(float); per_layer_types=collections.defaultdict(set)
for v in range(48):
    L=phys(v)
    for name,t in ts.items():
        m=re.match(rf'blk\.{L}\.(.+)\.weight$',name) or re.match(rf'blk\.{L}\.(.+)$',name)
        if not m: continue
        k=m.group(1).replace('.weight','')
        b=t['bytes']
        if k.endswith('_exps'): b=b/128*8; k=k+f'[{t["type"]}]'
        cat[k]+=b
cat['output.weight(head)']=ts['output.weight']['bytes']
cat['token_embd(row)']=2304*2
tot=sum(cat.values())
for k,b in sorted(cat.items(), key=lambda x:-x[1]):
    if b>1e5: print(f'{k:40s} {b/1e6:9.2f} MB  {100*b/tot:5.1f}%  @80GB/s {b/80e9*1e3:6.2f} ms')
print(f'TOTAL {tot/1e6:.1f} MB/token  -> roofline @80GB/s {tot/80e9*1e3:.2f} ms ({80e9/tot:.1f} tok/s), @70 {tot/70e9*1e3:.2f} ms')
for n in ['blk.0.attn_rel.weight','blk.6.loop_q_ctrl_down.weight','blk.6.loop_q_ctrl_forget.weight','blk.0.ffn_gate_inp.weight','blk.0.ffn_gate_up_exps.weight','blk.0.ffn_down_exps.weight','blk.5.attn_k_conv_proj.weight','blk.0.attn_sink_proj.weight','blk.6.loop_msg_query.weight']:
    if n in ts: print(n, ts[n]['type'], ts[n]['dims'])
print(sorted({(t['name'].split('.')[1], t['type']) for t in inv['tensors'] if 'exps' in t['name']}, key=lambda x:int(x[0])))
