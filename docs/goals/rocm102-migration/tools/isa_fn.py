#!/usr/bin/env python3
"""Opcode mix of named kernels in two all.s dumps (A, B): VOPD dual-issue, dot, waits, VMEM, SALU, branches.
isa_fn.py A.s B.s REGEX..."""
import sys, re, collections
def funcs(path, pats):
    out = {}; cur = None; body = []
    with open(path) as f:
        for line in f:
            m = re.match(r"^[0-9a-f]+ <(.+)>:", line)
            if m:
                if cur: out[cur] = body
                cur = m.group(1) if any(re.search(p, m.group(1)) for p in pats) else None; body = []
            elif cur and line.startswith("\t"):
                body.append(line.split()[0])
    if cur: out[cur] = body
    return out
pats = sys.argv[3:]
A, B = funcs(sys.argv[1], pats), funcs(sys.argv[2], pats)
def mix(ops):
    c = collections.Counter()
    for o in ops:
        c["total"] += 1
        if o.startswith("v_dual_"): c["vopd"] += 1
        if o.startswith("v_dot") or "_dot" in o: c["dot"] += 1
        if o.startswith(("s_waitcnt", "s_wait_")): c["wait"] += 1
        if o.startswith(("global_load", "buffer_load")): c["vmem"] += 1
        if o.startswith("s_") and not o.startswith(("s_waitcnt", "s_cbranch", "s_branch")): c["salu"] += 1
        if o.startswith("v_") and not o.startswith("v_dual_"): c["valu"] += 1
        if o.startswith(("v_mul_lo_u32", "v_mul_hi_u32", "v_mad_u64")): c["qrate"] += 1
        if o.startswith(("s_cbranch", "s_branch")): c["br"] += 1
        if o.startswith("s_delay_alu"): c["delay"] += 1
    return c
keys = ["total", "valu", "vopd", "dot", "salu", "delay", "wait", "vmem", "qrate", "br"]
for n in sorted(set(A) & set(B)):
    a, b = mix(A[n]), mix(B[n])
    print(n[:110]); print("   " + "  ".join(f"{k} {a[k]}->{b[k]}" for k in keys))
