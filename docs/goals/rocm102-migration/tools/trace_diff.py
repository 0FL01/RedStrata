#!/usr/bin/env python3
"""Per-token decode kernel time, A vs B (rocprofv3 kernel-trace CSV dirs), softcap_kernel = token boundary.
Also prefill kernel totals by family (before the first decode token).
trace_diff.py DIR_A DIR_B [top]"""
import csv, sys, collections, glob
def short(n):
    n = n.replace('(anonymous namespace)::', '').replace('void ', '')
    depth = 0
    for i, c in enumerate(n):
        if c == '<': depth += 1
        elif c == '>': depth -= 1
        elif c == '(' and depth == 0: return n[:i][:120]
    return n[:120]
def load(d):
    f = glob.glob(f'{d}/**/run_kernel_trace.csv', recursive=True)[0]
    K = sorted((int(r['Start_Timestamp']), int(r['End_Timestamp']), short(r['Kernel_Name'])) for r in csv.DictReader(open(f)))
    mk = [i for i, k in enumerate(K) if 'softcap_kernel' in k[2]]
    # decode: tokens between consecutive markers, skip the first interval (prefill tail)
    i0, i1 = mk[1], mk[-1]; ntok = len(mk) - 2
    dec = K[i0 + 1:i1 + 1]
    wall = (K[i1][1] - K[i0][1]) / ntok / 1e6
    agg = collections.defaultdict(float); cnt = collections.Counter()
    for s, e, n in dec: agg[n] += (e - s) / ntok / 1e3; cnt[n] += 1
    gaps = sum(max(0, dec[j + 1][0] - dec[j][1]) for j in range(len(dec) - 1)) / ntok / 1e6
    pre = collections.defaultdict(float)
    for s, e, n in K[:mk[0]]: pre[n] += (e - s) / 1e6
    return dict(wall=wall, ntok=ntok, agg=agg, cnt={k: v / ntok for k, v in cnt.items()}, gaps=gaps, pre=pre,
                pre_wall=(K[mk[0]][1] - K[0][0]) / 1e9)
A, B = load(sys.argv[1]), load(sys.argv[2]); top = int(sys.argv[3]) if len(sys.argv) > 3 else 30
sa, sb = sum(A['agg'].values()) / 1e3, sum(B['agg'].values()) / 1e3
print(f"decode: tokens {A['ntok']}/{B['ntok']} wall/token {A['wall']:.3f} -> {B['wall']:.3f} ms; kernel sum {sa:.3f} -> {sb:.3f}; gaps {A['gaps']:.3f} -> {B['gaps']:.3f}")
keys = sorted(set(A['agg']) | set(B['agg']), key=lambda k: -max(A['agg'].get(k, 0), B['agg'].get(k, 0)))
print("   A us/tok   B us/tok    delta   n/tok  kernel")
for k in keys[:top]:
    a, b = A['agg'].get(k, 0), B['agg'].get(k, 0)
    print(f"  {a:9.1f}  {b:9.1f}  {b - a:+8.1f}  {B['cnt'].get(k, A['cnt'].get(k, 0)):6.1f}  {k}")
d = sorted(keys, key=lambda k: B['agg'].get(k, 0) - A['agg'].get(k, 0))
print("largest decode deltas:", ", ".join(f"{k.split('::')[-1][:40]} {B['agg'].get(k,0)-A['agg'].get(k,0):+.1f}" for k in d[:5] + d[-5:]))
pa, pb = sum(A['pre'].values()), sum(B['pre'].values())
print(f"prefill: span {A['pre_wall']:.2f} -> {B['pre_wall']:.2f} s; kernel sum {pa / 1e3:.3f} -> {pb / 1e3:.3f} s")
pk = sorted(set(A['pre']) | set(B['pre']), key=lambda k: -max(A['pre'].get(k, 0), B['pre'].get(k, 0)))
for k in pk[:top]:
    a, b = A['pre'].get(k, 0), B['pre'].get(k, 0)
    print(f"  {a:9.1f}  {b:9.1f} ms  {b - a:+8.1f}  {k}")
