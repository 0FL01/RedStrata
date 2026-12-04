#!/usr/bin/env python3
"""Compare two kernels.tsv (A=7.13, B=10.2): totals, scratch, spills, occupancy-relevant VGPR changes.
isa_diff.py A.tsv B.tsv [name-regex ...]"""
import sys, re, csv
def load(p): return {r["name"]: r for r in csv.DictReader(open(p), delimiter="\t")}
A, B = load(sys.argv[1]), load(sys.argv[2])
pats = sys.argv[3:]
common = sorted(set(A) & set(B))
print(f"kernels A {len(A)} B {len(B)} common {len(common)}")
num = lambda r, k: int(r[k])
tot = {k: (sum(num(A[n], k) for n in common), sum(num(B[n], k) for n in common)) for k in
       ["total", "valu", "dot", "salu", "vmem_ld", "vmem_st", "smem", "lds", "wait", "branch"]}
for k, (a, b) in tot.items(): print(f"  {k:8s} {a:9d} -> {b:9d} ({(b - a) / max(a, 1) * 100:+.1f}%)")
def occ(v):  # gfx11 wave32: 1536 VGPRs per SIMD lane-slice, granule 8 (wave32 alloc granularity 8 on gfx11 w32? use 16 waves cap)
    v = max(int(v), 1); g = 8; v = (v + g - 1) // g * g
    return min(16, 1536 // v)
sc = [(n, num(A[n], "scratch"), num(B[n], "scratch")) for n in common if num(A[n], "scratch") != num(B[n], "scratch")]
print(f"scratch changed in {len(sc)} kernels; max A {max(num(A[n],'scratch') for n in common)} B {max(num(B[n],'scratch') for n in common)}")
for n, a, b in sorted(sc, key=lambda x: -abs(x[2] - x[1]))[:15]: print(f"  scratch {a:6d} -> {b:6d}  {n[:110]}")
sp = [(n, A[n]["vspill"], B[n]["vspill"], A[n]["sspill"], B[n]["sspill"]) for n in common
      if (A[n]["vspill"], A[n]["sspill"]) != (B[n]["vspill"], B[n]["sspill"])]
print(f"spill counts changed in {len(sp)} kernels")
for r in sp[:15]: print(f"  vspill {r[1]}->{r[2]} sspill {r[3]}->{r[4]}  {r[0][:110]}")
oc = [(n, A[n]["vgpr"], B[n]["vgpr"]) for n in common if occ(A[n]["vgpr"]) != occ(B[n]["vgpr"])]
up = sum(occ(b) > occ(a) for _, a, b in oc); print(f"VGPR occupancy class changed in {len(oc)} kernels ({up} up, {len(oc) - up} down)")
for p in pats:
    print(f"== /{p}/")
    for n in common:
        if re.search(p, n):
            a, b = A[n], B[n]
            print(f"  {n[:100]}\n    vgpr {a['vgpr']}->{b['vgpr']} sgpr {a['sgpr']}->{b['sgpr']} scratch {a['scratch']}->{b['scratch']} lds {a['lds']}->{b['lds']} "
                  f"total {a['total']}->{b['total']} valu {a['valu']}->{b['valu']} dot {a['dot']}->{b['dot']} salu {a['salu']}->{b['salu']} "
                  f"vmem {a['vmem_ld']}->{b['vmem_ld']} lds_ops {a['lds']}->{b['lds']} wait {a['wait']}->{b['wait']}")
