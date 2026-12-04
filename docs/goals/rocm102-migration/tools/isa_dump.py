#!/usr/bin/env python3
"""Extract every gfx1103 code object from an executable's .hip_fatbin and write per-kernel metadata + ISA.

isa_dump.py SDK_ROOT EXE OUTDIR  ->  OUTDIR/co-*.o, OUTDIR/kernels.tsv (name, vgpr, sgpr, spills, scratch,
LDS, instruction counts by class), OUTDIR/all.s (disassembly).
"""
import os, re, struct, subprocess, sys, collections
sdk, exe, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
llvm = f"{sdk}/llvm/bin"
data = open(exe, "rb").read()
hdr = subprocess.run([f"{llvm}/llvm-readelf", "-S", "-W", exe], capture_output=True, text=True).stdout
m = re.search(r"\.hip_fatbin\s+PROGBITS\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)", hdr)
off, size = int(m.group(2), 16), int(m.group(3), 16)
fb = data[off:off + size]
# bundles start with uncompressed or compressed magic, 4096-aligned or packed; scan for both
starts = sorted({x.start() for x in re.finditer(rb"__CLANG_OFFLOAD_BUNDLE__|CCOB", fb)})
cos = []
for i, s in enumerate(starts):
    e = starts[i + 1] if i + 1 < len(starts) else len(fb)
    b = f"{out}/b{i:03d}.bundle"; open(b, "wb").write(fb[s:e])
    co = f"{out}/co-{i:03d}.o"
    r = subprocess.run([f"{llvm}/clang-offload-bundler", "--unbundle", "--type=o", f"--input={b}",
                        f"--output={co}", "--targets=hip-amdgcn-amd-amdhsa--gfx1103"], capture_output=True, text=True)
    os.remove(b)
    if r.returncode == 0 and os.path.getsize(co) > 0:
        cos.append(co)
    elif os.path.exists(co):
        os.remove(co)
print(f"{len(starts)} bundles, {len(cos)} gfx1103 code objects", file=sys.stderr)

def cls(op):
    if op.startswith(("global_load", "buffer_load", "flat_load", "scratch_load")): return "vmem_ld"
    if op.startswith(("global_store", "buffer_store", "flat_store", "scratch_store", "global_atomic")): return "vmem_st"
    if op.startswith(("s_load", "s_buffer_load")): return "smem"
    if op.startswith("ds_"): return "lds"
    if op.startswith(("v_dot", "v_wmma")): return "dot"
    if op.startswith("v_"): return "valu"
    if op.startswith(("s_waitcnt", "s_wait_")): return "wait"
    if op.startswith(("s_cbranch", "s_branch")): return "branch"
    if op.startswith("s_"): return "salu"
    return "other"

rows = {}
with open(f"{out}/all.s", "w") as fall:
    for co in cos:
        notes = subprocess.run([f"{llvm}/llvm-readelf", "--notes", co], capture_output=True, text=True).stdout
        for blk in re.split(r"\n\s+- \.", notes):
            name = re.search(r"\.name:\s+(\S+)", blk)
            if not name or not re.search(r"\.symbol:\s+\S+\.kd", blk): continue
            g = lambda k: (re.search(rf"\.{k}:\s+(\d+)", blk) or [None, "0"])[1]
            rows[name.group(1)] = dict(vgpr=g("vgpr_count"), sgpr=g("sgpr_count"), vspill=g("vgpr_spill_count"),
                                       sspill=g("sgpr_spill_count"), scratch=g("private_segment_fixed_size"),
                                       lds=g("group_segment_fixed_size"), co=os.path.basename(co))
        dis = subprocess.run([f"{llvm}/llvm-objdump", "-d", "--no-show-raw-insn", "--mcpu=gfx1103", co],
                             capture_output=True, text=True).stdout
        fall.write(dis)
        cur = None
        for line in dis.split("\n"):
            mm = re.match(r"^[0-9a-f]+ <(.+)>:", line)
            if mm: cur = mm.group(1); continue
            if cur and line.startswith("\t") and cur in rows:
                op = line.split()[0]
                c = rows[cur].setdefault("ops", collections.Counter()); c[cls(op)] += 1; c["total"] += 1
keys = ["total", "valu", "dot", "salu", "vmem_ld", "vmem_st", "smem", "lds", "wait", "branch"]
with open(f"{out}/kernels.tsv", "w") as f:
    f.write("name\tvgpr\tsgpr\tvspill\tsspill\tscratch\tlds\t" + "\t".join(keys) + "\n")
    for n, r in sorted(rows.items()):
        c = r.get("ops", {})
        f.write("\t".join([n, r["vgpr"], r["sgpr"], r["vspill"], r["sspill"], r["scratch"], r["lds"]] + [str(c.get(k, 0)) for k in keys]) + "\n")
print(f"{len(rows)} kernels", file=sys.stderr)
