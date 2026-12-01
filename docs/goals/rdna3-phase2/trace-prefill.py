#!/usr/bin/env python3
"""Summarize one-output prefill traces or multi-output 780M Q5_K-head serial traces."""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path


def rows(path, suffix):
    for file in sorted(path.rglob(f"*_{suffix}_trace.csv")):
        with file.open(newline="") as stream:
            yield from csv.DictReader(stream)


def interval(row):
    return int(row["Start_Timestamp"]), int(row["End_Timestamp"])


def union(intervals):
    end = total = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(b, end)
    return total


def summarize(path):
    kernels = sorted(rows(path, "kernel"), key=lambda r: int(r["Start_Timestamp"]))
    # The first prompt stream norm follows model load and the backend warmup. With one output
    # ID the remaining dispatches are prompt plus the logits head, not serial decode.
    start = next(i for i, row in enumerate(kernels) if "rms_norm_kernel" in row["Kernel_Name"])
    kernels = kernels[start:]
    lo, hi = interval(kernels[0])[0], max(interval(row)[1] for row in kernels)
    copies = [row for row in rows(path, "memory_copy") if lo <= interval(row)[0] < hi]
    api = [row for row in rows(path, "hip_api") if lo <= interval(row)[0] < hi]
    busy = union([interval(row) for row in kernels + copies])
    print(f"span {(hi-lo)/1e6:.2f} ms; GPU busy union {busy/1e6:.2f} ms; gap {(hi-lo-busy)/1e6:.2f} ms")
    groups, tiles, counts = Counter(), Counter(), Counter()
    flashes = 0
    for row in kernels:
        name = row["Kernel_Name"]
        a, b = interval(row)
        dt = b - a
        mmq = re.search(r"\bmul_mat_q<\(ggml_type\)(\d+), (\d+), (true|false)>", name)
        if mmq:
            qt, j, fallback = mmq.groups()
            shape = (qt, j, fallback, row["Workgroup_Size_X"], row["Workgroup_Size_Y"], row["VGPR_Count"],
                     row["LDS_Block_Size"])
            tiles[shape] += dt
            counts[shape] += 1
            group = "MMQ Q2_0" if qt == "42" else "MMQ other (MoE and dense)"
        elif "pilot_rco_down" in name:
            group = "experimental register-reuse RCO MMQ"
        elif "pilot_wmma_ctrl" in name or "ctrl_wmma_kernel" in name:
            group = "split-half controller WMMA (pilot also BF16)"
        elif "mmvq_slots" in name or "rdna3_iq4nl" in name:
            group = "expert slot matvecs"
        elif "situ_rows" in name:
            group = "expert SiTU (incl. fused row quant)"
        elif "quantize_mmq_q8_1" in name:
            group = "MMQ activation quant (MoE and dense)"
        elif "moe_sum" in name:
            group = "MoE reduction"
        elif any(k in name for k in ("flash_kernel", "flash_lean_kernel", "flash_h2_kernel", "pilot_wmma_flash")):
            # Inkling runs 48 visits per prompt batch, with every sixth visit global.
            group = "prefill flash attention / " + ("global" if flashes % 6 == 5 else "SWA")
            flashes += 1
        elif "copy2_kernel" in name:
            group = "router/table copy kernels"
        elif "gemv_rows_dual" in name:
            group = "dual row projections (incl. router)"
        else:
            group = "other kernels"
        groups[group] += dt
        counts[group] += 1
    for row in copies:
        a, b = interval(row)
        group = row["Direction"]
        groups[group] += b - a
        counts[group] += 1
    for row in api:
        if row["Function"] == "hipEventSynchronize":
            a, b = interval(row)
            groups["host hipEventSynchronize (overlaps GPU)"] += b - a
            counts["host hipEventSynchronize (overlaps GPU)"] += 1
    print(f"flash dispatches: {flashes}")
    for group, dt in groups.most_common():
        print(f"{dt/1e6:9.2f} ms / {counts[group]:5d}  {group}")
    for shape, dt in tiles.most_common(24):
        qt, j, fallback, x, y, vgpr, lds = shape
        print(f"{dt/1e6:9.2f} ms / {counts[shape]:5d}  "
              f"MMQ type={qt} J={j} fallback={fallback} WG={x}×{y} VGPR={vgpr} LDS={lds}")


def summarize_decode(path):
    kernels = sorted(rows(path, "kernel"), key=lambda r: int(r["Start_Timestamp"]))

    def head(row):
        return "rdna3_mmvq::kq_kernel<13, 1," in row["Kernel_Name"] and int(row["Grid_Size_X"]) > 1_000_000

    heads = [row for row in kernels if head(row)]
    if len(heads) < 2:
        raise ValueError(f"{path}: need at least two serial Q5_K head dispatches")
    n = len(heads) - 1
    lo, hi = interval(heads[0])[1], interval(heads[-1])[1]
    steps = [row for row in kernels if lo <= interval(row)[0] < hi]
    groups, counts = Counter(), Counter()
    for row in steps:
        name = row["Kernel_Name"]
        if head(row):
            group = "Q5_K head"
        elif any(k in name for k in ("mmvq_slots_kernel", "iq4nl_slots", "pilot_slot_groups")):
            group = "expert slots"
        elif any(k in name for k in ("decode_q8_kernel", "decode_combine_kernel")):
            group = "attention (+ combine)"
        elif any(k in name for k in ("mmvq", "gemv", "gemm", "control", "mix", "norm", "quantize")):
            group = "projections, controllers, norms and quantization"
        else:
            group = "other kernels"
        start, end = interval(row)
        groups[group] += end - start
        counts[group] += 1
    busy = union([interval(row) for row in steps])
    print(f"{n} intervals: {(hi-lo)/n/1e6:.3f} ms/token, kernel union {busy/n/1e6:.3f} ms/token, "
          f"uncovered {(hi-lo-busy)/n/1e6:.3f} ms/token")
    for group, dt in groups.most_common():
        print(f"{dt/n/1e6:9.3f} ms/token / {counts[group]:6d}  {group}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", action="store_true", help="summarize the serial decode tail (gfx1103 Q5_K head)")
    parser.add_argument("trace", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.trace:
        print(path)
        (summarize_decode if args.decode else summarize)(path)


if __name__ == "__main__":
    main()
