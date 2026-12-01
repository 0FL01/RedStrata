#!/usr/bin/env python3
"""Summarize rocprofv3 CSVs from bench-prefill.sh with one output token (sixth argument)."""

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
        elif "mmvq_slots" in name or "rdna3_iq4nl" in name:
            group = "expert slot matvecs"
        elif "situ_rows" in name:
            group = "expert SiTU (incl. fused row quant)"
        elif "quantize_mmq_q8_1" in name:
            group = "MMQ activation quant (MoE and dense)"
        elif "moe_sum" in name:
            group = "MoE reduction"
        elif "flash_kernel" in name or "flash_lean_kernel" in name or "flash_h2_kernel" in name:
            flashes += 1
            group = "prefill flash attention"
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+", type=Path)
    for path in parser.parse_args().trace:
        print(path)
        summarize(path)


if __name__ == "__main__":
    main()
