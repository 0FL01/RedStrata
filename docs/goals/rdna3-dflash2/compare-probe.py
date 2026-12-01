#!/usr/bin/env python3
"""Summarize same-history W1 and DFlash2 traces with no raw state output."""

import re
import sys
from pathlib import Path

source, run = map(Path, sys.argv[1:])
sys.path.insert(0, str(source / "rdna2-rnd/dflash2/divergence"))
from compare import load, stat

logs = [(run / f"k{k}.guard/stderr").read_text() for k in (0, 1)]
meta = [re.search(r"DIV_PLACEMENT slots=(\d+) layout=(\w+) swaps=(\d+) mode=(\w+) n=(\d+)", log) for log in logs]
assert all(meta), "missing placement diagnostics"
assert meta[0].groups()[:3] == meta[1].groups()[:3], "placement mismatch"
print("placement:", [m.groups() for m in meta])
a, b = [load(run / f"k{k}.dvt1") for k in (0, 1)]
assert sorted(a) == sorted(b) == [4096, 4097], "capture did not include both selected rows"
for at in sorted(a):
    shared = [k for k in b[at] if k in a[at]]
    assert a[at][-1, "input_ids"] == b[at][-1, "input_ids"], "different forced input"
    assert a[at][-1, "embedding"] == b[at][-1, "embedding"], "embedding mismatch"
    changed = []
    for key in shared:
        kind, data = a[at][key]
        kind_b, data_b = b[at][key]
        assert kind == kind_b and len(data) == len(data_b), (at, key)
        if data != data_b:
            if key[1] == "moe_cpu_sum":
                # GPU-only MoE need not leave this scratch array meaningful.
                continue
            changed.append(stat(key[0], key[1], kind, data, data_b))
    print(at, len(shared), "shared stages, first differences:")
    for item in changed[:8]:
        print(item)
    print("logits:", next((x for x in changed if x["stage"] == "softcapped_logits"), "exact"))
