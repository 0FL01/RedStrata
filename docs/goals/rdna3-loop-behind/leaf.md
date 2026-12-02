# P2 — Diagonal routed-slot replay

Run the CPU preparation and relink on Phoenix after the P1 `paired` capture. Put
`leaf-routes.py`, `leaf-build.py`, and `leaf.cpp` beside `paired.cpp` under the
private run's `src/`. Use the same built HIP Ninja directory as for `build.py`;
its `libstrata_kernels.a` must include the exact gfx11 grouped-slot entry point
from `92da40f5`. Neither step uses the GPU or changes that build directory.

```bash
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
work=$r/rdna3-loop-behind
release=$r/rdna3-swa-hot/public-end-clean-01
# Use the identical Ninja build passed to P1 build.py if different.
ninja_file=$(find "$release" -maxdepth 3 -name build.ninja -print -quit)
test -n "$ninja_file"
build=${ninja_file%/build.ninja}
# Change only this path to the completed P1 capture. A direct paired stderr
# file works too; the extractor ignores non-CASE/non-ROUTE lines.
trace=$work/paired-01/guard/command.log
prep=$work/leaf-prep-01
mkdir "$prep"
python3 -B "$work/src/leaf-routes.py" "$trace" "$prep/diagonal.tape" 2>"$prep/coverage.json"
python3 -B "$work/src/leaf-build.py" "$build" "$prep/bin"
```

The operator owning the GPU guard can then run the following. `run.sh` supplies
the same `$model` used by the P1 capture, the lock, guard, and service lifecycle.
Use a fresh prep and guarded run name for a second experiment.

For the reported `leaf-01` and `actual-routes-24`, pass `--max-per-layer=3`
to the extractor and `4` (not `8`) to `leaf`. The second trace is the
per-row W1 route path of the live LB3 V-sharing policy, not canonical W1
projected onto a hypothetical diagonal.

```bash
bash "$work/src/run.sh" leaf-bench-01 bash -ec \
  'exec "$1" "$model" "$2" 8 >"$out/slots.csv"' \
  leaf "$prep/bin/leaf" "$prep/diagonal.tape"
```

### Selection and interpretation

- For physical layer `L` and newest absolute position `t`, W2 uses
  `(t−1,L+12),(t,L)`; W3 adds `(t−2,L+24)` first. Each row contributes its eight
  IDs in router order. Rows never cross cases or get shifted to cover missing
  routes. `coverage.json` reports the observed span (exclusive end), missing
  eligible windows **inside** that span, and complete/written multiplicity by
  width. Unlogged positions outside the observed span cannot be counted. Run
  preparation with `--max-per-layer=0` to keep every complete window; the default
  keeps up to eight evenly spaced windows per case/layer/width, including C1.
- The leaf uses actual joined gate/up and down matrices from the traced model;
  only used experts are uploaded, one tensor at a time. Gate/up shares one
  seeded Q8_1 row per token; down uses one seeded Q8_1 row per route slot.
  The same pointers, inputs, and destinations are compared in separate
  eight-slot calls (`independent_us`), one independent-slot launch (`flat_us`),
  and, when supported, one weight-reusing launch (`grouped_us`). A blank
  `grouped_us` means the shipped entry point declined that format or route; use
  `flat_us` for its fallback. C1 and unsupported grouped formats still have the
  independent and flat controls.
- The leaf checks every FP32 output bit before timing each arm. Events time the
  whole W2/W3 set in µs, on one stream with ABBA or ABCCBA ordering, repeated on
  each window. Compare like-for-like by `width`, tensor, and `maxcount`; the
  pairing key is `(case,anchor,layer,width,tensor)`. A grouped-policy result
  should include its flat fallbacks rather than averaging eligible windows only.
  `slots - unique` measures potential pointer reuse; multiplying by
  `expert_bytes` gives logical matrix bytes, not measured DRAM traffic.
- These are warm comparisons of GPU-accessible MoE matrix products with
  canonical P1 routes. They exclude router, norm, SiTU/quantization, MoE
  accumulation, placement changes, KV/short conv, launches outside the leaf,
  and changes to the route distribution once an LB policy starts generating.
  Neither leaf parity nor a leaf win establishes full-model parity or ITL.
