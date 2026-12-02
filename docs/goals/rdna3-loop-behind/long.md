# Long-context historical K/V crossover

## Run

Place the `long*` files in the private run's `src/` on Phoenix. CPU prep uses the
same rendered C++ debug task suffix as the short crossover (`inputs/2.ids`).
Each prompt has exactly 4096 or 8192 IDs, ending in the **same complete suffix**.
`long-build.py` reuses the release Ninja objects and substitutes only a private
`inkling2.cu` overlay and the driver `main`; the engine starts no server.

```bash
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
work=$r/rdna3-loop-behind
release=$r/rdna3-swa-hot/public-end-clean-01
source "$r/rdna3-780m/paths.sh"
"$py" -B "$work/src/long-analysis.py" prepare \
  "$r/rdna3-780m/prompt-65536.ids" "$work/inputs/2.ids" "$work/long-inputs-01"
"$py" -B "$work/src/long-build.py" "$release/build" "$work/long-bin-01"
sha256sum "$work/long-inputs-01/"*.ids
```

Only the GPU guard owner runs this step. The existing wrapper supplies the
frozen placement settings, lock and guard. Use a fresh run name on retries.

```bash
bash "$work/src/run.sh" long-01 bash -ec \
  'exec "$1/long-bin-01/long-probe" "$model" "$1/long-inputs-01/4096.ids" "$1/long-inputs-01/8192.ids" "$out/capture"' \
  long "$work"
"$py" -B "$work/src/long-analysis.py" score "$work/long-01/capture" > "$work/long-01/scores.json"
```

## What is compared and checked

- The driver performs **one full three-pass Q8 prefill per length** (batch
  2048) in a single engine with the same allocation geometry. It feeds the
  final prompt row natively, uses the stock argmax as the fixed input to the
  following serial row, and never advances to a second generated row. There
  are 16 one-row calls per length, including before/after controls.
- For each of physical layers **10/16 (SWA)** and **11/17 (global)**, run K-only,
  V-only, and K+V interventions at pass 1 with Coda. Immediately before that
  layer, the overlay replaces the chosen K/V **code and scale** descriptors
  with those of visit `layer+24` (pass 3 of the same physical layer). Thus the
  fused head store writes the **current pass-1 row** into the swapped plane and
  the attention kernel reads the existing deeper past. The original host
  descriptors are restored after the layer. Convolution addresses, current
  query/relative/gate/sink, and any unselected layer remain on the ordinary
  pass-1 path.
- The starting snapshot restores all convolution taps and the 1023 SWA rows
  that the probe can read. The full global prefix `[0,pos)` persists in place:
  each probe makes only current-position global writes, and every visited
  current K/V row is written before reading, even through redirected planes.
  The driver checks one redirect per arm, the exact visit set, identical
  upstream captures, and bitwise-equal target Q/relative/gate/sink and current
  packed Q8 K/V against early. At `pos−1` each selected K/V side must equal its
  pass-3 snapshot, and each unselected side must equal pass 1. Both stock and
  early before/after controls must match in every captured byte and all logits.
- `capture/{4096,8192}/complete.tsv` is written only after these checks pass.
  Per arm, `*-attention.f32` is little-endian FP32 `[48,24,128]`, indexed by
  logical visit and query head. It is the real `att_` vector after attention
  (including sink/gate) and before output projection. Pass-1 arms mark skipped
  visits 18–41 with NaNs. `*-logits.f32` contains exactly 200058 FP32 values.
  The scorer rechecks all tapes, controls, and upstream attention, then reports
  direct target vector distances (also per query head), subsequent Core and
  Coda attention distances, and full-vocabulary KL/top-1 against both readouts.
  At layer 17 there is no later Core visit in the pass-1 path; Coda remains.
  This is a fixed-row mechanism test with a real task suffix, not a task grade
  or a throughput benchmark.
