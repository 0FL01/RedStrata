# B4: replay the assignment, not the arithmetic

Research overlay only; start from `git archive aa510b52` in a new private source directory. Apply
`b4-prefill.patch` and use the goal's full gfx1103 CMake build. Do not mix the changed `Engine` layout
with existing objects. This is **not** an option in the production binary. The hardware build and
RECON inputs are under `phoenix-uma-native/b4-diagnostic-01` and the run paths in the goal.

The tape covers the first native text `GEN` after `RESTORE` in a fresh worker, until first output.
Run the existing `live198` graded harness with the same model, SAVE, template, quota, input IDs and
adaptive share. Set **one** of `STRATA_B4_PREFILL_RECORD=/new/path` or
`STRATA_B4_PREFILL_REPLAY=/existing/path`. First record independent runs, then replay each tape into
the same configuration and the opposite pack setting. For example, from the private run directory:

```bash
STRATA_B4_PREFILL_RECORD="$PWD/trace-a.tsv" bash run.sh NEW_A b4-diagnostic-01/build/strata-poly live198 Delastic
STRATA_B4_PREFILL_REPLAY="$PWD/trace-a.tsv" bash run.sh NEW_B b4-diagnostic-01/build/strata-poly live198 Helastic
python3 compare.py trace-a.tsv NEW_B/Helastic/stderr NEW_A/Delastic/wire.jsonl NEW_B/Helastic/wire.jsonl --expect-replay
```

Replay checks the wire digest, position, visit, physical layer, batch, formats, dispatch parameters,
per-expert counts, ordered routes, eligible experts and resident slot layout. It reapplies the same
prefix of the CPU-eligible list. A shape mismatch, unused entry or absence of mixed work fails the
replay, rather than falling back to an arbitrary split. The tape keeps fingerprints of the FP32 router
weights and the overlapping CPU/GPU timings; they are observations, not the replay key. Do not add the
two times or report capture timing as production throughput. W1, sub-32-row evaluation, later tool turns
and arithmetic within each backend are untouched. Compare the **first** generated sequence separately
from the final grade; later turns run without the tape.

For `b4-quarter-tape-01`, apply the same overlay, then widen just its diagnostic guard in
`src/poly/engine.cpp`: replace `!(opt_.cpu_share < 0)` in the `if (visit < 0 || ahead || freeze_experts_ …)`
check with `!(opt_.cpu_share < 0 || opt_.cpu_share == 0.25f)`. Build in a separate directory. Record
`split198 Helastic` into `q.tsv`; replay it into `live198 Delastic Helastic`. Replay the successful
`b4-diagnostic-01/b.tsv` in the reverse direction using `split198 Helastic`. This does not set the
quarter fraction when running adaptive: all unforced decisions still use the real host estimate.

To compare just prompt-end state without the diagnostic overlay, build the private prompt with
`PYTHONPATH=source "$py" -B b4-input.py "$PWD" "$PWD/b4-inputs-01/cpp.ids"` (directory must exist).
Then `run.sh NEW ELF b4-state Helastic1 Helastic2` and repeat with `b4-state-quarter`. Compare both
canonical `save.sve` files within each series. This uses one output to observe the committed prompt;
its wire length differs from the graded case and it cannot use the graded tape.

For timing observations independent of the graded tasks use `PHOENIX_CAL_ROWS=N bash run.sh NEW ELF
b4-cal Helastic` (restore the frozen 63,488-row documentation prefix and append `N+1` rows). At N =
32 / 48 / 64 / 96 / 128 / 192 / 256, `b4-cal64-*-01` had 23 / 33 / 25 / 38 / 43 / 48 / 48 mixed
visits out of 48. At 32 rows 13.13% of all routed rows went to the CPU, median mixed CPU/GPU-side
time 5.67/10.39 ms; at 256, 9.26%, 27.05/24.15 ms. The two clocks overlap; this is not CPU-only or
GPU-only bandwidth. These v1 tapes do not distinguish bounce vs packed payload for fitting a cost table.

## Independent cost calibration (research only)

Apply [`cost/b4-cost.patch`](cost/b4-cost.patch) **after** the replay patch and build a second private
HIP target. Leave `STRATA_B4_COST_TABLE` unset for observation. Record `b4-cal` with adaptive placement,
pack on and widths **32, 64, 128, 256**, one fresh worker per width. The enhanced tape counts CPU
rows/groups, cached/staged GPU rows and active launch groups, and nominal packed vs bounce payload.
This payload is not measured bus traffic. For the extended series use the same four widths twice more,
setting `PHOENIX_CAL_SUFFIX_AT` to **8192**, then **20000** to append other documentation excerpts to
the unchanged 63,488-row SAVE. No held-out agent input, grade or answer enters the fit.

Run `python3 fit.py NEW_TABLE /absolute/path/to/each/Helastic.tsv …` with the [fitter](cost/fit.py).
Each format/configuration needs ≥32 timed visits, ≥3 widths and ≥3 distinct requests. Group repeated
wire inputs in the same validation fold. Keep only identifiable nonnegative CPU/GPU models with
leave-request-out relative errors ≤25% median and ≤50% p90 on both clocks. Reject the pilot if no class
covers 32–63 rows; do not generate coefficients by hand. If a table qualifies, freeze its digest before
testing *either* depth. The experimental evaluator minimizes the larger predicted concurrent time over
supported sorted CPU prefixes. Unsupported covered visits explicitly fall back to quarter, not to an
unreported adaptive estimate. Record fitted/fallback counts and time to **correct** on two new workers
each at 128K/198K. Matching IDs alone is insufficient. Neither overlay nor any table is in production.
