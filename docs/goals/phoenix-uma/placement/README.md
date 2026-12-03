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
