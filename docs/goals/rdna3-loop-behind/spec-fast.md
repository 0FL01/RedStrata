# Paid P1 self-speculation in ordinary GEN

This private `strata-poly` worker uses native greedy W1 by default. `all` pays
for a proposal on each eligible anchor, and `tool` does so only after the model
has emitted an Inkling invoke marker and before the next control token. Both
use `SPEC_FAST_MARGIN` (default 3 logit units). A shallow EOS or a margin below
the threshold takes the W1 suffix. At most one extra token is verified. Once
the candidate would be the final token, or the SWA allocation could wrap, the
worker uses plain W1.

The worker pays Start + pass 1 and six Coda visits, followed by the real LM
head. At visit 18 it saves the live residual, prelude and three depth rows.
It copies post-anchor conv for visits 0–17 and pre-anchor conv for visits
42–47 into separate device `snap_` slices. The W1 fallback restores only the
Coda conv slice and starts at visit 18. W2 restores that slice, runs only the
candidate through visits 0–17, then joins the saved anchor for visits 18–47
using the native verifier. Rejection keeps the complete anchor snapshot.
Both continuations write canonical current-row Coda K/V before reading it;
the proposal cannot overwrite previously committed K/V within this no-wrap
domain. Speculative convolution state never crosses the host.

## Build and compare token IDs

Place `spec-fast*` in the private Phoenix run's `src/`. The build reads the
existing Ninja tree and substitutes three private objects at link time.
Both stock and candidates use this binary, dense Q8 on gfx1103, frozen zero
swaps, and the same W4 lookup-epoch allocation. The worker accepts only
ordinary unpenalized greedy text `GEN`; prompt reuse and disk persistence
are disabled. Each GEN starts cold.

```bash
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
work=$r/rdna3-loop-behind
release=$r/rdna3-swa-hot/public-end-clean-01
source "$r/rdna3-780m/paths.sh"
"$py" -B "$work/src/spec-fast-build.py" "$release/build" "$work/spec-fast-bin-01"
```

Use the existing `inputs/{0,1,2}.ids`, or render them once if absent:

```bash
PYTHONPATH="$release/source" "$py" -B "$work/src/tasks.py" render "$work/inputs"
```

The guard owner can run one 64-token trajectory across native W1, forced W1
suffix, and W2 admission at default and zero margin:

```bash
bash "$work/src/run.sh" spec-fast-01 bash -ec \
  'exec "$py" -B src/spec-fast-suite.py ./spec-fast-bin-01/spec-fast-worker "$model" "$out/compare" inputs/2.ids --max-new 64 --arms stock resume all all0'
```

Add the other input paths before `--max-new`, select `--arms stock all tool`
for soft tool admission, or use `--max-new 192` for a longer turn. The `resume`
arm uses `all` with a finite threshold of `1e30`; `all0` removes the margin
filter but still skips guessed EOS. `--margin` changes the margin of `all`
and `tool`. `parity.json` compares emitted IDs and finish reason to stock and
records the first mismatch, the placement hash and per-turn decode timings.
The stderr logs and JSON split paid proposals, W1 resumes, W2 attempts,
acceptances, and plain W1. The suite requires actual fallback work in `resume`
and an actual W2 attempt in `all0` if selected. Timing is diagnostic; repeat
with fresh run names for performance comparisons.

Later private qualifiers use `spec-fast-build.py --warm` (or its compact-head
wrapper `weak-head-build.py --warm`). This leaves prompt reuse enabled and
uses the native verifier's **1023 + 4** SWA history margin instead of
refusing all wrapped positions. It does not enable these features on the
installed server. With `LB_FREE_EXTEND=1`, after a paid proposal an existing
3–16 ID suffix match in the last 8192 inputs can offer one or two more IDs,
up to the current native verified width. The candidate prefix uses the right
convolution snapshot slot for each row and commits only through the last
verified match. Without the variable it still runs one W2. The original
`spec-fast-suite.py` counters assume W2; use `warm-qual.py`/`warm-scores.py`
for the wider policy, not the W2-only counter checker.

To check the low-level widened join separately, `build.py RELEASE/build B
recycle`, then run `LB_RECYCLE=1 LB_CHECK_STATE=1 LB_FREE_EXTEND=1 B/spec
"$model" inputs "$out"` under `run.sh` with `STRATA_RDNA3_RAGGED_MOE=1
STRATA_RDNA3_EXACT_MULTI=1`. This compares **every FP32 vocabulary logit**
on the selected greedy prefix and the final full convolution/SWA/global
checkpoint against uninterrupted W1 on the same allocation. Do not mix its
diagnostic timing with a run without `LB_CHECK_STATE`.

## Optional complete tool round trips

`tasks.py grade` already launches these arms with the required greedy flags.
It compares task outcomes through the existing safe tool adapter; the simple
GEN suite above is the direct same-placement token parity check. Use fresh
run names and compare the grader's `wire.jsonl` and `stderr` across arms:

```bash
bash "$work/src/run.sh" spec-fast-grade-01 bash -ec '
  export STRATA_RDNA3_UMA_EXPERTS=1 STRATA_INKLING_COLD_SKIP=0 SPEC_FAST_MARGIN=3
  for arm in stock all tool; do
    SPEC_FAST_MODE=$arm "$py" -B src/tasks.py grade "$out/$arm" "$PWD/spec-fast-bin-01/spec-fast-worker" "$model" 3
  done
'
```
