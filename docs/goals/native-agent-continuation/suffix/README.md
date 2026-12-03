# P2 — private Phoenix no-drafter pilot

`build.py` relinks two private overlays against the existing D2 Ninja build. `run.py` uses
the live worker's argv and the sibling guard. It leaves the installed arm's argv and
settings intact, never writes the live expert profile, and does not dump the inherited
environment. Private arms explicitly disable model draft and default lookup; only the
private verifier arms opt into the existing exact machinery. No E4, swaps, forced CPU
share, fixed allocation or change to the original prompt tape.

Run on Phoenix from the checkout (or point `S` at the transferred directory):

```bash
S=$PWD/docs/goals/native-agent-continuation
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$R/rdna3-780m/paths.sh"
mkdir -p "$R/native-agent-continuation"
P=$R/native-agent-continuation
"$py" -B "$S/suffix/build.py" "$R/phoenix-uma-native/build" "$P/p2-build-01"
bin=$P/p2-build-01/strata-poly
fixture=$R/phoenix-uma-native/deep-64-receipt/A
"$py" - "$fixture/64k.ids" > "$P/p2-micro-64k.ids" <<'PY'
from pathlib import Path
import sys
x = Path(sys.argv[1]).read_text().strip().split(',')
assert len(x) == 65536
print(','.join(x + x[-24:]))
PY
for sampling in greedy sampled; do
    out=$P/p2-price-$sampling-01
    bash "$S/guard.sh" "$out" "$py" -B "$S/suffix/run.py" "$out" "$bin" \
        --installed --sampling "$sampling" --outputs 96 \
        --prompt "$P/p2-micro-64k.ids" \
        --restore "$fixture/64k/save.sve" --prefix 65536 --limit 65560
done
```

For live proposals, use a chronological original request capture (`native-ids.jsonl`: `prompt`,
`marks`, `done.generated`), in its original order, with its original prompt IDs and cache marks.
The following is the first W4 screen; replace `--widths 4` with `--widths 234` for the whole grid.
If the recording was originally replayed from a SAVE, pass the same `--restore` and `--prefix`.
No prompts/continuations are copied between requests by the runner. It uses the two separate explicit
sampling settings above, with seed 17; it does not claim to reconstruct an unrecorded client seed.

```bash
tape=$R/rdna3-swa-hot/p3-opencode-8k-01/opencode/native-ids.jsonl
for sampling in greedy sampled; do
    out=$P/p2-tape-$sampling-01
    bash "$S/guard.sh" "$out" "$py" -B "$S/suffix/run.py" "$out" "$bin" \
        --capture "$tape" --sampling "$sampling" --widths 4
done
```

### Readout

- Installed D2 → private bare W1 → verifier-loaded W1, then W2/W3/W4 with identical
  verifier allocations. Stop on bare/loaded ID, resume/fresh/route accounting or resident/UMA slot
  hash differences. The hash is at the first decode call of each request, after prompt evaluation.
  The original, uninstrumented binary supplies its actual outputs and route counts, not a hash.
  A mismatch means there is no matched performance comparison. `verified_width()` still checks
  window state, KV coverage/context, and all required expert aliases for every attempted round.
  In a **paid** arm, `gpu_routes` reports different accounting (W1 also credits UMA, verifier commits
  credit resident slots only); preserve it in the diff but judge IDs, placement and total work separately.
  `--matched-only` deliberately bypasses the **bare-to-loaded gate** for a diagnostic and compares
  every priced or natural arm to loaded W1, not to bare. A successful diagnostic does not establish
  production parity; check the bare/loaded rows in all cases.
- Price mode feeds future W1 IDs as a **diagnostic**, deliberately replacing the first guess every
  fourth paid round to exercise rejection and rollback. It is not a deployable proposer or an
  acceptance estimate. Require at least four paid rounds at each selected width. `round_ms` includes
  keep/commit and sampling; `verify_ms` is the synchronous `verified_window` call. Inspect committed
  rows per paid round and cost per committed row, not just milliseconds per verifier launch.
- Natural local lookup is the existing same-request `SuffixDrafter` (minimum six matched tokens).
  Consensus uses only earlier completed text responses of the same private worker, up to 32 unique
  responses of at most 1,024 IDs. It searches 6–32 generated suffix IDs and needs a unique winning
  continuation supported by at least two distinct answers; a tied or ambiguous source abstains.
  No candidate/source draws from RNG. The target sampler runs at the same emitted position and
  stops verifying after the first mismatch. Same-seed sampled IDs are a reproducibility check,
  separate from greedy; these captures are not a statistical distribution test or an agent grade.
  The original output count bounds each replayed request; a recorded client cancellation at 50 IDs
  is replayed as a 50-ID request, not as the original asynchronous CANCEL event.
  `--adaptive --matched-only` uses the vote before `verified_width()`, widest profitable width first
  using the observed 64K extra-kept break-even plus 0.1 row of margin. It discounts small vote
  totals using one vote for each side as a prior. This is a fixed diagnostic heuristic, not a
  calibrated estimate of natural hit rate or permission to ignore matched placement.
- `comparison.json` stores first unequal ID positions, work/placement receipts and paid rounds.
  `totals.json` stores per-width time and commits plus full request times and admission reasons.
  Check `denied` (verifier cannot run) separately from `missed` (no proposal); zero paid rounds is
  a nonqualification on that tape. Compare natural consensus against loaded W1 and local lookup on
  the same tape. Require matching IDs and placement, nonzero paid rounds, and a cumulative request
  win with acceptable p90 (`receipt.json`) on a reversed/repeated comparison before promoting.

### Donor findings

- [ArcticInference `aca5d9a8`](https://github.com/snowflakedb/ArcticInference/tree/aca5d9a8a62474035c15d114d40a01abc8c94b51):
  `arctic_inference/suffix_decoding/cache.py::SuffixDecodingCache.start_request`, `add_active_response`,
  `stop_request`, `speculate` use a local prompt tree and FIFO-bounded global response tree; the
  highest-scored draft wins. `csrc/suffix_decoding/suffix_tree.cc::SuffixTree::speculate`,
  `_speculate_path`, `_speculate_tree` use longest matching context and branch counts. Arctic can
  expose active responses; this pilot restricts reuse to completed responses and requires separate
  response votes rather than counting repeated occurrences inside one sequence.
- [vLLM `92677eb2`](https://github.com/vllm-project/vllm/tree/92677eb299479286e38429bfae274430a1a48fd6):
  `vllm/v1/worker/gpu/spec_decode/suffix/speculator.py::SuffixSpeculator.on_requests_finished` and
  `propose` ingest completed output into a bounded device corpus, use indexed suffix starts and
  extend matches, and track acceptance by context/source buckets via `_suffix_observe_kernel`.
  `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py::RejectionSampler._verify` is a separate
  target validation path. Here a small CPU bank avoids extra GPU work and target sampling is the
  existing PolyStrata sample-and-match path; no donor GPU index or rejection arithmetic was ported.
