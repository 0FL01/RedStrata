# AgentOps Quality Evaluation Suite

Run from the repository root. The offline checks require Python 3.11+, Git, and
on Linux, bubblewrap with user namespaces enabled. Track 1's C++ fixture also
requires the system `g++` and linker. No package installation, model, server,
GPU, or Node runtime is needed for the default self-test.

```sh
python3 -m bench.agentops_quality.runner --cpu-self-test
python3 -m unittest bench.agentops_quality.budget_test
```

The suite includes 24 cases: six code repairs, six live tool loops, seven
long-context queries, and five diff/structured/reasoning cases. Dev and
holdout have distinct task families. The repository holdout is a fixed fixture
bank, not a sealed independent release sample. Do not iterate against it or
publish its prompts, patches, or private transcripts as release evidence.
The model receives no hidden expected outputs or reference fixes. Model code
runs against bounded typed inputs in an ephemeral, networkless worker with
read-only sources. The grader checks values in the parent, not pass messages
printed by candidate code. The runner refuses to run executable cases if the
confinement probe fails.

## Live arms

For high-effort Qwen4 C7 comparisons, follow the [C7 dev calibration and budget
freeze](HIGH_EFFORT.md) before qualification. The generic historical command
below uses the uncalibrated legacy (reasoning-off) settings.

Use a dedicated loopback Strata instance and arrange the repository's [GPU
guard and shared lock](../../rdna2-rnd/scripts/README.md) before any GPU
run. The runner does not launch a server, manage snapshots, or claim to verify
that the requested sampling or arithmetic policy took effect. Hold configuration
and workload constant between arms. Point both runs at the same model ID
and keep the exact and candidate receipts in different, fresh directories:

```sh
python3 -m bench.agentops_quality.runner --transport http --suite dev --tracks 1,2,4 \
  --reasoning-effort off --url http://127.0.0.1:8080 --arm-name baseline --out /path/to/private/baseline
# Repeat against the candidate instance with a fresh --out and --arm-name candidate.
python3 -m bench.agentops_quality.score --baseline /path/to/private/baseline \
  --candidate /path/to/private/candidate
```

Use `--seeds 0,42,1337,2026` (the default) for greedy plus sampled pairs.
Match the deployed reasoning effort. On Qwen4-35B-A3B at high effort, the initial
960-token coding and 640-token dependency-reasoning budgets truncated all dev
attempts in those families. Calibrate on baseline dev and freeze the same
adequate budgets for both arms before using the suite for qualification.
The client records hashes, raw SSE data, tool calls/results, grade records, and
server telemetry in `events.jsonl`, outcomes in `cases.jsonl`, and the schedule
and checksums in `summary.json`. These are private logs. Comparisons cluster
by family and report missing or interrupted data; the confidence and power
numbers are descriptive. The loss-rate bound is shown under a hypothetical
IID assumption, not as a release decision. TTCC runs through grading. Compare
`common_success_ttcc_ms` for time to a correct result on exactly the same
solved cases. The arm summaries in `ttcc_ms` include each arm's own passes,
which can be different tasks. Report pass counts and `deadline_capped_ttcc_ms`
(fixed deadline for misses) alongside the common-case times. Reported Chat TG uses
completion tokens (including any inserted reasoning-wrap tokens); use engine
counters to measure native TG. A service `length` is a miss, but inspect the
worker logs before attributing it to a token cap. W2 acceptance pools
accepted/offered counts; absent telemetry and zero offers do not become 100%.

## Track 3 lengths

Source excerpts come from a pinned Git commit in `include/`, `src/`, and
`tools/` under the repository's MIT license. Rollout logs are synthetic. Offline
checks size the text in lexical units and validate the source anchors. For live
Track 3, add `--tokenizer /path/to/the/installed/model/tokenizer` to use the
existing PolyStrata BPE and its already-installed `regex` dependency. The
runner sizes each corpus body to 32,768, 131,072, or 196,608 BPE tokens and checks
that server `usage.prompt_tokens` fits the intended length plus chat/query
overhead. Paired scoring rejects different observed prompt lengths but does not
prove that neither arm trimmed the prompt or clamped its output cap. For locked
Track 3, disable trimming, verify the rendered prompt and requested answer room
fit on both arms before the run, and keep front-end/worker settings and wire
receipts. Exact ID frontiers, nested/shared prefixes, and snapshot equivalence
are not certified by this HTTP harness.
CPU-only verification does not imply live quality or performance results.
