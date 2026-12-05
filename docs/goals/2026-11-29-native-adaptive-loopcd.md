# Goal: Inkling-2-Mini — Native Adaptive LoopCD Architecture on RDNA2

Status: stopped 2026-12-05 — LoopCD adaptive ω .5 stays in production for the user's own task check; no quality gain shown (see "Q4")
Source: local user request (`loopcd/request.md`), 2026-11-29
Last updated: 2026-12-05

## Objective

Raise reasoning quality and the efficiency of real AgentOps work on the production Ablit49
(`Tideglass-OrcaRouter-Inkling-2-Mini-UD-IQ4_XS-Ablit49.gguf`) on the RX 6700 XT (gfx1031) + Ryzen 7 5700X
with **native LoopCD**: a reference coda that runs on the state of an earlier core pass with its own causal
history, an adaptive logit contrast, and the cheapest joint execution of both branches on RDNA2. Success is
measured on tasks (grades, reasoning tokens, retries, wrong tool calls, time to a correct answer), not on
logit change alone, and must sit on top of the current fast production decode.

## Execution directive

The plan is clay. Work on the smallest unresolved question whose answer can change the next decision. Record
every measurement here with its conditions, including negative results. Keep the default path byte-identical.

## Contract

### Required outcomes

- R1 — native reference coda. Six extra cache/state slots (visits 48–53 on physical layers 18–23) with their
  own KV and convolution histories, prepared on every prefill chunk, correct under SWA wrap, prefix reuse,
  SAVE/RESTORE, tool-return continuation and lookup verification windows. Reference logits checked against an
  independent one-pass oracle.
- R2 — guidance operators kept apart: canonical Logits (fixed ω), Adaptive Logits (ω = ω_max(1 − (p1 − p2))),
  Hidden (pre-coda extrapolation), and variants for control tokens / thinking spans. Each one opt-in, α = 0 is
  the stock path.
- R3 — cost on RDNA2: paired head read, GPU-resident top-2/LSE, no extra host synchronization; decode, TTFT,
  prefill and VRAM measured against the production baseline.
- R4 — quality: LoopCD × reasoning effort (medium, high, xhigh), graded tasks with real tool returns, code
  execution, long context, multi-turn reuse; reasoning tokens, retries, wrong tool calls, time to correct.
- R5 — reasoning_effort path through Chat Completions, Responses and the official template.
- R6 — integration if a deterministic gain is measured: commit, push, production binary, new baseline; or a
  documented reason why none qualified. Ledger updated.

### Constraints

- RDNA2 HIP only; family gates, not one gfx name.
- Opt-in; with LoopCD off the engine produces the same IDs and logits as `dacc440e` at fixed placement.
- Guarded GPU runs (`rdna2-rnd/scripts/run_guarded.py --output DIR -- COMMAND`); private runs in
  `~/.cache/opencode-tmp/opencode/polystrata-runs/loopcd-20261129/`.
- Serving stays on `127.0.0.1` with its API key.

## Baseline (production, 2026-11-29)

`~/.config/strata/inkling2-mini/strata-poly-dacc440e`, Ablit49 IQ4_XS, `--kv q8_0 --max-context 200000
--prompt-batch 2048 --vram-reserve-mib 2048 --threads 8 --expert-swaps 64`, cold skip
`share=0.12,visits=0-47`, mixed W1, compact SWA, hot session cache, lookup 3 (default) with verifier windows,
sampling temperature 1.0 / top-p 1 / top-k 0. Service unit `strata` was inactive at start.

## Initial plan (2026-11-29)

1. RECON of the loop: where the pass-1 state lives at the visit-18 restart, what a reference coda must own.
2. Native prototype behind `STRATA_INKLING_LOOPCD`: slots 48–53, reference coda, reference head, contrast
   kernel; Hidden in the same switch as a separate operator.
3. Oracles: (a) one-pass semantic oracle (`passes=1` forward of the same binary) vs reference logits;
   (b) FP64 contrast oracle on dumped strong/reference rows; (c) chunked prefill vs token-by-token, SAVE/RESTORE
   and window replay of the reference slots.
4. Logit-level RECON on real trajectories: how often the contrast flips the argmax, by token class (reasoning,
   answer, control/tool tokens), and how ω_max and the reference pass change that.
5. Task RECON: graded corpus + tool debugging + billing repair (`qtasks`-style harness), LoopCD × effort,
   separate arms, interleaved seeds.
6. Cost: paired Q6_K head, fused reduction, cold-skip and residency interaction; production-bench decode/TTFT.
7. Decide, integrate, roll out, update ledger.

## RECON log

### Architecture findings (code reading, 2026-11-29)

- **The pass-1 reference state is already in place at the visit-18 restart.** In `Inkling2::run_visits` the
  restart copies `depth_[2]` (pass-1 x12) to `bank0_` and `r_` (pass-1 out17) to `bank1_`, then reloads `r_`
  from `prelude_` and cuts `depth_n_` to 1. Between the bank copies and the reload, `r_` and
  `depth_[0..2] = [emb, prelude, x12_p1]` are exactly the state a one-pass model hands its coda. A reference
  coda run **there** needs no extra block buffers: it consumes `r_` and pushes `out17_p1` into `depth_[3]`,
  which the restart discards anyway. Running it after the main coda instead would need two extra
  rows × 2304 FP32 banks (37.7 MB at the 2,048-row prompt batch) because visit 30 overwrites the banks.
  For reference pass 2 the same holds at the visit-30 restart.
- Reference visits are ordinary visits on physical 18–23: `local()` already gives 48–52 SWA and 53 full;
  `messages()` is false; `il % 6 == 0` makes visit 48 a block boundary, as visit 42 is. Only `physical()`
  needs a branch, and `kVisits` doubles as the slot count in ~45 storage loops (caches, conv state, SWA
  rows, session images), which must iterate slots instead.
- Inkling's `Engine::run` returns into `run_visits` before the per-layer graph machinery, so reference visits
  add no layer graphs; only the logits tail graph in `eval_rows` is recorded.
- Lookup verification windows keep per-token conv snapshots of `rec_n_ = recurrent_floats()` floats; sizing
  that by slots carries the reference histories through window rollback.
- `n_vocab_` is 200,058 (the padded 201,024 rows are not projected). Control tokens start at 199,998.
- Cold skip is configured per logical visit 0–47 (`ColdSkip::kVisits`); reference visits are outside it
  unless mapped explicitly.

### Donor variants (kept apart)

| Donor | Reference | Guidance | Control tokens | Thinking |
|---|---|---|---|---|
| capy-flash v0.16.5 | coda on pass b (slots 48–53, own K/V, all columns incl. prefill) | z + w(z − z_b), adaptive w = ω(1 − (p1 − p2)) on softmax(z), after both softcaps, FP32 | guided | guided |
| inference.rs | same slots | same adaptive | keep last pass's logits (ids ≥ 199,998) | guided |
| omlx | same | same adaptive ω .5 | control mass preserved: ordinary tokens shifted so their total mass equals the unguided one | optional skip |
| llama-modchip v3.2.2 | adaptive ω .5 ref 0 (pass 1); Hidden ω .4 ref 1 | — | — | — |

Paper (2610.02185v1): first pass is the best logit reference; generation needs smaller fixed strength than
scoring; adaptive margin gating tolerates larger caps; gains concentrate on close decisions; the guided
distribution is ∝ p_R^{1+ω} / p_1^{ω}.

### reasoning_effort path (R5, code + render check)

Rendered with the production tokenizer's template (identical to the official one):

| Client value | Server kwargs | Template level |
|---|---|---|
| absent | — | **0.9** (template default) |
| `none` | `enable_thinking=False` | 0 |
| `minimal` | `enable_thinking=False` | 0 (official map: 0.1) |
| `low` | `low` | 0.2 |
| `medium` | `medium` | 0.7 |
| `high` | **`xhigh`** | **0.99** (official map: 0.9) |
| `xhigh`, `max` | `xhigh` | 0.99 |

`serve/frontend.py` `EFFORT` maps `high` to `xhigh` on Chat Completions, Responses (`effort_kwargs`) and the
Anthropic path; `serve/test_effort_paths.py` asserts it. The comment there describes a template that knows
only low/medium/xhigh; Inkling's knows `high` = 0.9. Consequence: a client asking for `high` gets 0.99, and
0.9 is reachable only by sending no effort. For the experiments the harness renders template keys directly so
medium (0.7), high (0.9) and xhigh (0.99) are distinct arms.

### Prototype p1 (2026-11-29): native reference coda

`STRATA_INKLING_LOOPCD=MODE[,omega=W][,pass=B][,control=guide|keep]`, parsed in `Inkling2::load_geometry()`:

- `logits` / `adaptive` (ω 0.5 unless given): `slots_` = 54. Six reference visits 48–53 (physical 18–23, own SWA
  rings for 48–52, own full cache for 53, own convolution tails) run inside `run_visits()` at the restart after core
  pass B, between the bank copies and the prelude reload, on every row of every call (prefill chunks included).
  `run_reference()` then mixes and normalizes the scored rows into `ref_h_`. `guide_logits()` (new `Engine` hook,
  called after `finish_logits()` in `eval_rows()` and `window()`) projects them with the same Q6_K head, softcaps and
  runs `loop_guide_kernel`: one block a row, one pass for (largest, second largest counting ties, Σexp), then
  z + w(z − z_ref) in place, FP32. No host synchronization; graph-safe.
- `hidden`: before visit 42, `r_` and `depth_[2]` move away from pass B's (banks for B = 2, two saved rows for
  B = 1). No extra slots.
- Storage loops (caches, conv state, SWA rows, session images, packed checkpoints) iterate `slots_`; `local()` and
  `slots_ / 6` already give 45 SWA + 9 full slots. The disk-session geometry includes the state/row sizes, so a
  54-slot image cannot load into a 48-slot engine.
- Diagnostics (not for serving): `STRATA_INKLING_PASSES=1` (one-pass model: the coda reads pass 1),
  `STRATA_INKLING_RESERVE_REF=1` (allocate and charge the reference slots without running them, for
  placement-matched oracles), `STRATA_INKLING_LOOPCD_TAPE=file` (strong, reference, w, guided rows; disables only
  the logits-tail graph while open).

### Correctness (R1), RX 6700 XT gfx1031, Ablit49, Q8 KV, frozen placement (no swaps, no lease, no cold skip)

| Check | Rows | Result |
|---|---:|---|
| LoopCD off vs installed `dacc440e`, greedy, live placement | 96 + 76 IDs | identical IDs |
| strong logits under LoopCD vs off (same placement), short forced | 283 rows | 0 of 56.6M values differ |
| reference logits vs one-pass oracle (`PASSES=1`), short forced | 283 rows | 0 of 56.6M differ |
| same, 3K prompt (2 chunks) and 16K prompt (8 chunks, SWA wrap, KV cover growth), 384 forced IDs each | 768 rows | 0 of 153.6M differ (strong and reference) |
| adaptive w vs FP64 (same rows) | 1,051 rows | max error 1.5e-7; guided max error 5.7e-6; argmax 1,051/1,051 |
| serve: SAVE → unrelated GEN → RESTORE vs uninterrupted, forced history | 5 rows | strong, reference, guided bit-identical (image 106.8 MB at 117 positions) |
| serve: warm prefix reuse + tool-return suffix, reference vs one-pass | 5 rows | 0 differ; strong vs off 0 differ |
| serve: conversation switch A → B → A (recomputed cold, `resume 0`) reference vs one-pass on the same path | 5 rows | 0 differ |
| serve: lookup windows (`--lookup 3 --window 4`) vs serial, greedy 256 IDs × 3 prompts | 768 IDs | identical, stock and LoopCD |

Two measurement traps found on the way (both mine, not engine defects): the diagnostic tape first copied on the
default stream while the head ran on `st_` (stale rows); and the serve worker without
`STRATA_INKLING_EXPERT_KV_MIB` sizes the expert cache from free VRAM at startup, so two identical runs differed from
row 0. With the cap, repeats and runs with different unfed picks are bit-identical.

On stock teacher-forced trajectories adaptive ω 0.5 changes the argmax at 10/173 (tool), 7/110 (logic), 23/384 (3K
code history) and 18/384 (16K review) positions; mean w 0.07–0.11, max 0.50.

### Cost of p1 (separate head, reference visits outside cold skip)

Teacher-forced, production placement (live swaps, lease, cold skip on visits 0–47), serial, two interleaved
runs per arm, same tokens:

| Case | decode off → adaptive (tok/s) | p50 interval (ms) | prefill (tok/s) |
|---|---|---|---|
| 70-ID tool prompt, 173 IDs | 49.65 → 41.6 (−16%) | 19.4 → 23.2 | 50 → 48 |
| 3K history, 384 IDs | 47.2 → 39.5 (−16%) | 20.6 → 24.5 | 681 → 612 (−10%) |
| 16K review, 384 IDs | 42.9 → 36.0 (−16%) | 22.4 → 26.8 | 779 → 691 (−11%) |

About +4 ms/token. Estimated parts: one more 378 MB Q6_K head read (~1 ms), six more visits (~180 launches,
~0.2 GB of resident coda experts, extra CPU misses because visits 48–53 were outside the cold-skip policy).
The extra global KV slot also costs two expert slots at the 5,460 MiB cap (1,213 → 1,211), more at long context.

### Logit-level effect on stock trajectories

On 283 forced stock rows (tool + logic), adaptive ω 0.5 flipped the top token 17 times, **all inside thinking**,
mostly wording ("Only" → "Just", "No" → "Check", "." → " carefully"). One flip ends thinking earlier (`\n\n` →
`<|end_message|>`). The guided pick is consistently sharper (chosen-token probability 0.06–0.40 → 0.38–0.87).
Mean control-token mass inside thinking 0.0070 → 0.0065. Under production sampling (temperature 1) part of any
effect may therefore be plain sharpening rather than re-ranking toward what recurrence was raising. Control arm
added: `STRATA_INKLING_LOOPCD=sharpen` = (1 + w) z with the same adaptive w and no reference.

### p2 changes

- Paired head: `Engine::paired_head()` (new hook, used by `eval_rows()` and `window()`); Inkling copies the strong
  and reference rows next to each other and runs one `native_q6_k_mmvq_warps_cols` launch (its columns have
  `native_q6_k_mmvq_warps`' sums, the serial strong head), then one softcap over both and the contrast into the
  logits. Up to four rows; otherwise the separate path. `STRATA_INKLING_LOOPCD_PAIRED=0` restores p1's.
- Reference visits take the cold-skip policy of the coda visits they repeat (`moe_visit()` maps 48–53 → 42–47);
  `STRATA_INKLING_LOOPCD_SKIP=0` disables that.

### Is the pass-1 reference weak but aligned? (forced stock trajectories, adaptive ω 0.5)

| Trajectory | NLL of next token, strong / reference / guided | top-1 agreement strong vs ref | JSD (bits) | entropy strong / ref (nats) |
|---|---|---:|---:|---|
| tool, 172 rows | 0.132 / 0.784 / 0.155 | 79% | 0.20 | 0.26 / 1.08 |
| logic, 109 rows | 0.149 / 0.933 / 0.176 | 68% | 0.26 | 0.32 / 1.46 |
| 3K code history, 383 rows | 0.231 / 0.829 / 0.260 | 76% | 0.20 | 0.55 / 1.46 |
| 16K review, 383 rows | 0.139 / 1.712 / 0.171 | 64% | 0.42 | 0.30 / 2.67 |

A weaker, aligned predictor, the regime in which the paper reports gains (Ouro 0.71 bits after pass 1, Huginn's
first step disagreeing on 51%); weaker at long context. Guided NLL of the stock model's own tokens is higher, as
it must be on a trajectory the stock model chose.

### Task harness (`agent.py`, `suite.py`, `suite2.py` in the run directory)

Native `--serve` worker with production args/env, production sampling (temperature 1, top-p 1, top-k 0), lookup
3 with default windows, live placement (swaps, lease, cold skip), 5,460 MiB expert+KV cap, 6,144 IDs a turn, up
to 8 tool turns, parallel tool calls executed in order. Template effort keys rendered directly (medium 0.7, high
0.9, xhigh 0.99). Generated code and `run_python` run in `bwrap` (read-only /usr, private /tmp, no network,
CPU/AS limits). Suite 1: 10 executed code tasks, 4 tool tasks (list/read/run_python), 10 exact reasoning, the
two read_fixture debugging tasks and the billing repair from `tideglass_quality`. Suite 2 (harder): 6 edge-case
code tasks (expression parser, CSV quoting, business days, path normalization, k-th permutation, Dijkstra with
lexicographic ties), a two-bug repository revealed one test at a time, 8 multi-step exact reasoning tasks. Every
hidden test and answer was produced by a reference solution and the expected values were read by hand.

### Q1 (stopped): medium, stock vs adaptive ω 0.5 pass 1, suite 1, seed 1 only

| Arm | solved | generated / task | reasoning / task | s / task | decode tok/s |
|---|---:|---:|---:|---:|---:|
| stock | 27/27 | 1,082 | 918 | 24.9 | 46.1 |
| adaptive | 23/27 | 676 | 525 | 17.7 | 41.4 |

One seed, not a result. Adaptive lost `code-rle` (undefined variable), `code-semver` (tuple subtraction) and
`billing-repair` (the right tested expression returned inside backticks; the strict grader rejects it). The
fourth loss, `code-topo`, was a harness defect: hidden tests passed edges as JSON lists although the spec says
tuples, so `set(edges)` failed. Q1 was stopped, the runner now passes the spec's tuples, and full answers are
stored. Suite 1 alone is at ceiling for stock at medium effort, hence suite 2 and Q2.

### Plan v2 (after Q1, 2026-11-29)

The first seed says LoopCD may trade reasoning length for care. Before tuning anything:

1. Q2 (running): suites 1 + 2, medium, stock / adaptive ω .5 pass 1 / `sharpen` control, three seeds rotated.
   Questions: does the token cut hold; does correctness drop; is the cut the reference's doing or plain
   sharpening?
2. Depending on Q2, variants in this order: `think=skip` (guide only outside thinking, omlx-style; p3 tracks the
   thinking phase per position from fed tokens), `control=keep` (inference.rs-style), ω 0.25, pass 2, Hidden.
3. Effort matrix: the best LoopCD variant at medium/high/xhigh vs stock at each.
4. Long context: 197,021-ID CPython history, SAVE/RESTORE, invoice tool task (118 checks) and the repository
   question (`longctx.py`).
5. Cost of p2 (paired head, reference visits under cold skip) and route overlap between the two codas
   (`STRATA_INKLING_ROUTE_TAPE`) before deciding whether joint coda execution is worth building.

### Incident: input folders deleted (2026-11-29, ~19:30)

`polystrata-runs/unified-arena-20261128/` and `cold-skip-20261128/` were permanently deleted by accident. Q2
seed 3 and the first Q3 attempt then failed at startup (missing `profile.seed`) and were discarded
(`failed-profile/`). Restored from the session's context: `force.py`, `qtasks.py`, `qsum.py`, `c1.sh` verbatim.
Substitutes, documented in each folder's `RECONSTRUCTED.md`: the profile seed is now a frozen copy of the
production Ablit49 profile (md5 `98789fdd…`, also `loopcd-20261129/profile.seed`); forced trajectories were
rebuilt from this goal's own stock greedy runs. Q2 seeds 1–2 used the old seed for all three arms, seed 3 and
everything after use the new one for all arms, so comparisons stay within one starting profile per seed.
The LoopCD run directory now holds its own copies of every input (`profile.seed`, `hist197k.csv`, `traj/`).

### Q2 result: medium effort, recommended sampling (T 1, top-p 1), suites 1 + 2, 3 seeds × 42 tasks

Binary p2 (paired head, reference visits under cold skip), production placement, lookup on. Seeds 1–2 started
from the old profile seed, seed 3 from the production-profile copy; all arms of a seed share it.

| Arm | solved | lost / gained vs stock | generated | wall | solved ≤40 s / ≤80 s |
|---|---:|---|---:|---:|---|
| stock | 109/126 | — | 170,176 | 3,599 s | 91 / 103 |
| adaptive LoopCD ω .5, pass 1 | 114/126 | 7 / 12 (sign test p ≈ 0.36) | −22.3% (geo 0.88 [0.81, 0.96]) | −9.5% | 93 / 109 |
| sharpen ω .5 (no reference) | **118/126** | **3 / 12 (p ≈ 0.035)** | −11.8% (geo 0.94 [0.86, 1.03]) | −10.2% | **100 / 112** |

By kind (stock → LoopCD / sharpen): code 40 → 41 / 44 of 48; reasoning 50 → 54 / 54 of 54; tool 11 → 10 / 12 of
15; repair 2 → 3 / 2 of 3; fixture 6/6 everywhere. Per seed (stock / LoopCD / sharpen): 36/38/40, 34/37/38,
39/39/40. LoopCD's repeated losses are code (`code-wildcard` 2 of 3 seeds, `code-semver`, `code-duration`);
`t2-inventory` losses partly reflect the non-persistent `run_python` workspace of this harness version.

Reading: under the model's recommended T 1 sampling the gain comes mainly from the margin-gated sharpening part
of adaptive LoopCD (effective temperature 1/(1+w) ∈ [0.67, 1] only on close decisions). The pass-1 contrast adds
a larger cut in generated tokens but not accuracy, and costs decode speed. Not yet excluded: that a plain lower
temperature does the same (Q3 T 0.7 arm), and that the contrast pays off where sharpening cannot act (greedy).

### Q3 (interrupted by the pause, 2026-11-29)

Same harness as Q2 (`agent3.py ws=0`), binary p3, production-profile seed. Completed: `q3-t07-s1` (stock at plain
T 0.7, seed 1): **37/42** against stock 36 and sharpen 40 on Q2 seed 1 (different starting profile; placement not
identical). T 0.7 gained the same reasoning tasks as sharpen (`r2-stairs`, `r2-ru-coins`, `c2-eval`,
`billing-repair`, `tool-trace`) but lost three code tasks sharpen kept (`c2-csv`, `c2-dijkstra`, `code-wildcard`);
generated −10.2%, wall −10.7%. One seed, not a result. `q3-shp1-s1` (sharpen ω 1.0) stopped at 14/42 tasks
(13 solved); discard or rerun. Not started: T 0.7 seeds 2–3, sharpen ω 1.0 seeds 1–3, greedy stock vs adaptive.

## Checkpoint and resume (paused 2026-11-29)

### Required outcomes

| | Status | Evidence / what is missing |
|---|---|---|
| R1 native reference coda | **verified** (prototype) | bit-exact reference vs one-pass oracle and strong vs off: short, 3K, 16K prompts, SAVE/RESTORE, warm reuse + tool return, conversation switch, lookup windows (tables above). Hidden: implemented, not evaluated. |
| R2 operators kept apart | implemented | `logits`, `adaptive`, `hidden`, `sharpen` (control), modifiers `pass=1|2`, `control=keep`, `think=skip|only` (p3, phase tracked per position; not yet run). |
| R3 cost on RDNA2 | partial | p1 measured (−16% decode, −10% prefill). p2 (paired Q6_K head through `native_q6_k_mmvq_warps_cols`, reference visits under the coda's cold-skip policy) built, used in Q2, **its speed not measured** (`cost.sh` prepared, needs trajectories from `traj/`). Route overlap between the two codas not measured (`STRATA_INKLING_ROUTE_TAPE` ready). |
| R4 quality | partial | Q2 complete at medium (table above). Missing: effort matrix (high, xhigh), T 0.7 / sharpen ω 1 controls over three seeds, greedy arms, `think=skip`, long context (`longctx.py` ready, not run), persistent-workspace harness rerun (`agent3.py ws=1`). |
| R5 reasoning_effort path | verified | `high` → `xhigh` (0.99) on Chat Completions, Responses and Anthropic paths; `minimal` → 0. Not changed in code yet. |
| R6 integration | not started | Nothing committed. A decision needs at least the T-control result and the effort matrix. |

### Current reading (to be confirmed)

Under the recommended T 1 sampling the measurable quality gain on these tasks comes from margin-gated adaptive
sharpening (`sharpen`, no reference coda, no decode cost); full adaptive LoopCD shortens output more (−22%) but
is not more accurate and costs 10–16% decode. If plain T 0.7 matches sharpen over three seeds, the finding is
about sampling temperature for Ablit49, not about LoopCD; if it does not, adaptive sharpening is the candidate
to integrate, and the reference coda stays an opt-in for greedy/low-temperature use if the greedy arms show a gain.

### Code state (uncommitted working tree on `main`)

`src/poly/{engine.cpp,engine.hpp,inkling2.cu,inkling2.hpp}` (+411/−49): `STRATA_INKLING_LOOPCD`, reference slots
48–53 (`slots_`), `run_reference()`, `guide_logits()`, `paired_head()`, `loop_guide_kernel`, Hidden extrapolation,
phase tracking; diagnostics `STRATA_INKLING_PASSES`, `STRATA_INKLING_RESERVE_REF`, `STRATA_INKLING_LOOPCD_TAPE`,
`STRATA_INKLING_ROUTE_TAPE`, `STRATA_INKLING_LOOPCD_PAIRED`, `STRATA_INKLING_LOOPCD_SKIP`. LoopCD unset: same
greedy IDs as installed `dacc440e` (checked with p1). Before any commit: re-run the off-identity check on the final
build, drop or keep diagnostics deliberately, disk-session policy tag for Hidden, docs (`INKLING2.md`, `DETAILS.md`).

### Run directory `~/.cache/opencode-tmp/opencode/polystrata-runs/loopcd-20261129/`

- Binaries: `p1-strata-poly` (prototype, separate head), `p2-strata-poly` (+ paired head, reference cold skip,
  sharpen, route tape), `p3-strata-poly` (+ `think=` phase modifier). Inputs: `profile.seed` (production-profile
  copy, md5 `98789fdd…`, read-only), `hist197k.csv`, `traj/`.
- Tools: `run.py` (CLI forced/greedy), `state.py`/`state2.py` (serve state tests), `look.py` (lookup windows),
  `tape.py`/`oracle.py`/`weak.py`/`flips.py` (tape analysis), `suite.py`/`suite2.py`/`sbx3.py`, `agent.py`
  (Q2 harness), `agent3.py` (`temp=`, `ws=0|1`), `qsum.py`, `qcmp.py`, `longctx.py`, `cost.sh`/`costsum.py`,
  `g.sh` (guarded run), `chain.sh`.
- Results: `o-*`, `l-*`, `s-*`, `f-*`, `k-*` (correctness), `c-*` (p1 cost), `q1-*` (stopped), `q2-*` (complete),
  `q3-t07-s1` (complete), `q3-shp1-s1` (partial), `failed-profile/` (discarded after the deletion).

### Resume

1. `cd ~/.cache/opencode-tmp/opencode/polystrata-runs/loopcd-20261129`; move `q3-shp1-s1` and its guard dir aside.
2. Remove the already finished lines (`q2-shp-s3`, `q3-t07-s1`) from `q3.sh`, then `nohup ./q3.sh > q3.log 2>&1 &`.
3. Then: effort matrix (high, xhigh) for stock / sharpen / adaptive; `longctx.py` stock vs best arm; `cost.sh` with
   p2 on `traj/`; then decide R6 and update `docs/goals/ledger.md`.

## Resume 2026-12-04: stabilization and rollout

User direction (2026-12-04): production Inkling with adaptive ω_max 0.5, template effort 0.7 and temperature 0.8;
continue LoopCD study and stabilization so that it can stay in production.

### Lost run directory

`polystrata-runs/loopcd-20261129/` (binaries p1–p3, harness, all Q1–Q3 results) no longer exists on disk. The
harness was rebuilt from the earlier agent transcripts (Write/Edit calls and heredocs): `run.py`, `suite.py`,
`suite2.py`, `agent.py`, `sbx3.py`, `tape.py`, `oracle.py`, `look.py`, `longctx.py`, `qsum.py`. `agent3.py` could not
be recovered and was rewritten as `agent4.py` (suites 1 + 2, numeric template effort, `temp=`, persistent
`run_python` workspace). The code itself survived as the `experiment/inkling2-loopcd` checkpoint (`cdf07fe4`).
New run directory: `polystrata-runs/loopcd-20261204/` (frozen copy of the production profile, md5 `6803eb22…`).

### Rebased build and gates (RX 6700 XT gfx1031, Ablit49 IQ4_XS, Q8 KV)

The checkpoint rebased onto `main` without conflicts. All gates on that build:

| Check | Rows | Result |
|---|---:|---|
| LoopCD unset vs installed `dacc440e`, greedy, live placement (tool, logic, 3K) | 366 IDs | identical |
| strong logits under adaptive vs off, frozen placement (tool, logic, 3K, 16K with SWA wrap) | 1,051 rows | 0 of 210.3M values differ |
| reference logits vs one-pass oracle (`PASSES=1`), same rows | 1,051 rows | 0 of 210.3M differ |
| adaptive w / guided vs FP64 | 1,051 rows | max error 1.4e-7 / 3.8e-6; argmax 1,051/1,051 |
| serve, teacher-forced through `GEN(prefix, 1)`: warm reuse + tool suffix, SAVE → GEN(B) → RESTORE, conversation switch; strong vs off and reference vs one-pass on the same path | 3 × 17 rows | 0 differ on every path |
| serve greedy: `--lookup 3 --window 4` vs serial, off and adaptive | 3 prompts × ≤256 IDs | identical |
| serve greedy: paired head vs `STRATA_INKLING_LOOPCD_PAIRED=0` | 3 prompts × ≤256 IDs | identical |

Warm or restored logits differ from a cold full prefill of the same IDs in both strong and reference values
(9.6M of 9.6M values, greedy IDs equal): different prefill chunking, a property of the base engine, so the
same-path comparison above is the valid one.

### Cost of p2 on the current main (production placement, teacher-forced, two interleaved runs per arm)

| Case | decode off → adaptive (tok/s) | p50 interval (ms) | prefill (tok/s) |
|---|---|---|---|
| 70-ID tool prompt, 173 IDs | 48.1 → 43.1 (−10%) | 19.7 → 22.0 | — |
| 3K history, 384 IDs | 47.3 → 42.1 (−11%) | 20.4 → 22.9 | 773 → 688 (−11%) |
| 16K review, 384 IDs | 43.1 → 38.1 (−12%) | 22.2 → 25.1 | 989 → 879 (−11%) |

About +2.5 ms a token (p1 with the separate head: +4 ms). Quality at the production settings is measured next.

### Production rollout (2026-12-04)

Production on the RX 6700 XT now runs `strata-poly-39e499af` with `STRATA_INKLING_LOOPCD=adaptive,omega=0.5`,
template effort 0.7 and temperature 0.8 (user settings; reasoning effort as a number since `77c445a2`), slot
directory `slots-ablit49-loopcd` (54-slot images). Smoke: tool call → tool reply → answer, prefix reuse, streaming.

### Q4 (stopped by the user, 2026-12-05): production settings, stock vs adaptive ω 0.5

`agent4.py`, suites 1 + 2 (42 tasks), template effort 0.7, T 0.8, top-p 1, live placement, lookup 3, one seed so far.
A first stock attempt silently ran with LoopCD on: `rdna2-rnd/kvq-v3/worker.py` reads the **live** production config
by default, which now carries the LoopCD env. Discarded; `agent4.py` now pins `worker.CONFIG` to a frozen copy.

| Arm (seed 1) | solved | lost / gained vs stock | generated | reasoning | wall | solved ≤40 s / ≤80 s | decode tok/s |
|---|---:|---|---:|---:|---:|---|---:|
| stock | 37/42 | — | 46,774 | 39,467 | 982 s | 32 / 37 | 49.9 |
| adaptive ω .5 | 37/42 | 3 / 3 | 44,600 (−4.6%) | 37,460 | 1,060 s (+8%) | 29 / 34 | 44.3 |

Adaptive lost `code-duration`, `code-roman` (edge cases) and `billing-repair` (answer not the tested expression)
and gained `code-topo`, `code-wildcard`, `c2-dijkstra`. One seed: no quality difference shown; the 11% slower decode
costs more wall time than the 4.6% fewer tokens save. Not the Q2 picture at T 1 (−22% tokens), as expected if part of
that cut was sharpening that T 0.8 already provides.

Stock seed 2 (same settings): **39/42**, 49,924 generated, 1,074 s. Stock against itself, seeds 1 and 2 differ on
4 of 42 tasks (`code-topo`, `code-bracket`, `c2-eval`, `c2-dijkstra`) — the same size as the 3 lost / 3 gained of
adaptive against stock. The adaptive seed-2 arm was stopped after 8 tasks and discarded; seed 3 was not run.

Why this test is slow and what it can show: 84% of generated tokens are reasoning, the 9 longest tasks are 59% of
the time, the harness itself costs ~1 s; one arm per seed is ~16–18 min of pure decode. At ~88% solved, 3 seeds
(126 runs per arm) resolve only a ~10-point drop; a ~5-point effect needs ~200 runs per arm (≈6 GPU hours).
A speed win needs a
token cut above the ~11% decode cost; that can be checked on the 9 long tasks alone (~10 min per arm).

Decision (user, 2026-12-05): keep LoopCD adaptive ω .5 in production and judge it on the user's own task; stop the
sampled tests. Run directory `polystrata-runs/loopcd-20261204/` (`q/`, partial arms in `discarded/`).
