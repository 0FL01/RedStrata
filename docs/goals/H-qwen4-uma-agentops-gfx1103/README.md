# Phoenix Qwen4 AgentOps Performance (`gfx1103`)

**Goal:** Aggressively optimize end-to-end performance of **Qwen4-35B-A3B** on **Radeon 780M (`gfx1103`, Ryzen 7 7840HS, UMA DDR5, ROCm 10.2, `low-power`)** for real AgentOps workloads — prefill, decode, short tool-result appends, prefix reuse, and session switching / auxiliary isolation — including architectural changes that eliminate whole classes of redundant work.

## Native mixed-precision prefill campaign — active (2026-12-10)

**Operator contract (2026-12-10 handover): choose the faster arithmetic first, then make it
reproducible.** Do not spend this campaign preserving historical MMQ rounding. FP16/BF16 operands,
FP32 accumulation and online softmax, and fused epilogues are in scope. Use the chosen arithmetic
as the operator reference; test valid and adversarial inputs, tile/chunk invariance, and explicitly
tag incompatible policies. Do not waive causal masking, speculative verification, sampling,
committed state, STOP/retry, parking/rewind, or session isolation. The certified QSA selector and
LM-head still owe their own exact contracts. The historical exact work below remains a control.

- **Outcome:** first milestone **700+ PP**, research target **900–1000 PP**, not a stopping point.
  Prioritize time to correct completion on real tool results and large appends at 32K–196K, not
  just short cold PP. Keep original split UD-IQ3_S, external Q8_0 Engram, native W2, physical
  200K Q4_0 KV, T4096, tools/vision, low-power and memory headroom.
- **Operator update — build host (2026-12-10):** use `phoenix-nxm` for all builds,
  compilation, CPU test runs, data preparation that consumes CPU, and guarded GPU experiments.
  Do not use the current workspace host for CPU-intensive work; use it only to edit, inspect,
  and orchestrate the laptop runs. Serialize laptop compilation and other CPU-heavy work with
  paid GPU measurements as well, so they do not compete for the low-power budget.
- **Laptop job ownership:** submit one campaign job at a time as a transient user service.
  Acquire `rdna3-prefill-next/gpu.lock` then `gpu.lock` nonblocking in the supervisor;
  never pass their descriptors to the command. A busy lock means no job was started.
  Keep the GPU guard inside the lease. After an SSH disconnect, reconcile the unit and
  its receipt rather than resubmitting. Never remove a lock file to bypass a live lock.
  The supervisor replaces the legacy script's lock preamble before running it: the
  preamble in the source is not evidence that the worker is blocked. Require a
  completed result as well as a clean guard; an interrupted unit can leave an
  empty stop-reasons file. After a cancellation, check the service independently
  and run the HIP health guard before restarting it if the worker left it stopped.
  On Dec 11 an orphaned process in a closed campaign SSH session retained both locks.
  The private `agentops-k123-qual-20261210/lease-v3/` runner was checked on the original
  inodes: a competing invocation exited 75, the child inherited neither descriptor,
  and both locks were available again after exit.
- **Qualification:** pair deployed C7 and the candidate on the same fixtures, with a separate
  prefix prepared under each policy. Measure TTFT, PP/TG, TTCC, route widths and GPU phases;
  verify raw IDs within each fixed policy, snapshot checks in both directions, and greedy/sampled
  lifecycle. Use dev, locked qualification and independent release samples separately. A fixed
  suite or a wide uncertainty interval is not evidence of population noninferiority.
- **Operator update — quality test budget (2026-12-10):** use `reasoning_effort=high`
  (`--reasoning-effort high` in the AgentOps runner) for both the deployed baseline and every
  candidate in live task-quality comparisons. Keep the effort, sampling settings, seeds and
  budgets identical within each paired series. Calibrate per-task token/turn/deadline budgets
  on the baseline dev set so reasoning and the final answer or tool loop fit; the original
  960-token coding cap truncated all eight baseline coding attempts at high effort. Choose
  economical, independently graded dev screens for fast iteration, then freeze adequate
  budgets before qualification and holdout. Report length/deadline failures and actual
  time-to-correct-completion separately; do not treat truncated reasoning as an arithmetic
  regression or silently exclude failed tasks. Prior reasoning-off results remain diagnostic
  evidence, not the qualification recipe. Do not lower effort or shrink the holdout merely
  to obtain a faster or more favorable quality result.
- **Deployment decision:** keep exact C7 inference. The separately qualified streaming
  RESTORE reader is live ([deployment and rollback](#paying-for-a-restored-parent-not-a-live-cache-hit)).
  Native BF16 with fused projection and sequential GDN
  raised [32K / 196K +4096 prefill](#native-bf16-against-deployed-c7-32k196k-matched-append-abba)
  from 495 / 467 to 654 / 603 tok/s. A separate cold 6144 screen reached 702, not a long-context
  milestone. In the [14-attempt live archive comparison](#does-disabling-bf16-routed-storage-recover-the-wider-archive-tasks)
  C7 solved 14, native BF16 and native FP32 Dm each solved 10, with different misses.
  [U1 off with FP32 Dm](#u1-off-on-the-full-restored-archive-panel) solved 13, with a new near-cap miss. Prioritize
  correct completion and actual tool-return frontiers before promoting a faster worker. Treat
  the short internal panel and the extra verifier between GENs as separate numerical boundaries.

Paths below are relative to `~/.cache/opencode-tmp/opencode/polystrata-runs/` on `phoenix-nxm`.

### Cutovers 5–7 — deployed exact reference

| Cutover | Change and same-host evidence | Receipts |
|---|---|---|
| C5 `0c2fd174` | Certified split-INT8 WMMA QSA prefill scan. 196K/T2048 steady select **1,425 → 742.5 ms**, **387.2 → 446.9 PP** versus C4. 2,472 IDs and 24 full SAVE hashes matched; bidirectional restore, unpark, rewind and STOP/retry passed. | `wmma-campaign-20261210/qual-c5-{abba,lifecycle*}` |
| C6 `589531cc` | `norm_kh`, low-VGPR scan, WMMA sampling and 32K+ dispatch. 196K/T2048 steady **445.6 → 466.7 PP**, 32K/T2048 **477.2 → 487.4 PP** versus C5. 2,472 IDs and 27 SAVE hashes matched. | `wmma-campaign-20261210/qual-c6-abba`, `smoke-cutover6.json` |
| C7 `3aee725a` | Certified Q3_LM64 screen with exact selective Q6_K rescore for plain greedy W2. GPU head leaf **4.871 → 2.890 ms/window** on 115 real W2 rounds; ~201 MiB proxy. 4K **43.17 → 45.23 TG**, 32K greedy replay **43.36 → 45.53 TG**, 196K AgentOps Edit **41.98 → 44.19 TG**; sampled essentially unchanged. 4,272 IDs and 15 SAVE hashes matched; live text/vision/tools passed. | `p2-decode-20261210/qual-c7-abba`, `smoke-cutover7.json` |

Original C7 control and rollback: `qwen4-780m-agentops-3aee725a-q8-engram`, ELF
`7c22533265f80d4cb6aaf11fe3ffdb38cdd0301962356734fd6c8927f0e980d6`. C6 is
also retained. The live runtime keeps C7 inference with the one-file reader change below.

### K1–K3 screening and independent review

- **K1:** register-held Q5_K/Q6_K/Q8_0 FP16 WMMA with FP32 sums, no expanded weight buffer;
  fused HC upmix from `lo16`, narrow Q8 HC down/inject remains INT8. Controlled FP16
  comparisons (seven shapes, maximum absolute error ≤1.91e−6) and 526.4 → 548.4 PP in the prior
  fresh screening arms. Producer admission must not omit FP16 inputs for a WMMA consumer.
- **K2:** four-query sparse union attention reaches **648.8 PP** at 5,889 fresh on the screen,
  but at 32K/T2048 U1 beats U4 (**544.6 vs 534.5 PP**). The earlier exact label was the candidate
  ELF with flags disabled, not deployed C7. Independent source review found that union tile
  breaks depend on future queries and change earlier FP16 PV rounding even with correct ID
  membership. A future-only FP16 overflow can also propagate through masked `0 * Inf`.
  Keep U4 as a research receipt, not a causal policy. Single-query WMMA is the current candidate.
- **K3:** paired FP16 gate/up + SwiGLU, FP32 down, 64 routed rows per tile, original expert bytes.
  Actual GGUF leaf on three layer type pairs, ragged 1–95 routes: GU relative RMS 0.042–0.047%,
  down 0.027–0.068% vs ggml dequant + FP64 dot/SwiGLU; zero nonfinite and zero retile differences,
  canaries intact. With K1 + experimental U4 held fixed, toggling K3 gives **643.7 → 683.7 PP**
  at 5,889 fresh (64 IDs equal, 31/31 drafts), **621.0 → 657.0 PP** at 4,096 (repeatable by
  policy, first cross-policy mismatch index 48, generation lengths 49 vs 64). Neither is a
  quality verdict. Register-held K3 is a different design from the earlier slower FP16 MoE.
- **Open review gates:** the original candidate aliases U1/U4 and implicit-on/off attention in
  its SAVE key. Freeze one recipe, test policy rejection and exact-off parity. Q5_K/Q4_K
  packed-half scale and bias can separately overflow for format-valid extremes even where the
  FP32 dequantized value is zero; cover real scale ranges and adversarial inputs, not just
  ordinary leaf data. K1/K2 short-row and image fallbacks require explicit compatibility
  boundaries; fixed-policy continuation does not imply equality after arbitrary rechunking.
- **Evidence:** `rdna3-native-recon-ZGSFmqvI/REVIEW.md` and `evidence.sha256` (all entries checked),
  `k3-leaf-guard`, `k3-abba-guard`, `k3-abba/report.json`, pinned candidate
  `c14126d934d7ad282d919a4c46b5eee250b71ef76d4d3ef20fc95895d82e17aa`.
  Prior `prefill-campaign-20261210/` has K1/K2 screens. The 5,889/4,096 prompts already took part
  in performance tuning; they are not independent release data.

### Live dev and native leaves (December 10 follow-up)

- **Live dev, real C7 vs immutable K1+U1+K3:** four seeds over six short task families, loopback
  HTTP with the same model and reasoning off. Both text/vision/tools smokes passed and the guard
  reported `[]`. C7 **8/24**, candidate **7/24**; both passed both greedy tool loops, and neither
  passed coding/structured cases. The candidate lost sampled `tool_retry_backoff` seed 1337
  (six schema-valid calls out of eight, vs all valid on C7). On seven common successes the
  median paired TTCC change was **+0.86 s** (slower); deadline-capped mean **80.86 → 88.18 s**
  over all attempts. Pooled native W2 acceptance **93.71% → 93.90%**. This rules out claiming
  qualification from the short PP screen. It is six families of dev data, not a population test.
  Receipts: `agentops-k123-qual-20261210/{quality-dev-guard,comparison.json,c7,k123-u1}`.
- **Revision 1 candidate:** U4 dispatch removed; enabling the old U4 or chunked GDN override
  now fails in the Phoenix profile. One frozen recipe owns dispatch and versioned SAVE identity.
  Scoped to single-device qualified gfx1103/Qwen4 native W2/Q4_0 and actual mapped-role admission.
  U1 filters invalid/future cells before reading pages. K1 checks vector alignment and launch
  errors; legacy role WMMA remains available unchanged outside mixed mode. Fixed recipe has
  declared tail, ordinary verify and image fallbacks; do not claim arbitrary-rechunk parity.
  Rebuilding and testing the revised ELF does not retroactively qualify `c14126d9`.
- **Effective dispatch follow-up:** `STRATA_PROMPT_ATTN_OLD` can bypass U1 and
  `STRATA_F16_RANGE` can bypass the fused K1 HC consumer. The R1 key did not represent those
  presence-based overrides. Recipe revision 2 rejects them, including values `0` and empty,
  without changing the exact profile. Twelve fresh-process host cases passed; R1 timings and
  states do not qualify the revised key. The guarded matrix uses the frozen R1 ELF with both
  overrides absent.
- **GDN leaf:** actual production quad2c arithmetic, clang 24 (same compiled order/ISA in the
  baseline), nonzero state, partial windows, split T33 (`1/3/4/9/16`), signed zeros and canaries.
  Default scheduling paired no FMACs in the two K-dot chains. `max-ilp` pairs 11 there and
  reduces VGPRs **224 → 204**; `vopd_perm` also replaces six LDS permutations and drops two
  identity reads. All checked state/raw FP32/normalized FP32/FP16 bits matched. Guarded recurrence
  ABBA: `vopd_perm` **4.254 → 3.825 ms** (T1025) and **11.532 → 10.478 ms** (T4097).
  `vopd` alone gained ~4.5% paired throughput; `clause_stagger` lost despite lower VGPRs.
  Not an end-to-end claim. `agentops-k123-qual-20261210/{gdn-leaf,gdn-leaf-guard}`.

### R1 matched-prefix performance — not a qualified cutover

Guarded C7/R1/R1/C7 on the deployed C7 ELF and frozen R1 `48ebf678…`, independent
policy-owned prefixes. Suffixes here are replay/development fixtures, not a population test.
Rates below divide fresh input tokens by the mean of the two measured prefill times. The
`cold-5889` receipt label is historical; all four cold arms processed 6,144 new tokens.

| Prefix / appended tokens | C7 PP | R1 PP | Change |
|---|---:|---:|---:|
| Fresh 6,144 | 508.2 | 643.6 | +26.6% |
| Fresh 4,096 | 531.3 | 646.1 | +21.6% |
| 32K / 16 | 91.6 | 94.3 | +3.0% |
| 32K / 128 | 275.0 | 321.0 | +16.7% |
| 32K / 2,048 | 492.3 | 606.7 | +23.2% |
| 32K / 4,096 | 515.5 | 637.2 | +23.6% |
| 64K / 4,096 | 499.6 | 614.8 | +23.1% |
| 128K / 4,096 | 485.7 | 593.2 | +22.1% |
| 196K / 16 | 83.6 | 87.2 | +4.3% |
| 196K / 128 | 256.7 | 298.4 | +16.2% |
| 196K / 2,048 | 459.7 | 553.9 | +20.5% |
| 196K / 4,096 | 473.9 | 577.3 | +21.8% |
| 196K / AgentOps Edit (382) | 358.4 | 435.6 | +21.5% |

- At 32K/T2048 (2,047 batched plus one verifier token), mean phases save about 272 ms
  in attention, 121 ms in HC read, 85 ms in QSA projections and 49 ms in router/shared.
  The roughly 268–274 ms R1 combine and 222–223 ms recurrence remain candidates. The
  `gemm gate/up` phase includes both routed matrices in R1, unlike C7.
- Both R1 arms report the same IDs, finish reason and draft accept/offer counts on all
  27 jobs. Three of the four R1 pairwise SAVE comparisons match; **32K/T2048 full SAVE
  hashes differ** despite equal output. The original matrix failed its SAVE assertion before
  the lifecycle stage, not because of a reported GPU fault. The retained rerun below identifies
  the exact field and why the discrepancy did not change continuation.
- 32K/T32 has isolated multi-phase timing spikes on C7 and R1; the 32K sampled T512
  R1 arms differ **2,251.1 vs 1,000.5 ms** with the outlier concentrated in routed timing.
  Do not claim a shape crossover from those means; keep both arms and repeat the stratum.
- `agentops-k123-qual-20261210/{matrix-v2/runs.json,matrix-revision1-v2-guard}`.
  No arbitrary-rechunk equivalence or population quality claim.

### R1 saved-frontier diagnosis and combined projection leaves

- **Same-policy SAVE discrepancy localized.** Three guarded R1 workers retained six
  32K/T2048 saves: the two direct/replay histories always produce `3d65938a…`, and
  rebuilding the 4K→196K warm-up in the same worker before replay reproduces `aa21a36b…`.
  Both histories emit the same 32 IDs and 15/15 drafts. Consumed frontier is **35,055**.
  All 22 changed K/V parts (10 target layers plus draft, both heads) differ **only at cell
  35,055**, the unconsumed slot of the last page. Committed K/V, GDN, PLE, indexer and
  NextN running state are byte-identical; the other difference is the payload checksum.
  Immediate restore→SAVE matched its shared prefix. This is serialized stale padding, not
  evidence of an active numerical race. Added opt-in mixed SAVE zeroing at the streaming
  boundary; exact saves, disk layout and live pools stay unchanged. Both R1 files were restored independently and
  continued across the page boundary: 512 fresh, 32/32 same IDs, 15/15 drafts and identical
  resulting SAVE `ed227331…`. The mixed R2 canonical writer passed 8,551 checks on gfx1103;
  the full R2 admission/restore/STOP matrix is separate.
  Receipts: `agentops-k123-qual-20261210/{r1-state-repro-guard,r1-repro/diff.txt}`.
- **Single-query attention oracle:** revised U1 on gfx1103 matches stable FP64 attention
  within the oracle budget (e.g. maximum absolute error **0.0004883** in the missing-page
  fixture). Bitwise across split/permuted row launches, including future-only overflow poison.
  Canaries and inputs intact. This is an operator test, not whole-model rechunk parity.
  Receipt: `agentops-k123-qual-20261210/r1-u1-leaf-guard`.
- **Original GGUF packed-half range:** scanned both split shards, 551 tensors across
  Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS (144,871,680 encoded blocks). The largest
  conservative absolute decoded bound was **21.2581** (IQ3_S `blk.12.ffn_gate_exps.weight`);
  no packed-half scale, bias or decode overflow in the scanned tensors. This evidence is
  for the original weights, not a guarantee for all valid GGUF blocks or dynamic activations.
  Receipt: `agentops-k123-qual-20261210/half-range-report.txt`.
- **GDN projection→conv/L2** from the original layer-0 Q5_K: fuse causal FP32 convolution
  and SiLU in the K1 LDS epilogue, write only the first/last three raw rows per tile for
  seam/history, and make the ordered Q/K L2 reduction one wave. Z still uses its separate
  K1 projection. Conv-only is **15.83 → 13.86 ms** at T2048 and **30.56 → 27.78 ms** at
  T4096. Including both projections and L2, guarded ABBA is **16.28 → 13.99 ms** and
  **32.83 → 28.01 ms**. Short/ragged lengths, nonzero history and canaries pass bitwise.
  The R1 prototype's first two seam rows had a different FMA contraction; explicit RN
  matches the incumbent without changing its code. The comparison uses standalone
  conv+L2 in the control, not the optional `STRATA_GDN_CONVL2` kernel. Advance to integrated
  appends; do not extrapolate leaf rates to engine PP.
- **Q5_K prepack no reliable paid win.** The 27 MiB K32 prep per GDN matrix preserves
  outputs but the paid T2048 arms are **16.36/16.42 ms**, between the two direct K1 controls
  (**18.78/13.52 ms**); T4096 is **28.99/28.83** vs **31.76/27.06 ms**. At ragged T257
  prepack is also slower than the warm direct arm. Do not retain an extra pack pass for
  this scheduling-only change. Projection receipts: `agentops-k123-qual-20261210/`
  `combined-r3-fma-guard`, `projection-r3-packed-screen-guard`.

### R2 live high-effort dev — budgets still limit the comparison

Guarded loopback live Qwen4, same pinned C7 configuration and `reasoning_effort=high` in
both arms; R2 ELF `d9b2362d6f4ab208f498e2f425167dc30c7d4e33c12816d71d9a159827a96f1f`.
The C7 dev receipt is from the preceding guarded series, not an interleaved timing control.
Both arms passed live text, vision, post-vision text and tool call/follow-up smoke.

- **10/24 each** (nine common successes, one paired gain and one paired loss in the same
  structured-output family). All eight tool-loop cases passed in each arm, with all calls
  schema-valid (46 C7, 48 R2). Both arms hit length on all eight coding cases (960 tokens)
  and all four dependency-schedule cases (640 tokens). These 12 paired truncations are
  evidence of inadequate budgets, not evidence that the arithmetic preserves coding quality.
- Common-success median paired TTCC changed by **−0.74 s** (9 pairs), deadline-capped
  mean **72.27 → 71.21 s** (24 pairs), pooled W2 acceptance **84.86% → 85.41%**.
  The sample is six dev families: no population quality or release claim, despite equal
  total successes. The [baseline-only high-effort calibration runbook](../../../bench/agentops_quality/HIGH_EFFORT.md)
  records versioned budgets and uses actual completion tokens (including reasoning). Start with
  two seeds, then confirm the selected caps on all dev seeds before locking qualification.
- Receipts: `agentops-k123-qual-20261210/{r1-cross-page,quality-high-canon-v3,r2-high-canonical-v3-guard}`.
  Guarded live high completed without a GPU stop. Production C7 did not change.

### R2 matched-prefix ABBA — reproducible state, short latency still noisy

Deployed C7 against pinned R2 `d9b2362d…`, original weights, low-power and policy-owned
prefixes. Rates use the paired mean of the fresh-read times; context names are rounded.
The 196K/T4096 job consumes 199,976 prompt tokens before a reduced output limit.

| Prefix / new tokens | C7 PP | R2 PP | C7 / R2 TTFT (s) |
|---|---:|---:|---:|
| Fresh 6,144 | 514.7 | 647.2 | 11.99 / 9.54 |
| 4K / 4,096 | 513.3 | 634.9 | 8.03 / 6.50 |
| 32K / 128 | 272.4 | 320.7 | 0.52 / 0.45 |
| 32K / 2,048 | 487.3 | 599.9 | 4.25 / 3.46 |
| 32K / 4,096 | 509.0 | 629.1 | 8.10 / 6.56 |
| 64K / 4,096 | 494.8 | 607.2 | 8.33 / 6.80 |
| 128K / 4,096 | 481.3 | 588.1 | 8.57 / 7.03 |
| 196K / 16 | 82.0 | 86.9 | 0.27 / 0.26 |
| 196K / 2,048 | 457.3 | 548.8 | 4.55 / 3.80 |
| 196K / 4,096 | 470.2 | 570.7 | 8.78 / 7.25 |
| 196K / AgentOps Edit (382) | 357.7 | 439.7 | 1.14 / 0.94 |

- Across 27 jobs **977 IDs per policy**, finish reason and draft accept/offer counts match
  between each policy's two arms. Four full SAVE pairs per policy match, including the
  formerly noncanonical 32K/T2048 (R2 `33a5f74f…`). The 32K/T2048 first cross-policy ID
  difference is at index 1; the 196K/T4096 pair emits the same raw IDs. Neither is a grade.
- Short-read outliers persist: 4K/T16 R2 **180.2 and 589.2 ms** vs C7 **181.4 and 183.1**;
  32K/T32 R2 **225.2 and 431.6 ms** vs C7 **245.9 and 243.9**. The C7 32K sampled T512
  control also has one **2,933.6 vs 1,249.9 ms** spike. Do not infer a short crossover or
  a doubled sampled prefill rate from these means.
- Both C7↔R2 restores, R1→R2 and U1→off reject on config identity. Same-policy round
  trips and resident state after the bidirectional rejection match. The matrix started
  from C7's explicit `STRATA_ATTN_Q4_WMMA=0`; its auto-default test stopped in a harness
  assertion before starting the auto worker. Run the separate lifecycle continuation
  with those two knobs removed from the candidate's cloned environment only.
- Receipts: `agentops-k123-qual-20261210/{matrix-v3-r2,r2-matrix-v3-guard}`.
  The guard recorded the failed harness command, not a fresh GPU fault. Keep C7 deployed.

### R2 lifecycle continuation — passed on the pinned candidate

The separate guard fixes the matrix's test environment, not the engine. With the two
knobs removed only from the candidate's cloned environment, implicit-on K1/U1 with
buffered RESTORE matches explicit-on streamed RESTORE on 32K/T2048 (IDs, draft counts,
finish, full SAVE). Exact-off R2 restores a C7 session and repeats C7's output and full
SAVE byte for byte. C7↔R2, R1→R2 and U1→off again reject on config identity.

- At 196K, both greedy and sampled W2 STOP during decode expose only a prefix of the
  uninterrupted IDs. Retry repeats all 32 IDs; an unrelated title request followed by
  unpark/continuation repeats the next 32. The check compares IDs and finish, not draft
  counts across an interrupted trajectory.
- At 32K, STOP after a sealed prefill chunk and retry with 25 and 2,048 tokens remaining
  both match uninterrupted generation: 48 IDs and the entire SAVE in each of C7 and R2.
  This covers two actual STOP boundaries. It does not prove equivalence across arbitrary
  rechunking or transitions between verifier and batched arithmetic.
- `agentops-k123-qual-20261210/{r2-lifecycle-v4-guard,r2-lifecycle-v4/lifecycle.json,prefill-stop-r2/report.json}`.
  Guard `[]`. No C7 cutover. The baseline-only dev budget calibration and real high-effort
  tool-response appends are separate from the lifecycle tests.

**Measured R2 phase budget to guide the next experiments** (first R2 matrix arm, not a
sum of projected wins). At 32K/T4096 the GPU timeline is 6,446 ms: paired routed matrices
1,258 ms; GDN projection, conv/gates, recurrence and output 2,005 ms combined; HC read
588 ms; QSA projection 565 ms, attention 863 ms and selector 350 ms; combine 388 ms.
At 196K/T4096, total 7,102 ms and selector **1,067 ms**. At 196K/T128, routed matrices
consume **175 of 418 ms**, so gains in that stratum require a different dataflow from
large dense GEMM. Even eliminating the entire 196K/T4096 selector would leave over six
seconds on this trace. Price the certified selector, projection+conv+L2 and GDN recurrence
as separate experiments; long-context speedups will require multiple operators.

### Effective policy review after R2

Independent source review found two settings outside the pinned R2 runs that could share
its SAVE identity while changing execution: CPU prefill share can bypass K3 for a layer
once a CPU future starts; boot-level message cuts can move a short segment to verifier
arithmetic. The first is timing-dependent in `auto`, so recording the environment string
would not solve it. GDN diagnostic overrides can also bypass the resident leaf; `NOY`
changes the signed-zero semantics of its FP16 pack.

The next scoped recipe (R4; R3 is reserved for the isolated projection experiment)
requires actually admitted mapped prompt roles, disables CPU prefill share, rejects
legacy recurrence/conv diagnostics, and keys the effective boot-level turn cuts. This
is not an equivalence promise for request-local rechunking. Production C7 has none of the
newly rejected overrides. R4 build: pinned gfx1103/clang 24, ELF `76fd5432…`, 28
fresh-process host policy checks passed. The R2 samples above stand for R2, not release
qualification of R4. Verify the same-plan payload, effective key and exact-off SAVE.

The guarded R4 identity run matched the R2 prefix and T2048 continuation payloads
and IDs, refused R2/C7 files without changing the resident state, and preserved
exact-off IDs and full C7 SAVE bytes. The harness then incorrectly expected the
legacy message toggle to split R4's key. Native MTP saves `native_live_prefix` first
and sets `o.prompt_cache=0` before any legacy turn cuts or key construction, so
those legacy options are inert for the admitted worker. Native turn rewind uses an
independent committed `n-1` mark, not a split at a message token. A targeted alternate
option fixture will verify compatibility instead of requiring a different key.
Receipt: `agentops-k123-qual-20261210/r4-key-check-v1` (command deliberately failed
its last assertion; no GPU fault reported).

### Paid register-held dense leaves and a real tool-return miss

- **Original Q5_K layer-0 QKV and Z:** hold the same GGUF header and high plane across four
  K64 stages. Guarded gfx1103 ABBA/BAAB, medians across four legs per arm, seeded FP16 X:
  **13.762 → 12.523 ms** (T2048), **27.516 → 25.146 ms** (T4096). T257 was an oracle,
  not a timing gate. Output bits match, no nonfinite or canary changes. This is separate
  from the projection→conv/L2 experiment; do not add their leaf savings without pricing
  the combined implementation. Unlike global prepack, no extra paid preparation pass.
- **Original Q6_K layer-3 Q and QSA out:** reuse bit planes within K128. Same-label medians
  for Q **9.379 → 8.601 ms** (T2048), **19.017 → 17.507 ms** (T4096); QSA out
  **5.548 → 5.201** and **11.099 → 10.402 ms**. Q loses at T128/257 and QSA out's short
  latency is noisy. Keep the small shapes on the incumbent. Outputs/canaries matched on
  all four test lengths. Integrated speed and combination with other changes are unknown.
  Both leaves: `agentops-k123-qual-20261210/r2-register-held-dense-guard`.
- **Real archive tool test (C7 only so far, not paired):** high reasoning on pinned
  C7 solved six 32K cases with real `read_source` replies, verified fresh counts about
  **34 / 241 / 3,278** at one / twelve / 160 source lines. At 160 lines the append alone
  was ~6,895 ms (~475 PP), but sibling queries often reread all 33K, so observed TTCC
  was **81.7–118.1 s** across the series. The 196K/one-line case issued a valid call,
  but the result request missed prefix reuse and timed out within its 130 s case budget;
  the runner did not reach the candidate. Keep this failure separate from a warm append.
  `token_mismatch reused=0 live=197521 exact_tokens=197488 mark=197490 parked=2` came
  after the 512-token answer-room wrap split the tool query into two GENs. The enabled
  Qwen4 raw tool replay intentionally only records one GEN; canonical re-render diverged
  even before the saved turn mark. Two slots did not supply an eligible prefix. Test
  the exact final-GEN tape without admitting rewritten or unsealed prefixes; also pin
  the measurement's warm parent and account separately for its SAVE/RESTORE.
  `agentops-k123-qual-20261210/{r2-archive-dev-v2,r2-archive-dev-v2-guard}`.

### Integrated projection dispatch check — first run was a no-op

`projection-r3-abba` ran all retained-prefix ABBA jobs and cross-policy rejection,
but neither candidate emitted its fused-dispatch witness. In `Prefill::run_impl`,
the local `C` is the prompt chunk size. It shadows the file-scope `C` used for
compiled convolution channels. The integration used local `C` to check the
QKV/tap tensor shapes and to report the seam capacity; a T2047/T4095 batch never
matches the 8,192-channel tensor. This run is neither a fused parity check nor
an end-to-end speed result. The isolated follow-up uses the runtime geometry's
explicit `ssm_conv_channels` and keeps the dispatch witness as a required gate.
The measured standalone projection result is unaffected.

### Fixed tool replay, production C7 engine unchanged

Commit `e5109b54` extends the
opt-in Qwen4 raw tool replay only when answer-room budget wrapping actually appended IDs.
The final GEN must stop naturally on `im_end` using the exact cumulative input tape;
cut, retried, uncheckpointed and unmatched turns still fall back. The next tool result
can then reuse the sealed prefix without changing the engine matcher. Seventy-five
CPU checks passed, including a loopback wrap and the excluded cases.

The guarded repeat of the 196,608-token archive case reused **197,521** tokens and read
**34** fresh in **275 ms**; correct completion took **18.08 s**. The pre-fix test timed
out at 130 s. This is one reproduced case with the C7 engine, not a population speed
estimate or a comparison against the old production frontend’s local STOP behavior.
The separate frontend rollout restores upstream capped-pass behavior and retains the
same C7 ELF (`7c225332…`), physical 200K context, weights, W2 and launcher config.
Guarded production health and text/vision/tools smoke passed. The previous frontend
is untouched; remove `zz-tool-replay-e5109b54.conf` from `strata.service.d`, reload
systemd and restart `strata` to roll it back. Receipts under
`agentops-k123-qual-20261210/{c7-wrap-replay-fixed,frontend-e5109b54-deploy}`.

The deployed frontend follow-up (`2a1468a6`, December 11) closes a
queue race: another request could publish its DONE between receipt selection
and acquiring the FIFO. The regression reproduces a stale 238-ID splice where
216 canonical IDs should be sent. The follow-up chooses canonical input under
the FIFO if the receipt went stale, recomputes context and usage, and sends no
GEN after a known disconnect or a context refusal. The native matcher remains
unchanged. The guarded production rollout checked the live C7 ELF SHA, 200K context,
health and text/vision/tools smoke, then checked health again after restart. To return to
`e5109b54`, remove only `zz-tool-replay-next-2a1468a6.conf` from `strata.service.d`, reload
the user systemd configuration and restart `strata`. Receipt:
`agentops-k123-qual-20261210/frontend-2a1468a6-deploy/{identity,smoke,restarted}.json`.
This is a correctness fix, not a measured PP or TTCC gain.

### Combined projection integration — cold screen, not long qualification

The corrected and isolated stack (`82d42387…`) uses explicit convolution width 8192.
The exercised fused path gave **519.9 / 637.5 / 652.8 / 660.7 PP** at cold 4096 for
C7 / R4 / R4+projection fusion / fusion+register-held Q5 and Q6. At cold 6144 the
same arms gave **490.4 / 632.5 / 647.6 / 609.6 PP**; the two combined legs took
9,399 and 10,758 ms. Keep both timings; no robust combined 6144 win yet. All three
mixed choices matched greedy IDs, draft counts and observed SAVE payloads. The smoke
verified fused dispatch but not each register-held path. The next long run uses a
host-witness build (`90d6e11b…`) to require the fused Q5, direct Q5, Q6 Q and Q6 out
markers on actual eligible batches before crediting speed. Compare combined GDN phase
buckets: fusion moves most of convolution/L2 into the projection bucket. Receipts:
`agentops-k123-qual-20261210/{stack-cold-v1,stack-cold-v1-guard}`.

### C7 high-effort budget pilot with the deployed frontend

The first expanded C7-only dev run covered seven tasks with two seeds (14 attempts)
under the same 200K context, model and high-effort frontend used for paired runs.
**5/14** passed; no length, deadline, accounting or turn-limit failure. All four
coding generations reached a natural stop, rather than the old 960-token ceiling.
They still failed the strict diff protocol: two interval variants would parse with
an added final LF (not a scored result), while the two pagination replies contained
code fences or a mismatched hunk. Both 32K retrieval replies took the wrong evidence
line number, not the output budget. Pagination used 3,452/3,764 of 4,096 tokens, both with
answer-room wrapping, so the next C7-only budget check increases the shared coding/
structured ceiling to 4,864 and keeps all task/grade definitions unchanged. Do not
pool these results with the older 24-attempt comparison or use them to characterize
candidate quality. Receipt: `agentops-k123-qual-20261210/c7-cal-pilot-v3`.

### Captured routing: distinct narrow and large-append problems

Pinned R2 captured all 40 router outputs for append sizes 16, 32, 128, 512, 2,048
and 4,096 at both 32K and 196K, plus the real T4095 layer-0 K3 activation and
three certified QSA selector layer inputs at each depth. The last fresh token in
these native W2 requests is processed outside the batched route capture.

At 196K+T128, **87.7% of K3 role tiles** have at most 16 live rows, representing
**52.1% of routed rows**. This includes short final tiles after a full 64-row tile.
At T4096 those shares are **16.2% / 2.3%**. But **78.7%** of T4096 tiles belong to
experts with more than one tile. For groups of at most four tiles of the same
expert, **53.7% of stock tile weight visits** are repeats within a group, versus
**40.8%** at T2048. These are counts, not bandwidth or speedups: CTA raster order
can only help via cache, while a wider token tile can share actual decode work
at a register/occupancy cost. Price short roles and long roles independently.
Receipts: `agentops-k123-qual-20261210/{r2-real-dataflows-guard,routes-r2,r2-selector-inputs}`.

### Real tool results: faster prefill does not always improve TTCC

Guarded live C7 versus R4 (`76fd5432`), both with the deployed `e5109b54`
frontend, `reasoning_effort=high`, seed 0, and a real `read_source` response from
the pinned repository corpus. Each sibling explicitly restores its own warm
parent; TTCC below includes that restore, the question, tool and final answer.
Both arms passed all five objective grades and text, vision and tool smoke.
Every result appended after a verified cached prefix at or above the target
length. R4 and C7 each processed the same number of fresh result tokens.

| Warm archive | Fresh result | C7 → R4 result PP time | C7 → R4 result TTFT | C7 → R4 TTCC |
|---|---:|---:|---:|---:|
| 32K | 34 | 218 → 210 ms | 284 → 277 ms | 6.43 → 9.52 s |
| 32K | 241 | 770 → 644 ms | 838 → 754 ms | 7.05 → 7.39 s |
| 32K | 3,278 | 6,856 → 5,660 ms | 6,930 → 5,740 ms | 13.15 → 14.00 s |
| 196K | 34 | 275 → 264 ms | 435 → 481 ms | 20.33 → 15.57 s |
| 196K | 241 | 829 → 716 ms | 1,022 → 923 ms | 19.07 → 15.61 s |

At 32K the tool query emitted **84 → 179 IDs**; at 196K **561 → 417**. The
first result also took **148 → 192 IDs** at 32K and **150 → 77** at 196K.
This path measures the whole behavior change; do not infer a decode throughput
regression from output length or a universal TTCC win from faster PP. A
3,278-token result at 196K was not attempted because it does not fit once real
conversation overhead and answer room are reserved. These are dev examples,
not a multi-seed held-out quality comparison. Receipts:
`agentops-k123-qual-20261210/{r4-real-archive-v1,r4-real-archive-v1-guard}`.

### One-digit selector tier: rejected on captured queries

The certified cheap IU8 pass preserves all selected IDs on the controlled and
captured queries, but gives too wide a candidate set. On three layers from a
32K/T512 and three from a 196K/T2048 R2 append (128 queries per capture), the
paid compact pass including split-INT8 confirmation is slower on all six.
For example 32K layer 9 takes **1.23 → 1.60 ms**, and 196K layer 5
**3.95 → 5.55 ms** in HIP-event ABBA. At 196K layer 5 the cheap pass admits
7,960 candidates/query on average before overflow fallback; the incumbent's
final split bound averages 2,958. Grouped reservation with the original split
bound alone stays close to the incumbent. Keep certified C7 unchanged.
Receipt: `agentops-k123-qual-20261210/r2-selector-paid-v1-guard/command.log`.

### Routed leaves driven by real 196K appends

The captured layer-0 T4095 activation and actual top-8 gathers were replayed
with original IQ3_XXS GU / Q4_K down for 16 experts spanning route extremes
(2,943 rows). Independent ggml dequant/FP64 samples gave **0.0363%** relative
RMS error at H, **0.0409%** at chained down, and **0.0276%** at down with matched
FP16 H. Every live H/Dm bit matched under descriptor reversal; no guard or
nonfinite failures. Largest captured FP32 input was 2.608.

| Variant | Paid result on original layer-0 weights | Decision |
|---|---|---|
| Reorder 64-row CTAs to reuse weight in cache | Actual T4095 X/routes, cap 2/4/8: 0.3–0.9% chain medians, block variation comparable, still decode each CTA | Not a meaningful lever; price wide **shared decode** instead. |
| BN16 on at most 16 live rows | 32K and 196K route counts at T15/31/127/511, synthetic common X; **+8.5–8.6% / +7.9–8.0% / +6.5% / +3.2–3.3%** chain throughput; bitwise H/Dm, intact guards | Integrate for admitted short batched shapes only. The T15/31 leaves do not replace the production verifier path. |
| BF16 Dm, FP32 down sums and combine | 196K route counts with synthetic X; paid down+combine **8.357 → 7.476 ms** T2047, **14.935 → 13.334 ms** T4095. Combined output RMS difference about **0.047%**; correct RNE/no nonfinite. T15/31 effectively neutral. | Price distinct large mixed recipe; requires new quality and SAVE-policy evidence. |
| Half IQ3 grid | IQ3_XXS L0 variant 1 **+2.7–3.2%** GU+down at long counts; variant 3 **−3.3–3.7%**. Bitwise on these fixtures. | Narrow positive lead, lower priority than wide decode reuse; do not generalize to IQ3_S or other placements. |

All timed changes are leaves, not service speedups. Down/combine results
price both kernels, not just halved output bytes. Raw receipts:
`agentops-k123-qual-20261210/{k3-real/real-196K-L0-v2,r2-routed-paid-v2-guard}`.

**Sharing decoded GU fragments between two wave groups lost.** The 32-output-pair
cohort uses one set of IQ3_XXS decoded K16 fragments for two 64-token groups via
LDS. On the original 196K/+4096 L0 operands (4,095 captured rows, 32,760 routes,
256 expert weights; stock IQ3_S down), the paid chain rose **30.877 → 44.420 ms**
in six alternating ABBA/BAAB quartets. The corner and real full-bank replays
matched H and Dm bits, including holes, with no nonfinite outputs or canary
writes. On-device resource queries reported **101 → 183 VGPRs**, **12,288 →
15,424 B LDS**, zero scratch and **4 → 2** active blocks per multiprocessor.
Keep the paid serial GU128 mechanism distinct: halving this cohort's decode
work did not pay for the extra handoff and lost residency.
`k3-native-cohort-paid-v2-result/guard/command.log` (`063d3d26…`), guard `[]`.

**One signed byte per IQ3 K256 block failed the numerical screen.** Using the
original IQ3_XXS gate/up and IQ3_S down, 4,095 captured 196K L0 activation rows
and the frozen 16-expert sample, the independent ggml/FP64 reference gave the
following pooled relative RMS errors for H / chained down:

| Operand policy | H / down relative RMS error |
|---|---:|
| K3 FP16 model | 0.0330% / 0.0410% |
| K256 A8 alone, original dequantized weights | 0.755% / 2.486% |
| K256 A8 + shifted odd IQ3 codes | 0.970% / 2.648% |

Adaptive shifts chose exactly the fixed shifts on this sample. There was no
activation clipping, nonfinite output or FP16 H saturation; A8 alone already
misses the 0.2% / 0.3% gate. Do not spend GPU time on this K256 scheme or try
another odd-weight shift to solve an activation error. This does not price a
different activation precision or bound task quality. Laptop CPU receipt:
`agentops-k123-qual-20261210/k3-odd-iu8-cpu-v1-result/report.json` (`87218ea5…`).

**Factoring the IQ3 base scale out of FP16 WMMA also stops before HIP, for a
different reason.** The integer grid code times the odd K32 scale fits exactly
in half for both IQ3 formats. A fused half decode could remove one packed
add by using `fma(1152 + code, odd, -1152*odd)` and applying the original GGUF
base scale once per K256 in FP32. For a full GU tile the optimistic 64 saved
packed adds per lane pay for 8 row-scale gathers and 32 extra FP32 FMAs before
bias/reset costs. A second 32-register accumulator is estimated to move the
101/107/108-VGPR kernels above the four-CTA 128-VGPR budget. This is a static
stop, not a numerical rejection or a timed loss. No new A8 path was tested.

### Integrated dense stack — confirmed on long appends

Same-ELF R4 ABBA on `phoenix-nxm` (`90d6e11b…`, gfx1103/ROCm 10.2,
original model, low-power). A is R4; B adds Q5_K GDN projection+conv+L2,
resident Q5_K QKV/Z metadata, and the two large Q6_K QSA K128 leaves.
Both B workers logged all four dispatch witnesses; both A workers logged none.
In 14 jobs, the repeated and cross-arm IDs, finish reasons and W2 counts matched.
Six matched SAVE payloads and both prepared prefixes per policy also matched;
separate opt-in config keys rejected cross-restore without changing live state.

| Fresh at matched prefix | R4 → stack PP | R4 → stack TTFT |
|---|---:|---:|
| 32K + 1793 | 580.1 → 601.1 | 3138 → 3031 ms |
| 32K + 2048 | 609.1 → 645.9 | 3410 → 3219 ms |
| 32K + 4096 | 614.7 → 648.3 | 6712 → 6366 ms |
| 196K + 1793 | 531.0 → 547.2 | 3450 → 3348 ms |
| 196K + 2048 | 553.2 → 577.5 | 3775 → 3619 ms |
| 196K + 4096 | 569.0 → 594.7 | 7283 → 6973 ms |

Combine the two GDN projection and conv buckets when comparing, since the fused
kernel moves work between them. At 196K/T4096 their sum dropped about **244 ms**;
QSA projections saved about **44 ms**, and selector and attention barely moved.
T32/T512 and the sampled small append were nearly flat. Cold 6144 reached **677.2 PP**
(9025/9120 ms); the two stock times were 10991/9785 ms, so the apparent cold percentage
is inflated by a control outlier. Cold and real warm append results are not interchangeable.
The revisions have not been shipped; real quality and added-path lifecycle are still open.
Receipt: `agentops-k123-qual-20261210/{r4-stack-long-v1,r4-stack-long-v1-guard}`.

### GDN norm: output ownership matters more than fusion

On the guarded gfx1103 leaf, a wave covers the full norm row while preserving
stock XOR reductions, FP32 accumulation and signed-zero-safe FP16 rounding.
The FP16-only store (the prompt output projection's only consumer) matched all
FP16 bits and canaries. Norm-only T129/T1025/T4097 measured
**0.145 → 0.085 / 0.829 → 0.520 / 3.231 → 2.132 ms**; keep FP32 recurrence
state and scratch. The full-head resident recurrence+norm variant also matched
state and output bits but **lost** to measured VOPD recurrence + official norm:
**4.273 → 4.688 ms** at T1025 and **13.564 → 14.412 ms** at T4097. Dropping
a global intermediate did not repay the smaller CTA grid and added exchange
for this shape. Test integrated half-only output; don't promote full-head fusion.
Receipt: `agentops-k123-qual-20261210/r4-native-norm-v1-guard/command.log`.

### Integrated dense stack lifecycle — verified at sealed retry points

Guarded gfx1103 `r4-stack-life-v2{-guard}`, same `90d6e11b…` ELF and retained
append state. C7/R4 and R2/stack config mismatches reject without replacing
live state; exact-off matches C7 IDs, W2 counts and whole SAVE. Buffered
RESTORE with implicit U1/K1 matches streamed explicit-on output and SAVE.
Greedy and sampled STOP/retry/title/unpark match the uninterrupted continuations
from 195,880 cached + 2,048 fresh. A 4,096-token fresh append fits the near-cap
performance case but not with both the additional edit and generation reserve.
At 32,976 cached, STOP after 8,192 fresh and retry with 25 or 2,048 fresh matches
all 48 IDs and whole SAVE in both tested prompt plans. This is not a proof of
arbitrary rechunking or of quality compatibility with C7.

### Follow-up native leaves and C7 budget confirmation

Guarded Radeon 780M/ROCm 10.2, original split weights, low-power:

- **Deep-K Q5_K GDN out:** S128 vs A128 **4.468 → 4.206 / 9.463 → 9.089 ms**
  at T2048/T4096; BN64 is slower there. At T257, matched A128 versus A64
  **0.788 → 0.739 ms**, and A128 versus S64 **0.788 → 0.684 ms**.
  All widths/arms matched FP32 bits and guards. T128 timing is noisy.
  `agentops-k123-qual-20261210/r4-native-proj-v2-guard/command.log`.
- **Standalone QSA prep:** first fused split/RMS/RoPE/FWHT leaf stopped on
  bit parity (no GPU fault, FP64 tolerance and canaries passed). ISA showed
  an RMS square contracted where stock rounds both, plus different analytic
  versus table RoPE contraction. Fix and preserve the original baseline before
  paying the corrected leaf. That guard did not reach the shared expert.
- **Shared-expert fused Q6_K gate/up → SwiGLU:** original layer-0 K2048×N512,
  compare against two BN64 K1 projections, identical down paid. H and down
  bits/guards match; FP64 samples and signed-zero probes pass. T127 arm medians
  **0.438 → 0.392 ms** and T4095 **4.556 → 4.110 ms**. T511 and T2047
  have substantial run-order noise; price warm ABBA/BAAB before dispatching.
  `agentops-k123-qual-20261210/r4-native-shared-v1-guard/command.log`.
- **Wide K3:** actual 196K/T4096 layer-0 input and routes (4095 grouped
  tokens, 32760 live rows). BN128 GU with stock down **31.187 → 29.840 ms**,
  wide GU/down **31.240 → 29.630 ms**; activation-stream variants save less.
  All H/Dm bits and guards match, including synthetic expert counts across
  64/128 boundaries. This prices the full routed leaf, not a trunk speedup.
  **Reject four-chain GDN dots:** fixed-order FP32/FP64 and split oracle passed,
  but T4097 recurrence+norm **13.624 → 13.608 ms** and recurrence alone
  **10.786 → 10.960 ms** against VOPD, despite fewer ISA delay slots.
  `agentops-k123-qual-20261210/r4-native-dataflow-v1-guard/command.log`.
- **Certified QSA aggregate upper + exact weighted cut:** all six real tapes
  produce exact ordered lists. At 196K layer 5 aggregate candidate mean
  **2958 → 3379** and FP32 cap fallback **1 → 12 / 128 queries**. The first
  control time is much higher than the last in the aggregate series, so no
  robust aggregate gain; do not promote on these receipts. The hybrid keeps
  original candidates and saves about **2.5–5.2%** in the later, more stable
  196K quartets; retest whole selector with warm, reversed-order pricing.
  `agentops-k123-qual-20261210/r4-native-selector-v1-guard/command.log`.

C7 expanded high-effort V2 confirmation (`c7-cal-confirm-v2{-guard}`) scored
**11/28**: coding 0/8, tool 8/8, 32K retrieval 0/4, structured 3/8. All 28
finished without a terminal length/deadline/turn/accounting failure. All four
pagination seeds reached automatic answer-room wrap and stopped with invalid
raw patches, charging **4163–4440/4864** IDs. Retrieval actually received 32877
prompt IDs on all four seeds. Other completed tasks had more headroom. Keep the
C7-only cap sensitivity diagnostic separate. V3 proposes 6656/300 s for tracks
1 and 4 and leaves tracks 2/3 fixed; no candidate or holdout guided the change.
Do not treat low baseline scores, answer-room intervention, or a wider cap as
proof of no quality regression.

C7 V3 targeted sensitivity (`c7-cal-v3-sensitive{-guard}`, two dev pagination
and two dependency-schedule attempts) passed 1/4, with no length or transport
errors. The frontend raised the natural-thinking gate from 3,648 to 4,992 IDs,
but **both** pagination seeds still hit it and produced invalid patches
(5,470 and 5,407 charged IDs). Appending just a final LF as a diagnostic did
not repair either patch. In V2 it made one of four pagination and all four
interval-merge responses syntactically applicable; their official grades were
not changed. Repeated 12-word sequences account for about 7–12% of the pagination
reasoning here, so the trace alone does not establish a tight repeat loop or
that another cap increase will help. Before freezing a production-settings
profile, separate the effect of forced closure from natural completion with a
C7-only no-wrap probe. It is not a matched service-quality arm and does not
open the holdout. The seed-0 probe (`c7-cal-nowrap-v1{-guard}`) stopped
naturally at **7,127/8,192** charged IDs in **166.05 s**. It still failed the
unchanged grader: the visible response had a valid hunk only after adding a
terminal LF. Natural completion is measurable, but the normal frontend's V3
thinking limit is below that observation. V4 proposes **12,288/360 s** for
tracks 1 and 4, with the original answer-room policy restored (9,216 thinking
IDs) and other limits fixed. The proposed thinking cap is at least 25% above
the entire observed no-wrap output. Verify naturally stopped pagination on C7
dev before a whole-profile confirmation; do not treat this sensitivity as
candidate/holdout evidence or change the grade.

C7 V4 pagination sensitivity passed the **budget** check, not the task:
all four seeds stopped naturally at **5,656–9,119 / 12,288** charged IDs in
**137.8–224.4 s** (360 s limit), with no answer-room closure. All four raw
patches still failed the unchanged grader. The caps now permit this dev
fixture to finish, without implying better coding accuracy. Confirm the
whole four-track, four-seed C7 dev profile before freezing it. Receipt:
`agentops-k123-qual-20261210/c7-cal-v4-paging-v1{-guard}`.

The guarded C7 V4 confirmation completed all **28** high-effort dev attempts
with no length, deadline, total-token or turn censoring, no accounting errors,
and no answer-room closures. Pagination still used **5,656–9,119 / 12,288** IDs;
all four Track 3 requests saw **32,877** prompt IDs with their full **2,048**
output cap. C7 solved **9/28**: 6/8 tool loops, 3/8 structured, 0/8 raw diff,
0/4 retrieval. The two tool-loop misses stopped after three turns; this is
not a budget cap. A previous C7-only calibration with the same tool limits
scored 8/8 on those loops, so do not ascribe differences between separate
pilot and candidate runs to precision. Freeze V4's effective limits, then
use fresh paired C7 and candidate receipts with the same frontend. No
holdout was run. Receipt: `agentops-k123-qual-20261210/c7-cal-confirm-v4{-guard}`.

### Locked V4 dev pair: C7 and native BF16

A fresh paired run on the deployed frontend `e5109b54`, exact C7 and pinned
native `c0d57332…` with BF16 routed down staging. The locked V4 budget digest
is `186d8139…`; high effort, seeds 0/42/1337/2026, seven dev families. All
28 attempts per arm were retained, with no length, deadline, token-budget,
turn-budget, transport, or accounting failure. The exact-fit Track 3 check
reported no errors. No holdout ran.

| Dev group | C7 | Native BF16 |
|---|---:|---:|
| Raw code repair diffs | 0/8 | 0/8 |
| Tool loops | 8/8 | 8/8 |
| 32K retrieval | 0/4 | 0/4 |
| Structured / reasoning | 3/8 | 5/8 |
| Total | 11/28 | 13/28 |

Both passed 4/7 at seed 0. Across all seeds, candidate-only successes were
three structured attempts and one structured attempt passed only on C7.
Both arms emitted valid schema on every tool call (46 C7, 48 candidate).
On the eight correct tool pairs, mean TTCC was **18.90 → 18.92 s**, paired
median delta **−0.35 s**, despite mean PP **364.4 → 444.8**. Over the ten
pairs correct in both arms the mean TTCC delta was **+0.21 s**. An all-task
penalty score with failures charged at deadlines is not observed TTCC.
The seven fixed dev families, including two tracks where both arms failed
every attempt, do not establish noninferiority or qualify deployment.
Receipt: `agentops-k123-qual-20261210/c7-locked-v4-paired-native-bf16-v1{-guard}`
(`recipe.json`, `paired.json`, `track3-observed-errors.json`).

### Native BF16 against deployed C7: 32K–196K matched append ABBA

Guarded Radeon 780M (`gfx1103`, low-power), actual C7 `7c225332…` and pinned
`c0d57332…` with fused GDN projection/conv, resident Q5/Q6, VOPD GDN, half-only
GDN norm and large-routed BF16 staging. Same original model, external Q8 Engram,
Q4_0 200,000-token KV and W2. Each arm restores its own snapshot of the same
token prefix. These are identical input tapes, not live tool trajectories.

| Prefix | +34 PP (C7 → native) | +241 PP | +2048 PP | +4096 PP |
|---|---:|---:|---:|---:|
| 32K | 135.1 → 134.1 | 323.3 → 383.1 | 472.6 → 613.5 | 495.0 → 654.0 |
| 64K | 136.2 → 148.6 | 333.1 → 397.3 | 474.3 → 614.8 | 493.3 → 646.6 |
| 128K | 128.5 → 143.5 | 325.0 → 396.0 | 465.0 → 595.9 | 478.5 → 622.1 |
| 196K | 124.1 → 134.4 | 315.1 → 381.2 | 450.9 → 572.3 | 466.8 → 602.9 |

Cold 6144 was **509.2 → 680.9 PP**, below the earlier 701.9 cold screen on a
separate ELF/run. At 196K/+4096, mean TTFT **8.864 → 6.868 s** with the prefix
already restored, and all emitted IDs matched across policies on that tape.
The 32K/+34 mean TTFT was **299.3 → 301.9 ms**. All 21 same-policy ABBA jobs
repeated their IDs, W2 counts and finishes; four full SAVE digests per arm
repeated, and a wrong-key restore in either direction left the current SAVE
unchanged. Cross-policy differences still occur on other fixed tapes (e.g.
first ID at 32K/+4096; indices 0/3 on the two sampled cases). This does not
establish chunk-cut invariance or live model quality.

At 196K/+4096, the largest remaining GPU buckets are routed matrices **1230 ms**,
selector **1069 ms**, attention **863 ms**, GDN projection/conv **843 ms**, HC
read **587 ms** and QSA projection **529 ms**. The selector is about unchanged
from C7; preserving its certificate still matters. QSA projection work includes
the Q prep epilogue, the next paid integration candidate. Moving this one phase
cannot close the gap to 900 PP: at 196K/+4096 that would require another 2.24 s
from the measured 6.79 s prefill.

Receipts: `agentops-k123-qual-20261210/native-long-qual-bf16-v1{-guard}`
(`recipe.json`, four arm JSON files, `prefixes.json`, `report.json`,
`summarize-native-long.py`). Guard stop reasons empty. No production cutover.

### Live archive tool appends — higher PP did not lower paired TTCC

Actual deployed C7 ELF `7c225332…` and native BF16 `c0d57332…`, same
`e5109b54` frontend, high effort, low-power gfx1103. Restore the warm archive
before each tool workflow and charge that time to TTCC. The two arms use the
same archive text and, after a valid source read, the same source span and
tool payload bytes. They can generate different reasoning. This is one reused
development family, not an independent release sample. Arm order was C7 then
native, not ABBA.

| Prepared prefix | Actual fresh tool return | C7 PP (seeds 0 / 42) | Native PP (seeds 0 / 42) |
|---|---:|---:|---:|
| 32K | 34 | 155.9 / 155.4 | 155.7 / 164.2 |
| 32K | 241 | 313.3 / 325.2 | 381.0 / 398.1 |
| 32K | 3487 | 478.8 / 495.9 | 609.4 / 632.9 |
| 196K | 34 | 124.0 / 125.8 | 130.5 / 134.5 |
| 196K | 241 | 291.3 / 292.1 | 352.0 / 353.2 |

All ten tool reads per arm passed the call schema; all ten returns had warm
cache/fresh telemetry consistent with their payload. These are HTTP receipts
and engine counters, not a byte-level worker pipe proof. At 32K/+3487 the
return's TTFT dropped **7.362/7.109 → 5.802/5.587 s**. Across the ten scheduled
pairs C7 completed correctly on **9**, native BF16 on **8**. All three
failures were incorrect evidence line numbers, not bad calls, transport
failures or time-outs. Both native failures were seed 0 at 196K; the C7
failure was seed 42 on the large 32K return. Count both rather than dropping
failures whose warm telemetry is valid.

Among the seven jointly correct cases, the paired median native minus C7
TTCC including RESTORE was **+1.83 s**. The first 32K turn emitted **84/175 →
179/337 IDs** by seed, with similar TG (about 40–44). This added enough work
that even the jointly correct 32K/+3487 case took **13.59 → 14.98 s**. The two
jointly correct 196K cases moved in opposite directions. A single family's
paired medians neither establish a general slowdown nor support a cutover.
Keep the recipe and grader frozen for the wider-depth check; report generated
work and correctness separately from PP. Diagnose BF16 admission and
fixed-history logits independently rather than tuning to these wrong lines.

Receipts: `agentops-k123-qual-20261210/native-real-archive-matrix-v1{-guard}`
(`schedule.json`, per-arm `report.json`, raw events, worker/ELF receipts,
`archive-attribution.py`); guard stop reasons empty.

### Wider live archive matrix — large returns faster; four candidate-only failures

Same pinned C7/native BF16 ELFs and frontend as above, native first this time,
high effort on low-power Radeon 780M. Two seeds × three widths at retained
65,536 and 131,072, plus two substantial returns at 193,000. The last is a
**reduced precursor**, not a 196,608-token archive: a +3487 return and the
conversation must still fit the physical 200K context. No format, context
capacity, or weight change. Every executed tool call used the planned bytes.

| Prepared prefix | Actual fresh tool return | C7 return PP, seeds 0 / 42 | Native return PP, seeds 0 / 42 |
|---|---:|---:|---:|
| 65,536 | 34 | 138.7 / 137.3 | 146.2 / — |
| 65,536 | 241 | 308.4 / 310.7 | 368.1 / — |
| 65,536 | 3487 | 458.8 / 471.4 | 591.8 / — |
| 131,072 | 34 | 126.1 / 125.8 | 115.9 / 136.4 |
| 131,072 | 241 | 298.5 / 297.5 | 275.8 / 364.3 |
| 131,072 | 3487 | 439.6 / 452.8 | 561.2 / 586.1 |
| 193,000 | 3487 | 421.6 / 439.7 | 524.8 / 550.6 |

C7 solved **14/14**, native **10/14**. At 65,536 seed 42 the native first
turn failed the tool check on all three width attempts, before a tool result
could be submitted (three workload attempts, not three independent task
families). At 131,072/+3487 seed 42 the fast append ran but the final symbol
and evidence were wrong. Warm return telemetry was present in **14/14 vs
11/14**. Both +3487 arms at 193,000 completed correctly; return TTFT fell
**8.466/8.093 → 6.810/6.296 s**. TTCC including RESTORE fell **28.61 →
19.76 s** on seed 0, but only **29.61 → 29.34 s** on seed 42: on the latter,
native emitted 130 vs 561 query IDs and then 606 vs 164 result-turn IDs.
The median **−3.41 s** TTCC on the ten joint successes is conditional on
passing and does not offset the four misses in the scheduled denominator.
Short returns are mixed. Do not select or tune a numerical policy from these
answers. This is the same dev family as the earlier matrix, not a population
quality estimate; the paired result does not isolate BF16 from K1/U1/K3.

Receipts: `agentops-k123-qual-20261210/native-real-archive-wide-v1{-guard}`
(`schedule.json`, per-arm raw events and reports, `archive-attribution-v2.py`);
no guard stop reasons. Counts document usage and warm-reuse telemetry, not
exact pipe/commit evidence.

Across **all scheduled attempts**, what was the time without a correct
answer within the existing 130 s deadline? Count RESTORE plus time to the
first correct completion, capped at 130 s; count 130 s for an unsuccessful
attempt, even if it returned a wrong answer earlier. No simulated retry.
This is a capped score, not measured runtime on failures.

| Dev matrix | Correct by deadline, C7 / native BF16 | Mean capped time, C7 → native | Paired mean difference |
|---|---:|---:|---:|
| 32K/196K (10 attempts) | 9 / 8 | 25.81 → 37.82 s | +12.01 s |
| 64K/128K/193K (14 attempts) | 14 / 10 | 21.54 → 49.80 s | +28.26 s |

Both matrices used the same family. All non-completions here were model
failures, not guard stops or HTTP errors. In the wider matrix a report
restricted to joint successes gives the opposite impression. Reproduce
from the two uninstrumented receipts above with `archive-capped.py`.

### Does disabling BF16 routed storage recover the wider archive tasks?

No on the complete dev schedule. We repeated all 14 native attempts on the
same `c0d57332…` ELF, frontend, model, budgets and seeds. Only the private
routed-down storage policy changed to FP32, including during prefix creation.
Each native policy solved **10/14**, against **14/14** for the earlier deployed
C7 control. Six attempts passed under both policies, four only with FP32 and
four only with BF16. Each native arm had eleven warm tool returns. The mean
130 s capped time including RESTORE was **51.89 s** with FP32, **49.80 s**
with BF16 and **21.54 s** for C7. These were separate runs, not a timing ABBA.

At 65,536 the FP32 first turn failed before the return on seed 0 at all
three widths; BF16 failed on seed 42 instead. At 131,072 each missed one
final answer after a warm return, on different attempts. Both solved both
193,000 cases. Warm ingress matched at all three depths, but the first query
request objects already differed between policies in 12/14 attempts, including
all eight with discordant grades. This comparison tests the *whole trajectory*,
not the effect of a BF16 cast on one fixed tool return. Reverting that cast
alone is not a quality fix. The repeats are still one archive family.

Receipt: `agentops-k123-qual-20261210/native-real-archive-wide-fp32-v2`,
`paired-dm.json`, `history-pair.json`; guard `[]`. No deployment change.

**Fixed public histories at 64K.** Took the two different public assistant warm
messages from the original FP32/BF16 runs. With a fresh worker, submit the
same 65,849- or 65,890-ID first query to both policies; no preceding warm GEN
or RESTORE. Same ELF, high effort, seed 0, 12 actual source lines, 360 s
diagnostic deadline. For each history the initial native GEN wire and ID tape
matched across policies. All **four** cells made the required call, received
a verified +241 fresh return and answered correctly. The original FP32 miss
did not recur even with its own public history. That history plus the Dm mode
alone does not reproduce the miss. Cold rendering/prefill is not the original
warm committed state; this does not overturn the 10/14 grades, identify the
cause, or measure ordinary warm TTCC. Receipt:
`agentops-k123-qual-20261210/archive-warm-cross-64k-v1/{report,plan}.json`, guard `[]`.

**Natural warm control.** The 64K FP32 worker produced the same public warm history and
submitted the same initial query GEN (all wire bytes, including the 65,849 IDs) as the
successful empty-worker replay. With 65,738 reused and 111 fresh IDs it called the wrong
tool. Saving and restoring the warm state in a new worker reproduced that grade and
frontier (925 ms RESTORE). Thus RESTORE is **not necessary** for this failure. Conversely,
the correct +241 return from the empty replay is not evidence that the natural warm path
works. This compares one trajectory; the first generated ID that differs was not captured
in these receipts. `archive-live-root-64k-v1/{report.json,live,restored}`, clean guard.

A separate raw replay matched the complete initial wire, including `GEN 512 top_k=20
turn_at=65845`. In the warm and empty FP32 arms, output ID index **1** was respectively
**6171 and 1156**. The warm worker emitted 512 IDs with no STOP write; the empty worker
emitted 220 and received one STOP. The first difference is observed, but these are not
matched uninterrupted generations. Do not attribute the full trajectory difference to
segmentation alone. Receipt: `agentops-k123-qual-20261210/archive-matched-tape-raw-v2/`
`{report,warm-root,empty-root}.json`; guard `[]`.

**No-STOP control on the actual saved parent.** On gfx1103 the same C0 FP32 worker
read exactly the same 65,849-ID GEN either from empty or after restoring the real
65,738-ID warm state. Empty produced 220 IDs (W2 104/115); each restored repeat
produced 512 (236/274), matching the original uninterrupted live warm generation in
full. Both start with `760`; the next ID is `1156` from empty and `6171` after
RESTORE. No worker received STOP. Thus the warm state versus rereading its exact
ID prefix suffices to change this query. This does **not** locate the difference in
the target or draft, or grade the resulting full text.

**Disabling proposals during the query does not remove this difference.** After
reproducing both default runs, the only GEN header change was `spec_min_p=1`.
Both workers reported zero offers and zero accepts. Each emitted exactly the same
IDs and finish as its own default: 220 from empty (`stop`) and 512 after RESTORE
(`length`), still diverging at index 1. Do not tune query-time proposal acceptance
to fix this particular miss. The saved parent was *built* with normal W2; this
control does not separate how its state formed or identify an attention operator.
Receipt: `agentops-k123-qual-20261210/archive-real-parent-target-width-v2/report.json`,
guard `[]`.

A different experiment primed the first 65,738 query IDs with a one-output GEN
instead of using that saved conversation. Against one cold GEN, the first different
output was index 0 on authentic C7 (`760` vs `9764`) and index 1 on C0 (`1156` vs
`6171`). Forced C0 matched the first two natural warm IDs but not its full trajectory
(the forced split ended with `stop`). Do not substitute artificial priming for the
saved parent. Receipts: `archive-gen-seam-control-v3`, `archive-real-parent-no-stop-v2`;
both guards `[]`.

### Which switch changes the natural 64K archive outcome?

On the same 65,536-token dev archive, changing **U1 sparse attention** changed the
first tool decision even with the same warm conversation. This was a natural warm
request followed by a query for 12 lines, not a replay of a forced assistant message.
The eight settings below used the same `c0d57332…` ELF, FP32 routed intermediates,
frontend `e5109b54`, high effort and greedy seed 0. Bits are dense K1, U1 attention,
and routed K3, in that order. Each worker built its own state from the same ingress.

| Worker | Query IDs reused | Outcome |
|---|---:|---|
| `000` / `100` | 65,738 / 65,738 | Both called the tool and answered correctly |
| `001` / `101` | 0 / 65,778 | Both correct; `001` reread the prompt |
| `010` / `011` | 65,738 / 65,738 | Both called the wrong tool |
| `110` / `111` | 0 / 65,738 | Both called the wrong tool; `110` reread the prompt |
| `111` repeat / deployed C7 ELF | 65,738 / 65,778 | Same wrong call / correct |

The cleanest contrast is `000` vs `010`: both warm GEN inputs and outputs matched;
then the complete query GEN matched (65,738 reused + 111 fresh). **The very first
output ID was 6065 vs 760**, before any tool result. This locates a behavioral change
when only the attention policy changes across the trajectory. It does **not** locate
it at the query rather than warm-state construction, or prove an attention kernel
error. Other contrasts changed the warm history or hit a cold reread. The `111`
repeat matched its complete observed trajectory. C7 passed here and on the earlier
restored control with identical result bytes; the public call identifier differed.
All five successful arms consumed the same tool payload with a verified warm return.

This is **one task**, not four independent wins for the alternate attention path.
Keep both attention policies in qualification; do not set a default or tune cutoffs
from this family's grade. Private receipts: `agentops-k123-qual-20261210/`
`archive-natural-factor-64k-v1/{report.json,*/receipt.json}`, guard `[]` on gfx1103.

#### Separate warm-state attention from query attention

On the exact retained 64K archive GENs above, reran the original `000` and `010`
workers without STOP. They reproduced the original warm IDs, the 65,738 reused +
111 fresh query input, and the original first output IDs (6065 and 760). Then a
private relink switched U1 independently for warm prefill and for the query
prefill; dense K1, routed K3 and all decode settings stayed fixed. The no-op and
all-off control relinks reproduced original C0 host `.text` and gfx code. On the
actual replay, patched `00` and `11` matched both corresponding original no-STOP
runs through the complete ID sequences, finish, W2 and cache accounting. All
four arms used the same panel geometry; dispatch was checked per QSA layer.

| U1 during warm prefill | U1 during query prefill | First query output ID |
|---|---|---:|
| off | off | 6065 |
| off | on | 6065 |
| on | off | 760 |
| on | on | 760 |

**On this tape, changing warm attention is sufficient for the first-ID change;
changing only query attention is not.** Query attention still affects the later
sequence: the first differences with warm policy held fixed are at zero-based
indices 19 (warm off) and 11 (warm on). Identical warm output IDs do not imply
that the internal state is identical. This run did not grade a task, submit a
tool result or measure timing. It does not identify a kernel defect, distinguish
which warm rows matter, or justify an attention switch based on turn or depth.

Receipt: `agentops-k123-qual-20261210/c0-warm-query-controlled-replay-v8/report.json`
(SHA-256 `b19aa02d227c3016eb76529c4f9005e3630143c9e652b1f9b855505821fd4d65`),
guard `[]` on gfx1103; production C7 inference resumed unchanged.

### U1 off on the full restored archive panel

Changing only U1 in the FP32 routed policy recovered all four previous misses, but
introduced a different near-cap miss. Same `c0d57332` ELF, each worker's own warm
SAVE, high effort, seeds 0 and 42, `e5109b54` frontend, low-power Radeon 780M.
Initial public requests and the 14-case plan matched. The `111` and C7 controls are
historical, not same-day timing ABBA.

| Prefix content / return widths (lines) | C7 | Native `111` | Native `101` (U1 off) |
|---|---:|---:|---:|
| 65,536 / 1, 12, 160 | 6/6 | 3/6 | 6/6 |
| 131,072 / 1, 12, 160 | 6/6 | 5/6 | 6/6 |
| 193,000 / 160 | 2/2 | 2/2 | 1/2 |

At 193,000 seed 42, `101` reused 193,242 IDs and read 111 on the query; the tool
return reused 193,552 and read 3,487 in 6.763 s. It gave the right file and value
but the wrong symbol and evidence. This was a completed wrong answer after a warm
append, not a timeout or cold reread. With RESTORE included and failures scored at
130 s (not elapsed failure time), the mean cost was **21.54 / 51.89 / 25.98 s** for
C7 / `111` / `101`. Keep `101` as a candidate for other workflows; 13/14 on one
reused family does not qualify it over C7. This run used normal request metrics,
not private per-ID tool-span instrumentation. Receipt:
`agentops-k123-qual-20261210/native-real-archive-wide-101-v1/paired.json`, guard `[]`.

The retrospective join (`wide-101-frontiers-v1.json`) distinguishes the first query
from the tool return. C7 and `101` sent identical public queries in 12/14 cases but
identical full return requests in **0/14**. All 14 warm returns matched in tool result
bytes and fresh token count; summed prompt time on those turns was **51.039 → 43.528 s**.
The saved parent token lists matched at 65,536 and 131,072, not at 193,000. For C7 vs
`111`, only 11/14 returns matched on bytes and width. These are historical trajectories,
not matched native states, verified native spans, or a timing ABBA.

### Two long-context repair workflows with real tool returns

Cold upstream source packets followed by actual edits, visible tests and hidden grading;
no RESTORE. Same initial request and native GEN wire for each pair, high effort, seed 0,
six turns, 1,536 IDs/turn, 6,144 total, 600 s deadline. Both arms return tool results
without exposing the harness's two wall-clock fields to the model. The raw diagnostics
remain in the receipts: on the earlier V4 run all eight pairs of first test results
differed solely in those clocks. This is a new dev comparison, not a rescore of V4.

| Task / initial native IDs | Deployed C7 | Native `c0d57332`, large-panel BF16 |
|---|---|---|
| `tool_cache_locale` / 33,496 | failed: rejected tool batch after two executed calls | correct, 2/2 hidden checks, 68.92 s |
| `tool_retry_backoff` / 66,280 | correct, 3/3 hidden checks, 166.34 s | correct, 3/3 hidden checks, 124.73 s |

From the end of the first reply through correct completion, the shared success took
27.12 → 19.32 s; that is not pure append latency. Actual dispatched tool payloads were
verified inside the native GEN on 3 C7 and 4 native return requests (+17 to +115 fresh).
Other returns have cached/fresh telemetry but no such single-payload proof. Retain all
attempts. Do not pool these two repair families with the archive retrieval rate or
extrapolate native quality. Receipt: `agentops-k123-qual-20261210/repair-append-dev-paired-v1`
(`plan`, `report.json`, per-arm raw events and wire joins), guard `[]`.

### Large public test results on 128K and 184K repair packets

Same C7 and `c0d57332` workers and limits as above, but with four extra public batch
checks per fixture, unchanged hidden grading, two seeds and reversed worker order.
First native reads on seed 0 were 131,800 and 189,159 tokens (zero reused by both
workers). The first failing public test result was 5,739 / 4,081 UTF-8 bytes for
locale / retry. After the first assistant turn both workers actually read **3,384 /
3,675** new IDs on those warm requests. Those counts cover the entire tool turn:
the existing single-result span verifier did not bind the large payload inside a
multi-result GEN. A later offline check recovered the complete fresh slice from the
recorded requests and compared its little-endian ID hash with the worker's hash.
On seed 0 **the two arms read identical fresh IDs** for each task. Both ordered tool
payloads were wholly within that slice: 3,197 and 169 content IDs (locale), 3,554 and
103 (retry). Native prompt time on those actual warm GENs was **7.382 → 5.809 s**
and **8.213 → 6.588 s** (C7 → mixed). These are not cold PP, whole-history equality
or proof that the answer used the result. Seven of the eight scheduled attempts have
a verified large return; the incomplete C7 retry has none. The seed 42 guard remains
failed. Receipt: `repair-batch-fresh-proof-v1/report.json`.

| Dev task | Seed | C7 outcome and TTCC | Native outcome and TTCC |
|---|---:|---|---|
| `tool_cache_locale` | 0 | pass, 299.63 s | pass, 236.59 s |
| `tool_retry_backoff` | 0 | pass, 430.79 s | pass, 343.87 s |
| `tool_cache_locale` | 42 | pass, 312.55 s | rejected tool batch after two executed calls; no TTCC |
| `tool_retry_backoff` | 42 | worker aborted during initial prefill; no TTCC | pass, 370.84 s |

Seed 0 guard `[]`. On seed 42 the C7 no-progress watchdog stopped the worker at layer 4
of the chunk starting at 8,192. No terminal native usage or correct completion was
observed; 208.31 s through grading is **not** TTCC. The reporting script then indexed
`native_total` in the incomplete GEN and exited 1. Keep the failed guard and the raw
attempt; do not score this as a model error or use it to claim a native win. A subsequent
guarded HIP health probe passed. Receipts: `agentops-k123-qual-20261210/repair-batch-long-dev-v1-s{0,42}`
(`plan/plan.json`, `paired/{c7,native}/archive/`, `joined.json` under each arm and the
C7 `worker.log`); these are two development families, not release qualification.

The failed C7 worker logged `experts via mmap` and no KFD listener. In C7,
`kfd::start` is in the other (resident arena) branch. The watchdog's subsequent
“released the verify window's GPU waits … 9 ms” is a teardown action on **verifier**
streams, not a measurement of the blocked prefill stream. The park and subsequent
COW backups already passed checked device fences. Neither a stale W2 wait nor queue
eviction is established. Keep the watchdog and attribute a recurrence on the
blocked stream; zero observed eviction reports without a listener proves nothing.
`repair-batch-join-v3/report.json` retains all eight original grades, including the
missing terminal usage; no rerun substituted for the aborted attempt.

**Attention ablation on the repair tasks.** On the same `c0d57332` ELF, leave K1,
K3 and large-panel BF16 routed storage on and disable U1 (`101`). All four cold
initial requests and their first native GEN matched the historical native `111`
inputs. Both seeds passed both tasks. Locale / retry TTCC was **296.89 / 392.11 s**
at seed 0 and **250.89 / 376.80 s** at seed 42. U1 off recovered the seed-42
locale failure, but was slower on both seed-0 successes and on seed-42 retry.
The C7 watchdog abort remains an infrastructure failure, not a fourth C7 timing.
Do not infer identical subsequent requests from equal ingress. Unlike the archive
ablation above, this one uses **BF16**, not FP32 routed storage. Receipts:
`agentops-k123-qual-20261210/repair-101-bf16-v1-s{0,42}/report.json`, both guards `[]`.

The retained worker receipts also match complete tool-result suffixes, not just
public ingress. At seed 0, C7 / `111` / `101` took **7382 / 5809 / 5975 ms**
for the same 3,384 fresh IDs after 131,891 cached (locale), and **8213 / 6588 /
7027 ms** for the same 3,675 after 189,250 (retry). At seed 42, C7 / `101`
matched +3384 at 7774 / 6185 ms; `111` / `101` matched +3585 at 6386 / 6804 ms.
Each matched suffix contains the ordered tool output from the failing public test.
This does not imply identical hidden states or matched generation after the
return. The failed `111` locale and aborted C7 retry have no matched return.
`repair-101-paired-frontiers-v1.json` (`350fd88b…`); no new model runs.

### Paying for a restored parent, not a live cache hit

On `phoenix-nxm`, compare two streaming readers on the **same** retained C7 archive
parents. B records the running payload hash state at each K/V span boundary and
checks that transition in pass 2; it doesn't rehash the same span a second time in
pass 1. Both readers still do both reads. Each passed 265 conversation file checks.
At 196K (1,591,424,612 bytes), two opposing quartets gave **1,868–1,888 ms stock,
1,708–1,717 ms B** for both passes together; pass 2 stayed at 790–800 ms. At 32K
(321,992,288 bytes), ranges overlapped: **334–419 vs 344–389 ms**. Same sink samples
and before/after full file hashes. This CPU reader benchmark does not include restoring
GPU state. Validate full RESTORE, error atomicity and continuation before changing
production; there is no corresponding work on an ordinary warm tool return.
Receipt: `agentops-k123-qual-20261210/stream-parent-price-v1/{provenance.json,price.log}`.

**Full explicit RESTORE on C7, not a live-hit gain.** Against the deployed ELF,
use the same authenticated archive parents +111 fresh native query IDs, fixed
32-token continuations, greedy and sampled. Two restores per arm on `phoenix-nxm`
(gfx1103, ROCm 10.2, low-power, Btrfs) gave:

| Parent / sampler | RESTORE wall ms A → B | RESTORE + first token ms A → B |
|---|---:|---:|
| 196K greedy | 2702 / 2979 → 2442 / 2486 | 3206 / 3486 → 2947 / 2993 |
| 196K sampled | 2670 / 3111 → 2370 / 2491 | 3182 / 4769 → 2874 / 3460 |
| 32K greedy | 577 / 549 → 541 / 496 | 1512 / 1040 → 1463 / 990 |
| 32K sampled | 536 / 557 → 2642 / 521 | 2294 / 1064 → 3134 / 1080 |

32K does not have a reliable price. At 196K, greedy GEN-only first token
stayed at 503–507 ms: the measured gain is in RESTORE, not PP or decoding.
IDs, W2 counts, finish and admitted tape agreed in all 16 branches. The strict
full-SAVE gate failed at 32K across opposite sampler orders, then offline
review verified all 16 saved hashes and located the only 32K changes in the
unconsumed cell 33,151 (both K/V heads, ten trunk layers and NextN) and the
payload checksum. The committed state matched; full files matched between A
and B within each sampler order at 32K and across all arms at 196K. This does
not establish canonical dormant bytes. A separate guarded run refused all
eight corrupt header/payload inputs before transfer, preserving each live
full SAVE byte for byte. Pass-2 mutation is covered by the host file tests,
not the live refusal test. The controls are fixed sampler diagnostics from
a real query, not the HTTP task's TTCC.

**196K lifecycle gate passed.** Reused the retained sampled real-query branch
on the deployed C7 and the one-file relink `b6f8a4b7…`. Each stopped after 5
emitted IDs, rewound to the final prompt row, and retried with the same 32 IDs
and W2 counts (13/17) as the uninterrupted reference. An unrelated 13-ID
request reused none of the deep branch. The next fixed diagnostic append
unparked exactly 196,992 tokens and reached the same 197,032-token SAVE as
the uninterrupted continuation. Full SAVEs were byte-identical across the
readers and across uninterrupted/retry and uninterrupted/parked controls.
`c7-stream-lifecycle-v2-result/report.json` (`8c66742c…`), guard `[]`. This
qualifies the reader separately from mixed-precision inference.

**Live on Dec 11.** Deployed `d4ed5996` as
`qwen4-780m-agentops-d4ed5996-q8-engram`, ELF
`b6f8a4b74242e39b973cd10472080c748303fd420d5c04ddfc80f3b3d169f40d`.
The guarded trial passed text, vision, text-after-vision and tool-call/return
on the unchanged `2a1468a6` frontend. The final `/proc` check matched that
ELF and the original worker arguments, working directory and `low-power`
profile; health reported 200,000 tokens and vision. Only the executable in
the copied server config differs. Receipts:
`agentops-k123-qual-20261210/c7-stream-deploy-d4ed5996-v2/{live.json,smoke.json,guard}`,
guard `[]`. For rollback, remove only
`~/.config/systemd/user/strata.service.d/zzzz-strata-reader-d4ed5996.conf`,
then `systemctl --user daemon-reload` and restart `strata`. The original config,
original ELF and prior overrides are unchanged. The first deployment attempt
rolled back without serving the new reader: an existing systemd environment file
out-ranked `Environment=`. The live override sets the config on the existing
launcher invocation. No native mixed arithmetic or new PP/graded TTCC claim.

Receipts under `agentops-k123-qual-20261210`: `c7-stream-restore-abba-v1/report.json`
(`1170bc5b…`, exited on the full-SAVE gate, no GPU faults),
`c7-stream-diff-v1/comparison.txt` (`72c1f0ae…`), and
`c7-stream-reject-only-v1/report.json` (`3289444a…`, guard `[]`).

**Single-scale pooled-key shortcut: stop before HIP.** Keep both query digits
but use one K8 scale across each 128-coordinate pooled key, instead of four
scales. On the six authenticated 32K/196K selector tapes (L0/5/9, 128 queries
per tape), the CPU price model on 196K L5 raised rows past the candidate-cap
or confidence gate from 1 to 16. The other five tapes had no modeled retries
in either arm. The extra fallbacks break the pre-registered gate despite the
cheaper integer reconstruction; this is not a measured GPU result. Receipt:
`agentops-k123-qual-20261210/qsa-row-scale-price-v1/raw.jsonl` (`6d726a23…`).

### Does disabling proposals change the target output on the tested appends?

On C7 and `c0d57332` large-panel BF16 separately, restore each worker's own prefix
and change only request `spec_min_p` (0/1/1/0). At 32K and 196K, test +34/+2048
greedy and +512 sampled (temperature 0.7, seed 42). All 12 worker/tape pairs
matched all 32 IDs with and without proposals and ended by length. W2 repeated
its historical IDs/accept/offer; the other arm offered no drafts. This rules out a
width-dependent token change on those tapes, not a state difference or an AgentOps
failure on another input. `agentops-k123-qual-20261210/native-target-width-v1`, guard `[]`.

### Native BF16 lifecycle on the pinned long-append binary

The separate guard on `c0d57332…` passed. C7 and the native stack reject
one another's snapshots without changing active state; the stack rejects R2
and its own snapshot with U1 disabled. With mixed prefill off, the candidate
restores C7 and matches its IDs, W2 and full SAVE on 32K/+2048. Buffered restore
with implicit U1/K1 matches streamed restore with explicit U1/K1 in IDs and
full SAVE. The guarded run also passed 196K greedy and sampled STOP/retry and
return from an unrelated title session. At 32K, STOP during prefill and retry
matched uninterrupted IDs/W2 and full SAVE for both tested lengths (8,217 and
10,240 fresh). These are retry boundaries on a fixed tape, not evidence that
arbitrary cuts or API-turn repartition preserve BF16 arithmetic.

Receipt: `agentops-k123-qual-20261210/native-lifecycle-bf16-v1{-guard}`
(`lifecycle.json`, `recipe.json`); no GPU stop reasons. Separate laptop CPU
checks passed 8/8 for the private input-span metrology and 15/15 for the
synthetic release loader and typed HTTP result recorder. Neither verifies
worker-side consumption or grades a release sample.

### Different GEN boundaries are not equivalent, even with FP32 routed intermediates

Guarded common-root probe, native `c0d57332…`, native W2 on gfx1103. Both
Dm policies restored a separately prepared 512-ID SAVE with identical
payload and distinct policy keys. Replay one fixed prompt tape with +2048
or +4096 total fresh IDs as one GEN or two equal GENs. Every GEN had one
traced target prefill panel of `fresh−1` rows; the last input ID went through
verification. The first call's output in the two-GEN schedule is not
appended to the tape. Do not equate this with splitting the internal prefill
panels of one GEN: the two-GEN run verifies an extra intermediate input row.

ABBA repeats matched IDs and SAVE payload within each schedule and policy.
In **FP32 Dm**, one GEN vs two first changed committed K/V at **1535** for
+2048 or **2559** for +4096 (zero-based). In each case that is the intermediate
verifier row; the restored prefix and preceding appended K/V agreed. This
is not the previous dormant SAVE discrepancy. Live GDN, PLE, pooled QSA,
and NextN fields differ at the final frontier. Final generated IDs match in
the +2048 case; the first final ID differs in +4096 even without BF16.

**BF16 Dm** additionally changes both full-panel cases from the first
appended K/V cell (**512**) versus FP32 Dm. For two +1024 GENs both panels
are below the compact Dm gate and the FP32/BF16 SAVE payloads and IDs match
(the keys still differ). For +4096 BF16 also differs across the two GEN
histories, first at the same **2559** verifier seam in its committed K/V.
A policy-level restore key protects the selected arithmetic, not arbitrary
GEN-cut equivalence. Preserve the exact request history for deterministic
reproduction; test internal panel sizes separately before claiming that
changing boot chunk size preserves the state. This probe uses one tape and
one final greedy ID per leg, not a quality or TTCC comparison.

Receipts: `agentops-k123-qual-20261210/native-chunk-boundary-v4-bf16-v1{-guard}`
(`report.json`, `cross-policy.json`, retained divergent SAVEs, worker traces,
`chunk-classify.py` with parsed committed cell positions); guard clean.

**Why the last prompt row is different (source review, `c0d57332…`).** For this
native W2 path the first target window processes the last prompt ID alone. It
samples at that cell, commits the target row, appends the same prompt ID to
NextN and seals it with the target residual before publishing the sample.
The sample is not yet a committed input. A native proposal can first be made
when that sample is consumed on the next window. Thus the extra GEN at the
measured seam replaces a batched target row with a T1 target row; it does
not deliberately ingest the intermediate GEN's output twice.

Do **not** extend the last prefill cut from `n−1` to `n` as a one-line fix.
In `src/program/generate.cpp`, `sp.on_chunk` also fills `nxt` from
`cur[p0+t+1]`; this would read beyond the final prompt ID. More importantly,
`Prefill::run` advances live state and hands off residuals, not an uncommitted
verifier window, full logits or an `n−1` rewind image. A different handoff
would need to prove the full head and sampler on the same residual first,
then test the first actual proposal, the target and NextN frontiers, and STOP
before and after publishing the sample. Include a row that closes a four-cell
pooled block and one that does not. This is a separate policy experiment,
not a repair for a short internal panel. No speed or quality result follows
from this source review.

### One GEN with different boot panels — compact Dm changes the arithmetic

Separate guarded probe on the same pinned `c0d57332…` ELF and GFX1103. One
GEN consumes an identical **+2049** fresh-ID tape under each of four worker
recipes. All independently prepared 512-ID roots match in committed payload
and output IDs. Boot prefill `4096` yields one 2048-row target panel; `1024`
yields two 1024-row panels. In both cases the final input ID goes through
verification. There is no extra verifier row at the internal panel boundary.

| On the same tape | Boot 4096 vs 1024: generated ID | SAVE payload | Session keys |
|---|---|---|---|
| FP32 Dm | equal | equal | distinct |
| BF16 Dm | first ID differs | first appended K/V differs at cell 512 | distinct |

Both restored repeats per recipe agree in IDs, W2, finish and SAVE payload.
The 2048-row BF16 path shows the compact Dm dispatch witness. With 1024-row
panels the compact stage stays off: FP32 and BF16 match IDs and payload
despite distinct keys. At boot 4096 they diverge at the same first appended
cell as the cross-panel BF16 comparison. The result isolates a **shape-dependent
compact-Dm policy** in the tested case; it is not evidence that FP32 Dm is
invariant across all panel sizes (short attention/CPU dispatch remains untested)
or that changing Dm alone fixes any AgentOps failure. Preserve distinct keys;
prefer FP32 Dm for the next dev ablation. If compact Dm is pursued, either make
its arithmetic independent of admitted panel shape or expose and qualify the
boundary explicitly instead of promising the same result at a new boot size.

Receipt: `agentops-k123-qual-20261210/native-internal-panels-v1{-guard}`
(`recipe.json`, `report.json`, `classification.txt`, retained roots/final SAVE,
traced panels); guard clean. This probe uses one tape and one greedy output ID,
not an AgentOps quality metric.

### BF16 on every admitted K3 panel: the tested internal cut now agrees

On the Radeon 780M, a new opt-in `all-panels-v1` policy casts routed down
outputs to BF16 on **every mapped K3 panel**, instead of only at 1,792 rows
or more. FP32 dots, FP32 residual and verifier arithmetic are unchanged.
On ELF `2939a36c…`, start from one verifier-only ID, then submit **one**
+2049 GEN. The trace shows either one 2048-row panel or two 1024-row panels
before the last input ID is verified. All six worker configurations had the
same root payload and distinct keys. Each restored repeat matched its IDs,
W2, finish and SAVE. The new policy rejected both older Dm keys at each
boot size, without changing its state.

- FP32: same payload across this cut. Large-panel-only BF16: different
  payload, even though its one generated ID matched. At 1024 it matched FP32.
- All-panel BF16: **same payload across the cut** and same payload as the
  original BF16 mode at 2048. The dispatch trace confirms the smaller panel
  now uses compact Dm. No state was transplanted across numerical policies.

This fixes the demonstrated internal boundary, not the extra verifier row
between separate GENs. It does not cover short panels where K3 itself declines,
latency or AgentOps quality. Receipt: `agentops-k123-qual-20261210/`
`native-all-k3-panels-v1{-guard}` and `native-dm-panel-build-v1/BUILD.sha256`.

**Short internal tails still change committed state.** On the same `2939a36c…`
ELF, restore a verifier-only one-ID root per worker. Submit one fixed GEN with
2,048 + *r* batched rows and one final verifier row. Compare cap 4096 (one
panel) with cap 2048 (full panel and tail); no extra GEN at the seam. For both
FP32 Dm and all-panel BF16, `r=0,64,128` matched generated IDs, W2, finish
and SAVE payloads across caps. For **every** `r=1,15,16,31,32,63` the payload
differed. First unequal committed Q4 cell: **2049**, the first row of the
tail, not any cell in the restored root or preceding 2048 rows. Both modes
still produced identical IDs/W2/finish across caps at `r=1`. All 36 worker/tape
combinations reproduced on restore. This narrows the next experiment to
short-panel dispatch, not BF16 storage alone. No speed or quality grade.
Receipt: `agentops-k123-qual-20261210/native-dm-ragged-cut-v1/`
`{report,localized}.json` and retained divergent states; guard `[]`.

**Admitting the short operators closes only part of the gap.** On isolated ELF `0b6ec45c…`,
mask bits 1/2/4 admit short K1 / HC upmix / U1 respectively; all arms use all-panel BF16
Dm. Compare each restored cap-2048 arm directly to cap-4096 mask 0, not just to its own
same-cap control. The combined mask matches the whole SAVE payload, IDs, W2 and finish at
**r=16 and 63**; none of the individual masks matches the payload there. U1 was already
admitted at those sizes; this is not evidence that all three overrides are needed. Both
no-op controls (r=0,64) match. At **r=1 and 15**, all four short-path witnesses (K1, HC,
U1, K3) fire but committed K/V still differs from **cell 2049**. The eight output IDs match
at r=1; the first mismatch at r=15 is ID index 5. All 12 cross-key rejections passed.
Do not claim arbitrary panel invariance or deploy the mask. Guarded receipt:
`gfx1103-native-tails-qual-v1/{BUILD.sha256,guard,replay,direct-cuts.json}`.

The sub-16 observer on that ELF found no feature differences before the tail. With
regular generic WMMA on, r=16 matches; r=1 differs at the first L0 rounded selected
weight despite matching BF16 router-input image, and r=15 differs at L1's router
input. Turning generic WMMA **off for the whole worker** does not fix either case
and breaks payload equality even at r=16. This is not a direct test of admitting
one sub-16 BF16 GEMM, nor a full-precision hidden-state comparison.
`native-sub16-router-v1/{report,runs}.json`, clean guard.

**Direct BF16 admission was not sufficient.** On isolated ELF `de5692df…`, enable
only the generic BF16 GEMM for real sub-16 panels, in addition to the existing K1/HC/U1
tail mask. Launches were witnessed at r=1,15; off reproduced the previous ELF and both
cross-key RESTORE refusals passed. Versus the unsplit panel, the first unequal committed
K/V cell remained **2049** at both sizes. First unequal generated ID: **4** at r=1 and
**5** at r=15. At r=0 and 16 no new launch occurred and the SAVE payload and generation
matched the unsplit reference. Do not promote this gate or assume BF16 GEMM is the only
source of drift. A different test is to move the internal cut without adding any rows or
changing GEN/verifier boundaries. No PP or task-quality result here. Receipt:
`gfx1103-subwave-bf16-qual-v1/{BUILD.sha256,guard,replay/report.json}`.

**Moving the cut without changing kernels did close this gap.** Same all-panel
`2939a36c…` worker, one committed ID, one GEN with `2048+r` batched rows and the
same last verifier row. Cap 1984 produces **1984 + (64+r)** instead of 2048 + r.
For r=0,1,15,16,31,32,63,64,128 all nine payloads and generation signatures
(IDs, W2 and finish) matched cap 4096. Each cap-1984 leg repeated from RESTORE.
The old cap-2048 comparison failed on six of those same tapes. Test a scheduler
that borrows rows only for a short internal tail, without moving GEN or checkpoint
boundaries. This is not yet a patched scheduler, a long-context result, a speedup,
or equivalence between separate GENs. `native-balanced-cut-proxy-v1`, guard `[]`.

**The actual scheduler also passed the small-root test.** `ae002b99…` on gfx1103
borrows 256 rows only from the last full panel when the remaining internal tail has
1–63 rows and the checkpoint and geometry guards permit the move. With cap 2048,
the observed panels were **1792 + (256+r)** at r=1,15,16,63. At r=0,64 the schedule
was unchanged. All six matched the corresponding cap-4096 SAVE body, generated IDs,
W2 counts and finish; restored repeats matched. Off reproduced the previous ELF.
All four opposite-policy restores were refused without changing the saved state.
No extra prompt rows or verifier steps. This tests one committed root ID, **not**
long-context appends, a STOP at the moved boundary, PP, or separate GEN histories.
`native-gen-tail-borrow-v1/{report.json,runs.json,workers.json}`, guard `[]`.

**The same move passed at 32K and 196K.** Starting at 32,976 and 195,880 committed
IDs, compared cap 2048 against cap 4096 on the same ELF. Each cap restored its own
independently built root twice. At both depths, moving the internal boundary to
1792 for `2048+r` batched rows (r=1,15,63) matched the unsplit SAVE body, eight
output IDs, W2 counts and finish. The r=64 control kept its original boundary. An
unchanged +241 suffix from a verified 64K tool return matched too. This last test
replayed actual token IDs at two different roots; it did not execute the tool or
measure TTCC. Ten comparisons passed. Cap 4096 was the **unsplit reference**, not
a test of moving its own boundary. STOP/retry during the move, checkpoint-triggered
decline and separate GEN seams remain distinct tests.
`agentops-k123-qual-20261210/native-gen-tail-depth-v1/{roots,report}.json`, guard `[]`.

**Moving the production-width boundary also matched.** On the same two roots and
`ae002b99…`, a single GEN with `4096+r` batched rows was run twice per cap
from RESTORE. At 32K and r=1,15,63 the cap-4096 schedule used `3840 + (256+r)`;
cap 2048 used `2048 + 1792 + (256+r)`. At r=64 neither cap borrowed rows.
At the 195,880-ID root the r=1 test ended at **199,985 saved IDs**. All five
comparisons matched the first QSA layer's ordered selection and steps, complete
SAVE payload, eight generated IDs, W2 counts and finish. The header config keys
remain distinct. This is an internal-panel correctness test, not a timing run
or evidence for separate GENs. `native-gen-tail-prod-cap-v1/report.json`, guard `[]`.

**In-flight STOP and live retry, 32,976 retained tokens.** With `ae002b99` and
cadence zero, STOP during the moved first panel at caps 2048/4096 kept exactly
34,768/36,816 tokens. Neither cancellation emitted a token or offered a draft.
Retry read the remaining 320 tokens without restoring the root. Both retries
matched the uninterrupted run's eight IDs, W2 counts (1/5 and 3/3), and entire
SAVE file. At cap 4096 a sibling rewound from 37,143 to the real 37,135 mark;
its eight IDs, W2 (2/4) and full SAVE also matched after retry.

The cadence control exposed a **snapshot policy collision** in this experimental
scheduler. On the same wire and same restored cap-4096 parent, changing only
`--prompt-cache-every` from 0 to 3968 moved the split from 3840+319 back to
4096+63. Both files had config key `dec784fcf268d9e2` and no legacy checkpoints;
the second generated ID was 3172 vs 628 and the committed payloads differed.
Native W2 serve sets legacy cache capacity to zero: `checkpoint_at` then returns
without saving, but the scheduler still consults the requested interval. Do not
promote or share borrow-v1 snapshots. This is not a defect in deployed C7.
`native-gen-tail-stop-native-v2/report.json` (`9354c14a…`), guard `[]`.

Revision 2 (`da9d0d93`) ignores the legacy interval when checkpoint storage is
actually disabled. On gfx1103 with one committed root ID and 4,159 real batched
rows, the cadence-3968 worker restored the cadence-zero v2 parent. Both used
3840+319 twice, with the same eight IDs, W2 3/3 and byte-identical complete SAVE
(`7590e13b…`). V1 at cadence zero matched the v2 committed body. Both workers
rejected the other revision's snapshot without changing their live state. This
closes the reproduced key collision, not a deep STOP or quality test of v2.
`native-tail-cadence-check-v2/report.json` (`58476c5b…`), guard `[]`.

### Routed work and router membership on fixed inputs

The 40-layer R2 routed captures distinguish issued 16-row WMMA tiles from the
64-row descriptor capacity. Useful/issued rows are **89.4–89.5% at +2048** and
**94.3–94.4% at +4096**, at 32K and 196K. At +4096 the R2 routed phase took
1,223/1,261 ms; even at the 16.115 TF/s register-only peak the issued math would
take 542 ms. Expanding every active expert's three matrices once per layer to
FP16 and reading them once costs **118.4–118.6 GB logical write + read**. Do not
assume a 4× opportunity from tail padding or count a full global expansion as free.
`agentops-k123-qual-20261210/routed-work-price-v2.json` (CPU model, not new GPU timing).

**Budget on the later qprep native stack.** Recomputed the two qprep-on arms
of `6d6c5ba1…` from the exact GPU phase receipts, on the original 780M low-power
profile. `+2048` and `+4096` include one fresh verifier row outside the GPU trunk
panel. This is a calculation on measured times, not a new speed measurement.

| Retained / fresh | PP | Milliseconds to remove for 700 PP | For 900 PP | For 1,000 PP |
|---|---:|---:|---:|---:|
| 32,976 / 2,048 | 664.2 | 158 | 808 | 1,036 |
| 32,976 / 4,096 | 661.2 | 344 | 1,644 | 2,099 |
| 195,880 / 2,048 | 596.0 | 511 | 1,161 | 1,389 |
| 195,880 / 4,096 | 607.2 | 894 | 2,194 | 2,649 |

At 195,880/+4096, accounting for useful operations on the original shapes gives
**7.40 TF/s** for GDN QKV+Z, **4.97 TF/s** for GDN out and **6.71 TF/s** for
routed GU+down (both in the gate/up timing bucket). These ratios charge the
whole respective phase but omit extra operations and padding; they are not
achieved instruction rates. The **16.115 TF/s** register-only microbenchmark is
not a GEMM target. Even subtracting the entire measured routed phase from the
+4096 wall time would give just **742 PP** at 196K (827 at 32K); subtracting
attention or selector alone gives **696** or **722 PP** there. These are
illustrations, not additive speedup estimates. The separate R2 counts above
cannot be used as if they were the qprep worker's routes. For 900–1000 PP,
measure changes that remove substantial work across phases; do not extend a
small epilogue or tail sweep just because its leaf improved.
`agentops-k123-qual-20261210/native-phase-budget-v3-result/report.json`
(`b81c2bd4…`; input hashes and inherited guard receipts in the calculator).

On the separate 2,048-row C++ source panel, observing ordered top-eight IDs and rounded
selected weights reproduced uninstrumented full logits and generation in all eight
native FP32-Dm factor combinations. The repeated all-on trace matched byte for byte.
Across the four single-factor contrasts per operator, all eight members agree on
**57.6–57.7%** of (token, layer) pairs for dense K1, **63.9–72.7%** for U1 and
**59.5–65.2%** for K3. At layer zero only K1 changes membership (1,667/2,048 sets
unchanged); downstream changes accumulate. These are not quality losses or 81,920
independent tests. `agentops-k123-qual-20261210/native-router-factor-cpp-v1`, guard `[]`.

On a fixed **196K/+4096 L0** capture, independent FP64 dots on the rounded BF16
input and original router weights reproduced **all 4,095** observed ordered top-eight
routes. Against FP64 on the unrounded input, the BF16 and FP16 operand models
matched the top-eight **set** on **4,051 and 4,088** rows respectively (exact order:
3,973 and 4,081). A two-part BF16 input recovered every set and order in this host
model. The FP16 cast leaves 60,948 input elements subnormal: verify actual GPU
behavior before assuming the CPU result transfers. This locates an operand-rounding
effect, not the cause of a task failure or a GPU timing. `router-real-margin-v1/report.json`.

### Native two-digit QK plus certified interval selector

Guarded same-ELF ABBA on low-power `gfx1103`, original weights, Q8_0 Engram,
200K Q4_0 and T4096. `da2570cd…` links the separately measured two-digit QK and
interval selector objects. A uses the original qprep roots; B creates its
own roots via the same native GEN ladder (329 s one-time preparation outside
PP/TTFT). Neither loads the other policy's state. At the near-cap root, +8
fresh declined both paths and +4096 issued both. PP is fresh divided by mean
prefill wall; adjacent pairs give the ranges below. RESTORE is separate.

| Retained / fresh | PP A → B | PP wall savings, first / second pair | TTFT savings | Selector / attention phase savings |
|---|---:|---:|---:|---:|
| 32,976 / 4,096 | 643.8 → 646.7 | −62 / +120 ms | −52 / −67 ms | 31–32 / 65–70 ms |
| 195,880 / 4,096 | 614.9 → 634.8 | +197 / +222 ms | +253 / +226 ms | 111–112 / 76 ms |

32K does **not** show a repeatable wall win: one combine bucket rose by 195 ms
and one B decode leg fell to 18.32 TG (other legs 36.43–36.79). At 196K TG
ranges overlap (34.49–38.82 vs 36.24–37.85), and live host `MemAvailable`
samples stayed above 17.7 GiB. Generated IDs match across both 32K arms, differ
at index 0 at 196K, and repeat within each policy. Both depths keep the tested
W2 counts and finish; this is not task quality or a lifecycle matrix. **About
601 / 1,901 ms** more at the candidate's ~6.452 s near-cap wall time is needed
for 700 / 900 PP. The phase savings are measured together, not a sum of
isolated leaf reports. Keep both sets of roots for follow-up R&D; no deploy.
`agentops-k123-qual-20261210/native-qk2-interval-stack-screen-v1/report.json`
(`48478d27…`, guard `[]`) and `native-qk2-interval-stack-link-v1/relink.json`.

### Native near-cap dispatch trace after the QSA stack

A guarded `rocprofv3` kernel trace of `da2570cd…`, original low-power gfx1103
recipe, reused the authenticated combined-policy 195,880-token root and
processed +4,096 fresh (4,095 batched rows). All 16 greedy IDs and the 7/7
W2 counts match the unprofiled combined run. The GEN envelope contains
19,271 dispatches, including decode, and 6,839.66 ms of kernel interval union.
The profiler raised prefill wall time from about 6.449 to 7.031 s. Use the
trace to choose operators, not to price PP, TG or cumulative wall savings.

| Dispatch group | Count | Summed kernel time |
|---|---:|---:|
| QSA split-IU8 collect (144 VGPR) / exact rescore | 320 / 320 | 668 / 143 ms |
| QSA two-digit QK attention (136 VGPR, 17,920 B LDS) | 10 | 753 ms |
| K3 paired GU / BF16 down / combine | 40 / 40 / 40 | 795 / 400 / 99 ms |
| HC D4 writer / fused Q6 upmix | 78 / 80 | 348 / 333 ms |
| GDN fused QKV / register-held Z / nonresident Q5 out / recurrence | 30 each | 533 / 258 / 274 / 327 ms |

K3 GU spans all three dispatched formats: 16 type-21, 16 type-23 and eight
IQ3_XXS (type-18). The existing GU128 leaf covers only those eight layers;
~1.35 ms saved per eligible layer on the real L0 replay would leave a large
append mostly unchanged. GDN out still dispatches the stock nonresident
BN128 body even when QKV/Z are resident. The Q5 S128 leaf already measured
9.463 → 9.089 ms at T4096 with exact GPU bits; taking that to all 30 GDN
layers is only an ~11 ms opportunity before integration, not a milestone.

Source inspection confirms that the HC D4 writer already emits the shared
Q8 product input without a normalized FP16 round trip through global memory.
Moving RMS outside the two projections still requires group-scale reconstruction;
there is no global transpose to subtract from this trace. The Q8_0 down/inject
chain must be priced together with the actual writer before it can claim a win.
The current direct Q6 K16 A8 proposal likewise adds more scale/conversion/FMA
issue than register-held plane decoding removes, even if activation packing
is free. Neither opportunity estimate is a measured regression.

`agentops-k123-qual-20261210/native-deep-trace-v1-result/report.json`
(`1a3877c5…`, raw trace `d0858332…`, guard `[]`). The uninstrumented
same-policy reference is still **634.8 PP**; the gaps to 700/900 are **601/1,901 ms**.

### Key-owned native interval scan: a leaf win below the integration gate

Transpose the signed split-IU8 tile so a lane owns one key and eight query
outputs. Move the query's positive power-of-two scale after the four rounded
group FMAs; all nonzero intermediates in this proof are normal FP32. Keep
the same error intervals, weighted cut, exact rescore and fallback. The
gfx1103 build went from **144 to 127 VGPRs** and 77 to 62 static VM instructions,
with no LDS or scratch and the same 16 static native IU8 WMMA instructions.
It paid 120 lane permutations in the epilogue.

On six original 128-query tapes the **complete selector** kept exactly the
same ordered cells as qualified FP32. Packed intervals, per-row counts and
cut/rescore state matched the existing interval kernel, including the 127-row
adversarial controls and the 196K/L5 fallback. In uninstrumented ABBA/BAAB the
196K mean savings were **0.347 / 0.321 / 0.267 ms** (L0/5/9); pooled median
savings were **0.260 / 0.261 / 0.273 ms**. All three are below the prespecified
median **0.3125 ms** integration gate. The 32K L0 pooled median also reversed
under run-order drift despite both quartet means improving. Keep this as a
working leaf, not a native dispatch change. Receipt:
`agentops-k123-qual-20261210/p1-transposed-price-v1-result/` (`72020249…`, guard `[]`).

### Coalescing packed selector Q does not remove much selector time

Only the packed-query scratch changed: prep writes K16 fragments contiguously
across each 16-query group, and sample and collect use matching readers.
The arithmetic, candidate bounds, and existing scratch size are unchanged.
At fixed K16 the full wave goes from 16 to 2 distinct 128 B line addresses,
but visits the same distinct query lines over the full loop. On gfx1103 the
scan kept the same 77 static VM instructions, 16 IU8 WMMAs, zero LDS/scratch,
and used 143 instead of 144 VGPRs. The complete-selector ABBA/BAAB at
196K saved **0.074 / 0.093 / 0.049 ms** in pooled medians on the six-capture
screen's three deep layers. All are below the **0.3125 ms** integration
threshold; at 32K/L0 the median instead regressed from 1.347 to 1.528 ms
with substantial run-order drift. Both layouts matched ordered FP32
selection and each other's metadata and bounds, including compact tails,
poison and forced overflow. Per-instruction address coalescing is not a
read-byte or elapsed-time estimate. No integrated price.
`agentops-k123-qual-20261210/p1-query-scratch-tile-v1-result/report.json`
(`3e2da03b…`, guard `[]`).

The next source screen kept the original query-owned split-IU8 arithmetic
but separated fully visible key tiles from the causal fringe. The proposed
interior path would still issue 64 Q fragment reads, eight K fragment reads,
16 packed K-scale reads, eight certificate-metadata reads and 64 IU8 WMMAs
per full wave (source counts, not dynamic ISA). Even budgeting 200 serialized
cycles/wave for the removable checks and address work gives about **60 ms**
at an illustrative 2.2 GHz, short of the **100 ms** gate. This is a static
price, not a bound on elapsed time. Only revisit with measured hot control
work or a resource tier change; an interior cut must be based on the minimum
committed `bid`, leave the partial block on the masked path, and retain every
numerical validity check. No HIP run for this split.

### Wave64 WMMA and the selector integer-lattice counterexample

Two gfx1103 objects in one guarded ELF used the actual wave32 and wave64
instructions, equal useful work, four distinct accumulator chains and warm
ABBA/BAAB. Register-only rates (wave32 → wave64): **14.53 → 14.41 TF/s**
FP16→FP32 and **13.84 → 13.82 TOP/s** signed IU8. No wave64 compute advantage
in this probe. Each wave64 also needs four copies of A/B inputs instead of
two; only revisit it with a specific dataflow that improves paid residency
or usable work, not as a replacement for the existing wave32 path.

**FP16 native WMMA is not an exact integer-lattice dot on this device.** In
both wave modes, with C=0 and FP16 operands that are small exact integers,
113/256 results differed from the integer/FP32 oracle. At row 0, column 1,
the exact dot is −9 but native returned `-0x1.1ffffcp+3`; max error was
`0x1p-17`. Both wave modes agreed bitwise on this fixture, and signed IU8
agreed exactly with the integer oracle. The small FP16 errors are not an
attention correctness defect, but rule out the proposed exactness argument
for replacing certified split-IU8. Receipt:
`agentops-k123-qual-20261210/native-wave64-roof-v4-result{,-guard}/`
(log `8414c7f6…`, guard `[]`).

### Native memory counters: test the existing LDS layout, not a new arithmetic tier

On the same `da2570cd…` near-cap recipe (195,880 retained +4,096 fresh), a
filtered `rocprofv3` counter pass produced 1,305 selected dispatches. A
separate gfx1103 calibration measured **0 vs 96.86%** `LDSBankConflict` for
linear vs deliberately conflicting LDS reads, and about **1,032 vs 524,859**
L2 miss events for repeated 64 KiB vs streaming 64 MiB inputs. These counters
are event ratios/counts, not fractions of execution time or bytes from DRAM.
`ALUStalledByLDS` was zero even in the forced-conflict control; do not use it.

| Native operator | L2 hit ratio, reported events | LDS bank conflict, valid dispatches |
|---|---:|---:|
| Two-digit sparse QK + PV | 74.3% | ~41% (7/10) |
| K3 IQ3_S paired GU | 91.7% | ~24% (13/16) |
| K3 IQ4_XS paired GU | 87.7% | ~0.53% (16/16) |
| Fused resident Q5 GDN QKV | 81.7% | ~0.69% (22/30) |
| BF16 routed combine | 14.4% | no LDS |

The original parser stopped on a device wave count of 32,864 for a nominal
32,768-wave HC dispatch; counts and output were retained. Raw recovery joined
all 1,305 kernel names/counts to the earlier trace and verified the profiler
reached its parser only after same IDs/W2 and exact fresh count. Some
payloads were zero despite live dispatches (including all eight IQ3_XXS GU
and corresponding down); do not infer zero work, extrapolate absolute issue
cost, or use profiled latency. Missing payloads are excluded from the LDS
comparisons above, not treated as conflict-free. The guard marked the failed
parser command; there was no new GPU fault and the HIP health probe passed.
The usable signal is narrow: inspect banking of the **current** QK2 V/score
layout and IQ3_S gather tables first, and measure complete uninstrumented
kernels. The high detected L2 hit ratio does not prove which tensors hit.
`agentops-k123-qual-20261210/gfx1103-pmc-cal-v2-result{,-guard}` and
`native-deep-pmc-v1-analysis2/report.json` (`39cd9d33…`, raw `58147e83…`).

### Native LDS layout screens: QK2 clears the gate, IQ3_S sign pairs do not

The QK2 leaf keeps the two-digit QK, rank-64 softmax and ordered FP16 PV
unchanged. Its low query plane now has a 68- instead of 64-dword head
stride; eight distinct low fragments no longer start on the same bank
quad. The expanded V tile keeps its existing footprint using an aligned
gap between producer lane halves and a fixed rank-K8 swap for the two
consumer fragments. On gfx1103 both arms use 129 live VGPRs, 17,760 B
explicit LDS, zero scratch, the same WMMA/barrier counts and unchanged
stock retry. The native `ds_load_b128` count goes from 12 to 20 static
sites as fragment reads become aligned. These address changes do not
by themselves establish the fraction of time previously lost to banks.

| Exact same-ELF QK2 test | Stock → skew | Paired median saving |
|---|---:|---:|
| L9, 32,976 retained +4,096 | 72.986 → 63.991 ms | 9.013 ms |
| L9, 195,880 retained +4,096 | 73.660 → 64.886 ms | 8.795 ms |
| All ten layers, 195,880 retained +4,096 | 8.205–9.284 ms saved per layer | 89.732 ms sum |

Timing uses all 4,095 distinct real rank rows per layer with synthetic Q and
physical Q4 K/V, including the conditional stock retry dispatch. It is not
a model wall saving. A separate replay of 48 actual rows across both depths
matched all stock and QK2 bits in the retained reference; full ranked panels,
split/tail canaries, mapped future poison and both fallback reasons also
passed. The first ten-layer replay accidentally included the old one-digit
driver via the inherited include path. It failed cross-arm parity before
timing. The corrected run pins the tested host fixture and both paid device
objects and rejects a one-digit witness. Both successful runs have guard
`[]`. This is enough to price the layout on the native engine, not to adopt
it on the leaf alone.
`agentops-k123-qual-20261210/qk2-lds-skew-price-v2-result/report.json`
(`25d2c73e…`) and `qk2-lds-skew-ten-v2-result/report.json` (`200118a4…`).

For K3 IQ3_S GU, the two-dword sign table moved the byte prebias to CTA
setup. The compiled gather narrowed from b128 to b64 (eight sites), LDS
fell from **15,360 to 13,312 B**, and 107 VGPRs and zero scratch held. On
original L8 weights and the actual near-cap input (4,095 rows, 246 active
experts, 666 tiles), all H and unchanged IQ4_XS FP32 Down bits/canaries
matched. Paid GU+Down saved **0.844 ms** median, 0.802–0.880 ms across six
ABBA/BAAB pairs. This is a leaf win below the **1.5 ms** integration gate;
the actual native stack's BF16 Down+combine was not priced. The scope is
IQ3_S GU, not IQ3_XXS or IQ4_XS GU. Do not retry sign padding on this signal
alone. `agentops-k123-qual-20261210/k3-l8-sign-pair-paid-v1-result{,-guard}`
(log `8c1907b9…`, guard `[]`).

The separate serial 128-token IQ3_S GU lowered the same L8 workload from
666 to 425 GU tiles. The original weights, actual routes and X, and the same
IQ4_XS FP32 Down were retained. All output and guard checks matched, including
64/65/95/127/128/129/230 transitions. The wide kernel used 155 VGPRs and
24,576 B LDS, with no spill. Six paid pairs saved **1.255 ms** median
(1.212–1.286 ms), short of the **1.5 ms** integration gate. This is not a
measurement of IQ4_XS GU, the BF16 stack's full routed phase, or narrow
appends. No extension into the engine.
`agentops-k123-qual-20261210/k3-gu128-iq3s-l8-price-v2-result/guard-L8-gu/command.log`
(`3801c399…`, main and corner guards `[]`).

### QK2 skew on the full native stack

The low-power gfx1103 same-ELF ABBA reused the authenticated combined
recipe's own roots; no new numerical mode, snapshot retag or weight change.
A separate dispatch witness confirmed all ten skew launches at near-cap
(T4095 physically) and decline at +8. The timed arms ran without these
per-layer witnesses. All generated IDs, W2 counts, finish status and both
full near-cap SAVE hashes matched; guard `[]`, minimum sampled free VRAM
**2,429 MiB** and production active after the test.

| Retained / fresh | PP stock → skew | QSA attention saved | Prefill wall saved | TTFT saved |
|---|---:|---:|---:|---:|
| 32,976 / 4,096 | 673.7 → 665.8 | −22 / +102 ms | −246 / +103 ms | −415 / +103 ms |
| 195,880 / 4,096 | 616.6 → 625.1 | +91 / +93 ms | +52 / +129 ms | +55 / −143 ms |

Near-cap QSA attention moved **771/773 → 680/680 ms**. Both pairs improved
prefill wall; TTFT did not consistently improve. Near-cap decode speed was
39.95/19.30 TG for stock and 39.30/19.59 for skew. The slow decode legs in
both arms also had the long combine interval (337/703 vs 352/707 ms);
this co-occurrence does not identify a kernel or a cause. At 32K one skew
leg also had slower routed/combine work, so neither the leaf price nor the
positive second pair establishes an E2E gain there. Retain the skew as a
same-policy near-cap R&D component, not a cutover. Report the matched
616.6→625.1 PP result separately from the earlier 634.84 PP combined run;
adding 92 ms of phase savings to that earlier result is not a measurement.
`agentops-k123-qual-20261210/native-qk2-lds-skew-stack-v1-result{,-guard}`
(report `83dcf405…`, ELF `616b6595…`).

### The first near-cap append waits for the Engram gather

Two consecutive 195,880/+4096 requests in one fresh low-power gfx1103
worker restored the same own-policy root and used the same tape. Both ran
all ten skew attention launches and produced the same IDs, W2 counts and
finish. The profiled combine bucket was **685 → 355 ms** on the repeat, but
GPU kernel interval union across the whole GEN changed only **24.76 ms**.
The dispatch gap after the L0 FFN write and before L1 PLE `to_bf16` was
**409.543 → 78.908 ms**. At that boundary the host joins the
`gather_batch` future before enqueuing the PLE upload. This locates an
exposed join, not SSD service time alone. The phase timer spans the join;
the combine kernels themselves do not account for the difference. Decode
also had separate first-use gaps after prefill. Do not price throughput
from this trace or treat a same-tape repeat as a novel tool append.
`agentops-k123-qual-20261210/native-shape-warm-dispatch-v1-result/report.json`
(`7ad51752…`, raw gaps `14a50d83…`, guard `[]`).

An **untraced** same-ELF ABBA changed only the blocking `O_DIRECT` pool from
16 to 32 submitter threads. Each fresh worker ran two identical
restore-then-GEN requests, with RESTORE charged separately. Process thread
counts were 34 and 50 at READY; all eight requests matched the reference
16 greedy IDs, W2, finish and admitted 4,095-row GPU panel. The original
Q8_0 table, cache limit, context, and power profile were unchanged.

| Request in worker | Prefill wall (16 → 32 threads, two pairs) | Paired savings | Host PLE timer (16 → 32 threads) |
|---|---:|---:|---:|
| First | 6801.6→6679.1 / 6796.6→6640.9 ms | 122.5 / 155.7 ms | 475/474→304/294 ms |
| Repeat | 6366.0→6307.1 / 6344.9→6303.5 ms | 58.9 / 41.4 ms | 578/576→349/336 ms |

Both first requests improved, but only one cleared the predeclared
**150 ms per pair** gate. First TTFT saved 119/661 ms with a slow control
decode leg (10.45 TG, other first legs about 30); repeat TG stayed about
40. The host timer includes overlapped work and is not equal to exposed
wall. No thread-default change. A different bounded direct-I/O backend
would need to price the actual 4,095-row gather at fixed cache capacity
before another engine test. Guard `[]`, production active.
`agentops-k123-qual-20261210/native-ple-width-v1-result/report.json`
(`39d1410f…`, paired run inputs and guard in `COMPLETE`).

Native Linux AIO with 256 outstanding reads passed a four-page `O_DIRECT`
read/byte check on the original Btrfs Q8_0 file. It was **slower** in a
same-ELF CPU-only `PleReader::issue/collect` ABBA on the real 4,095-row
panel and its two predecessor IDs. Each first panel requested 65,520 rows
and paid 45,380 reads; first/straddle/last/out-of-range checks and raw and
FP32 decoded hashes matched. Compared with 16 blocking readers, time to
first full decoded panel was **585.9→862.5 / 591.4→829.2 ms**; repeat was
**175.8→253.5 / 175.1→255.9 ms**. This is a fixed matched probe/cache/idle
setup, not the server's live cache state or GPU prefill wall. The AIO
facility is available, but this schedule does not warrant engine work.
`agentops-k123-qual-20261210/native-ple-aio-price-v2-result/COMPLETE`
(`84a04505…`, production stayed active).

### GDN Z and recurrence overlap only a small fraction of their cost

On the low-power gfx1103 a same-binary leaf used the pinned native device
images for Q5 projection and the seam, FP32 VOPD recurrence, B2 half-only
norm and output projection. Original L0 Q5 weights and convolution taps
were used, with seeded activations, ready alpha/beta logits and nonzero
history/state. The experimental side stream starts Z after the seam and
joins before B2; the event makespan includes QKV through output. The
separate serial reordering control uses the same operator order without
a side stream.

| Physical rows / half output stride | Paired median saving (ABBA / BAAB) |
|---|---:|
| 4,095 / 4,160 | +0.635 / +0.671 ms |
| 2,047 / 4,160 | +0.357 / +0.332 ms |
| 4,095 / 4,096 | +0.675 / +0.712 ms |
| 4,095 / 4,160, serial reorder | +0.013 / −0.053 ms |

All checked outputs, history and state matched bitwise, canaries were
intact, and the independent FP64 Z/recurrence/normalization checks passed.
The savings are far below **2.5 ms** in each large pair; the experiment did
not measure actual dispatch overlap or a full append. No integration or
follow-up trace. Guard `[]`, production active. Receipts:
`agentops-k123-qual-20261210/native-gdn-z-overlap-v2-result{,-guard}/`
(`COMPLETE` `875c77bf…`, raw log `d0a6f2dd…`).

### Packed FP16 subnormal operands work, but the Q5 Z gain is small

Use the low bits of a binary16 subnormal to encode each original Q5
integer code instead of making `1024+q` and subtracting 1024. Multiply
the Q5 scale by the inverse power of two, keep the same FP16 bias, and
use the same packed FMA on that admitted scale range. This tests the
packed FP16 opcode, **not** exact summation inside FP16 WMMA. The gfx1103
ROCm 10.2 device image has FP16 denorm mode 3 and actually issues
`v_pk_fma_f16`. For inverse scales of `2^20`, `2^21`, and `2^24`, each
arm matched software RN16 at **157,696** admitted outputs, including
signed zeros, subnormal inputs, and exponent edges. Forcing the code
operand to zero broke more than 102,000 results per variant as expected.
The first-over-cap overflow control also fired in all three.

The original layer-0 Z tensor fits both the tested timing caps. On the
same 780M and same S64 binary (seeded X), all **8,388,608** FP16 weight
words per variant matched an independent GGUF oracle; the full FP32 Z
and padding matched before and after timing. At T4095, pooled medians
are **8.177 → 7.983 ms** for `2^21` and **8.149 → 7.952 ms** for `2^20`.
Stable ABBA or BAAB quartets save **0.189–0.209 ms**; the reversed `2^20`
quartet loses 0.437 ms with a slow first B leg. T2047 stable quartets
save about 0.09 ms; first-leg clock drift is present there too. The
static S64 bodies remove 32 `v_pk_add_f16` instructions, retain 32 packed
FMAs and 32 WMMAs, and use free VGPR counts 147/148/155 (stock/`2^21`/`2^20`),
16,896 B LDS and no scratch. These are static counts, not dynamic issue.

A checked original-weight census for `2^21` across all 30 GDN layers finds
**1,200/983,040** QKV, **243/491,520** Z, and **1,224/491,520** output
wave-K32 groups failing the positive-normal scale test. Only five Z
tensors admit that path unconditionally (no QKV or output tensors). A
mixed-domain path would charge a vote on every group. The small homogeneous
Z gain does not warrant that integration or support the **80 ms** append
opportunity gate. Packed-FP16 denorm behavior is reusable for a different
operator only under separately checked scale, sign and rounding contracts.
No append or quality inference. Both guards `[]`, production active.
`agentops-k123-qual-20261210/native-q5-denorm-v2-result{,-probe-guard,-z-guard}/`
(`COMPLETE` `ec3f3e68…`, probe `487e31f0…`, Z log `9ce1396c…`) and
`q5-subnormal-wave-census-v1-result/census.log` (`53d98eec…`).

### Signed-subnormal K3 decode saves 1.20 ms on one real layer

The IQ3_S magnitude and sign can form the FP16 operand directly instead
of building and re-centering a signed byte. With `grid << 4`, lift the
original scale by `2^20` and keep the packed FMA and FP32 WMMA order. A
CPU census rechecks the full original L8 Gate and Up banks. Gate has two
over-cap K32 scales in 8,388,608; Up has none. Experts 43 and 118 own
the exceptions and account for **365 routed rows / seven of 666 tiles**
in the real 196K/+4096 capture. Stable-pack just the descriptors. The
exception suffix goes through the stock GU entry without hot-loop votes;
both arms use the same grouped table and unchanged IQ4_XS Down.

The first device build produced NaNs on every fast row. Clang narrowed
the lifted multiplier to FP16 *before* multiplying it by the base scale;
even the smallest factor `2^20` is then infinite. This is a compilation
error in the proposed dataflow, not a permitted rounding difference.
An explicit FP32 multiply with a VGPR materialization emits
`v_fma_mix_f32` followed by RN16 conversion. Check the actual code:
nominal FP32 C++ operands are not enough.

The corrected same-ELF guarded L8 ABBA/BAAB verifies all H and Dm bits
and untouched holes in both layouts plus isolated writes from each GU
cohort. It keeps **107 VGPRs**, no scratch and **15,360 → 13,312 B LDS**.
The full GU+Down chain saves paired median **1.197 ms** (six quartets,
**1.173–1.240 ms**); extra descriptor packing costs **1.93 µs** on the
host, and the second GU launch is paid. Below the **1.5 ms/layer** gate:
no integration, extrapolation to other formats, or append gain. Guard
`[]`, production active. `agentops-k123-qual-20261210/native-k3-denorm-p4-v2-result`
(`COMPLETE` `da8608bc…`, guard `command.log` `a696aee4…`); rejected first
build is separate under `native-k3-denorm-p4-v1-result-guard`.

### Routed activation reuse hits the register limit

The native K3 BN64 IQ3_S gate/up kernel already stages X once per CTA,
but all eight waves issue the same LDS X loads. A four-wave CTA with two
disjoint output groups per wave reuses each X fragment for both groups;
the K16 FP32 accumulation order, route slots and Down stay unchanged.
The original 196K L8 capture has 4,095 input rows and 666 tiles. From its
route counts the candidate removes about **4.00–4.45 GiB of wave-local LDS
requests** after deduplicating lane addresses within each wave, not DRAM
traffic. It also doubles the FP32 accumulator state per lane, from four
to eight groups of eight floats.

The pinned Clang 24 gfx1103 build emits **189 VGPRs and five estimated
waves/SIMD**, missing the predeclared ≤168 and ≥6 gates. Stock uses 107
VGPRs. The laptop stopped at device assembly; no GPU timing or numerical
pass for this layout. A larger output tile keeping the same extra
accumulators does not address the demonstrated limit. Reopen only with
materially shorter accumulator or decode-stage lifetimes.
`agentops-k123-qual-20261210/k3-xreuse4-price-v1-result/{build.log,k3-leaf.s}`.

### Stop two more native arithmetic screens before GPU

- **Factored FP32 GDN decay:** remove one multiply per entry on three rows
  of each four-row window by carrying a shared scale. Of the 64 current
  update multiplies per row in the saved `vopd_perm` token loop, 27 are
  already paired (eight multiply/multiply and eleven mixed pairs). Only
  **45 issue slots** per admitted row would come out before rescheduling.
  The estimate over the measured 327 ms recurrence is **28–41 ms**, or
  **46 ms** with optimistic re-pairing, before reciprocal, output scale,
  a veto, and register pressure. The existing synthetic deep-decay gate
  range would admit only ~45% rather than 75% of rows under independent
  draws; this is not a measured model histogram. Below the 50 ms gate;
  no new recurrence or GPU run. Baseline ISA:
  `gdn-quad2c-vopd.dhDCD2/clang24/vopd.s`, blocks `.LBB1_46`–`.LBB1_49`.
- **IU4 probability/value only:** keep QK2 and causal rank order; scale
  probabilities by the original per-cell V block scale, encode both
  signed digits in the two halves of the output rows, and feed raw
  signed V nibbles. On the deep L9 rank count, the register-only rates
  and an ideal compact LDS transpose price at most **~8.5 ms gross**
  in this model, treating both sources as fully exposed and additive.
  The gate is >8 ms/layer *net*. The price still owes new probability
  scaling and packing, the V fragment transpose, and two-digit output
  reconstruction. No evidence of that margin, no CPU accuracy result
  and no HIP run. This does not price IU4 QK or exact panel skipping.

### Native layout opportunity screens that did not warrant HIP work

- **PV low-mass rank64 skips:** even granted a free final softmax
  denominator and exact renormalization on the 48 actual rows (768 heads),
  no near-cap panel passes a mass budget of 0.0001 or 0.0005 across **all**
  eight heads. At 0.001, L0/L5/L9 allow at most **0/2/0 of 528** panels
  each, far below the 25% gate. This is a more permissive test than a
  causal online implementation, not a measured runtime or quality loss.
  `u1-v-panel-mass-oracle-v1-result/report.json` (`211bce97…`).
- **Native resident Q5 producer waves:** a 64-output × 128-token K32 model
  with disjoint producer/consumer waves needs **24,960 B LDS** for both
  slots; compared with resident S64 Z it adds about **512 MiB** of logical
  activation reads and **1.5 GiB** of useful LDS traffic to save about
  **192 MiB** of logical raw weight reads. No demonstrated overlap payoff;
  the 64-output slice also cannot emit the existing complete-head fused
  QKV consumer. These are counts, not measured DRAM or latency.
- **Q5 activation transpose:** the existing S64 mapping already requests
  four fully populated aligned 128-byte spans per wave. A separate
  blocked input would add **32 MiB** logical read/write at T4095 without
  reducing required load sectors. No new cache-set evidence or run.
- **GDN Z → gated norm:** Z is not needed by recurrence. Fusing its only
  consumer would avoid the FP32 Z write/read, but the B2 gated norm costs
  only **63.786 ms** over 30 calls in the near-cap trace. To clear a
  1.5 ms/layer gate the fused epilogue may add at most **0.63 ms** per
  layer for the raw Y read, reductions and gated half stores; no schedule
  establishes that margin. The separately priced overlap of the two branches
  also stays below its gate, without replacing B2.
- **K3 IQ4_XS wide loads:** archived native K3 ISA already uses b128
  payload reads at offsets 8/24; a 136-byte GGUF block does not guarantee
  16-byte alignment for both parities. The peer-duplicate loads already
  share addresses within a wave. No alignment-only hypothesis or HIP run.

### Compact HC bridge clears the long-panel leaf gate

On the 780M, the paid same-ELF chain is **D4 write → Q6_K upmix → D4 write**,
with original L0 FFN weights and successor norm and seeded inputs. It rounds
only the attention-to-FFN residual bridge to BF16; FP32 final R, both full D4
products and the original upmix/FP32 sum stay. The chosen-format shadow,
sampled FP64, canaries, signed-zero and rounding ties passed. Fixed-input
final R relative L2 change was **0.1523%** on the short numerical fixture.

| Rows | Stock → compact bridge | Paired median saving (range) |
|---:|---:|---:|
| 33 | 0.310 → 0.298 ms | 0.012 ms (0.011–0.015) |
| 2,047 | 6.695 → 5.912 ms | 0.773 ms (0.623–0.801) |
| 4,095 | 13.250 → 11.822 ms | 1.422 ms (1.367–1.493) |

Only T4095 exceeds the 1.25 ms leaf gate. Actual native admission suggests
38 pairs, L1–L38; ~54 ms is an extrapolation, not booked. The two Q8
products, answer-producing model trajectories, and scratch alias/headroom
were not checked by the leaf, which uses a separate area for the compact
bridge and frozen `lo16`/injections/BO. Before pricing the stack, pre-admit
both writers and the Q6 upmix for the complete pair, preserve fresh D4
inputs for native Q8 consumers, and explicitly key the BF16 recipe. Do not
make the BF16 decision depend on a new performance-only T threshold.
`agentops-k123-qual-20261210/hc-bridge-paid-v2-result{,-guard}`
(ELF `c84895cd…`, log `a68bf12b…`, guard `[]`).

### Native HC bridge: priced at 32K, phase gain not isolated

The first worker that reached admission failed before prefill. The private
host gate incorrectly treated `gr_unfused()` as forbidding native HC;
`q4_lite` sets it at compile time for the **generic** path. Native HC uses a
separate fused read/write branch. The corrected host checks that branch's
conditions and still rejects the explicit unfused override. The correction
relinks only the host prefill object; it keeps the paid bridge GPU bodies,
QK2 skew and interval selector. The dense MMQ cache is admitted before READY.

Low-power gfx1103 same-ELF ABBA, retained 32,976 / fresh 4,096 (physical
T4095), each arithmetic policy on its own root. Separate witness requests
check **38** compact pairs including their K1 Q6 and both Q8 D4 consumers;
+8 takes stock HC. The new B root took **59.1 s**, not charged to append PP.

| Arm | PP | Prefill wall (ms) | TTFT (ms) | HC read + combine (ms) | TG |
|---|---:|---:|---:|---:|---:|
| Stock skew | 665.1 | 6178 / 6138 | 6360 / 6507 | 1278 / 1309 | 35.69 / 24.70 |
| BF16 bridge | 675.5 | 6036 / 6091 | 6192 / 6240 | 1284 / 1250 | 34.17 / 36.18 |

Both pairs improved PP and TTFT, but paired HC+combine savings were **−6 /
+59 ms**. Both B legs also had 25–29 ms less GDN output time despite no
change to that kernel. Treat this as a positive screen, not proof of the
whole wall gain from bridge traffic. Same-policy IDs/W2/finish repeated;
first cross-policy ID differs at index 0. No quality, vision, 196K or
same-policy chunk qualification. Guard `[]`, minimum sampled free VRAM
**2,428 MiB**, production restarted. Keep the candidate private; a new
196K root ladder is not warranted solely for this mixed phase result.
`agentops-k123-qual-20261210/native-hc-bridge-skew-screen-v3-result{,-guard}`
(report `b0e090e2…`, ELF `2fc528c3…`).

### Q5 column bands: decoding once did not pay for the repeated X sweeps

A guarded same-ELF low-power gfx1103 replay with the original layer-0
Q5_K QKV/Z and conv weights compared resident S64 with a temporary
**256-output-row / 1 MiB FP16 band**, reused over all tokens. The cost of
every band expansion, GEMM and common convolution/L2/history path is included.
At T4095, median was **25.79 → 57.31 ms**; at T2047, **12.89 → 29.02 ms**.
Both ABBA and BAAB agree. All 25,165,824 FP16 operand bits, QKV/Z outputs and
history matched, with intact guards. The strided T129 raw control also matched
and passed sampled FP64 dots. The pressure model predicts repeated sweeps of
X and loss of the stock raster, but this experiment does not isolate misses
from launch and delivery costs. Reject this band dataflow, not transient
staging in general. No test of narrower B128 is warranted here.
`agentops-k123-qual-20261210/q5-nband-b256-v1-result{,-guard}` (log
`ba052823…`, guard `[]`).

### Resident Q5 GDN output on the combined QSA stack

A same-ELF guarded ABBA (`054f6b3a…`, low-power gfx1103) compared stock
BN128 versus register-held S128 on the existing two-digit QK + interval
recipe. No new roots or snapshot tags; both paths use the same FP16 operands
and ordered FP32 accumulation. Only GDN out changes; +8 at the near-cap root
verified decline in both arms. Greedy IDs, W2 and finish matched in every arm;
the two retained full near-cap SAVEs also had identical hashes.

| Retained / fresh | PP stock → S128 | GDN out reduction | Prefill wall savings, first / second pair |
|---|---:|---:|---:|
| 32,976 / 4,096 | 681.5 → 635.2 | 11 / 15 ms | −27 / −848 ms |
| 195,880 / 4,096 | 613.5 → 612.3 | 11 / 8 ms | −18 / −8 ms |

Near-cap TTFT was 23 / 8 ms slower in the paired arms. The much larger
32K spread is not attributable to a slower GDN out operator. This run's
stock absolute PP differs from the earlier combined-stack screen; compare
within each ABBA, not across dates. **Do not select S128:** the expected
small phase gain is real, but neither depth improved paired wall or TTFT.
`agentops-k123-qual-20261210/native-q5out-stack-v1b-result/report.json`
(`8054eb07…`, guard `[]`, production confirmed active afterward).

### Full-vocabulary check on fixed long histories

Deployed C7 versus `c0d57332…` with **large-panel-only BF16**, not the new
all-panel build. Both arms restore their own matched prefixes, consume exactly
the same input IDs and use the full head for the dump. At each depth/append
pair the first distribution follows prefill. The next 16 each follow one
known token, not the arm's chosen token. All 85 full-vocabulary rows per arm
were finite and reconciled with the actual GEN frontier and greedy output.

| Prefix / append | First top-1 agrees | First KL(C7‖native) | Forced T1 top-1 matches | Mean forced T1 KL |
|---|---|---:|---:|---:|
| 32K / 34 | yes | 0.057 | 12/16 | 0.086 |
| 32K / 2048 | no | 0.170 | 14/16 | 0.064 |
| 32K / 4096 | no | 0.209 | 14/16 | 0.080 |
| 196K / 2048 | yes | 0.045 | 12/16 | 0.048 |
| 196K / 4080 | yes | 0.070 | 14/16 | 0.060 |

Mean forced-token NLL differences (native minus C7) ranged from −0.174 to
+0.066 nats across these five cases. One repeated 17-ID teacher continuation
is not a corpus, a high-precision reference, or a test of task correctness.
Do not ascribe this difference to Dm alone or compare it to donor KL against
F32. Receipt: `agentops-k123-qual-20261210/native-teacher-fixed-bf16-v1{-guard}`,
`checked-score.json` and per-arm logits. Both guards above finished clean.

**Which operator changes the logits?** A separate full factorial replay uses native **FP32 Dm**
(`c0d57332…`): independently switch dense (including its fused consumers), U1, and routed
K3. The other native settings stay fixed; all-off is **not** deployed C7. The two fixed
public source continuations have anchors at 2049 and 6149 tokens, each followed by four forced
single-token steps. All 200 full-vocabulary rows across eight factor arms, a 111 repeat and
an authentic C7 arm reconcile to the actual emitted ID. The 111 repeat is byte-identical;
111 agrees with C7 on 20/20 top IDs and with native 000 on 19/20. On the C++ forced steps
enabling dense, U1 or K3 changed the top ID on respectively 2, 0 and 2 of 32 matched edges.
Mean label NLL moved in **opposite directions** on prose vs C++ for several factors. These
are 20 positions on two tapes, not independent samples: no evidence to disable an operator
for AgentOps, or that C7 represents exact logits. Guarded receipt:
`agentops-k123-qual-20261210/native-factor-teacher-v2/{recipe,scored,summary}.json`.

### Native stack landmarks — repeatable, still below 700 PP

Same pinned gfx1103 ELF `c0d57332…`, dense stack in both arms. Enable
VOPD quad2c, half-only wave GDN norm and large K3 BF16 Dm together. The
first build had mapped prefill not compiled and failed admission before
running a job; the measured revision uses `STRATA_PREFILL_MMQ=ON` for the
required mapped HIP plumbing, not as the arithmetic target.

| Prefix / new IDs | Dense PP | Native PP | PP time (ms), both workers per arm |
|---|---:|---:|---|
| Fresh 6,144 | 666.7 | 671.3 | 8915.8 / 9515.3 vs 9227.4 / 9077.6 |
| Fresh 4,096 | 662.9 | 678.0 | 6099.9 / 6257.5 vs 6079.2 / 6003.1 |
| 32K / 34 | 126.0 | 134.4 | 282.7 / 257.2 vs 254.7 / 251.1 |
| 32K / 2,048 | 593.6 | 606.9 | 3420.9 / 3478.8 vs 3383.1 / 3365.6 |
| 32K / 4,096 | 636.0 | 651.7 | 6375.5 / 6504.6 vs 6300.5 / 6269.3 |
| 32K / sampled 512 | 488.6 | 489.8 | 1033.6 / 1062.0 vs 1050.9 / 1039.9 |

32K/T4096 GDN recurrence averages **491.5 → 407.5 ms** and combine
**515.5 → 449.0 ms**. Cold PLE and projection drift is larger than the
wall gain; neither cold candidate arm crossed 700 PP. All six jobs repeat
with equal IDs, finish, W2 counts and three full SAVE hashes per arm. Both
cross-policy restores reject without changing the resident state; cold 6144
first cross difference is ID index 4, 32K/T4096 index 0. Sampled T512 IDs and
W2 agree across policies although its prepared committed payload differs.
No quality grade or 196K performance claim from this run. Price GDN alone
before choosing whether BF16 is worth a separate quality burden.
Receipts: `agentops-k123-qual-20261210/native-stack-landmarks-v2{-guard}`.

The GDN-only ablation used the same ELF and stack, leaving routed Dm FP32.
All six jobs retained every generated ID, W2 count and finish reason between
arms; all three saved committed payloads and the prepared prefix matched.
Repeated whole SAVEs are identical within each policy; both cross-policy
loads reject and leave state unchanged. Recurrence plus its half-only normalizer
cost **505.5 → 410.5 ms** in the 32K/T4096 timeline; PP **629.5 → 639.0**
and T2048 **588.1 → 594.8**. Cold 6,144 is **664.1 → 666.8 PP**, with the
**126.5 ms** recurrence phase saving offset by movement in other buckets.
T34 was unchanged, and the sampled T512 control had a separate HC read spike.
This supports a same-order GDN route without rounding Dm; it does not qualify
production, long-context performance or 700 PP.
Receipts: `agentops-k123-qual-20261210/native-stack-gdn-exact-v1{-guard}`.

### C7 with only the VOPD schedule: repeat SAVE gate failed

This is a different test from the native-stack ablation above. On the 780M,
run the **deployed C7 ELF** (`7c225332…`) and a separately built C7 with
only the GDN schedule requested (`7c618fd9…`), in ABBA order. Each restores
its own matched prefix. In the first B worker, prepare those prefixes through
196K before running the jobs; the second B worker starts with RESTORE. Both
prefix payloads match C7, with distinct configuration keys.

| Prefix / fresh IDs | C7 PP time, two legs (ms) | Scheduled C7 PP time, two legs (ms) |
|---|---:|---:|
| 32K / 2048 | 4275.7 / 4264.5 | 4278.6 / 4280.7 |
| 32K / 4096 | 8040.2 / 8623.9 | 8046.2 / 8065.0 |
| 196K / 2048 | 4563.3 / 4539.9 | 4550.8 / 5480.2 |
| 196K / 4096 | 8603.1 / 8565.3 | 8543.2 / 8593.9 |

At 196K / 4096 the recurrence phase is **464 / 451 → 423 / 424 ms**;
end-to-end PP has no reliable gain across these four pairs. All eleven jobs,
including the sampled one, matched every generated ID, W2 count and finish
in all four arms. That is not SAVE parity: at **both 32K / 2048 and 4096**
the first B worker's output SAVE payload hash differs from the other three
workers. The 196K hashes tested agree. The original harness unlinked its
scratch files after hashing, so those hashes alone cannot distinguish stale
unused KV from a committed-state difference. Do not waive the failed check
or transfer the earlier native canonical-SAVE result to the C7 writer.

The guard stopped on the harness assertion, not a reported GPU fault. The
post-ABBA cross-key checks and separate kernel trace did not run in this
series. No C7 cutover. Receipt: `agentops-k123-qual-20261210/`
`gdn-c7-authentic-v1{-guard}` (four arm JSONs, `prefixes.json`, worker logs).

**Retained rerun:** same 32K input and preceding append sequence, fresh C7 vs fresh scheduled
worker give equal output payloads (distinct keys). Rebuilding the prefix ladder first in
the scheduled worker reproduces both mismatches. Parsing both sides locates **only one
unconsumed cell** in each output: cell 35055 at +2048, cell 37103 at +4096, K and V in
11 layers, both heads, plus the checksum trailer. All parsed committed state agrees here.
This resolves the location, not the failed byte-repeat check or the missing wall-time win;
leave the exact production writer and VOPD dispatch unchanged. Receipt:
`agentops-k123-qual-20261210/gdn-c7-retained-state-v1/{comparisons.json,B-prepared-*.diff}`;
replay guard `[]`.

### Native cold screening reaches 702 PP; paired epilogues stay off

Guarded laptop ABBA (`05b93112…`, pinned clang24) with the dense stack,
VOPD, half-only GDN norm and large K3 BF16 Dm enabled in **both** arms. B
also enables Q5 S128 GDN out and paired shared Q6_K gate/up → half SwiGLU.
Both new dispatch witnesses fired only in B. All 24 jobs (48 output IDs
apiece), W2 and finish outcomes repeat; across dispatch arms IDs and the
three saved committed payloads agree. Whole SAVEs repeat within an arm
and the two keys reject cross-restore without replacing state.

| Prefix / new IDs | Native base PP | With two epilogues PP | PP time (ms), both workers per arm |
|---|---:|---:|---|
| Fresh 6,144 | 701.9 | 686.4 | 8782.4 / 8724.9 vs 9053.4 / 8848.6 |
| Fresh 4,096 | 655.3 | 681.5 | 6469.2 / 6031.6 vs 5911.4 / 6110.0 |
| 32K / 34 | 133.0 | 129.9 | 256.5 / 254.7 vs 260.5 / 262.9 |
| 32K / 2,048 | 611.8 | 611.5 | 3352.1 / 3342.8 vs 3353.7 / 3344.4 |
| 32K / 4,096 | 657.9 | 658.7 | 6236.2 / 6215.4 vs 6230.1 / 6206.5 |
| 32K / sampled 512 | 495.9 | 492.4 | 1025.2 / 1039.6 vs 1039.5 / 1040.3 |

**Cold screening only:** the native control averaged 701.9 PP, with
individual results 699.6 and 704.2, versus the previous 671.3 cold result
under the same intended native recipe. Neither sustained 700+ PP nor a real
long-context tool speedup is established by this campaign point. At
32K/T4096 B lowers router+shared by **17.5 ms** and GDN out by **9 ms**
in the averaged phase profile; other phases offset that saving. Leave the
pair off. Avoid a 4K win claim: the A pair spans 438 ms, greater than the
mean difference. Long-context work should attack routed traffic, sparse
QSA attention/selection and HC read rather than count these leaf wins twice.
Receipts: `agentops-k123-qual-20261210/native-epilogues-abba-v1{-guard}`.

### Sparse attention rank capture and exact Q prep

Captured actual sorted selector IDs and per-query steps on R2, all ten QSA
layers, T512/T4096 at 32K/196K and cold 6144. Matching K16 panels at identical
rank offsets between neighboring queries could remove only **0.08–0.16%** of
QK panels on warm appends (both pair phases); an equal 64-slot prefix is
rarer. A per-rank-64 QK-only union has an optimistic panel-count saving of
**9.2–12.4%** before merging, masking and row exchange. That is not a reduction
in PV or total attention time. Cold has **11.1%** equal panels and a **26.0%**
union ceiling because many early queries have contiguous tapes. Don't tune
an extra union path as a long-context priority based on cold results.

The corrected single-wave Q epilogue keeps the original rounded RMS-square
and analytic/table RoPE FMA orders, then applies the same FWHT. GPU oracle:
zero FP32 differences and intact guards for all tested corners (including
NaN gate poison), T128/512/2048/4096 and original layer-3 Q6_K weights with
seeded X. K1 Q projection **plus** prep at position 196,000 measured
**12.885 → 10.194 ms** T2048 and **25.997 → 20.580 ms** T4096. Position 123
T4096 was **26.072 → 20.517 ms**. Both widths are exact; select a one-wave
experiment first. The leaf uses stock K1 rather than integrated Q6 K128;
price that producer and actual Q consumption (including selector inputs)
in end-to-end testing before booking a gain.
Receipts: `agentops-k123-qual-20261210/{u1-ranks-qprep-v1-guard,r2-u1-ranks/rank-overlap.tsv}`.

**Transposing V by physical quartets did not pay.** On 4,095 actual layer-9
rank rows starting at position 195,880, only 266,116 of 528,255 rank-16 groups
(50.38%) admitted a direct, aligned quartet fragment. Used synthetic Q/Q4 KV
and permuted physical pages with these real selections. All 16,773,120 output
words matched U1 before timing. Including the V conversion, same-device
medians: stock **84.35 ms**, ordinary V image **85.21 ms**, transposed V quartet
**90.86 ms**. Each temporary image costs 57,593,088 bytes. Keep stock V; the
one-layer leaf is not an end-to-end attention timing. Receipt:
`agentops-k123-qual-20261210/native-u1-vquart-ranks-v3/{paid-L9,oracle}.log`, guard `[]`.

### FP16 QSA certificate screen — paid leaf win, proof still missing

Keep selection exact: this experimental scanner changes only the initial
candidate bound. It expands the original pooled Q8 image to FP16, uses eight
FP16→FP32 WMMAs per head instead of sixteen split INT8 WMMAs, then runs the
stock exact rescore and fallback. The transient key image is 12,936,792 B
at 49,003 pooled rows; conversion alone costs 0.370 ms. It does not replace
Q4 KV or the original pooled keys.

Guarded low-power gfx1103 replay, 128 actual R2 queries at 196K in layer 5:
all ordered IDs and checked intervals matched, as did payload canaries for
RNE, flush-to-zero, raw Q8 scales and row-local nonfinite/overflow handling.
Mean candidate count rose **2957.8 → 3029.8**; cap fallbacks **1 → 4/128**.
With raw preparation charged each call, steady BAAB was **3.911 → 3.613
ms** (8 reps per leg; ABBA first control was a cold 8.105 ms outlier).
Without a refresh, both orders yielded about **3.92 → 3.29 ms**. Neither
number is an inference or general selector gain.

The provisional device interval uses an assumed WMMA error envelope, not
an established `gfx1103` accumulation guarantee. Passing one tape and
synthetic canaries does not certify it. Keep it out of engine dispatch;
price more layer/depth fixtures only as research, and require a rigorous
bound or an independently certified reject/rescore path before integration.
Receipts: `c7-qsa-f16-standalone/` (pinned C7-family blobs from `2a1468a6`,
`build-pinned.sh`) and `agentops-k123-qual-20261210/selector-f16-real-196k-l5-v1-guard/`.

### U1 on captured model operands and three attention alternatives

On the qprep native build, sampled **48 real rows** (768 query heads; eight rows at
layers 0/5/9 of each 32K/196K +4096 append). The observer reads pre-inverse-FWHT
attention outputs and only the selected cells' actual Q4 bytes. IDs, W2, finish and
SAVE matched the uninstrumented control at each depth. Maximum per-row relative RMS
vs FP64 attention of the original packed inputs: **0.02175%**. Against an independent
rank-64 softmax with FP16 operands and rounded probabilities: **0.00144%**. Only
**6/196,896** (rank, KV head) entries had zero FP16 probability on all eight heads in
that proxy; do not build a zero-probability V skip for these loads. This is not a GPU
flag counter or a comparison to unquantized model weights. Receipts:
`native-u1-real-rows-v{1,2}` (`v2/combined.json`, `v2/oracle.json`). The first run's
196K request exceeded 200K and was refused before execution; the guarded continuation
uses the control's 16-output budget, not a smaller context.

We also ran the U1-off fallback on **the same Q, ranks and physical Q4 values**.
The device traces show 24 `attn_chunk_x8_kernel<true>` launches with U1 off and
24 `attn_prefill_q4_wmma_kernel` with it on; each trace separately contains 54
runtime copies. The on arm reproduced all 48 original rows bit for bit. Against
FP64 on the stored operands, median / p95 / worst head-relative L2 was
**0.0000136 / 0.0000248 / 0.0000429%** for X8 versus **0.01039 / 0.02398 /
0.04428%** for U1. X8 was closer on all 768 heads. This distinguishes the two
operators on fixed inputs; it does not identify which step caused the 64K task
failure. `u1-real-fallback-v2/report.json` (`5d9b8933…`), device guard `[]`.
The initial CPU report counted runtime copies as unexpected attention launches;
only the report parser was corrected, not the trace, kernels or outputs.

On synthetic inputs (guarded same-ELF HIP event comparisons), register-held QK
matched U1 bitwise but was 4.5–4.7% slower on sparse 196K/T512 and T2048. A K-only
compute image including prep also lost at 196K/T4096 (103.41 → 105.20 ms); K+V was
near flat at 102.61 ms. **INT8 QK only**, with unchanged FP16 PV, is a different
arithmetic: at 32,768 cells, 256 queries and width 2,051, it took 6.865 → 6.120 ms
including query quantization. It passed the synthetic FP64, poison and same-policy
split/permutation checks. That screen alone did not price real model operands. Receipts: `u1-qreg-hostfix-v1`, `u1-pageimage-{qual,price}-v1`,
`u1-int8qk-{qual,price}-v1` guard logs.

**INT8 QK on real operands.** The independent CPU proxy on all 48 original rows
(768 query heads at 32K and 196K) had median / p95 / max per-head relative L2 error
**0.140% / 0.330% / 0.864%** vs ideal attention. Incumbent vs ideal max was **0.0443%**.
On the 196K GPU replay, stock reproduced all 24 captured rows bit-for-bit. The integer
kernel's worst head was **0.783%** from ideal and **0.00105%** from its own independent
proxy. Repeating eight real rows per layer to make a 256-row workload at width 2,051
gave **5.711 → 4.536**, **5.514 → 4.385**, **5.368 → 4.254 ms** (L0/5/9) including
Q quantization. These reuse the same selected physical cells many times; they do not
measure a natural 256-row batch, 196K append PP or task quality. Proceed to isolated
integration, not deployment. Receipts: `agentops-k123-qual-20261210/u1-real-int8qk-operator-v1/`
(`cpu.json`, `gpu.json`, `guard-{parity,repeated-locality}`; both guards `[]`).

At **32K**, the same device objects also reproduced all 24 stock rows bit-for-bit.
Integer max per-head relative L2 was **0.864%** vs ideal and **0.00108%** vs the
integer proxy. At 256 locality-repeated rows, L0/5/9 took **5.481 → 4.301,
5.353 → 4.236, 5.394 → 4.271 ms**. This completes the two operator captures, not
E2E pricing of numeric guards or fallback. `u1-real-int8qk-operator-32k-v1`, guard `[]`.

**Integrated one-digit QK and a higher-precision alternative (Dec 11).** The
private `f9e6e0f1` worker uses the absolute depth of each query, not the end of
its panel. A device fixture exercised a full 4096-row panel vs splits, numeric
retry to stock for invalid Q or KV, and mapped future poison. On all 48 original
rows, integrated stock reproduced the captured model outputs and integrated IU8
reproduced the paid one-digit outputs bit-for-bit. No numeric retries on those
rows; maximum per-head relative L2 vs the independent integer proxy was
1.076e−5. This checks the operator, not its cost on a real model append.

A different QK policy uses WMMA rows 8–15 for a second signed query digit of
**the same head**. Join the integer dots before scaling; keep rank order, FP32
softmax and the original PV. Per-head relative L2 vs FP64 on the 768 real heads:

| QK arm | Median | p95 | Worst |
|---|---:|---:|---:|
| Original FP16 (device) | 0.010390% | 0.023983% | 0.044275% |
| One signed byte (device) | 0.14021% | 0.32984% | 0.86411% |
| Two signed digits (**CPU proxy**) | 0.005452% | 0.013580% | 0.020085% |
| Two signed digits (device) | **0.005470%** | **0.013413%** | **0.020080%** |

On the three-arm GPU replay, stock reproduced all 48 original operator outputs
and the one-digit arm reproduced all 48 earlier device outputs. The two-digit arm
needed no numeric retry and differed from its own CPU proxy by at most 1.044e−5
relative head L2. This clears the numerical gate for timing with distinct ranked
queries; it is not itself a speedup, a task result or a selector change. Device
receipts: `qk2-real-operator-v1/{report.json,two-digit.json}`, guard `[]`. Earlier receipts:
`int8qk-v2b-retry`, `int8qk-v2-real-reconcile/report.json` (both GPU guards `[]`),
`u1-splitdigit-cpu-price-v1/report.json` (`3b1c25eb…`).

**Integrated one-byte QK at depth (not the two-digit operator).** Same `f9e6e0f1…`
worker, qprep and BF16 routed down, integer QK off/on in ABBA. Both arms restored
their own parents. PP below excludes the RESTORE. Same 780M low-power profile,
physical 200K Q4 KV, native W2. These are replayed prompts, not graded tool turns.

| Restored depth | +34 | +512 sampled | +2048 | +4096 |
|---|---:|---:|---:|---:|
| 32K, off → on (tok/s) | 135.6 → 134.2 | 476.1 → 489.4 | 627.5 → 648.4 | 659.3 → 682.1 |
| 196K, off → on (tok/s) | 131.4 → 132.8 | 446.5 → 455.7 | 573.9 → 589.0 | 608.6 → 628.2 |

At 196K/+4096 the attention phase took **855/851 → 688/685 ms** and the whole
append **6762/6698 → 6527/6513 ms**. At 32K/+4096 attention took 866/859 →
699/690 ms. Cold6144 below the depth gate also varied (682.7 → 702.0 tok/s)
with identical output and state body: do **not** credit that difference to integer
arithmetic, or the entire wall difference at depth to the kernel.

Within each policy the IDs, W2 counts, finish and all four checked SAVE states
repeated; off reproduced the prior qprep control, and both cross-key RESTOREs
were rejected without changing state. Across policies both +4096 sequences
matched. First differing ID (zero-based): 32K/+34 **10**, sampled512 **0**,
+2048 **0**; 196K/sampled512 **3**. The others matched. This includes parent
state effects. No grade or TTCC, no rollout; price the distinct two-digit policy
separately. `rowdepth-int8qk-qual-v1/report.json` (`c1bafbe0…`), guard `[]`.

**One-byte QK on real archive tool turns.** Same `f9e6e0f1` ELF and frontend
`e5109b54`, separate saved parents, high effort, 130 s deadline. A is FP16 QK;
B changes only QK to one signed byte at depth. C7 is the historical control on
the same ingress, not a simultaneous timing arm. Seconds to correct completion,
including explicit RESTORE (not including initial archive construction):

| Retained archive / returned source lines | Seed | C7 | A | B |
|---|---:|---:|---:|---:|
| 65,536 / 12 | 0 | 17.33 | 18.34 | 112.73 |
| 65,536 / 12 | 42 | 18.12 | wrong tool behavior; no result | 110.01 |
| 193,000 / 160 | 0 | 28.61 | 19.37 | 18.97 |
| 193,000 / 160 | 42 | 29.61 | 28.84 | 24.39 |

B solved 4/4, A 3/4, historical C7 4/4. The two 64K B cases share one
warm parent, not two independent cache failures. Both RESTOREs succeeded at
65,768 tokens. The next query matched only the first 65,733 IDs; the worker
had no rewind mark or parked match, read all 65,841 query IDs and spent
99.49/99.09 s in prefill. The warm assistant had empty visible content in B,
versus `OK` in A. The subsequent **tool result** was warm in both B cases:
241 fresh IDs in 666/663 ms. At 193K B reused 193,239 on the query and read
3,487 fresh on each return in 6.26/6.03 s (A: 6.36/6.30 s). These are request
and worker metrics, not proof of identical native suffixes or parent states.
Do not promote B on pass count or append PP alone; do not bypass the token
match on restore. One reused dev family, no release noninferiority claim.
`rowdepth-one-byte-archive-dev-v1/{paired.json,frontiers.json}` (paired SHA
`8fd9dbad…`), guard `[]`.

Offline reconstruction on the laptop replayed the hash-matched 64K public query
through the pinned frontend, including its JSON wire key order. The stock render
extended A's entire 65,779-ID SAVE. In B it filtered the historical assistant
turn with empty visible content; first mismatch at ID 65,733 (saved 74455,
rendered 846), matching the live cache trace. `STRATA_KEEP_EMPTY_TURNS=1` alone
would **not** solve this: it extended the match to 65,765, still three IDs short
of the saved frontier. This last result is a CPU counterfactual, not a live hit.
`rowdepth-64k-parent-v2/result.json`.

**Can a worker safely rewind to an earlier shared prefix?** On gfx1103 a
private C7 build saved the trunk and NextN running state after a real 2,048-row
prefill chunk, at token 2,051. This text-only test used a three-token live
prefix, cap 2,048, parking off and an open four-cell pool. It added no prefill
split. Capture used 66,222,136 bytes and took 94 ms; writing an ordinary v2
file at the cut for comparison took another 539 ms. Neither number is a 64K
measurement. Capturing did not change the parent's IDs, W2 or state hashes.

After the parent grew, the sibling resumed at 2,051 and read 39 tokens. Its
12 output IDs, W2 (5/5), finish and committed state matched a separate restore
of that v2 file. Changing the last ID **before** the mark instead forced a
read from zero. On an immediate STOP at rewind there was no emitted token or
W2 offer, and SAVE matched the oracle over the committed trunk, NextN and K/V
(including the open pool). The first harness incorrectly required DONE `read=0`:
this path reported one pending prompt ID. The corrected test proves the frontier
from SAVE, not that counter; same ELF `3cacb3bb…`. Mark retained in RAM only:
restoring a full tip still drops it. This is not a fix for the two-digit 64K
archive miss. Receipt `c7-mark-cut-tiny-v3/results.json` (`b260b759…`), guard `[]`.

**Price of the second signed Q digit.** Used all 4,095 distinct captured L9 rank
rows at each depth, synthetic Q/K/V with identity page mapping, six timed legs
per arm. Median GPU milliseconds, stock FP16 / one-byte / two-digit: **81.30 /
65.11 / 74.35** at 196K and **80.02 / 64.18 / 73.40** at 32K. All arms used
the authenticated device objects; a host-only relink first repeated the separate
48-real-row oracle. The second digit improved that oracle and was faster than
FP16 on these ranks, but cost about 9 ms over one byte. Not full-engine PP or
any evidence that it fixes the archive miss. Receipts `qk2-ranked-real48-v2/`
and `qk2-ranked-l9-v1/raw-price.json` (`f17115c5…`), both guards `[]`.

**Integrated two-digit QK, explicit RESTORE.** On gfx1103, the private qprep
ELF `018223df…` linked the measured two-digit device object. The ABI replay
matched all six stock/candidate output hashes (48 real rows, 768 query heads,
no numeric retries). A separate nine-job serving ABBA on this same ELF changed
only the QK policy, keeping the certified selector unchanged. Each policy used
its own parents. PP in fresh tokens/s, FP16 off → two-digit on:

| Retained tokens | +34 | +512 sampled | +2,048 | +4,096 |
|---:|---:|---:|---:|---:|
| 32,680 | 136.9 → 138.3 | 481.1 → 458.0 | 634.1 → 642.3 | 666.0 → 674.1 |
| 195,584 | 131.8 → 132.7 | 450.4 → 456.1 | 578.3 → 587.4 | 614.3 → 622.9 |

Deep +4,096 attention took 851/850 → 780/780 ms. The two candidate prefill
times for 32K sampled +512 were 1,057 and 1,179 ms; retain both. The below-depth
cold control had identical IDs and SAVE body (680.9 → 672.9 PP, no QK gain
attributable). Both repeats matched IDs, W2 and finish within each policy on
all nine jobs, including four checked SAVE states; both cross-policy restores
were refused without changing the prior state. First cross-policy ID differences:
32K +34 at index 13, deep sampled +512 at 4, deep +2,048 and +4,096 at 0.
These are native worker continuations, not measured tool TTCC or task grades.
Receipts: `qk2-integrated-real48-v2/abi.json` (`de9febe3…`) and
`qk2-rowdepth-serve-abba-v1/report.json` (`9d5d63a4…`), both guards `[]`.

**Two-digit QK on real archive tool turns:** same `018223df…` ELF off/on, each
with its own saved parents; frontend `e5109b54`, high effort, same four dev
cases and historical C7 control as the one-byte test. Seconds to correct
completion including explicit RESTORE (not initial parent construction):

| Archive / returned lines | Seed | C7 | FP16 | Two-digit |
|---|---:|---:|---:|---:|
| 65,536 / 12 | 0 | 17.33 | 18.30 | 114.62 |
| 65,536 / 12 | 42 | 18.12 | failed before tool return | 117.96 |
| 193,000 / 160 | 0 | 28.61 | 19.65 | 26.67 |
| 193,000 / 160 | 42 | 29.61 | 28.42 | wrong evidence |

Both two-digit 64K queries restored 65,768 tokens but reused **zero** and read
65,841 in 102.62/99.20 s. Their subsequent warm +241 tool returns took just
669/658 ms. At 193K both queries reused 193,239; +3,487 took 6.33/6.26 s.
Seed 42 got the file, symbol and value right but not the required evidence;
its 29.92 s elapsed time is **not** TTCC. The policy trades one failure for
another (3/4 each vs historical C7 4/4). Do not roll it out: the real-operand
accuracy and +4,096 PP improvements did not fix the cold query or establish
better task completion. This is one reused dev family, not a release sample.
Receipt `qk2-two-digit-archive-dev-v1/paired.json` (`e8b86d0d…`), guard `[]`.

**The 64K miss also happens without RESTORE.** Replayed two-digit seed 0
on the same gfx1103 worker build, with the original warm and query HTTP
bodies. The live parent saved byte-for-byte identically to the historical
65,768-token file. With no RESTORE in between, the incoming query matched
65,733 IDs. The live mark was at 65,735, already past the first changed ID;
parking the tip didn't make it reusable. The query still read all 65,841
IDs (98.21 s prefill), then the +241 tool append reused 66,172 (668 ms
prefill). The task passed in 108.55 s, excluding warm construction. This
rules out loss of the current RAM mark on RESTORE as a sufficient
explanation. Do not bypass the exact-prefix check. Test a new ordinary
v2 snapshot at a genuinely shared, already scheduled cut before changing
production behavior. `qk2-role-resident-control-v1-result/report.json`
(`72ccfb6e…`), raw GEN/DONE, worker trace, guard `[]`.

**Restore at a known common cut instead of the tip.** On the same low-power
780M, a private build saved an ordinary v2 at 65,536, the end of the existing
`[61,440, 65,536)` chunk. It added no prefill split or verify window. The
original 65,736-ID warm request, generated IDs and STOP writes matched, and the
65,768-token parent SAVE was byte-identical to both earlier runs. Restored the
earlier file explicitly, then replayed the same 65,841-ID query wire. The exact
prefix check kept **65,536** and filled **305**, not 65,841. Query prefill fell
from **98.21 s** (no-RESTORE miss) to **0.745 s**. All 332 query output IDs and
its STOP write matched; the verified +241 tool return took 0.661 s prefill.
The task passed file, symbol, value and evidence: **11.91 s TTCC** including
0.945 s RESTORE, vs **108.55 s** without RESTORE and **114.62 s** restoring
the late tip. Writing the separate 573,993,884-byte file during warm-up cost
0.856 s, outside TTCC. This is one dev trajectory with an explicitly chosen
branch point, not an automatic cache hit or a production file-format change.
Don't guess a match from the saved length. Preserve exact IDs, model policy
and complete trunk/NextN state at the earlier cut. Next price a bounded resident
copy there alongside the current last-turn mark, without losing either on normal
continuations. `qk2-role-disk-cut-v2-result/report.json` (`eb4054c2…`),
`query-native.json` (`a4d4ad1c…`), guard `[]`; deployed C7 was restarted unchanged.

**The earlier cut also works without disk RESTORE.** On the same 780M and dev
trajectory, a separate one-shot resident copy captured 66,476,076 bytes of
trunk/NextN state in 77.2 ms at the same existing cut. It kept the late turn
mark until normal invalidation. The exact prefix check selected the earlier
mark and native rewind took 17.6 ms. Original warm GEN/IDs/STOP and full tip
SAVE matched; the same query reused **65,536 +305 fresh**, its 332 IDs and STOP
matched, and the verified +241 tool append and task grade passed. Correct
completion was **17.20 s without explicit RESTORE** vs **108.55 s** for the
resident miss. This run was slower than the explicit earlier-v2 branch: its
query reported 6.915 s prefill while the 304-row GPU timeline was 0.761 s
(v2: 0.745 s and 0.725 s). The existing trace does not attribute that gap;
it is not established rewind overhead or a head-to-head price. Reconcile
request timing before choosing between strategies. This fixture-only mark is
not a general retention policy; still verify exact-prefix rejection, rollback,
parking/isolation, near-cap headroom, and recovery across disk RESTORE if
proposed. `qk2-role-resident-cut-v1-result/report.json` (`0d812806…`), guard `[]`;
production C7 unchanged.

**A request-level trace locates most of the delay outside the rewind copy.**
Replayed only the same resident branch on `phoenix-nxm`, replacing a host
translation unit to add timestamps and leaving the GPU objects alone. The warm
full SAVE, native warm/query/tool wires, emitted IDs and STOP counts matched;
65,536 tokens were reused, the +241 return was verified, and the task passed.
Query prefill took **13.288 s** and TTCC **23.38 s**. From native request entry
through state mount took **10.180 s**, including only **16.344 ms** in the
rewind scope itself. The actual 304-row prompt pass took **3.096 s** (GPU event
timeline **3.090 s**, versus 0.761 s in the preceding run); lend and draft
context took less than 1 ms combined. The event timeline includes waits and
cannot attribute the longer pass to GDN arithmetic. The next discriminator is
to split the mount interval at the existing commit wait, match/park decisions,
rewind entry and exit, and to record worker CPU time, fault counts and I/O in
that same request. No resident-vs-disk speed claim or cache-policy cutover.
`qk2-role-resident-timing-v1-result/report.json` (`41d83bd4…`), guard `[]`;
production C7 restarted unchanged.

**The folded-commit fence dominated the mount on a second traced replay.**
On the same low-power 780M, the warm full SAVE, native warm/query/tool wires,
IDs and STOP writes again matched. The query reused 65,536 tokens and read
305; the +241 tool return and all four grade checks passed. Query prefill was
**1.640 s**, including **0.594 s** to mount and **1.034 s** in the 304-row prompt
pass (1.027 s GPU event timeline). Of the mount, **0.580 s** elapsed inside the
request-entry `ver.wait_commit` with folded GDN enabled, vs **13.7 ms** for the
rewind scope including buffer release. Matching and the generic park path
combined took less than 1 ms. The worker thread accumulated 0.558 s of CPU
inside the fence with no increase in its page faults or block I/O; this does
not distinguish a HIP busy wait from GPU execution, or identify the cause of
the earlier 10.180 s mount. Correct TTCC was **11.77 s** without explicit
RESTORE, numerically close to 11.91 s for the separate earlier-v2 run. The three
resident runs span **11.77–23.38 s**; do not rank RAM and disk using those
unpaired measurements. A successful GEN and an intervening SAVE already call
`wait_commit`; check whether the repeated folded flush is empty before trying
to elide work. Keep the existing asynchronous-commit safety fence for dirty or
unknown state. `qk2-role-resident-timing-v2-result/report.json` (`c7ce9eb3…`),
worker phase trace, guard `[]`; C7 with the streaming reader restarted unchanged.

**A bounded near-tail companion removes the known 64K miss without an exact-cut
hint.** The private two-digit worker `c30b37a6…` kept one extra recurrent/NextN
checkpoint at an existing near-tail panel boundary. It did not add a cut, change
the prompt, write a new snapshot format, or prefer this companion over a normal
live/turn/park match. On the same seed-0 archive request, it retained **65,536**
IDs, read **305** fresh, and passed the tool grade in **14.34 s** TTCC without
RESTORE (resident miss: **108.55 s**, **65,841** fresh; separate earlier-v2
restore: **11.91 s**). The subsequent result was warm (**66,172 +241**).
The complete warm SAVE matched the historical parent. The raw warm/query/tool
GENs, emitted IDs and STOP writes matched the earlier-v2 intervention; the
query/tool committed SAVE bytes were not compared in this run. Query PP took
**3.86 s**; extra capture took **1.989 s** at warm-up, compared with **77 ms**
in a separate fixed-cut run, and rewind took **18.6 ms**. Keep the warm-up cost
separate and do not infer a RAM-vs-disk win or a general benefit for cold
requests. `qk2-near-tail-v2-result/report.json` (`c78413b4…`), guard `[]`;
production restored. No cutover.

**A rejected GEN now expires the private companion.** Independent review found
an early validation return could bypass invalidation. In `79c302c8…`, each
GEN invalidates the companion on exit unless it completes with sealed state.
The authentic positive replay again retained **65,536 +305**, matched the full
warm SAVE and the earlier intervention's GEN/IDs/STOP, and passed in **14.04 s**
(3.94 s query PP, **77.1 ms** capture, **15.5 ms** rewind). That repeat did
not reproduce the v2 capture outlier; its cause is unknown. A separate direct
wire test first verified the authentic warm SAVE. `GEN 0` returned a validation
error and the full SAVE remained identical. The next probe shared 65,537 IDs,
but reused zero after the companion expired; STOP cancelled the probe before
any decode. The frontend also writes STOP on successfully drained turns;
keep it distinct from cancellation.
Receipts: `qk2-near-tail-v3-result/report.json` (`4f1c4744…`) and
`qk2-near-tail-lifecycle-v1-rejected-result/report.json` (`27b0b524…`), both
guards `[]`, production restored. Still a private mixed-policy dev result.

**The same private v3 passed before-mark rejection, unpark, and STOP/retry.**
After the authenticated warm SAVE, a probe changed the last token before
M=65,536. The exact LCP was **65,535**, the companion was dropped, and the
probe reused zero before cancellation. An independent return unparked all
65,768 tokens and reproduced the original entire SAVE. In a separate worker
an exact probe reused M and was cancelled after the valid rewind, with no
emitted IDs or W2 offers. Its committed trunk/NextN body at M matched the
ordinary-v2 oracle (not dormant KV bytes or mark metadata). The original
query then appended **305** fresh at M without a second rewind and matched
all reference IDs, finish and W2 (**157/174**) from the ordinary-v2 replay.
`qk2-near-tail-lifecycle-v1-{before-M,stop-retry}-result/report.json`
(`081dbc68…`, `ac447dcd…`), both guards `[]`, deployed C7 active afterward.
This covers the tested in-memory lifecycle; it does not persist the companion
through RESTORE, establish a general admission policy, or qualify mixed inference.

**Skipping a known-empty folded flush preserves the exact C7 lifecycle.** A
same-ELF 196K sampled ABBA on the 780M skipped only the empty GDN fold launch.
A successful full fence certifies the ring empty; every attempted saved-W2
commit invalidates that certificate before launch. The stream and event fences
remain. Both empty and dirty paths fired. All 16 full files and the IDs/W2
matched the deployed-reader control, including STOP/retry and park/unpark.
Median measured empty wait fell from **0.152 to 0.010 ms** (22 waits per arm).
The following short GEN took **296.9–298.1 vs 288.5–294.0 ms TTFT**. This is a
small lifecycle measurement, not a paired live TTCC result or an explanation
of the 580 ms qk2 wait above. Do not book the old qk2 wait as saved time or
change production based on this run. `c7-fold-fence-price-v1-result/report.json`
(`a686b38a…`), guard `[]`; the deployed C7 reader resumed unchanged.

**Compensating the two FP16 roundings did not meet the GPU screening threshold.**
Used the otherwise duplicate eight head rows for a second, scaled half of the same
query and probability, without changing rank order. On the 48 captured rows, the
CPU rank-64 proxy's median / p95 / max per-head relative L2 vs ideal fell from
**0.01041 / 0.02405 / 0.04442%** to **0.00761 / 0.02083 / 0.04051%**. The p95
improved by 13.4%, below the predeclared 15% minimum. Even exact Q and P with
half-rounded K/V gave p95 **0.02083%** on these heads. Do not spend GPU time on
this variant under the same criterion. This does not identify why a live tool call
changed or price integer QK. `u1-compensated-cpu-price-v1/report.json`.

**Moving V scale into split probabilities did not clear the frozen screen.**
On the same 48 retained operand rows (768 heads), with each QK held fixed, the
CPU rank-64 proxy splits FP32 `P*d` across the unused same-head WMMA rows and
uses exact signed V nibbles. PV-only p95 relative error falls from **0.01300 →
0.000097%** with FP16 QK and **0.01341 → 0.000094%** with two-digit QK. Against
full FP64 on the stored operands, p95 changes **0.02405 → 0.02081%** and
**0.01358 → 0.00128%**, respectively. The FP16-QK arm misses the predeclared
15% full-reference hurdle (13.47%). Keep both results; do not lower the gate,
turn numbers into a quality claim or GPU-time this accuracy variant.
`u1-pv-scale-on-p-cpu-v1/report.json` (`1bcc61c0…`); no GPU work.

**Four-column sequential GDN** (separate arithmetic). With FP32 recurrent state
and the same B2 output norm, `quad4c` beat `vopd_perm` in seven ABBA quartets:
12.569 → 11.894 ms at T4097 and 3.795 → 3.538 ms at T1025 (paired 1.057× / 1.073×).
The short run had clock ramp across quartets. FP64 and canary checks passed and each
arm reproduced across the tested split; the two arms' FP32 states are **not**
bit-identical on general inputs.
`native-gdn-quad4c-{oracle-v1,b2-4097-v1,b2-1025-v1}` guard logs.

The same-ELF 32K screen (`13da4544…`) used separately prepared own-policy roots
(B preparation 59.7 s) and +4,096 fresh, of which 4,095 entered batched prefill.
GDN recurrence fell from **404/390 to 367/369 ms**; aggregate **611.2 → 642.4 PP**
and TTFT savings of **200/35 ms** include unrelated GDN-out/PLE/combine movement.
Do not credit the full wall difference to recurrence. TG fell from **36.58/36.55
to 22.62/29.82**. Each policy repeated its 32 IDs and 15/15 W2 counts, with
cross-policy divergence at index 0. Minimum free VRAM was 2,427.9 MiB. Keep the
private arithmetic and receipt, but do not pay for a separate deep root ladder
for this isolated 21–37 ms phase win. No cutover or quality conclusion.
`agentops-k123-qual-20261210/quad4c-native-32k-screen-v3/report.json`
(`d9574134…`, guard `[]`).

### How much exact QSA rescoring can a two-sided interval avoid?

Keep the original split-IU8 collect, sample bound, tie order and fallback. Count
cells, not just blocks, in the lower/upper endpoint histograms; exact-score records
whose intervals still intersect the cutoff. The CPU screen matched full FP32 ordered
IDs on 32 contiguous queries per tape (L0/5/9 at both depths); no CAP fallbacks in
these 192 rows. At 196K the mean exact-score counts for stock → interval were
**2,034 → 979**, **3,034 → 1,713**, and **2,493 → 1,187**. At 32K they were
**1,806 → 715**, **2,218 → 1,321**, and **2,490 → 1,140**. Bottom clipping,
upper saturation, ties and tail weights 1–3 passed the hand fixtures.

These are visits, not GPU times. Using the historical 144.3 ms rescore and unique
pooled keys per 16-query group gives only **52/50/57 ms gross** at 196K before
histogram, endpoint packing or wave imbalance. Keep this separate from the scan
itself and from the provisional FP16 certificate. `qsa-interval-price-v2`, six
original R2 captures; no selector or certified contract change.

**Device result.** On the 780M, the complete selector was faster on all six original
tapes. Same ELF, 128 queries, eight repetitions per leg of ABBA and BAAB. Each
entry is the mean in milliseconds, stock → interval, including collection, pruning,
rescoring and any fallback:

| Capture | L0 | L5 | L9 |
|---|---:|---:|---:|
| 32K | 1.020 → 0.944 | 1.199 → 1.113 | 1.222 → 1.117 |
| 196K | 3.299 → 3.118 | 3.967 → 3.675 | 3.199 → 3.007 |

All 768 real ordered lists matched the reference. At 196K/L5 both arms sent the
same one of 128 rows to FP32 fallback. Random, equal-score, zero, excessive lower
bound, flat and poisoned fixtures also matched. This pays for the histogram and
remaining sparse work, **not** a model append. Test the integrated selector without
changing attention precision or the target head. `qsa-interval-device-v1/report.json`
and its guard log, `[]`.

**Integrated append on the 780M.** On native qprep `2e66f676`, compare only
interval pruning off/on, same ELF and physical 200K cache. Across 32K and 196K,
all **10,220** ordered lists and step tuples (511 rows × 10 layers per depth)
matched the original qprep, its full FP32 scorer, and the same-ELF off arm.
Independently built parent bodies and checked output SAVE payloads matched; each
worker rejected the other's key without changing the state it could save. All
eight ABBA jobs matched the pinned generated IDs, W2 counts and finish.

| Restored prefix | +34 PP, off → on | +512 sampled PP | +2048 PP | +4096 PP |
|---|---:|---:|---:|---:|
| 32K | 97.1 → 97.2 | 441.1 → 432.6 | 636.4 → 640.9 | 677.7 → 678.9 |
| 196K | 131.9 → 132.2 | 448.4 → 452.0 | 577.0 → 587.2 | **614.9 → 625.7** |

At 196K/+4096 the selector took **1053/1053 → 957/960 ms**. Favor deep,
large appends; the 32K/+512 pair got slower. These are explicit restored
prefills, not live tool TTCC or C7 deployment evidence. Receipt:
`qprep-certified-interval-ordered-v1/{report.json,recipe.json}`; guard `[]`.

**Transfer to deployed C7: correctness before timing.** The 780M trace of the
original C7 binary at 196K/+2048 recorded 160 split-IU8 sample launches, 160
collect launches, and 345 each for exact rescore and refine. A separate C7 build
(`e8a5ad68`, without native mixed prefill) enabled interval pruning only for deep,
large appends. Five controls — deployed C7, rebuilt C7, the new binary off/on,
and the full FP32 selector — matched on **133,060 ordered valid lists and step
tuples per arm** across ten layers. These were restored 32K and 196K parents,
each with +512 sampled and +2048/+4096 greedy. The interval kernel ran only at
196K/+2048 and +4096. Generated IDs, W2 counts, finish and cached/fresh counts
matched the recorded C7 continuations. At both depths, the +4096 SAVE bodies
matched across deployed, rebuilt, off and on. Both cross-key restores were
rejected; saving and continuing from the original state still worked.
This verifies dispatch and parity, not a C7 speedup or a tool-task result.
Receipts: `c7-interval-authentic-c7-trace-v1/witness.json` and
`c7-deep-interval-carrier-parity-v1/parity.json`; both guards `[]`.

**C7 timing: keep the deployed selector.** Mirrored ABC/CBA on the same laptop,
without the ordered-list dump: A = deployed C7, B/C = the same new ELF off/on.
PP is fresh tokens divided by mean prefill wall time. Disk restore is separate.

| Restored append | A (tok/s) | B (tok/s) | C (tok/s) | C minus B selector time, first / second half |
|---|---:|---:|---:|---:|
| 196K + 512 sampled (not issued) | 375.6 | 374.7 | 374.2 | 0 / 0 ms |
| 196K + 2048 | 452.7 | 452.7 | 448.2 | −48 / −48 ms |
| 196K + 4096 | 475.0 | 464.2 | 476.7 | −77 / −72 ms |

The selector itself won in both halves. At +2048, however, **prefill wall time**
changed by +133.0 / −42.5 ms versus off. At +4096 the on arm beat deployed C7
by only 8.6 / 50.9 ms. Negative controls also varied without a launch: the
32K/+512 sampled on arm took 1221.8 / 1676.0 ms versus off 1225.0 / 1225.8.
Do not attribute that outlier or the 32K swings to the interval kernel. The
predeclared wall-speed gate at **both** deep widths failed. No C7 cutover or
follow-on lifecycle run for this build; no live tool TTCC measured. Generated
IDs and W2 still matched. Receipt: `c7-deep-interval-price-v1/report.json` and
per-process `raw.json`; guard `[]`.

### Mid-dot selector rejection — no skip opportunity

Tried an offline upper bound after two of the four K32 groups of the certified
scan. It grants the first two dot products in FP64 on the original operands
and bounds both missing groups by their per-head Cauchy–Schwarz radii. To save
WMMA work, every visible pair in a 16-query by 16-key tile would have to reject.
On the six retained real R2 128-query tapes (32K and 196K, layers 0/5/9), none
of the six group splits rejected even one visible pair against the original
sample floor. Even granting a free cutoff constructed from full FP64 score
upper endpoints, no tile could skip. The best free issue saving was **0%**,
versus the predeclared **25%** gate at 196K. Stop before HIP; this specific
partial-dot bound does not justify another implementation. CPU only on
`phoenix-nxm`, `qsa-half-stage-screen-v1-result/raw.jsonl` (`589f0006…`), no
selector output or service change.

**Rejecting a whole physical K16 selector tile before scanning did not pay even
with free bounds.** On all six original 128-query R2 captures (32K and 196K,
L0/5/9), FP64 centroid-radius, coordinate-box and fixed H128-box summaries
all cut **zero** stock scan waves at the reconstructed sample cutoff. Even
bounds scored only against the exact target (without the extra requirement of
preserving the incumbent's candidate admissions) cut zero. The CPU proxy is
not a reproduction of device `L` at rounding ties; with zero ideal savings it
misses the 25% screening gate before any summary/WMMA construction cost.
`r2-qsa-physical-tile-cpu-result/price.jsonl` (`7023c582…`); no HIP variant.

### Paying for rank-band sharing in sparse QK

On the actual layer-9 196K/+4096 selection (4,095 query rows), two queries can share
keys over four rank-64 blocks without sharing softmax or PV: scatter scores back to
each query's original ranks. K16 panels per KV head fell from **528,255 to 383,210**.
The paid QK plus original-rank stores nevertheless rose from **29.32 to 31.74 ms**
(12 legs per arm, synthetic Q/KV, gfx1103). Parity passed for natural and reverse
pairs, invalid/future IDs, poisoned V and canaries. Keep U1: the count saving alone
does not pay for the union and rank placement. Not a complete-attention or E2E timing.
Receipt: `agentops-k123-qual-20261210/native-u1-band256-v1/{L9-parity.log,L9-price.log,isa.tsv}`;
guard `[]`.

### Integrated QSA query preparation — exact on the measured tapes

Guarded gfx1103 ABBA on `6d6c5ba1…`: native Q6 K128 producer, VOPD, and
large BF16 routed staging in both arms. Only W1 Q preparation changes.
The deployed analytic RoPE/FWHT mode (witness `mode=2`) was active in both
candidate workers. Admission uses GPU-prefill rows: +1792 fresh gives
1791 GPU rows (not admitted); +1793 gives 1792 (admitted).

| Fixed tape | QSA projection, off → on (two legs, ms) | Prefill wall, off → on (two legs, ms) |
|---|---:|---:|
| 32K/+2048 | 263/261 → 232/232 | 3121/3091 → 3090/3077 |
| 32K/+4096 | 525/525 → 468/468 | 6496/6207 → 6197/6194 |
| 196K/+2048 | 259/258 → 230/229 | 3465/3447 → 3439/3434 |
| 196K/+4096 | 521/515 → 460/462 | 6958/6782 → 6740/6751 |

QSA projection consistently saves about **29–58 ms**. End-to-end means at
+4096 are **644.9 → 661.2 PP** at 32K and **596.2 → 607.2 PP** at 196K;
these include a slower off leg at both depths. Compare the faster off
legs as well: about **10–13 ms** and **32–42 ms** saved, respectively.
Cold timing was noisy (other phases changed too); do not infer a 56 PP
cold improvement. +34/+512 are below admission and do not show a win.
The 32K edit tape is also below admission; one on leg was slow (1044 vs
854–860 ms across the other legs) without a corresponding QSA change.

All **592 generated IDs** per arm across the 17 jobs matched, including
sampled requests; W2 counts and finishes agreed. Four output SAVE bodies
and both independently prepared warm-prefix bodies matched. The on/off
session keys differ; both rejected the other key without altering state.
The flag-off 32K/+2048 check also matched the earlier native build's IDs,
W2, finish and admitted counts. This demonstrates a bounded phase gain,
not global rechunking invariance, live TTCC, or release eligibility.
Receipts: `agentops-k123-qual-20261210/qprep-native-long-bf16-v1{-guard}`
(`report.json`, lane dispatch and rejection receipts); guard stop reasons
empty. The pinned real HTTP comparison still uses `c0d57332…` to avoid
changing the recipe used in the earlier quality comparison.

With qprep **on** in the large-panel BF16 worker, cancellation during a
32K +8217 or +10240 read committed 8192 new IDs and emitted none. Retry
consumed just the remaining 25 or 2048 IDs. Each retry reproduced the
uninterrupted run's 48 generated IDs, W2 counts, finish and full SAVE hash.
At 196K +2048, stopping during greedy or sampled decode, retrying, then
parking and resuming after an unrelated request preserved the continuation
IDs and finish in both cases. Buffered implicit-on and streamed explicit-on
workers agreed at 32K; the exact-off worker still matched deployed C7 on the
checked tape. Cross-policy RESTORE was rejected. Receipt:
`agentops-k123-qual-20261210/qprep-lifecycle-bf16-v1/lifecycle.json`, guard
clean on gfx1103. These tests do not measure tool quality or TTCC.

### C7 transfer: Q preparation only

The private carrier `5de2b5fd…` transfers W1 after the original C7 Q
projection, without switching dense/routed arithmetic, the certified selector
or the W2 head. A selective relink used the clean C7 carrier and the paid W1
donor. The gfx1103 donor device code matched after normalizing the path-derived
HIP CUID and export table order; both dynamic hash tables resolved the exports.

Against the authentic C7 ELF `7c225332…`, carrier-off and carrier-on matched
all generated IDs, W2 counts, finish and committed SAVE bytes on the fixed
32K/+2048 and 195880/+4096 tapes. Carrier-on restored separately produced
own-key roots; both cross-key RESTOREs were rejected without changing live
state. Each ON job issued ten W1 kernels, at 2047/4095 rows, and kept the
stock certified selector and head in the trace. Native serve disables the
legacy role-marker cut, and W2 consumes the last prompt row. The first
parity scripts had a shutdown timeout or bad assertions; only the completed
v4 series is the parity receipt. It was profiled, not a speed measurement.
Receipts: `c7-qprep-relink-v2/receipt.json` and
`agentops-k123-qual-20261210/c7-qprep-c7-parity-v4-result/verified.json`
(`b08b5336…`), guard `[]`, production restored.

**Unprofiled same-ELF OFF/ON/ON/OFF, no cutover.** Each leg reproduced its
profiled control's IDs, W2, finish and exact prefix reuse. On the low-power
780M, 195880/+4096 gave **446.9 → 471.3 PP**; ON PP/TTFT was 772/894 ms and
176/177 ms lower in the two adjacent comparisons. The first pair read
12.06/10.08 GB from storage (OFF/ON); the second had zero major faults in
both legs and read 3.20/3.18 GB. At 32976/+2048, **484.6 → 434.6 PP**; ON PP
was 960 and 13 ms slower, and TTFT was 962 ms slower and 808 ms faster.
In the latter pair ON read 5.44 GB versus 2.26 GB and the OFF leg's TTFT
includes a 977 ms gap after PP. These are replay latencies, not isolated
kernel timings or time to correct task completion. Do not enable on the
mixed, I/O-sensitive wall results. Proven committed-state parity does not
establish a steady-state speedup; a future 196K-only qualification would
need comparable storage and same-day control on actual large tool returns.
`agentops-k123-qual-20261210/c7-qprep-c7-price-v1-result/report.json`
(`0f423c6a…`), guard `[]`, C7 reader restored.

### HC upmix: wave-local weights did not repay the gate exchange

Original Q6_K layer-0 attention and FFN `hc_*_up.weight`, real norm, seeded
inputs, identical four-image (and no-FP32-image) output masks. The gfx1103
resident-wave tile avoids LDS expansion of weights but writes a 32 KiB gate
tile, with changed token/dimension ownership and direct A traffic. All live
images, disabled stores and tested signed-zero/tail cases match. Paid FFN
T2047/T4095 (all images) **2.386 → 3.095 / 4.626 → 5.784 ms**; attention
T4095 **4.655 → 5.777 ms**. Omitting FP32 still loses; no integration. Do
not ascribe the extra time to occupancy alone without dynamic evidence.
Keep the existing FP16 upmix and FP32 residual bridge.
Receipt: `agentops-k123-qual-20261210/hc-resident-paid-v1-guard`.

### Device-side K3 route packing — not enough exposed work in the trace

The all-mapped paired path can reproduce the host order with a stable sort
of expert IDs and original flat slots. The shared expert does not need
those IDs, but the incumbent already runs it while the host groups routes.
On the pinned native BF16 ABBA, both B workers report **3 ms total host
grouping** (rounded) per 2047/4095-row pass at 32K–196K. The separate
post-chunk draft/progress bucket is **40/85 ms** in the second B worker;
that is not route grouping. The phase trace is not a full accounting of
submission bubbles, but it does not support a 50 ms routing opportunity.

The source-only stable-sort leaf is not built or timed. On the existing R2
196K counts, a bounded tile grid would add about **98–100K empty CTAs**
across gate/up and down over 40 layers. Do not spend a GPU lease here
without a measured missing submission gap or a different condition
(e.g. a short path where host wait is exposed) that changes the cost.
Trace: `agentops-k123-qual-20261210/native-long-qual-bf16-v1/{1-B,2-B}/worker.log`.

### Live tool-result accounting: keep the evidence levels separate

A guarded C7 pilot on the deployed frontend joined all five HTTP requests
with their frontend-selected GEN inputs and reported reuse/fresh counts:
**0/697, 787/358, 1280/293, 1701/17, 1745/87**. The final request stopped
normally. This checks correlation through the frontend and SSE receipts on a
short dev loop. It does not show that bytes were written to the worker pipe
or committed by the worker, and the extra instrumentation is not a timing
control. Receipt: `agentops-k123-qual-20261210/c7-span-pilot-v2/c7/frontier-joined.json`.

A separate live **synthetic** lookup binds the byte-exact result of an actual
typed read to the next HTTP body's opaque exchange and to the first GEN/DONE
on its owned native worker. C7 with the deployed reader and private `e5109b54`,
text-only on the 780M, reused **365** IDs and read **49** fresh. The entire
99-byte payload and its envelope were fresh (payload `[370,407)`). The join
failed closed unless the ingress digest, result/call identity, worker identity,
first GEN/DONE, fresh tape and SSE counts agreed. The six mock checks include
refusal controls. Only the private diagnostic disables answer-room splitting
so the first native cap equals the HTTP cap. This proves one short typed
admission, not general multi-result or release-bank coverage and not a PP/TTCC
comparison. `synthetic-first-gen-live-v2-result/{join.json,client.json,native.jsonl}`
(`join.json` `70f4da53…`), guard `[]`; production restored.

The same evidence chain now covers a **real 128K dev repair**, with the
normal high-effort and answer-room settings, on C7 with the deployed reader
and private `e5109b54`. The cold intake read 131,800 IDs. The first return
carried two actual results (5,739 and 602 bytes, including the red public
test). Its first native GEN retained **131,891** IDs and read **3,384**; both
ordered envelopes were entirely in that fresh slice. Later turns retained
135,405 / 135,851 / 136,056 and read 293 / 17 / 109. All five raw HTTP bodies
joined their owned first native GEN/DONE and SSE receipts, with no orphan
ingress or unverified tool return. The repair passed. This is one instrumented
dev trajectory, not paired TTCC or independent quality evidence; there was
only one GEN per request, so this run does not demonstrate a wrapped
multi-result turn. `repair-first-gen-live-v1-result/report.json`
(`1dabe3bf…`), guard `[]`; production restored.

The loaded-dev recorder is now verified on the live C7 reader with a separate
128K dev repair. The loaded case adds an immutable typed file and uses
status-only public tests. The original workspace failed the target checks on
turn 1; the repaired workspace passed on turn 5 and passed the independent
final checks. The cold intake exactly matched the pinned 131,897-ID root.
The designated read and red test returned 322 and 283 bytes; both complete
envelopes were in the first tool return's **131,989 retained + 181 fresh** IDs.
All six HTTP requests joined first native GEN/DONE and SSE on one owned worker.
No request wrapped. This is a dev adapter check, not a held-out task or a
paired TTCC measurement. `loaded-dev-live-v3-result/report.json`
(`8b352e9e…`), admission `admitted_loaded_dev_128k`, guard `[]`; production restored.

The same loaded 128K dev case was then paired on C7 with the deployed reader
and the two-digit mixed `018223df…` worker (no near-tail companion). The
original two-result limit had stopped an earlier candidate attempt before
some valid reads were dispatched. Freeze a common four-result limit for
both arms; retain every sibling in order and refuse an over-limit or malformed
batch before dispatch. The earlier attempt also lacked the private worker log
needed to verify effective dispatch, so it remains an incomplete receipt.

Both arms passed the objective grade. The pinned cold root was identical and
the designated two-result return had the **same complete native input tape**
in both arms: **131,989 retained +181 fresh**, both envelopes fully fresh.
The trajectories then differed: C7 verified a two-result return at
**132,299 +293**, the mixed worker a three-result return at **132,344 +468**.
The public checks were red on turn 1 in both; they were green after the final
edit on turn 5 for C7 and turn 4 for the candidate. All six C7 requests and
all five candidate requests joined raw HTTP, first native GEN/DONE, tool
results and SSE on their owned workers; none wrapped. The worker log inode
was bound to the pipe owner and the expected mixed dispatch markers were
present only on B. `loaded-dev-pair-v3-result/paired-dev.json` (`7943d54d…`),
complete, guard `[]`, production restored. This single instrumented dev pair
checks the recorder and a genuine repair. It does not establish a TTCC
improvement or erase the candidate's failures on other dev cases.

Six CPU join checks and eight adapter checks on `phoenix-nxm` cover warm/cold
reporting, wrapped first-vs-later GEN, owner/call/request swaps, missing DONE,
profile/scope refusal, and unverified or unfinished attempts. Receipts:
`loaded-native-join-v1-cpu/` and `loaded-dev-workflow-v1-cpu/`. No independent
cases were drawn. A release evaluation still needs pinned arm policies,
complete scheduled outcome accounting, and a loader for the independent
workflow families.

Use the uninstrumented HTTP path for the paired long archive timing matrix.
Grade the answer independently of cache admission, charge RESTORE to TTCC,
and keep valid cold/miss trajectories in the denominator. Match the exact
source span and tool payload across arms where both reach the tool, observe
actual cached and fresh lengths, and keep a reduced-history near-cap case
separate from a nominal 196K short result. Repeated depths and seeds of this
one dev archive are not an independent release sample. Exact tool-result
admission needs a separate wire and terminal-frontier join.

That join passed on one **196,608-token archive, one-line result, seed 0**
with the deployed C7 ELF and `c0d57332…` native **FP32 Dm**. Both workers
answered correctly. The same 22-token tool payload (source line 518) was
entirely in the 34 fresh input IDs. These are counts from the pinned worker’s
GEN pipe and terminal DONE, not estimates from decoded chat text:

| Worker | GEN calls for warm-up / query / result | Return reused + read | Tool payload token interval (half-open) |
|---|---:|---:|---:|
| C7 | 1 / 2 / 1 | 197521 + 34 | [197526, 197548) |
| Native FP32 Dm | 1 / 1 / 1 | 197377 + 34 | [197382, 197404) |

All three HTTP requests per arm joined with their GEN/DONE receipts; no
orphan request IDs. C7 took two GENs on the query and still reused its live
prefix for the tool return. The two arms have different prefix tapes, so
this proves delivery and warm admission on each trajectory, not identical
model state, rollback behavior, or a timing improvement. Guard clean.
Receipt: `agentops-k123-qual-20261210/native-real-archive-wire-196k-v1`,
per-arm `joined.json`, `wire-summary.json`, and matching payload SHA-256
`b96087d982a89fd1eca8f873a94d9a7c0b527b8f22ab06ce038a768810025d32`.

## Original Operator Request & Contract (historical)

The mixed-precision contract above supersedes the exact arithmetic requirement for new prefill work.

- **Hardware & Environment:** Laptop `phoenix-nxm` (`192.168.76.144`, Ryzen 7 7840HS / Radeon 780M `gfx1103`, 27 GiB RAM / 4 GiB BIOS carve-out, Btrfs, ROCm 10.2 SDK, `low-power`). Development checkout on Fedora (`~/ai/agent-frameworks/PolyStrata`); isolated build/run environment on the laptop under `~/.cache/opencode-tmp/opencode/polystrata-runs/agentops-gfx1103/` from current `main`.
- **Production Baseline (`4650af2b` / ELF `6e91abd5`, `qwen4-780m-long-decode-6e91abd5-q8-engram`, SHA-256 `d56edd21138facf18b150224a30d97564a60dd17cb2690d4af8cf1f42d96270f`):**
  - Original split `Qwen4-35B-A3B-UD-IQ3_S`, external `Q8_0` Engram (`--ple-gguf`), native W2 (`--native-mtp --spec 2 --mtp-max-t 2`), physical 200K `Q4_0` KV, mapped GGUF roles (`STRATA_QWEN4_GGUF_GPU_MIB=14900`), T4096 exact prefill, `--native-turn-cache`, `draft_vocab_en.bin` (40,525 base IDs).
  - Baseline numbers: ~504 PP at 32K, **42.81 TG** at 32K and **41.11 TG** at 196K (`explain` control), **36.84 TG** on 196K `agentops` holdout.
- **Correctness & Qualification Contract:**
  - Preserve target arithmetic, canonical state, raw generated IDs on exact matched fixtures, correct sampling, and task quality.
  - For speculative policy changes, separately prove verification, rejection, and lifecycle correctness; never claim an altered trajectory is exact-equivalent without proof.
  - Preserve 200K physical context, Q8_0 Engram, `low-power`, achieved PP/TG, memory headroom, vision, tool calling, STOP/retry, rewind, SAVE/RESTORE, cross-restore, and independent sessions.
  - Use recovery-aware GPU guard (`rdna2-rnd/scripts/run_guarded.py`) and serialize GPU runs.
  - Conduct arithmetic, lifecycle, and correctness reviews via `@general` subagent.
  - Localize reproducible stalls (RECON repeated 196K RESTORE stall; prior control verifier stall) rather than dismissing them as benchmark noise.
  - Qualify reproducible wins E2E, integrate into `main`, commit & push to `origin/main`, deploy qualified production ELF on laptop with rollback preserved; each cutover becomes the next baseline.

## RECON Sources & Real Workload Evidence

- **Primary RECON (`phoenix-nxm`):** `~/.cache/opencode-tmp/opencode/polystrata-runs/agentops-recon-yT3ZrRZb/` (`REVIEW.md`, `bench.py`, `smallsel.cpp`, `selector.cu`, `proxy.cu`, `freshshort.py`, `suffix_replay.py`, `suffix-summary.json`, guard receipts; `source.rev = 4650af2b`).
- **Additional Evidence:**
  - `~/.cache/opencode-tmp/opencode/polystrata-runs/qwen4-uma-long-decode-20261209/` (`base-q8` canonical 32K/64K/128K/196K snapshots, `replay.py`, `sweep.py`, `smoke.py`, `statecheck.py`)
  - `~/.cache/opencode-tmp/opencode/polystrata-runs/long-decode-recon-9vagU8Ob/`
  - [H-qwen4-uma-long-decode-gfx1103](../H-qwen4-uma-long-decode-gfx1103/README.md)
  - [H-qwen4-uma-exact-prefill-gfx1103](../H-qwen4-uma-exact-prefill-gfx1103/README.md)
  - [H-qwen4-uma-decode-roofline-gfx1103](../H-qwen4-uma-decode-roofline-gfx1103/README.md)
  - [2026-12-06-qwen4-long-horizon](../2026-12-06-qwen4-long-horizon.md)
  - [Hypothesis Ledger](../ledger.md)
- **Real `strata.service` Journal Analysis (Dec 5–9, `phoenix-nxm`, 1,011 requests):**
  - **825 warm continuations (`cached > 500`)**: **693 (84.0%)** append `9–16` fresh tokens (median `pp_ms = 660 ms`, total `460.4 s`), **55** append `17–32` tokens (median `913 ms`), **10** append `33–64` (`985 ms`), **14** append `65–128` (`1,499 ms`), **11** append `129–256` (`2,120 ms`), **22** append `257–512` (`2,814 ms`). Over 90% of warm continuations fall in the `1–512` short-append regime.
  - **Observed real evictions:** e.g. Dec 6 `57,140` warm session (`56,928` cached) followed by short `38/40/85`-token independent requests (`cached=0`) then `45,328`-token return (`cached=0`, **78.86 s** cold prefill); and RECON confirmed a 23-token title request evicts a 32K hot session costing **65.6 s** to return (disk SAVE+RESTORE prototype cut this to **5.18 s** with 64/64 exact IDs; 196K disk SAVE+RESTORE took **8.12 s** total for 1.58 GB).

## Live Architecture & Optimization Plan

1. **Triage & Infrastructure (Cycle 0):**
   - Build clean `4650af2b` baseline in isolated laptop directory (`agentops-gfx1103/`), verify parity against deployed `6e91abd5` ELF.
   - Localize the RECON repeated-196K-RESTORE stall with stage/wait instrumentation (`SWAIT`, host I/O/faults, HIP sync/copy timing) and audit `Verifier` wait boundaries.
   - Establish reproducible AgentOps benchmark harness covering session isolation / switching, short appends (2..512 at 32K/196K), and multi-turn replay.
2. **P0 — Native Session Isolation (Bounded In-Memory Prefix Undo-Log + Multi-Session Parking):**
   - **Architectural insight:** Full 200K QSA K/V + `idx_pooled` + `q8_proxy` is **1.63 GB**, but the non-KV recurrent frontier (30×GDN S/conv + PLE + NextN running + QSA tails/deads/cursors) is only **66.2 MB**, and an auxiliary request of `N` tokens only overwrites `[0 .. N)` (~**8.1 KB/cell** across all 11 QSA states: **340 KB** for a 40-token title, **33.4 MB** for a 4K summary/sub-query, **267 MB** for a 32K session!).
   - **Design:** Instead of calling full-arena `qsa_state_zero()` and evicting the primary 32K–196K session, support **bounded in-memory session parking with copy-on-write / incremental prefix undo-log**:
     - Save primary's 66.2 MB fixed frontier + metadata on switch-out (reusing the exact same fixed GPU device pointers so HIP graphs never recapture!).
     - Incrementally back up ONLY the `[0 .. backed_up_cells)` prefix of `K/V`, `idx_pooled`, and `q8_proxy` before the side request writes them (bounded by a RAM headroom budget; zeroing only the active prefix, never wiping `[backed_up_cells .. 200000)`).
     - On return to primary, restore only the 66.2 MB frontier + `[0 .. backed_up_cells)` prefix (~**10–30 ms** for title/short aux vs 5,182 ms disk park / 65,605 ms cold at 32K, and ~**10–30 ms** vs 8,120 ms disk park / ~400 s cold at 196K!).
     - Supports consecutive auxiliary requests without ping-ponging, multi-session switches within RAM budget, rewind/STOP/retry/SAVE/RESTORE parity, and vision/image-key/steering isolation.
3. **P1 — Exact Short-Append Acceleration (`1–512` fresh tokens on hot `32K–196K`):**
   - Profile real AgentOps `T=2..128` routing histograms (unique experts/layer, rows/expert distribution) and phase costs.
   - **P1a — Bound-certified `Q8_4x32` selector in small prefill:** Context/NQ-gated dispatch (`>= 64K`, `T <= 8`, handling odd singleton + ragged `n_bid`), saving ~14–16 ms at 196K `T=8` with exact ID parity.
   - **P1b — Exact `X1` / `X2` attention scheduling for small `T`:** Measure crossover vs `X8=1m` at `T=1..16` (at small `T`, `X8` under-populates 12 CUs with only `8*T` CTAs; `X1` has `z`-fastest L2 KV sharing and 64 CTAs/query).
   - **P1c — Exact narrow routed MMQ (`r=1..8` rows/expert) & device grouping:** Eliminate J=16 WMMA padding waste and 40 synchronous host-grouping barriers on small appends; exact MMQ inner arithmetic verified bit-exact.
   - **P1d — Small-T HC read & dense/GDN/QSA projections + per-turn fixed overhead:** Attack the 41 ms HC read and 27 ms dense/GDN/QSA at T32, plus per-request `DraftVocabulary` rebuild overhead.
4. **P2 — Speculative Yield, Draft Vocabulary & Native MTP:**
   - **P2a — DraftVocabulary overhaul:** Immutable base gathered once + incremental delta-only gather + remove the 48,717 hard full-head cliff (indexed overflow / bounded adaptive); test lower-bit Q5_K/Q4_K base head on acceptance and E2E wall.
   - **P2b — Width-neutral Verifier (`max_t <= 4`) + paid W2/W3/W4 curves:** Decouple direct-role validation scratch and actual-W2 GDN saved/fold stride from `max_t` capacity so W2 suffers zero regression, then measure paid W2/W3/W4 curves on current `6e91abd5+` verifier with `STRATA_PHOENIX_Q6_W34=1`.
   - **P2c — Confidence-gated suffix + native MTP hybrid:** Calibrated suffix consensus + unified multi-row verify/commit/reseal loop on real AgentOps/code/explain workloads.
5. **P3 — Post-Structural Re-Profile & Further Decode/Prefill R&D:**
   - Re-profile updated production ELF with `rocprofv3` and phase timers.
   - Attack remaining top bottlenecks (decode weight/state traffic, GDN recurrence, Q5_K/IQ prefill loaders, HC traffic, donor mechanisms from Gufo / llama.cpp / SGLang / vLLM).

## Receipts & Cutover Log

### Cycle 0 + Cycle 1 — Streaming Disk `RESTORE` (196K Stall Fix) & P0 Native Session Isolation (`NativeParkCache`)

- **Reproduced & Root-Caused 196K Repeated `RESTORE` Stall (`triage-r2` / `triage-bt3`, `phoenix-nxm`, 27 GiB RAM):**
  - After 3×32K `GEN` faulted `14.95 GiB` of HIP-registered file-backed GGUF pages (`RssFile`), non-streaming `RESTORE` of `c195584.session` (`1.58 GiB`) allocated `1.58 GiB` of pageable `RssAnon`, triggering Linux direct reclaim (`pgscan_kswapd=493,331`, `allocstall_normal=60`, `allocstall_movable=206`, `pswpout=1,517`) against HIP-registered GGUF pages and KFD MMU-notifier queue livelock (`61.2 s` read + >35 s hang in `SWAIT transfer 437`).
  - **Fix (`session_file_read_streaming`):** Two-pass 16 MiB `O_DIRECT` streaming disk `RESTORE` (Pass 1 parses metadata + hashes payload and per-span K/V digests without materializing K/V in RAM; Pass 2 streams K/V spans straight into device pools via `FileSource` with in-buffer `seek_aligned` reuse and verifies Pass-2 span digests against Pass 1, fail-closed `FATAL` on any mid-transfer change/error; escape hatch `STRATA_SESSION_STREAM_RESTORE=0`).
  - **Measured (`qual-p0-run3`, `phoenix-nxm` `gfx1103`, ROCm 10.2, `low-power`, guard `[]`):**
    - 32K A/B (`c32680.session`, `321.7 MB`): non-streaming `656.4 ms` (`VmHWM +353.6 MiB`, `RssAnon +340 MiB`) vs streaming **`618.2 ms`** (`VmHWM +103.6 MiB`, `RssAnon +93 MiB`, **−246 MiB peak RAM**, 64/64 exact IDs `535fda211f849935`, exact drafts `29/33`).
    - 196K repeated `RESTORE` (`c195584.session`, `1.58 GiB` × 3): non-streaming livelocked (`>61.2 s` + stall) vs streaming **`2,551 / 2,539 / 2,534 ms`** (0 stalls, 0 allocstalls, 64/64 exact IDs).
    - Also captured previously-missing 196K short-append phase breakdown (`triage-stream1`, `STRATA_PREFILL_TIMING=1`):
      - 196K `T=8` (`165 ms`): routed GU `44` + down `22` = `66 ms` (39.7%), HC read `26 ms` (15.8%), `qsa select` `23 ms` (13.7%), router+shared `11`, gdn `10`, qsa proj `9`, qsa attn `4`.
      - 196K `T=32` (`277 ms`): routed GU `86` + down `44` = `130 ms` (46.9%), HC read `40 ms` (14.5%), `qsa select` `32 ms` (11.7%), gdn `15`, qsa attn `12`, router+shared `12`, qsa proj `10`.
      - 196K `T=128` (`550 ms`): routed GU `124` + down `63` = `187 ms` (34.0%), **`qsa select` `125 ms` (22.7%)**, HC read `50 ms` (9.1%), qsa attn `46`, gdn `36`, qsa proj `24`, router+shared `20`.
- **P0 — Bounded In-Memory Native Session Park (`NativeParkCache`, opt-in `STRATA_NATIVE_PARK_MIB`):**
  - Keeps primary session's untouched GPU K/V + `idx_pooled` + derived `q8_proxy` tail in place across auxiliary requests and session switches while monotonically backing up only overwritten page-aligned prefix `[0..backed)` into segmented `ConversationBuffer`s with hard `allocation_peak` budget + safe UMA headroom (`MemAvailable - registered_file_bytes >= min_free_bytes`), plus full-RAM LRU slots for secondary sessions and a 1-slot pre-faulted `recycled_ckpt_` pool.
  - **Measured (`qual-p0-run3`, `STRATA_NATIVE_PARK_MIB=1024`, `phoenix-nxm`, guard `[]`):**
    - **32K primary + 2 consecutive aux (title + summary) + return:** tail unpark **`17.35 ms`**, return TTFT **`377.8 ms`** (vs RECON disk park `5,182 ms` / cold `65,605 ms` = **173× faster** than cold!), **64/64 exact IDs** (`535fda211f849935`), exact drafts `29/33`, **100% byte-identical 322 MB `SAVE` SHA-256** (`2664f65127b971fe`).
    - **Repeat parking with `recycled_ckpt_`:** cold park `83.15 ms` → warm repeat park **`10.95–16.45 ms`** (7–8× faster).
    - **32K turn-rewind after aux (OpenCode stripped `<think>`):** unpark **`9.24 ms`**, TTFT **`240.5 ms`**, 32/32 exact IDs (`0af35f8952bd5617`), `reuse=33007`.
    - **`STOP` mid-decode during aux:** preserves parked 32K tail cleanly; return unpark `15.89 ms`, TTFT `379.7 ms`, 64/64 exact IDs (`535fda211f849935`).
    - **Multi-session `A(32K) ↔ B(689) ↔ Title ↔ A(32K) ↔ B(689)`:** 100% exact IDs on A (`reuse=32976`, TTFT `374.6 ms`) and B (`reuse=689`, TTFT `255.7 ms` vs cold `1,531.9 ms`), AND **100% byte-identical 72 MB `SAVE` SHA-256** (`affc8a8e3ed2d613`) on B after RAM-slot unpark.
    - **Tight budget (`STRATA_NATIVE_PARK_MIB=80`):** graceful `drop tail` on 6,418-token aux (`cow delta=31.7 MB`), clean recovery on subsequent requests.
    - **196K primary + 2 consecutive aux + return + 2nd park cycle:** 1st park `84.23 ms` (`67.8 MB`), COW backups `4.30 ms` (`2.36 MB`), 1st unpark **`20.49 ms`** (vs `3,374 ms` disk RESTORE = **165× faster**!), return TTFT **`539.6 ms`** (vs cold ~400 s), **64/64 exact IDs**, exact drafts; 2nd park **`11.02 ms`** (recycled!), 2nd unpark **`18.43 ms`**, TTFT **`343.2 ms`**.
    - **Review (`@general` `e50dd7f2`):** PASS on all streaming RESTORE and `NativeParkCache` paths; 271/271 buffered + 271/271 Btrfs `O_DIRECT` streaming fault checks and 119/119 save-reclaim checks passed.
    - **Cutover 1 (`959ec59a`):** Deployed `qwen4-780m-agentops-959ec59a-q8-engram` (ELF SHA-256 `09680d63daeefd5936fa72688b10680ca376ba3a6448b039397e6ca71878fef`) on `strata.service` (`STRATA_NATIVE_PARK_MIB=1024`), preserving `6e91abd5` rollback. Passed live HTTP `smoke.py` (text, vision, text-after-vision, tool call, tool follow-up) and live HTTP P0 isolation (`1,841`-tok primary → title → return `0.38 s`, `unpark=15.36 ms`, `cache_n=1842`).

### Cycle 2 — P1 Exact Short-Append Acceleration (`1–256` fresh tokens on `32K–196K`)

- **Real AgentOps Routing Skew & `rocprofv3` Profile (`p1-baseline`, `32k-T32-base`, `196k-T128-p1a`):**
  - Real `route_T*.bin` histograms across 40 layers: at `T=8/16/32/128`, only `24.1 / 43.4 / 65.3 / 122.4` of 256 experts are active per layer, and **`85.9% / 82.8% / 73.8% / 53.3%` have `r <= 4` rows** (wasting ≥75% of the `J=16` WMMA tile).
  - `rocprofv3` at 32K `T=32` showed top GPU consumers: `mmq_tiles_kernel<IQ3_S, 16>` `56.7 ms`, `IQ3_XXS` `32.2 ms`, `IQ4_XS` `26.0 ms`, `mul_mat_q<Q8_0, 32>` `18.0 ms`, `Q5_K` `16.8 ms`, `mmq_dense_q6k` `14.8 ms`, rocBLAS BF16 `14.2 ms`, **`q8_narrow_kernel<4>` `14.1 ms` (1 CTA for 2.7 MB of `hc_inject` weights!)**, `attn_chunk_x8_kernel` `12.7 ms`, `Q4_K` `10.0 ms`.
- **Three Qualified Exact Winners (all reviewed PASS by `@general` `a92456c8`, `0` scratch spills across all kernels):**
  1. **Scalar-broadcast `q8_narrow_row_kernel` (`src/prefill/mmq_tiles.cu`):** `grid=(ceil(T/32), n_rows), block=32` (`62 VGPRs, 0 spills`), active by default under `STRATA_PHOENIX_Q8_NARROW=1` on `gfx1103` for `T <= 256` (`STRATA_PHOENIX_Q8_NARROW_ROW=0` disables). Isolated 32K win: **−7.2 to −11.1 ms across all `T = 2..256`**.
  2. **Batched bound-certified `Q8_4x32` prefill selector (`qsa_select_phoenix_q8_bound_batch` in `src/kernels/cuda/qsa_select.cu` + `src/prefill/prefill.cpp`):** Reuses unused upper rows `[nq, scores_rows)` of `m.sel_scores` (zero extra VRAM, disjoint from fallback `[0, nq)`), `p1_sample_prep_score_batch_kernel` (`92 VGPRs`), FP32 `G=4` `p1_scan_collect_batch_kernel` (`106 VGPRs`), `p1_qreg_fallback_batch_kernel` (`49 VGPRs`), all `0` spills. Active by default under `STRATA_PHOENIX_QSA_Q8=1` on `gfx1103` for `active_blocks >= 16384` (64K+; `STRATA_PHOENIX_QSA_Q8_PREFILL=0` disables). Isolated 196K win: **−4.4 to −36.5 ms across `T = 2..256`** (100% exact IDs).
  3. **Exact direct-register narrow-`r` routed MMQ (`mmq_narrow_r_kernel<type, 1/2/4>` in `src/prefill/mmq_tiles.cu` + contiguous binning in `src/prefill/prefill.cpp`):** Covers `IQ3_S`, `IQ3_XXS`, `IQ4_XS`, and `Q4_K` for `1..4` rows/expert (`44–62 VGPRs, 0 spills`), preserving exact `sub = 0..7` FP32 FMA order. Active by default under `STRATA_PHOENIX_MMQ_TILES=1` on `gfx1103` (`STRATA_PHOENIX_MMQ_NARROW_R=0` disables).
- **Closed P1 Hypotheses (reverted / removed from `main`):**
  - `mmq_narrow_r_kernel<..., 8>` (`RMAX=8`, `85 VGPRs`): lost to `RMAX=4` at every `T = 2..256` (`+1.7 to +11.1 ms` on 32K) and cold 8K (`+282.9 ms`) because WMMA `J=16` already achieves 31–50% tile utilization at `r = 5..8`. Removed.
  - `q8_small_t_kernel` (scalar `sudot4` on `hc_down` `N=256`): lost `+6 to +81 ms` vs WMMA `mul_mat_q<Q8_0>` at `T >= 4`. Reverted.
  - `q8_narrow_small_t_kernel` (8-lanes/row shuffles on `N <= 16`): lost `+8–9 ms` at `T=32..64` due to 96 shuffles/superblock; superseded by zero-shuffle `q8_narrow_row_kernel`. Reverted.
  - `STRATA_PHOENIX_ATTN_PREFILL_X1` (`X1` attention for small `T`): flat/slower (`+2.1 ms` at `T=2`, `−1.2 ms` at `T=16`) vs `X8=1m`. Reverted.
  - `p1_scan_collect_i8_kernel<4/8>` (INT8-Q × INT8-K `sudot4` P1 scan): lost `+33 to +502 ms` at 196K `T=32..256` due to 166 VGPR occupancy hit and looser INT8-Q bounds triggering `P1_CAP=4096` fallback. Reverted.
- **Measured Combined P1 Results (`qual-p1` + `qual-p1-def3`, pure default Phoenix env, `phoenix-nxm`, ROCm 10.2, `low-power`, guard `[]`):**
  - **Byte-identical 32K `T=32` `SAVE` SHA-256:** `b4bee2e2232af0d5` (matches baseline bit-for-bit across all KV/GDN/PLE/NextN/indexer state).
  - **Cold 8K `T4096` PP (`qual-p1`, exact IDs):** `15,766.3 ms` (520.1 tok/s) → **`15,312.0 ms`** (**535.5 tok/s, −454.3 ms, +3.0%**).
  - **32K short appends (`qual-p1-def3`, 16/16 exact IDs at every `T`):**
    - `T=2`: `103.7 → 91.0 ms` (−12.7 ms); `T=4`: `121.5 → 107.8 ms` (−13.7 ms); `T=8`: `137.8 → 123.7 ms` (−14.1 ms); `T=16`: `179.8 → 159.5 ms` (−20.3 ms); `T=32`: `241.6 → 219.9 ms` (−21.7 ms); `T=64`: `332.7 → 306.6 ms` (−26.1 ms); `T=128`: `486.2 → 463.8 ms` (−22.4 ms); `T=256`: `776.1 → 751.2 ms` (−24.9 ms).
  - **196K short appends (`qual-p1-def3`, 16/16 exact IDs at every `T`):**
    - `T=2`: `122.0 → 98.0 ms` (−24.0 ms, **1.24×**); `T=4`: `127.8 → 114.0 ms` (−13.8 ms); `T=8`: `159.0 → 129.4 ms` (−29.6 ms, **1.23×**); `T=16`: `222.8 → 172.1 ms` (**−50.7 ms, 1.29×**; TTFT `295.2 → 244.2 ms`); `T=32`: `272.8 → 244.5 ms` (−28.3 ms); `T=64`: `395.9 → 355.5 ms` (−40.4 ms); `T=128`: `594.4 → 551.2 ms` (−43.2 ms); `T=256`: `984.9 → 890.5 ms` (**−94.4 ms**; TTFT `1,057.1 → 952.6 ms`, **−104.5 ms**).
  - **Cutover 2 (`5eceb75f`):** Deployed `qwen4-780m-agentops-5eceb75f-q8-engram` (ELF SHA-256 `dd8c4ea01f41b1194effbf237836cef69363e8733cd68cee72714c9703d36a36`) on `strata.service`, preserving `959ec59a` and `6e91abd5` rollback. Passed live HTTP `smoke.py` (text, vision, text-after-vision, tool call, tool follow-up).

### Cycle 3 (P2-A) — Incremental `DraftVocabulary`, Indexed Overflow MMVQ & Lower-Bit Immutable Base Head

- **Architectural fix (`src/core/native_nextn.cpp`, `src/kernels/cuda/native_mmvq.cu`, `src/kernels/cuda/verify_kernels.cu`):**
  - Gather the immutable `40,525`-row base vocabulary ONCE at model load instead of copying all `40,525–48,717` rows (~164 MB R+W) on every turn and every newly generated rare token.
  - Prefix-aware `begin_request()` with `O(|delta|)` reset and exact `decode_added` retention/pruning (preserves exact `{base} U {tokens}` set across continuations, stripped `<think>`, rewinds, and session switches).
  - Exact global-ID tie-breaking `argmax_rows_global_id` (`(score, -global_id)`, never admitting `NaN` or `-inf`), eliminating the need to sort `row_ids` on every rebuild.
  - Eliminated the `48,717`-row full-head cliff via `native_mmvq_indexed` (exact RDNA3 `q6k_indexed_kernel` + generic `Q6_K`/`Q8_0` indexed fallbacks), scoring request overflow rows `[48,717 .. 160,000)` straight from shared `head.weights()` with zero extra weight VRAM.
  - Extended opt-in `STRATA_NEXTN_HEAD_QUANT=q4_k|q5_k` to requantize the immutable `40,525`-row base head once at load while keeping exact `Q6_K` for delta/overflow rows (−18.3 MiB VRAM for `q4_k`).
- **Review (`@general` `d2be8fcc`):** PASS after fixing `-inf` scan admission and `tmp_dev` exception safety. Guarded RX 6700 XT harness passed 515/515 argmax launches (`n=1..248320`, `nb=1..128`) and 584/584 bitwise indexed MMVQ comparisons; host boundary tests passed across `base_rows = 376..160276` and all `capacity`/`160000` transitions.
- **Measured (`bench-p2a-run2`, `phoenix-nxm` `gfx1103`, ROCm 10.2, `low-power`, guard `[]`, 100% exact target IDs across all arms):**
  - **Exact `p2a_q6k_exact` vs Cutover 2 (`5eceb75f`):** 100% bit-identical target IDs AND exact draft `accept/offer` (`15/15`, `58/69`, `55/71`, `60/66`, `55/71`) on every prompt.
  - **50,025-row overflow cliff (`40,525 base + 9,500 non-base > 48,717`):** Cutover 2 fell back to 248,320-row full head (`3,549.7 ms`, `36.06 TG`) vs `p2a_q6k_exact` (`3,309.4 ms`, **`38.68 TG`, +2.62 TG / +7.3%**, exact `55/71` drafts and 128/128 target IDs).
  - **Opt-in `STRATA_NEXTN_HEAD_QUANT=q4_k` base (`−18.3 MiB` VRAM, 100% exact target IDs):** 196K `explain` `40.08 → 40.21 TG` (`58/69` = identical), `code` `38.41 → 39.57 TG` (`55/71 → 57/70`), `ru` `40.60 → 41.02 TG` (`60/66` = identical, `−0.48 ms/window`). Kept opt-in pending broader acceptance testing.
- **Cutover 3 (`8d9e90d3`, P2-A):** clean `8d9e90d3` build (ELF SHA-256 `072799bf839f49afe0afaefbf120226f6bdf94b09d54e03eb5220895c6303b56`) against the Cutover 2 ELF in one guarded prod/P2-A/P2-A/prod series (`agentops-gfx1103/step1`, guard `[]`): 32K `explain`/`code`/`agentops_edit`/`counting` and 196K `agentops_edit`/`code`, 128 greedy IDs each, plus 64 sampled IDs (temperature 0.7, seed 42). All IDs, all draft `accept/offer` counts and the 32K `SAVE` SHA-256 are identical across the four workers. TG without vocabulary overflow is unchanged within noise (32K `code` 43.68/43.65/43.49/43.46, 196K `agentops_edit` 41.97/41.94/41.82/41.82; the first request of each worker is noisy and is not compared). The overflow gain stays the `bench-p2a-run2` result above. Deployed as `qwen4-780m-agentops-8d9e90d3-q8-engram` (drop-in `99-q8-engram.conf`, rollback chain `5eceb75f` → `959ec59a` → `6e91abd5` written in the drop-in); live `smoke.py` passed (text `323`, vision `green`, text after vision, tool call, tool follow-up `FERN-29`), receipt `agentops-gfx1103/smoke-cutover3.json`. The running worker's `/proc/<pid>/exe` hash matches.

### Cycle 4 (P2-B/C) — Wider native verify windows: closed, not promoted

The P2-B/C prototype (width-neutral verifier up to W4, NextN self-chain `propose_extra()`, multi-row accept/reseal, prefix-aware suffix, native suffix W4, skip-NextN) kept exact IDs everywhere it was run, but no width policy is faster on real AgentOps generation. The code is not merged; the patches are kept in `agentops-gfx1103/p2bc-wip-8d9e90d3.patch` (original) and `p2bc-simplified-trace-oracle.patch` (self-chain removed, `STRATA_SPEC_TRACE=1` round trace, profiling-only oracle drafts).

- **Real AgentOps fixtures.** `build_fixtures.py` renders real OpenCode sessions (local `opencode.db`, any model) with the production Qwen4 template and tokenizer up to an assistant turn that calls `edit`/`write`, with tool outputs capped at 8,000 characters. Dev set: 6 cuts from 3 sessions, 34–61K tokens. A holdout set (8 cuts from 4 other sessions, 35–63K) was built but not needed for the decision. Each arm restores the same snapshot and generates up to 768 greedy IDs; most turns end at EOS after the tool call.
- **Native W2 already accepts 90–99% of drafts on these turns** (e.g. 377/383, 203/204, 160/164).
- **Suffix W4 (`--spec 4 --mtp-max-t 2 --suffix-draft 3`) is neutral:** pooled 42.38 → 42.28 TG over the same 3,035 IDs. The policy turned down 957 suffix proposals; the 53 W4 suffix windows it took accepted 146/159 drafts. Per fixture: −2.1% to +2.0%. Its +17.7% on the synthetic 32K `code` prompt comes from verbatim reproduction, which these real turns rarely contain.
- **NextN self-chain does not pay:** on the same fixtures (16 fresh tokens after the restored prefix), W3 chain is **−4.6% to −15.6%** and W4 chain **−25% to −27%** vs W2, same IDs. First-draft acceptance is 0.90–0.995, but the second chained draft is accepted only **44–59%** of the time after an accepted first draft (2.29–2.57 IDs per W3 round).
- **Measured round costs (`STRATA_SPEC_TRACE`, 32–61K):** W2 45.9 ms (NextN proposal 2.07 ms included), W3 66.7 ms, W4 80.8 ms. With oracle drafts (every draft correct, same 128 IDs): 32K W2/W3/W4 **43.6 / 46.3 / 52.0 TG**, 196K **43.2 / 43.8 / 49.4 TG**.
- **Why W3/W4 cost so much (rocprofv3, 32K, kernel ms per round W2 → W4):** routed gate/up `w2_role_lds_q8` 8.6 → `native_gu_multi` 22.8; dense Q5_K GDN `q5_gdn_pair_kernel` 8.8 → `kq_kernel<13,4,3>` 19.4; GDN commit without saved deltas +4.0; QSA multi-query select +2.1; Q6_K/down/Q8 about +4.5. Total kernel time 47.8 → 80.0 ms. The W2 kernels have no W3/W4 counterpart.
- **Upper bound for W3/W4 kernels at W2 efficiency:** a 52 ms W3 round at the measured 2.29–2.57 IDs per round costs 20.2–22.7 ms per ID vs 22.6–23.6 at W2. That is at most a few percent, so that kernel work is not justified with the current one-step NextN head. A wider window needs a drafter whose second token survives far more often than 44–59%.
- **W2 decode floor in the same profile:** dense weights (Q6_K 11.9 ms, Q5_K 8.8 ms, Q8_0 2.7 ms ≈ 23.4 ms) run close to the bandwidth measured for the Q6_K head (Q5_K about 79 GB/s for ≈ 0.69 GB per round); routed experts 13.3 ms; the rest is small kernels.

### Cycle 5 (P3) — Re-profile of the deployed ELF and Cutover 4

- **Where a W2 decode round goes (rocprofv3, 32K, oracle W2 windows, per round):** 47.8 ms kernel time in 1,475 dispatches for a 45.9 ms round. Dense Q6_K (`q6k_kernel<2>` 8.9 + `q6k256_rows` 1.9 + `q6k_pair` 1.1 ms), Q5_K GDN `q5_gdn_pair` 8.8 ms and Q8_0 pair 2.7 ms ≈ 23.4 ms. Routed experts: gate/up `w2_role_lds_q8` 8.6 ms, down 4.7 ms. 972 dispatches under 1 ms each add up to 10.3 ms. Q5_K runs at about 79 GB/s for ≈ 0.69 GB per round, near the bandwidth measured for the Q6_K head, so the exact dense part has little headroom left.
- **Medium appends of real tool output** (production ELF, `STRATA_PREFILL_TIMING`, restored base-q8 snapshots): 32K T=512/2048/4096 **1,248 / 4,242 / 8,434 ms**; 196K **1,575 / 5,427 / 10,752 ms** (≈ 380 tok/s). At 196K, QSA select takes **25.7% / 29.6% / 29.8%** of these appends; at 32K 7–9%. rocprofv3 at 196K T=2048: `p1_scan_collect_batch_kernel` 1,257 ms (160 calls), `p1_rescore` 167, prep 68, fallback 46, refine 30.
- **Cutover 4 (`b5a44102`):** both prefill block scorers launched key tiles as the fast grid index, so the CTAs resident together read different keys and every query tile streamed all keys from DRAM. Making query tiles the fast index lets L2 share each key chunk. Arithmetic and outputs are unchanged. Guarded ABBA against the Cutover 3 ELF (`qual-c4`, `check196`, guard `[]`): QSA select 196K T=2048 **1,573/1,577 → 1,429 ms**, 128K T=2048 **1,124 → 1,007**, 32K T=2048 **362 → 250**, 32K T=512 **88 → 63**. Prefill wall 196K T=2048 steady **5,415–5,436 → 5,248–5,277 ms (−3.0%)**. IDs (greedy and sampled), draft counts and `SAVE` SHA-256 are identical in every case; decode TG is unchanged. 64K appends use another scorer and are unchanged. Neither the chunk count (16–128) nor lowering the Q8 selector threshold below 64K changed the result. Deployed as `qwen4-780m-agentops-b5a44102-q8-engram` (ELF `d2f5dc1fdbc93c376764efb4a4b0c40cec48b8bef25d841ce1e88bb6b5bf2ee3`, verified from `/proc`); live `smoke.py` passed (`smoke-cutover4.json`); rollback chain is in the drop-in.
- **Not pursued (EST):** the [DFlash2 drafter for Qwen4-35B-A3B](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (395M parameters, 8-token blocks, aux states from five target layers). At the measured W4 80 ms and about +15 ms per further row, W4 needs more than 3.5 and W8 more than 6 accepted IDs per round to beat W2's 23 ms per ID. With W2-grade wide kernels the estimate is about +5–10%, against a port of about 4K lines of donor HIP/C++. A WMMA rewrite of the Q8 scan is possible but needs a new dot-error bound (`kQsaQ8DotGamma` is derived for the current 4+5-round reduction).
