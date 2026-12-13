# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger) · [Qwen4 AgentOps baseline](agentops-prefill.md)

## Qwen4 AgentOps · Qualification and deployment

### H-phoenix-frozen-q — both primers clear 700 on fresh and paired deep visits
- **Verdict:** accepted for worker throughput and tested lifecycle, not a
  quality verdict. `b7c76aa2`, 780M low-power, split IU8 (no H13), Q8
  Engram, original split UD-IQ3_S. Untraced fresh Q 719.98/725.38 PP on
  195,880 + 4,096. Paired C7 468.12/472.91 vs Q 723.29/727.17. Every
  deep visit above 700; original 32K primer in paired series only 656.38
  and TG 23.03 → 22.25. At 32K original, IDs first differ at 0; shifted
  and deep match. STOP/retry and incompatible snapshot rejection passed.
- [Conditions, receipts and timings](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#frozen-q-against-deployed-c7).
- **Lab cutover:** the operator chose the measured trade-off and short
  tests. Same Q ELF, 65,536 + 4,096 first/repeat **753.48 / 767.60 PP**,
  identical 16 greedy IDs, 7/7 W2. Guarded trial and permanent HTTP checks
  passed including 64K RESTORE. One image-only CPU/VRAM fallback is expected
  in the vision smoke. Do not confuse it with zero mapped layers at boot.
  [Deployment and rollback](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#qwen4-lab-cutover-on-phoenix-nxm-2026-12-12).
- **Faster checks:** [replay the exact 64K SAVE](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#repeat-the-check-without-rebuilding-the-prefix)
  under the guard, not a shortened append. 83.815→28.693 s through the
  restart command; same 16 IDs and W2 7/7 on both visits. Not task grading.

### H-phoenix-q-archive — RESTORE alone still cannot recover a divergent rendered turn
- **Verdict:** material dev regression, not evidence about the independent suite.
  Frozen Q (`b7c76aa2`) vs deployed C7, same 780M, `high`, seeds 0/42,
  64K +241 and 193K +3,487, authenticated own parents. C7 solved 4/4,
  Q 3/4. Both Q 64K queries restored 65,768 tokens but matched 65,733;
  both paid 65,841 fresh instead of C7's 111. TTCC including RESTORE
  17.43/18.10 → 105.20/109.13 s. On 193K both queries and returns were
  warm, seed 0 improved 28.61 → 26.77 s, seed 42 failed evidence alone
  after normal stop (29.68 s). Text, image and tool smoke passed.
- Do not change prefix equality, tune on this archive or attribute the grade
  to a particular kernel. A resident-only mark is gone after disk RESTORE.
  Test binding a bounded mark to the validated SAVE and price its lifetime
  independently of task grades. `rc1-archive-result/{paired.json,B/worker.log,
  B/smoke.json,COMPLETE}`, guard `[]`. The initial Q warm request had a
  97.70 s decode outlier (18 windows); separate from the query miss.

### H-phoenix-q-loaded-repair — live reuse holds, restored short turns vary

- **Verdict:** positive dev repair, not release qualification. Frozen Q vs
  C7, high effort, 131,897-ID root: both solved, 314.64 → 202.67 s, six →
  five turns, every follow-up reused its live prefix. Separate untraced
  ABBA at 195,880 + 34/241/2048 improves GEN wall by 19/188/1445 ms. At
  32,976 + 34 wall regresses 484 ms despite higher PP. Do not equate
  throughput with restored-task latency or infer the cause from two legs.
- **Evidence:** [widths and paired repair](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#loaded-repair-and-restored-widths-on-q).

### H-phoenix-q-1k-ingress — reduce work, not only instruction counts

- **Verdict:** partial (gfx1103, frozen Q `b7c76aa2`, low-power). Live
  QK2 byte transpose saves 0.69–0.84 ms per observed deep layer with exact
  bytes. Reject shifted dot and quad transpose; KV grouping mixed. Avoid
  9-bit resident Q5 expansion at this reuse: 2.07–2.64 ms slower at T4095
  before packing. Query-owned IU8 reservation cuts atomic sites to three
  but raises VGPR and saves only 0.002–0.083 ms/deep 128, loses shallow.
- **Revisit:** different reuse across tiles or fewer selector dot products,
  not just fewer atomics. [Private controls and receipts](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#first-1000-pp-screens-against-q).

### H-phoenix-q-1k-operators — common-key bound and precomputed WY

- **Verdict:** partial, low-power gfx1103 with Q. Six tapes support one
  radius for all 16 ReLU subsets, not byte-only queries or coarser scale
  groups. Deep L5 2958 → 1794 mean candidates (CPU), still needs outward
  arithmetic and paid scan. Precomputed WY saves 4.30 ms per synthetic
  T4095 recurrence vs Q incl B2; reject ping-pong WY with or without extra
  compensation. Test raw WY with Z retirement as a new arithmetic policy,
  not as an exact substitute. **Withdraw** the E4M3 result in `6f536e4b`:
  generated BN128 Down still wrote BF16. Require both store sites and
  a second fill pattern; the previous CPU oracle shared unwritten bytes.
- **Evidence:** [arithmetic and power screens](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#arithmetic-and-power-screens-on-q).
- **Corrected E4M3 replay (H-phoenix-q-1k-operators):** reject for now.
  `rc1-kmini2` both stores, second-fill check and CPU combine passed;
  only 0.354–0.480 ms median saved per T4095 layer with 1.84–2.50% combine
  relative RMS. [Setup](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#corrected-routed-byte-replay-with-c7-available).

### H-phoenix-frozen-q-fixed-quality — a holdout tie hides an archive loss

- **Verdict:** partial, not authorization to switch. `b7c76aa2` vs C7 on
  low-power gfx1103, locked `high`, four seeds. Dev 11 → 14/28, holdout
  15 → 15/68. Tools 14 → 15/16, mean TTCC 30.62 → 27.97 s on 13 common
  holdout successes. Archive 1 → 0/24 including a greedy loss at 196K.
  The independent series was stopped between cases for service availability;
  require complete independent results, not pooling or tuning on these misses.
- **Evidence:** [morning checkpoint](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#morning-checkpoint-frozen-q-on-the-fixed-suites).

### H-phoenix-joint-reconstruction — joint bounds change the K128 premise

- **Verdict:** partial CPU screen, six Phoenix R2 captures. With a joint
  subset radius and fitted K128, two query digits need 2276/2140/1883
  candidates and zero fallback rows on deep L0/5/9 (128 rows each). Three
  split heads also fit, two overflow 5/7/0 rows. Reject one byte alone at
  this cut even with per-32 fitted query scales or a free prefix correction.
- **Revisit:** single reconstruction after all integer dots; include paid
  key prep. [Numbers and receipts](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#fewer-iu8-products-or-fewer-reconstructions).

### H-phoenix-joint-gpu — one common radius cuts exact rescores

- **Verdict:** positive selector replay only, `rc1-kbound-result`, gfx1103.
  Against Q deep L0/5/9 save 0.235/0.827/0.380 ms per 128. Shallow L0
  loses 0.019 ms. Ordered indices match FP32. Keep K32 joint as control
  for K128; require outward review and worker test before promotion.
- [Oracle scope and timings](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#paying-for-the-joint-radius).
- **K128 follow-up:** `rc1-k128-result`, same joint radius on both sides.
  Reject one amax/reconstruction as a general replacement: +4.2% time
  deep L0, −5.4/−4.3% L5/9, slower on all shallow tapes, more rescores.
- **HRA worker, partial:** joint K32 plus fused HC and watchdog recheck
  665.87/667.88 → 706.95/710.58 PP, shifted first **699.59**. Timing
  guard failed in a later dump-offset check. New clean causal capture
  matched all ordered lists, routes and residual dumps at 196K, including
  a suffix intervention. Not release evidence or isolated speed attribution.
  [Scope](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#fused-hra-with-joint-k32-on-restored-roots-2026-12-12).

### H-phoenix-wy16-z-vector — drain the previous chunk as vectors

- **Verdict:** positive seeded GDN chain only, `rc1-kwyleaf-vec` on 780M.
  Precompute WY into dead Z space and use wave-local LDS for raw FP32
  output. Save 2.377/2.393 ms ABBA/BAAB at T4095 vs archived quad2c +
  Z retire, with a large timing outlier. Scalar writes save under 1 ms;
  reject extra cache touches. Vector matches scalar WY, not quad2c.
- **Next:** own-policy worker checks; never reuse control roots. [Inputs,
  omissions and errors](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#wy16-with-vector-writes-before-z-retirement).

### H-phoenix-q-quality-attribution — two different archive failure mechanisms

- **Verdict:** format loss identified; no attribution of all misses to precision.
- Frozen Q vs C7 fixed holdout: the 196,730-token greedy miss is a Markdown
  fence around the correct object. Strict Track 3 remains 1/24 vs 0/24;
  diagnostic bodies alone 8 vs 12 correct, including one C7-only. Wrapping
  is neither necessary nor sufficient for fencing. No judge or prompt change.
- Separate 193K dev seed 42: Q points to constructor not class. Same warm
  live+KV bytes and wrong final answer on historical two-digit B. FP16 A
  recovered it but lost another. Do not assume reverting recent scheduling
  or weakening JSON checks solves the problem. Compare paid numerical error
  on identical operands, not distance from another generated trajectory.
- [Evidence and receipts](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#disentangling-strict-format-from-evidence-loss-2026-12-12).
- **Coding:** both directions have three-read batch violations (limit two).
  All 48 fixed diff replies lack final LF already in SSE. Diagnostic LF alone
  restores raw diff syntax for 20 C7 vs 15 Q; not an alternate grade. See
  [paired traces](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#coding-failure-boundaries-and-attention-precision-2026-12-12).
- **Onset:** all nine strict flips matched initial cache counts; both holdout
  losses cold. QK2 vs FP16 first changes QSA 1 saved K/V at exactly 32,000;
  C7 vs Q diverges already at QSA 0 token 0. Stock-attention/FP32-Dm `101`
  still has similar early distance from C7. Do not select a QK rollback from
  these distances. [Crossed controls](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#where-saved-trajectories-separate-2026-12-12).
- **Measured vs reference:** Q is closer than C7 to FP64→Q4 at the first
  attention layer on 61/64 and 124/128 initial rows. Forcing the nearest
  8/9 boundary en masse explains only one of four high-error rows on the
  latter input. [Early oracle](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#early-layer-reconstruction-and-the-missing-carry-2026-12-12).
- **Correction to dispatch:** frozen Q does not use BF16 HC bridge/carry.
  The q4_lite geometry makes `gr_unfused()` true; no K1 or bridge consumers
  in the host object. The private carry worker used a different guard.
  Keep measured Q as-is for comparisons, new policy identity if re-enabled.
- **Counterfactual:** forcing FP64 top-8 IDs in the mixed proxy cut early
  pre-Q4 relative L2 from 1.66/1.61% to 0.20/0.20%; the reverse reproduced
  six of seven actual Q outlier rows. On real L0/8/16 operands FP16 router
  GEMM reduces membership mismatches 91→12, but a router-only substitution
  does not improve the two propagated prefixes. Prioritize HC input precision
  over more router digits. [Route intervention](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#route-intervention-not-just-close-logits-2026-12-12).
- Combined HC+router FP16 reduces top-eight changes from 15 to 1 in an
  overlapping 192-row dev proxy. Original-weight HC FP16 leaf pays 8.384 ms
  including conversion and injection at T4095. Separate down from inject
  before assuming that every wide projection needs replacing. [Screen](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#paying-for-upstream-precision-2026-12-12).
- **Correction:** modeling Q8 activations for narrow GDN alpha/beta limits
  the improvement from HC+router alone. Linking actual candidate HR+AB
  projections into three early reconstructions cuts reference membership
  differences 62→16/1,728 and Q4 outliers 30→7. Adding AB to HR regresses
  C++ while improving prose and dev archive. Do not equate this with task
  recovery. [Linked operators](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#putting-narrow-gdn-gates-back-in-the-precision-test-2026-12-12).
- **40-block test:** forcing reference expert IDs cuts KL over 98% on
  each 64-position prefix; top-1 changes 16→1. Linked HC+router+AB instead
  gives 16→12, regressing C++ KL even though NLL improves. HRA not a
  sufficient fix. [Full vocabulary intervention](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#does-routing-still-matter-after-all-40-blocks-2026-12-12).
- **Continuation:** three common appended inputs on real matched C7 and Q
  histories show substantial independent GDN and QSA K/V effects. Forcing
  both token-layer expert IDs and attention cells after the boundary leaves
  KL .210/.118 at 32K/196K. [Do not add intervention effects](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#which-saved-history-moves-the-next-distribution-2026-12-12).
- **Recurrent oracle:** reject zero-start 1,024-token suffix as a long-state
  reference. Full 195,880-input L0 scan puts Q closer than C7 to FP64;
  the common last verifier QKV row explains 94.85% of squared discrepancy
  between all-batched proxy and actual Q. Keep verifier semantics unchanged.
  [Full history](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#first-layer-recurrent-state-and-the-last-input-2026-12-12).
- **Paid HRA:** 659.31/662.28 PP deep on independent roots vs historical Q
  719.98/725.38. No deep leg met 700. Keep as a precision control. Fusing
  four FP16 inject projections into down using one 16-row slice per wave
  cuts the T4095 leaf from 7.974 to 5.037 ms with identical output bytes on
  four shapes. [Worker and leaf](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#hra-on-independent-roots-and-fused-injection-2026-12-12).
- **Worker intervention:** actual HRA vs Q lowers initial KL on all three
  inputs (including C++), but does not reduce total top-1 changes (13→14).
  Forcing reference route membership in the worker reduces these to 3.
  Later archive teacher NLL worsens 2.843→2.879→2.923 (C7/Q/HRA); numerical
  agreement cannot replace task checks. [Actual worker](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#route-intervention-inside-the-actual-worker-2026-12-12).

### H-phoenix-watchdog-resume — stall reports can outlive a stall

- **Verdict:** confirmed on Phoenix HRA dev v1; infrastructure failure,
  not a task score. The worker saved its 163-token checkpoint during the
  two-sample report and was verifying at 251 when the watchdog still
  released waits and aborted. Why the save took 71 s is unresolved.
- **Decision:** revalidate the heartbeat, busy flag and allowance after
  diagnostics. Do not increase every request's timeout or blame GPU prefill.
- [Evidence](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#watchdog-fired-after-the-worker-resumed-2026-12-12).

### H-phoenix-agentops-wire-fit — predict the prompt from the serialized body

- **Verdict:** confirmed on the deployed Qwen4 frontend. Sorting nested tool
  keys in the HTTP client's JSON added seven tokens vs a direct Python dict
  on 48/48 tool requests, zero on 80/80 others. Both engines saw the same
  lengths. Reconstruct the client bytes before rendering; never add a fixed
  token allowance to an equality check. The failed guard stays failed.
- **Evidence:** [wire preflight, hashes and offline comparison](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#independent-panel-wire-preflight-failure-2026-12-12).

### H-phoenix-swift-first — a compatible split does not imply reusable expert offsets

- **Verdict:** confirmed at pack construction on Phoenix. Swift's first
  shard has the same 15,518,924,800 routed bytes but different offsets and
  dense payload. Rebuild the expert map **and** dense pack, not only the
  `--native` path. All five tokenizer files match the original.
- **Evidence:** [first-shard controls and release criteria](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-first-shard-ab-decision-and-controls-2026-12-12).
- **Effort:** a Qwen4 `high` control cannot stand in for `xhigh`. Explicit
  API `xhigh` already rendered correctly; config validation refused it and
  the budget loader did not require a matching profile. Keep the two
  profile hashes and results separate. [Tests and fit](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-effort-switch-2026-12-12).
- **Dev screen (partial):** Q `b7c76aa2`, 780M, `xhigh` on both arms:
  original → Swift 10 → 9 passes in 28, mean TTCR 35.57 → 44.63 s on
  eight common successes. The 12% aggregate token saving came from the
  all-failed diff track; common successes used 25% more tokens. Compare
  identical solved pairs as well as misses, not total tokens alone.
  [Dev evidence and limits](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-xhigh-dev-screen-2026-12-12).
- **Independent (rejected for release):** matched `xhigh` 40 → 30/64,
  tools 14 → 4/24. Common-pass mean time fell 94.78 → 84.07 s but mean
  deadline-charged cost rose 207.43 → 225.21 s. All 13 Swift turn-limit
  misses already had invalid calls. More turns alone cannot repair those
  transcripts. [Independent evidence](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-xhigh-independent-screen-2026-12-12).
- **Retired by operator:** [holdout interrupted](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-retired-original-quality-track-resumed-2026-12-12)
  before a single pair. No more Swift trials. Use the original weights
  for quality stabilization; do not merge `xhigh` and `high` scores.

### H-phoenix-w4-owner-reuse — one-pass Q5 and direct GU cut wide fallback costs

- **Verdict:** partial. Initial leaf test: 780M `gfx1103`, `b7c76aa2`, Swift first
  shard, seeded inputs. Exact W2×2 output bits. W4 Q5 GDN 16.809 → 9.099
  ms over 90 projections. Fused 1–4-owner GU wins all 21 generic-W4 bins,
  but loses against two W2 calls on disjoint top-8. Only revisit wider
  serving with real paid verification and sufficient proposal survival.
- [Evidence and conditions](../H-qwen4-uma-decode-accel-gfx1103/README.md#w4-projection-and-gateup-replay-2026-12-12).
- On original UD-IQ3_S, paired Q5 + grouped GU cut integrated 34K sampled
  oracle W3 59.76 → 53.13 and W4 72.11 → 59.82 ms incl. NextN. At 197K W4
  cost 67.74 ms; dense QSA took 10.27 ms in the trace. All 128 IDs matched
  per tape. No live throughput inference from perfect proposals.
  [Width curve](../H-phoenix-agentops-wide/README.md#integrated-width-curve).

### H-phoenix-cleanup-policy — unreachable carry did not mean an unused SAVE key

- Verdict: accepted for Qwen4 Q on `gfx1103`, `q4_lite` only.
- `b91e8f64` removed the compact BF16 HC bridge, impossible under Q's geometry guard.
  The fingerprint field, startup checks and eager workspace admission have independent
  effects and remain. The cleaned worker restored the old Q 64K SAVE and matched the
  pinned greedy IDs and W2 on both visits. Do not enable a different carry under that key.
- `c792c802`: use the compiled head count for GDN parity, not a fixed 48 on this model.
  Keep cold page-ins and driver suspensions visible alongside repeat measurements.
- [Scope, build and qualification evidence](../2026-12-12-inference-cleanup.md#qualification).

### H-phoenix-service-restart-budget — a restart command is not a loaded worker

- Verdict: rejected as a health check. After the lifecycle checks on the lab 780M,
  unmodified `b7c76aa2` restarted repeatedly under concurrent host memory use.
  One registration sample had 13,896,495,104 bytes available, below 15,518,928,896
  required plus the 3 GiB reserve. The mixed worker correctly refused to run on
  CPU/VRAM fallback. An ABBA precondition failed before the GPU test began.
- Check loaded loopback health, PID and actual 40-layer admission. Preserve the
  reserve and snapshot identity; do not make a failed start pass by accepting a
  different placement. [Qualification](../2026-12-12-inference-cleanup.md#qualification).
- Follow-up: `qualified` ran at 25,158 MiB available before the first launch.
  The cleaned binary cleared 700 PP on four visits and matched all pinned IDs.
  The old binary also saw a 427.60 PP outlier. Neither build has a demonstrated
  minimum under memory pressure. [ABBA](../2026-12-12-inference-cleanup.md#paired-replay-december-13).
- `roll-dbca6062-a`: successful trial and live RESTORE did not guarantee the next
  request progressed. A 91.694 s open KFD suspension coincided with concurrent
  memory use. No new kernel records; command exit 124; promotion rolled back.
  A fresh HIP probe passed. Require real post-switch traffic under the same lease
  rather than extending a deadline. [Evidence](../2026-12-12-inference-cleanup.md#cutover-conditions).
- Resolution on 2026-12-13: after overlapping builds ended, verified the previous
  Q, trial and persistent `dbca6062` and a subsequent clean restart. Installed
  `ae552df4…` matched both pinned 64K visits (749.28 / 798.35 PP, W2 7/7),
  RESTORE, text, vision and tool follow-up. No OOM or guard stops in these checks.
  Preserve both rollbacks. [Production receipt](../2026-12-12-inference-cleanup.md#production-receipt).

### H-phoenix-agentops-draft-screen — rank2 cut draft time, not time to success

- **Verdict:** partial, deployed `dbca6062` W2 on 780M, original UD-IQ3_S.
  Prior TRACE 0.795 → 0.336 ms for NextN head kernels. With shared CDF,
  warm replay 41.20 → 42.35 TG/s; four high-effort HTTP turns at ~197K
  39.13–39.23 → 39.34 emitted TG/s, same IDs and 3/4 correct. Q24 changed
  seeded outputs without a wall win. Even with oracle rank-20 thresholds,
  Q3_LM64 exceeded 131072 candidates on 47/49 W2 windows. Don't retest
  without cheaper verification, tighter bounds or different proposals.
- [Evidence location and next experiment](../H-phoenix-agentops-wide/README.md#receipts).

### H-phoenix-wide-admission — a pre-cleanup wide overlay alone cannot serve Q

- **Verdict:** partial. With `dbca6062` Q mixed prefill and `--spec 4 --mtp-max-t 2`,
  the earlier oracle overlay exits at the W2-only mixed-policy check before READY.
  This is startup validation, not a model or GPU failure. Keep the release check
  until the wider path is independently qualified, including state and prefill.
- [Experiment and rollback](../H-phoenix-agentops-wide/README.md#controls-and-instrumentation).

### H-phoenix-dflash2-prefix — deep hits do not rescue weak anchor predictions

- **Verdict:** partial, original UD-IQ3_S, 780M target captures, FP32 CPU replay.
  Attention HC mixed inputs, 32–255 committed rows, unmodified DFlash2 selector:
  W4 paid-prefix yield 2.49/2.31 greedy and 2.36/2.71 sampled at 34K/197K.
  Q8 selector pairs plus compact HC bring integrated 197K oracle W4 to 63 ms;
  at that cost 50 TG/s needs 3.15 IDs even before extra proposal work.
- Forcing native D1 in a real HIP Q8 selector brought the last 197K sampled
  rounds to 3.014 IDs/68.61 ms. Whole continuation 39.98 → 42.67 TG/s,
  but p90 47.43 → 69.27 ms and three other continuations slowed. 947 IDs
  matched. [Live verification with rejections](../H-phoenix-agentops-wide/README.md#integrated-causal-draft).
- Revisit with stronger conditioning, context or cheaper selective depth. Not the older
  Inkling/gfx1031 draft. [Taps and conditional counts](../H-phoenix-agentops-wide/README.md#paid-prefix-study).

### H-phoenix-hybrid-wide-http — the long B prefix overestimates full high-effort yield

- **Verdict:** rejected for rollout, Q8 DFlash2 W4, native D1, generated history
  only. 780M, same 1639 observed IDs, 3/4 correct. HTTP 38.75 → 30.32 TG/s,
  64.45 → 76.58 s requests. First-request KFD suspensions confound wall, but
  even the 531 W4 rounds only gave 2.712 IDs/70.019 ms, vs 3.014/68.61 on
  the short B sample. Don't extrapolate from that single continuation.
- Revisit if conditioning or target cost changes. [HTTP results](../H-phoenix-agentops-wide/README.md#graded-http-197k-high-effort).
- Reducing the pack from 527 to 305 MB cut proposal to 5.884 ms, but full
  197K high-effort yield stayed at 2.711, 38.78 vs 39.12 TG/s, same IDs and
  grades. Unmasking native D1 in the Q8 model didn't help consistently either.
  [Compact and conditioned trials](../H-phoenix-agentops-wide/README.md#cheaper-draft-and-d1-conditioning).

### H-phoenix-paid-depth — choosing width after draft has a cost even on W2

- **Verdict:** conditional, original UD-IQ3_S. On 224 short sampled anchors
  (Q8 DFlash2 replay + measured NextN guesses), even clairvoyant variable
  depth gives 45.75 modeled TG/s with 45/56/63 ms windows and 5.7 ms paid
  on fallback. Long B allows 50.63 at 47/59/66 + 5.7. Neither is measured
  generation. A causal D2-margin gate on compact HIP increased short sampled
  38.29 → 39.90 but decreased long 45.38 → 44.37 TG/s. At these prices
  improve conditional hits or decide *before* proposal, not just after.
- [Recurrence, suffixes and full GEN](../H-phoenix-agentops-wide/README.md#choosing-width-after-paying-the-draft).
- On full HTTP (`http5`) the gate chose 356 W4 rounds with 3.039 IDs
  each but also spent 4.732 ms on proposals in 301 W2 rounds. 39.076 →
  37.626 physical TG/s, worse KFD. Even the selected rounds only reached
  44.56 TG/s. [Results](../H-phoenix-agentops-wide/README.md#paying-for-a-decision-not-just-for-an-accepted-draft).
- CPU recurrence on the same recorded 780M
  Q8 DFlash2 + native D1 hit sequences, not an engine measurement. With
  optimistic 44/53/59 ms W2/3/4 at 34K and **4 ms** extra on a narrow
  fallback, clairvoyant paid width choice reaches 51.89 greedy, 48.43
  sampled TG/s. At 46/56/63 + 4 ms on 197K B, 52.26 and 53.22. Fixed W4
  in the same model: 45.20/42.18 short, 45.11/48.08 long. Reopen for
  better conditional predictions, not just cheaper W2 after drafting.
- [Reprice the four depth tapes](../H-phoenix-agentops-wide/reproduce.md#offline-checks).

### H-phoenix-sampled-witness — Q4 + dispersed exact rank-20 threshold

- **Verdict:** deployed opt-in on gfx1103. A per-wave disjoint residue class cuts median
  survivors from 31,298 to 9,839 on the tighter Q4 proxy. No cutoff or
  retained FP32 mismatch in 107 sampled W2 windows. High-effort 197K on
  780M: 39.014 → 40.204 physical TG/s; four requests 64.606 → 62.956 s,
  1639 identical IDs. Don't replace greedy Q3 or enable on full-logit paths.
- [Trace and HTTP](../H-phoenix-agentops-wide/README.md#disperse-exact-witnesses-instead-of-scanning-more-weights).
- Adding a rank-2 NextN screen (`mix1`) gave 40.235 TG/s, 63.080 s vs
  40.204 and 62.956 on Q4 alone in a different lease. No incremental
  HTTP win established. [Paired controls](../H-phoenix-agentops-wide/README.md#paying-for-a-decision-not-just-for-an-accepted-draft).
- Separate tables, `STRATA_PHOENIX_LM_TOP20=1`: clean Q ABBA 38.980 →
  40.034 physical TG/s, 64.376 → 63.270 s on the same four requests.
  34K/197K native sampled 40.567/37.911 → 41.225/38.928. Same greedy
  and sampled IDs, STOP/retry and live SAVE digests. +261.45 MiB. No
  reliable improvement on greedy or short tools. [Qualification](../H-phoenix-agentops-wide/README.md#integrated-qualification-deployed-elf-vs-two-independent-tables).
- `27011d0e` live on the lab host: one correct A-1337 at 41.84 TG/s.
  Keep `dbca6062` as [rollback](../H-phoenix-agentops-wide/README.md#production-receipt-27011d0e).

### H-phoenix-q5-rank — cheap exact factorization is not available here

- **Verdict:** reject simple rank truncation. Original UD-IQ3_S GDN layers
  0/16/36, 75% scalar budget retains 71–91% weight energy. At 99% all six
  factorizations exceed the original scalar budget. Also reject zero-order
  packing alone (ideal −3.31% bytes across 60 matrices). Revisit with
  structure or activation-aware training, not a byte transpose alone.
- [Probe and interpretation](../H-phoenix-agentops-wide/README.md#can-we-read-much-less-of-q5).

### H-phoenix-suffix-budget — native agreement helps throughput but delays delivery

- **Verdict:** no production switch. Original UD-IQ3_S, 780M `27011d0e`
  sampled Q4 W2 plus compact W4 verification, native D1 must agree with
  suffix lookup. On the first matched 197K four-turn pair 40.058 → 41.358
  physical TG/s, same 1639 IDs. W4 alone 52.64 TG/s for just 312 IDs.
  All four native p90 gaps rose, including 46.39 → 49.37 ms long sampled.
  W3/W4 decisions also depend on timing history. Capping wide rounds at
  10% of output count doesn't preserve delivery: W2 itself has a tail.
- `666694f8` adds [gap-budget replay](../H-phoenix-agentops-wide/README.md#width-vs-delivery-under-optimistic-prices).
  Reopen for earlier delivery or cheaper windows, not a threshold sweep.
  [Combined trial](../H-phoenix-agentops-wide/README.md#combined-q4-w2-and-lookup-on-the-new-baseline).
- [Reversal and holdout](../H-phoenix-agentops-wide/README.md#reverse-order-and-holdout):
  40.613 → 42.356 TG/s across eight requests, identical 2699 IDs and
  6/8 grades. Only 808 IDs used W4. Retry and replay kept IDs and state
  but offered 76 vs 81 drafts. Even a free W4 at this mix gives 56.15
  TG/s. The lab remains on [Q4 W2](../H-phoenix-agentops-wide/README.md#last-live-check).
