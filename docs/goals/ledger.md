# Hypothesis Ledger

Reusable findings from the [goal archive](README.md), consolidated on 2026-11-29. This is an
index of decisions and their evidence, not a new goal, experiment queue or replacement for the
reports. No new inference runs were made for this consolidation. Stable `H-` IDs name mechanisms;
update an entry when comparable evidence changes it, retaining the old conditions and links.

## Reading the ledger

- **Verdict:** `accepted` within the stated conditions; `rejected` for the tested mechanism and
  conditions, not forever; `partial` for a bounded win or incomplete qualification; `inconclusive`
  where the evidence cannot decide. Completed research can have a rejected or inconclusive result.
- **Evidence:** **E2E** = full engine/protocol/service path; **MICRO** = isolated operator;
  **TRACE** = instrumentation/captured state; **SIM** = replay/oracle/model using recorded inputs;
  **EST** = extrapolation; **UNVERIFIED** = untested assumption or explanation. A source reading
  establishes dependencies, not timing. A fixed-input replay does not establish live performance.
- Unless stated otherwise, local GPU measurements used **RX 6700 XT 12 GiB (`gfx1031`) + Ryzen
  7 5700X**, HIP, eight CPU workers. This is evidence on one RDNA2 card, not a family-wide test.
  Model names below matter: UD-Q4_K_XL, UD-IQ4_XS/NVFP4, Bartowski Q4_0 H0, Tideglass v2.1/v3 and
  Ablit49 are different baselines. The 13 Nov Qwen work is historical Flash-Next; it is not a Qwen4 baseline.
- TG/tok/s/ID/s concern generated IDs; PP concerns prefill. Separate cold start, RESTORE, TTFT,
  inter-token latency, total time to a **correct** result and success rate. A capped or wrong answer
  has no time-to-success. Grades such as 118/118 count grader checks, not independent tasks.
- Greedy ID agreement is weaker than full-logit/state parity. Fixed-placement parity is weaker
  than live equivalence. Changing CPU/GPU assignments can change arithmetic, even on forced IDs.
  Do not sum gains or trace spans from different series; trace gaps are not proven CPU stalls.

## Find or record a result

Search **all topics** from the repository root, not just this index. A mechanism can
appear on several cards or in a later qualification under different conditions.

```sh
rg -in 'KFD|page_budget' docs/goals/ledger/
rg -n '^### H-phoenix-native-k3-' docs/goals/ledger/
```

Edit the matching `H-` entry in its topic file. For a new mechanism, add a `### H-…`
heading there with its verdict, conditions, result, revisit criterion and evidence.
Use `../` for reports in `docs/goals/`. Change this index only when topics change.
For current deployments and active goals, use the [goal map](README.md).

## Qwen4-35B-A3B

| Topic | What to look for |
| --- | --- |
| <a name="qwen4-35b-a3b-on-gfx1031"></a>[RX 6700 XT · decode](ledger/qwen4-gfx1031-decode.md) | W2 roofline, residency, doorbells, CPU misses, Q4_0 and 350K |
| <a name="h-qwen4-prefill-strata-native-i8-gfx1031--the-launch-layout-and-the-arithmetic-are-separate"></a>[RX 6700 XT · prefill](ledger/qwen4-gfx1031-prefill.md) | NextN append, native INT8, dense and grouped dispatch |
| [RX 6700 XT · KFD](ledger/qwen4-gfx1031-kfd.md) | Registered backing, PTE invalidation, stalls and staging |
| [RX 6700 XT · intake](ledger/qwen4-gfx1031-intake.md) | GGUF, PLE I/O, native W2, Q8_0 and P1–P5 controls |
| <a name="h-qwen4-gsq-bf16-kv--a-native-dense-projection-is-not-always-gguf-quantized"></a>[Radeon 780M · UMA](ledger/qwen4-gfx1103.md) | GSQ, mapped roles, exact prefill, long decode and turn reuse |

## Qwen4 AgentOps · Radeon 780M (`gfx1103`)

| Topic | What to look for |
| --- | --- |
| [Qualification and deployment](ledger/agentops-release.md) | Frozen Q vs C7, quality, 1K screens (joint bounds, WY), Swift, W4, cleanup and rollback |
| [Baseline and integrated prefill](ledger/agentops-prefill.md) | Hardware, RESTORE, parking, K1–K3, admission, phase budgets and reset |
| [Tool turns and sessions](ledger/agentops-turns.md) | Wire replay, TTCC, prefix reuse, SAVE keys and reclaim |
| [QSA selection](ledger/agentops-selector.md) | QPREP, exact rescore, IU8, H13, error bounds and cutoffs |
| [Sparse attention](ledger/agentops-attention.md) | U1, QK2, PV, integer digits and rank reuse |
| [Routed and shared MoE](ledger/agentops-moe.md) | K3, IQ3/IQ4, gate/up, Down, Dm and combine |
| [GDN and dense projections](ledger/agentops-gdn.md) | Quad2c, VOPD, WMMA, Q5/Q6, CTA raster and Z retirement |
| [HC residuals](ledger/agentops-hc.md) | D4, K1, BF16 bridge, carry and recompute |
| <a name="h-phoenix-ple-striped-direct--interleave-sorted-ssd-runs"></a>[PLE and Engram](ledger/agentops-ple.md) | Row cache, unique projection, direct SSD reads and overlap |

## Cross-model and earlier work

| Topic | What to look for |
| --- | --- |
| [Numerical and measurement contracts](ledger/measurement.md) | Visit state, arithmetic, parity, noise and CPU draft controls |
| <a name="h-loopcd-adaptive--exact-opt-in-mode-no-measured-quality-or-speed-gain-at-t-08"></a><a name="h-loopcd-hidden--a-local-task-signal-not-a-qualified-warm-policy"></a><a name="h-loopcd-logits--a-different-target-policy-not-an-exact-decode-speedup"></a><a name="h-paired-q6k-head--share-the-read-before-adding-indexed-apc"></a>[LoopCD](ledger/loopcd.md) | Adaptive coda, hidden states, logits, paired head and indexed APC |
| [Prefill and serial compute](ledger/prefill.md) | MMQ, IQ layouts, LDS, dense grouping, attention and cold skips |
| [Placement and transfers](ledger/placement.md) | Routing, prefetch, expert tiers, arena swap and role reclaim |
| <a name="h-k256-selector--fewer-reads-can-help-near-cap-but-do-not-free-kv"></a>[KV and memory](ledger/kv.md) | SWA, prefix state, K256, VMM and scratch reuse |
| <a name="h-dspark-shortlist--a-cheap-head-does-not-repair-verifier-or-proposal-quality"></a>[Speculation and model changes](ledger/speculation.md) | Draft yield, DSpark, DFlash2, Polaris and weight transplants |
| [Phoenix runtime](ledger/phoenix-runtime.md) | Coda, W1, hot returns, CPU waits, ROCm, LLVM and THP |
