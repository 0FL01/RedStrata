# Goal: H-qwen4-prefill-roofline-1k

Status: active · 2026-12-04 · [Operator request](request.md)

## Objective and finish line

Identify and replace the fundamental Qwen4 prefill bottlenecks on Phoenix (RX 6700 XT, gfx1031).
1,000 tok/s is a research target, not a result or permission to change numerical quality.

| Outcome | Acceptance and primary evidence | Status |
|---|---|---|
| R1 — P0 baseline | Production-binary profile on original weights separates useful arithmetic, actual dispatch, GPU resources, transfers/overlap, and exposed stalls. Report measured ceilings and the gap to 500/750/1,000. | In progress |
| R2 — P1 scheduler | Fixed T512 attention replay separates expert row batch, weight lifetime, arithmetic and placement; price retained weights, expert-major aggregation, host spill and stream-all separately. An integrated replacement must preserve greedy IDs and live state across serving, vision, STOP and SAVE/RESTORE. | In progress |
| R3 — P2/P3 compute | Capture real inputs/routes and replay original expert and dense weights; compare actual product dispatch/time/error against the existing arithmetic. Qualify changes on logits, routes, greedy IDs and graded work; report approximate trade-offs separately. | Pending |
| R4 — P4 integration | Commit qualified replacements to RedStrata `main`, remove superseded Qwen4-only paths, build production binary and measure the combined 64K E2E workload and new roofline. Record misses, remaining limits and binary receipt. | Pending |

## Boundaries

- Production starts at `96e246b9`: original split UD-IQ3_S, original projector, 200,000 cells,
  Q8_0, direct SSD Engram, native MTP W2; preserve vision and existing sessions. Greedy is for
  matched comparisons, not a production sampling change. Keep decode and Flash-Next working.
- Scope: Qwen4 prompt execution under `src/prefill/`, its actual kernels, GGUF/weight lifetime,
  serving/state consumers as needed, and R&D documentation. No production flag graveyard;
  use the previous binary and git for rollback. Do not touch the 780M work or dirty checkout.
- Guard and serialize gfx1031 experiments. Follow-up instruction: “замеры на 64к контекста гонять,
  что бы время на тестах сэкономить”; use the matched 64K tape for model-level comparisons, no
  longer runs. Keep 200K capacity. Temporary probes and raw traces live outside source. Use a
  `general` reviewer for parity and measurement.

## Initial plan and current checkpoint

1. **R1, current:** Profile the exact production binary in a separate arm, with a matched
   fixed-T512 stream-all discriminator. Scale the model-level controls to the 64K tape, not to
   near-capacity. Separate kernel sums, DMA occupancy and timeline overlap; derive useful op
   counts from actual shapes/replay rather than marketing active parameters. Compare donors
   against observed Qwen4 behavior.
2. **R2:** Price a one-layer retained-weight schedule over 2/4/8 adjacent T512 microbatches
   before expanding the stateful scheduler. Preserve per-layer causal order and per-microbatch
   arithmetic; validate the reusable bank and staging/host traffic with the same routed tape.
3. **R3:** Replay original weights and activations through grouped MMQ, FP16-dequant/rocBLAS and
   native RDNA2 DOT4. Test independent gate/up and down choices; screen dense MMQ with the K-quant
   gate in a factorial comparison. Advance only mechanisms with measured headroom.
4. **R4:** Qualify integrated replacements at 64K, verify output and committed state, preserve the
   old binary, push to `main`, and reprofile. Reorder these steps when the critical path moves.

## Starting evidence and decisions

- [First production profile and 64K screen](recon.md): 278.40 → 548.93 tok/s with both MMQ
  gates, but not exact. The same-T512 stream-all probe loses with identical IDs. Isolate compute
  gates and preserve a separate, fixed-arithmetic retained-weight replay. The working engine
  and production defaults are unchanged.
- [Real-weight DOT4 replay](dot4-replay.md): five IQ products match pinned MMQ bitwise.
  The adapted Q4_K/Q5_K contract also matches pinned MMQ on the tested products; Q4_K down
  is faster, while exact Q5_K GDN is slower than pinned MMQ. The down-only live pair matches
  all 36 IDs and SAVE in the fast lane; its wall delta needs repetition. Neither changes
  the production FP16/FP32 contract. Keep live arithmetic and scheduler validation independent.
- [Actual 64K route accounting](recon.md#64k-route-and-matrix-capture): 1,288 GB payload, of which
  1,276 GB are repeat copies. A fixed 256 MiB bank at spans 1,024/2,048/4,096 makes the exact
  MMQ leaf faster, but the FP16 fallback leaf slower despite much less traffic. A separate
  candidate reprofile moves `wait copy` from 12.5 to 19.5 s as arithmetic falls.
- [Earlier bring-up RECON](../qwen4-gfx1031/recon.md), [prefill results](../2026-12-04-qwen4-prefill-gfx1031.md),
  [ledger](../ledger/qwen4-gfx1031-decode.md#qwen4-35b-a3b-on-gfx1031). Main source starting point `fb75c186`; benchmark the
  actually deployed `96e246b9` binary independently of the source checkout.
- Prior 64K qualification: 268.64 tok/s, 244.032 s to first ID, exact output; earlier T1024 changes residency,
  compute shape and copy schedule together and diverges at cold output index 12 at 32K. Deeper routed
  copy credits were negative. Neither observation isolates layer-major reuse.
- Prior 32K gate-off trace: 419,721 expert DMA visits; the 6.118 s `wait copy` event bucket is not the
  total copy-engine service time or a measured counterfactual. Prior select/NextN timer gains do not add.
- Work separately from the dirty local `main`; task commits must reach `origin/main` without including
  concurrent 780M files. No engine replacement or new throughput claimed at intake.

## Execution loop

Profile → hypothesize → probe → measure → implement only if justified → qualify → commit/push → reprofile.
Stop a route on measured disproof, not on the first diagnostic approximate-ID mismatch. Do not reopen
rejected routes without new evidence. Stop the goal only when the outcomes close or there is a proven
external block or no remaining falsifiable in-scope hypothesis; record the reason and smallest unlock.

## Current checkpoint

- **2026-12-05, route change ([large chunks](large-chunk.md)).** The operator asked for aggressive
  optimizations. MMQ for experts and dense products plus `--prefill 4096` on the unchanged
  `96e246b9` binary: 16K **288.70→926.77**, 64K **278.40→895.41** tok/s; `wait copy` 21 ms.
  Deployed as `qwen4-pp1k-96e246b9` (config only). The arithmetic change is the operator's
  decision; teacher-forced top-1 and first-window KL show no loss on two texts, not bit parity.
  Next: batch the native NextN prompt append (~0.14 ms/token; 1,055 tok/s at 16K without MTP).
  The T512 retention, aggregation and DOT4 routes below predate this and are superseded unless
  a T4096 profile shows their bottleneck again.
- **2026-12-05, [batched NextN prompt append](nextn-prompt.md), commit `3d3285b1`.** Replaces
  the per-row NextN prompt path (and `STRATA_NEXTN_PROMPT_CHUNK`): 64K **914.62→1,056.67**
  tok/s on the same build, same 36 IDs and W2 counts. Deployed as `qwen4-pp1k-3d3285b1`;
  serve smoke (warm appends, vision, SAVE/RESTORE, STOP) passed. **The 1,000 tok/s target is
  reached at 64K.** Next: reprofile T4096 for the remaining HC/GDN/QSA/expert costs.

### Earlier checkpoint (T512, production arithmetic)

- **GPU work resumed by the operator.** The Q4_K down ABBA interrupted before its final stock
  arm is not a complete repeat. Keep new runs in the guarded serial queue and preserve the
  prior service state around each benchmark.
- The first `general` review led to per-layer, fixed-T512 replay instead of porting either donor
  scheduler. On the private model prototype the follow-up review found an unpinned-stager deadlock
  and a legacy checkpoint hazard. The probe now admits native W2 serving with fully pinned experts
  only, fences on exit, never marks an incomplete span reusable, and checks scheduler engagement,
  copy/hit counts, the 512-row partition, greedy IDs, draft counts, live hashes and SAVE bytes.
- [Engaged 64K slice prototype](recon.md#engaged-64k-slice-prototype-separate-arithmetic-lanes):
  best exact 269.48→289.63 PP at span 4,096; best fast 516.33→560.18 PP at span 2,048.
  All 36 IDs, live hashes and SAVE bytes match *within each lane*. Combined MMQ remains
  approximate against production. The bank-off control prices retention, not pure traversal:
  this prototype repeats setup and fences, and lacks PLE lookahead. Exact span 2,048 was slower.
- The first IQ-only DOT4 64K arm stopped at the watchdog, but all subsequent KFD/HIP diagnostic
  arms completed with identical IDs and state. Long waits overlap queue evictions on both
  products; reclaim mitigation removes USERPTR and leaves SVM evictions. It does not explain
  the old unreproduced stall or establish a clean speed delta. Independently price the compact
  ragged worklist with unchanged K accumulation.
- The next private scheduler is a single `run_impl` submission loop with one QSA step upload
  per span, restored PLE read-ahead, and a compute-to-copy bank release event at each layer/span
  boundary. Run the same engagement/byte smoke before measuring it at 64K; the slice numbers
  alone cannot reject that architecture.
- [Expert-major checkpoint](aggregation.md#guarded-merged-row-replay-on-gfx1031): fixed J32
  aggregation more than halves device leaf time at span 4,096 on two real inputs, with exact
  activation and down bytes. Unguarded CPU simulation does not substitute for GPU timing.
  The combined 64K ranked tape shows 32 MiB is insufficient at 1,024 for most span/layer pairs.
  Use 64 MiB total Dm for the one-layer 1,024 engine proof and the stock router-K combine, then
  consider a bounded ordered pool for larger spans. Qualify reclaim policy independently on
  the deployed ELF; run NextN and dense arithmetic leaves independently.
- [Layer-8 engine proof](aggregation.md#layer-8-engine-proof-on-gfx1031): merging two T512
  microbatches into one expert-major span inside the engine is exact at 64K (36 IDs, W2, live
  hashes, v2 SAVE) and removes 8,847 copies (12.90 GB); PP 284.79→286.15 tok/s on one pair,
  inside noise. STOP, refused SAVE and RESTORE pass in the smoke. Next: the all-IQ-layer build
  (23 layers, compiled, not run), then same-build 64K A/B, then the fast combined lane separately.
- [Reclaim policy ABBA](dot4-replay.md#reclaim-policy-on-the-deployed-elf-cold-64k-abba): exact
  on the deployed ELF, no throughput gain (stock 283.31/284.06, mitigation 283.37/280.40 tok/s).
- No production path has been replaced yet. Preserve the active `96e246b9` binary and only
  publish a replacement after the corresponding full-model state and quality gates pass.
