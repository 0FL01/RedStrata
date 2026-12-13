# R&D anchor — `docs/goals/`

Start here before repeating an experiment. The [Hypothesis Ledger](ledger.md) indexes reusable
findings, including negative results and the conditions that would justify a retest. Search all
[topic files](ledger/) with `rg -in 'mechanism' docs/goals/ledger/` from the repository root. The goal
documents and their working directories remain the primary evidence: contracts, evolving plans,
measurements, reviews and artifact locations. This index does not reopen their execution plans.

[Phoenix AgentOps single-stream 50–60 TG/s](H-phoenix-agentops-wide/README.md) — target not reached.
Sampled W2 deployed (38.980 → 40.034 physical TG/s at 197K, four high-effort requests).
[Why the faster wide trial stayed out](H-phoenix-agentops-wide/README.md#reverse-order-and-holdout).

[Inference cleanup: scope, eight steps and verification](2026-12-12-inference-cleanup.md).

## Phoenix Qwen4 AgentOps — Q4 sampled head deployed on the lab host

[Original UD-IQ3_S on the 780M (`gfx1103`)](H-qwen4-uma-agentops-gfx1103/README.md):
[Native W2 `27011d0e` is live](H-phoenix-agentops-wide/README.md#production-receipt-27011d0e).
[Cleaned Q `dbca6062` is the immediate rollback](2026-12-12-inference-cleanup.md#production-receipt).
[Previous Q `b7c76aa2` and C7 remain separate rollbacks](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#qwen4-lab-cutover-on-phoenix-nxm-2026-12-12).
Use [short 64K checks](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#pareto-choice-and-short-64k-check-2026-12-12)
for this lab. Keep physical 200K, native W2, task quality and session isolation.
The 1,000 PP research target is deferred, not achieved.

## Phoenix Qwen4 UMA long-context exact decode — active

[Long-context exact decode of UD-IQ3_S on the 780M toward 40+ TG at 196K](H-qwen4-uma-long-decode-gfx1103/README.md):
QSA exact register scorer, bound-certified compressed indexer, context-sensitive top-k, and post-selector decode roofline.

## Phoenix Qwen4 UMA exact prefill — active

[Exact prefill of the original UD-IQ3_S on the 780M toward 450–500+ PP](H-qwen4-uma-exact-prefill-gfx1103/README.md):
roofline, routed tile waste, LDS-bound exact attention, qualified packages.

## Phoenix Qwen4 UMA decode acceleration — active

[Single-stream W2 decode on the 780M toward 40+ TG](H-qwen4-uma-decode-accel-gfx1103/README.md): round anatomy,
rejected overlaps, qualified exact kernel package.

## Phoenix Qwen4 numerical stabilization — active

[32K holdout replay, layer probes and deployment gates](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md).

## LoopCD goal — stopped 2026-12-05

**Inkling-2-Mini: Native Adaptive LoopCD Architecture on RDNA2** — [report](2026-11-29-native-adaptive-loopcd.md).
Shipped opt-in as `STRATA_INKLING_LOOPCD` (`39e499af`, [engine docs](../INKLING2.md)), exact against the serial
reference; production runs adaptive ω .5 on the user's choice. No quality or speed gain was measured at T 0.8:
[Adaptive](ledger/loopcd.md#h-loopcd-adaptive--exact-opt-in-mode-no-measured-quality-or-speed-gain-at-t-08).
Earlier pilots: [Hidden](ledger/loopcd.md#h-loopcd-hidden--a-local-task-signal-not-a-qualified-warm-policy),
[Logits](ledger/loopcd.md#h-loopcd-logits--a-different-target-policy-not-an-exact-decode-speedup),
[paired head](ledger/loopcd.md#h-paired-q6k-head--share-the-read-before-adding-indexed-apc).

External papers, pinned donor checkouts and official model config/template files are in the
repo-root `.artifacts/` directory. It is **local and gitignored**, not part of this tracked index;
its own `.artifacts/README.md` records provenance and download commands. No model weights are
stored there. Prior local RECON stays here, not in `.artifacts/`.

## Architecture and measurement boundaries

- [Engine reference](../INKLING2.md) and [loop dependency graph](arch-decode-recon/loop/loop-dependency-graph.md):
  24 physical layers, 48 logical visits. Zero-based prelude visits `0–5` use physical `0–5`;
  core visits `6–17`, `18–29`, `30–41` each use physical `6–17`; coda visits `42–47` use physical
  `18–23`. Weights are shared across core passes; KV and convolution histories are visit-specific.
- There are eight full-context visits (`5,11,17,23,29,35,41,47`) and 40 SWA visits. A full-context
  query scans history; eight visits does **not** mean eight cached rows read per token.
- At visits 18 and 30, completed core block outputs are published to immutable message banks and
  residual restarts from the saved prelude. Coda inherits pass 3's live depth/residual, not those
  banks. `layer_head`, grouped `heads()` and `layer_tail` are distinct dependency boundaries.
- Model, placement and verifier policy are part of a baseline. Early UD-Q4_K_XL, UD-IQ4_XS/NVFP4,
  Bartowski Q4_0, Tideglass v2.1/v3 and Ablit49 records are **not interchangeable**. A task grade
  such as 118/118 is a grader result, not an Ablit49 benchmark.
- [Evidence labels and interpretation](ledger.md#reading-the-ledger) distinguish E2E, MICRO,
  TRACE, SIM, EST and UNVERIFIED. Same-placement parity does not establish live-placement parity;
  a faster token stream does not establish less time to a correct answer. Do not add gains from
  different series or treat a completed investigation as a successful optimization.

## Goal map

Status below is historical, not a live service inspection. See each deployment receipt and
[current runtime documentation](../INKLING2.md) before selecting flags or a production baseline.
Unless a row says otherwise, it concerns Inkling on RDNA2.

| Goal / primary record | Outcome and useful handoff |
|---|---|
| [Qwen4 GSQ-RCO on Radeon 780M](2026-12-08-qwen4-gsq-rco-780m.md) | Native IQ1_M and about 14% faster GSQ decode on 780M. Compared both tables; original model retained after the strict task gates. |
| [Qwen4 Long Horizon prefix reuse](2026-12-06-qwen4-long-horizon.md) | Active: exact native MTP turn rewind and STOP/retry on RX 6700 XT and Radeon 780M. |
| [Qwen4-35B-A3B with native MTP and vision on RX 6700 XT](2026-12-04-qwen4-gfx1031.md) | Production bring-up complete, gfx1031. Original split UD-IQ3_S and F16 projector; native W2 and direct SSD PLE, 200,000 cells, `high`. See the [current Q4_0/c3200 deployment](H-qwen4-decode-roofline/README.md#deployed-baseline-200k-q4_0-and-c3200). |
| [Qwen4 UD-IQ3_S prefill on Phoenix RX 6700 XT](2026-12-04-qwen4-prefill-gfx1031.md) | Complete for this round. Exact NextN/QSA deployed; 198K cold PP 255.42→269.11 with identical IDs. 64K expert pair is an unshipped trial. |
| [H-qwen4-prefill-strata-native-i8-gfx1031](H-qwen4-prefill-strata-native-i8-gfx1031/README.md) | Eight exact Prefill paths shipped on Phoenix; Q8_0 c2560 and HC preserved as rollback. 1,350+ PP is from the split 200K Q8_0 benchmark, not today's all-DEVICE Q4_0 profile. |
| [H-qwen4-decode-roofline](H-qwen4-decode-roofline/README.md) | Active: Phoenix native W2 only; W3/W4 retired from scope. Q4_0 physical 200K, c3200 (3,606 slots). 120 TG not yet qualified. |
| [H-qwen4-prefill-roofline-1k](H-qwen4-prefill-roofline-1k/README.md) | Active on Phoenix, gfx1031. MMQ + T4096 + batched NextN prompt append deployed 2026-12-05: 64K **278→1,057** tok/s. Target 1,000 reached; reprofiling. |
| [Qwen4 at 200,000 cells on Radeon 780M](2026-12-05-qwen4-nxm.md) | Deployed on `phoenix-nxm`, gfx1103. Original UD-IQ3_S, W1, Q4_0 KV and direct SSD PLE; 198,051 fresh input IDs at **185.4** prefill tok/s. Inkling rollback kept. |
| [Native Qwen4 UMA decode roofline on 780M](H-qwen4-uma-decode-roofline-gfx1103/README.md) | Active. Clean main 32K W2 **21.99 tok/s**; isolated CPU/GPU stream **48.03/86.29 GB/s**, concurrent **71.46 GB/s total** (8 CPU workers). |
| [Qwen4 W2 decode on Radeon 780M](780m-qwen4-decode/README.md) | Read native expert rows in place on the CPU: 16K decode **9.87–10.12 → 19.59–19.62 tok/s**, all 96 IDs match. |
| [Tideglass Ablit49 prefill and decode on Radeon 780M](2026-12-04-ablit49-gfx1103.md) | Active, gfx1103. Batched NVFP4 opt-in: **36.2–37.0 → 277.2–278.9 tok/s** at 2K; 197,399-token HTTP gate passed. W1 still about 55 ms on the short forced tape; profile slots, dense Q8 and the new grouped path separately. |
| [Phoenix memory lifecycle (KV/VMM stalls, THP experts)](2026-12-04-phoenix-memory-lifecycle.md) | Complete, gfx1103, ROCm 10.2. Expert-cache shrink slept a full 100 ms VRAM wait (fixed opt-in `STRATA_PHOENIX_UNMAP_BASE`, rare in serving); KV trim/regrow rare in production; verified THP removes the mapped-expert penalty but an all-mapped oracle gained only −0.33/−0.53 ms at 4K/64K with unreliable huge-page supply: no tier. |
| [ROCm 10.2 migration and RECON on Radeon 780M](2026-12-04-rocm102-migration.md) | Complete, deployed 2026-12-04 on phoenix-nxm: ROCm 10.2 + `BF16_EXACT` + `KQ_UNIFORM`, 4K W1 50.4→46.3 ms, 64K 63.9→59.7, SAVE byte-identical, rollback to 7.13 kept. Same-commit SDK gain −1.7…−2.7% (build side); long cold prefill +1.77% at 128K (LLVM 24 far H2 VOPD loss); ROCr no longer spins; device routing ceiling 0.6 ms. |
| [Exact W1 decode speedup on Radeon 780M](2026-12-03-rdna3-decode-speed.md) | Closed unmet: best 4K 46.3–46.5 ms vs the 45.0 ms threshold (−8% from 50.2–50.6); BF16-exact controllers and uniform dense loads ship in production via the ROCm 10.2 goal. |
| [H-lookahead-kv on Radeon 780M](2026-12-03-lookahead-kv.md) | Complete, rejected. MiniMax-M4-style two-visit KV lookahead: active KV is already GPU-resident; L2 retention, translation and DRAM-slack bounds give an oracle ceiling of ≤0.35–1.8% of a 64K token vs the 5% gate. |
| [Native verifier and shadow experts on RX 6700 XT](2026-12-03-native-verifier-shadow.md) | Active. Full Polaris input/keep tapes and paid native windows; a colocated low-bit bank did not preserve quality or eliminate the CPU join. |
| [Native agent continuations on Phoenix](2026-12-03-native-agent-continuation.md) | Complete. Short-session cache minimum and RAM-gated trim deployed on 780M; 16K OpenCode −8.6% against original D2. Micro-prefill and paired W1 remain opt-in; no client changes. |
| [3 Dec: Polaris Draft Kit on RX 6700 XT](2026-12-03-polaris-draft-kit.md) | Ablit49: seeded fixed banks cut a first 323-ID record conversion from 7.33 to 5.87–5.97 s; two ordinary chat tasks passed both orders. Mixed decode and 8K review still favour production HIP. Separate [build and launcher](polaris-draft-kit/); no service change. |
| [Native Phoenix UMA execution](2026-12-02-phoenix-native-uma.md) | Complete, gfx1103: adaptive D2 deployed. Original vs D2 + opt-in title excerpt **313.01→201.09 s** on the 32K OpenCode sequence. 64K graded tasks tied 2/4; the combined pack/elastic profile lost a repeated 128K tool call and was rolled back. B1–B3 remain backlog. |
| [2 Dec: RDNA2 transfers on Phoenix](2026-12-02-rdna2-ports-phoenix.md) | Deployed: 64K→short shrink-turn TTFT 7.21→3.53 s; exact small GEMM +1.4%/+2.8% fresh 4K/8K prefill. The 64K continuation used CPU experts at every decode position. |
| [2 Dec: native loop-behind decode on RDNA3](2026-12-02-rdna3-loop-behind.md) | Phoenix: exact recycled P1 + compact proposals installed as a separate 8K greedy worker. Warm repair 22.88 → 21.09 s, same IDs, higher p90. The 200K API stays on W1; the 64K continuation offered zero guesses. |
| [2 Dec: RDNA3 native SWA compaction and hot replay](2026-12-02-rdna3-swa-hot-replay.md) | Production stabilized on Phoenix; protected headroom and the 4096/1536 MiB hot profile deployed. Further R&D stopped on request. |
| [2 Dec: RDNA3 native prefill acceleration](2026-12-02-rdna3-native-prefill.md) | Active on Phoenix, Radeon 780M. Starts from the routed MMQ traces and real-weight RECON. |
| [1 Dec: RDNA3 native prefill and decode, phase 2](2026-12-01-rdna3-native-phase2.md) | Complete, deployed on Radeon 780M: 267–269 prefill and 17.71–17.73 W1 tok/s at 4K. |
| [1 Dec: exact grouped DFlash2 on Radeon 780M](2026-12-01-gfx1103-dflash2-verifier.md) | Complete. Fixed W1 parity in the pilot; retained production W1 after the 8K and latency checks. |
| [13 Nov: RDNA2 adopt boost](2026-11-13-rdna2-adopt-boost.md) | **Qwen history, outside current scope.** R1, B/C measurements, publication and bounded deployment verified; unfinished R2–R4 qualification waived, not passed. |
| [21 Nov: native backend](2026-11-21-inkling2-mini-rdna2.md) | Completed native UD-Q4_K_XL backend, tokenizer and serving checks. |
| [21 Nov: throughput](2026-11-21-inkling2-rdna2-throughput.md) | Growing KV, MMQ, larger batch and trained profile shipped as a configuration bundle. |
| [21 Nov: prefill attention](2026-11-21-inkling2-prefill-attention.md) | Flash attention and direct staging shipped; registration has a first-use cost. |
| [21 Nov: decode](2026-11-21-inkling2-decode.md) | Decode kernels, swaps and lower reserve qualified together. |
| [21 Nov: dense decode](2026-11-21-inkling2-dense-decode.md) | Grouped projections and head improvements; packed duplicate weights rejected. |
| [21 Nov: decode stalls](2026-11-21-inkling2-decode-stalls.md) | Edge weighting, launch reductions and coalesced attention; host page cache materially changed timings. |
| [21 Nov: vision](2026-11-21-inkling2-vision.md) | CPU projector and real-image HTTP checks completed; not a throughput study. |
| [21 Nov: DSpark](2026-11-21-inkling2-dspark.md) | Speed target unmet; sampled Russian regressed; deployed without drafter. |
| [21 Nov: DSpark / pinned MoE](2026-11-21-dspark-decode-speed.md) | Speed target unmet; core pinning and device routing rejected. |
| [22 Nov: prefill E2E](2026-11-22-inkling2-prefill-e2e.md) | Prefill changes shipped; compare the direct final configuration, not summed patch gains. |
| [23 Nov: launch bound](2026-11-23-inkling2-decode-launch-bound.md) | Selected fusions shipped; graphs, broad fusion and spin changes did not qualify. |
| [23 Nov: decode throughput](2026-11-23-inkling2-decode-throughput.md) | Partial: attention tuning shipped, requested decode target not met. |
| [23 Nov: fork vectors](2026-11-23-inkling2-fork-vectors.md) | Selected donor mechanisms shipped; H2 attention is an opt-in numerical change. |
| [23 Nov: next levers](2026-11-23-inkling2-next-levers.md) | NVFP4 scale-bits/down-tail work shipped; routing and lending did not qualify. |
| [24 Nov: architecture contract](2026-11-24-inkling2-architecture-aware-decode-recon.md), [results](2026-11-24-inkling2-architecture-aware-results.md) | RECON complete, speed target unmet. [Working evidence](arch-decode-recon/research-manifest.md): placement, arithmetic, lossless KV and controller lifetime. |
| [24 Nov: decode implementation](2026-11-24-inkling2-decode-implementation.md) | NVFP4 scale-select shipped opt-in; VOP3 leaf win did not survive engine checks. |
| [24 Nov: Q4_0 decode](2026-11-24-inkling2-q4-0-decode.md) | Four-row slots and grouped dense shipped; separate baseline from earlier NVFP4. |
| [24 Nov: DSpark disk](2026-11-24-inkling2-dspark-disk.md) | Persistence and draft budget shipped, live speculation qualification unmet. |
| [24 Nov: exact DSpark throughput](2026-11-24-inkling2-dspark-exact-throughput.md) | Fixed-placement attention wins; live exact verifier remained slower than serial. |
| [24 Nov: weight execution](2026-11-24-inkling2-weights-execution.md) | Keep H0. [Weight evidence](inkling2-weights/f0-precision-report.md): H1–H3 benefits inconclusive, A1 experimental only. |
| [25 Nov: exact SWA compaction](2026-11-25-exact-swa-memory-compaction.md) | Borrowed staging selected; parity conditional on placement. Later deployment below. |
| [25 Nov: sampled agent mode](2026-11-25-tideglass-agent-mode.md) | AVX2 full-vocabulary sampler qualified separately from greedy and cold prefill. |
| [25 Nov: exact 64K decode](2026-11-25-tideglass-exact-64k-decode.md) | Target unmet; CPU-late work identified, tested changes did not clear controls. |
| [25 Nov: adaptive global KV](2026-11-25-adaptive-global-kv/README.md), [production decision](2026-11-25-adaptive-global-kv/production.md) | Dense global Q8 + exact compact SWA shipped; K256, V4 and H2 remained off in service. |
| [25 Nov: native donor RECON](2026-11-25-rdna2-native-donor-recon.md) | Completed through 26 Nov. [Integration handoff](native-donor-recon/integration.md), not a deployment. |
| [26 Nov: KV quant v3](2026-11-26-kv-quant-v3.md) | Research complete; V6R reader/integration and quality qualification not complete. |
| [26 Nov: native DFlash2](2026-11-26-native-dflash2.md) | Fixed-placement wins did not qualify the interactive production target; dense W1 retained. |
| [27 Nov: hot session cache](2026-11-27-hot-session-cache-swa-replay.md) | Full-tip parking, exact SWA replay and tiered cache deployed. |
| [27 Nov: Tideglass v3](2026-11-27-tideglass-unbound-v3.md) | v3 deployed after task/time comparison, not on short throughput alone. |
| [28 Nov: NVFP4 mixed prefill](2026-11-28-native-nvfp4-mixed-prefill.md) | Missing MMQ eligibility fixed; first-use registration cost separated from hot execution. |
| [28 Nov: upload stall](2026-11-28-rdna2-expert-upload-stall.md) | Safe reclaim opt-in deployed for observed USERPTR/SVM eviction stalls. |
| [28 Nov: unified arena](2026-11-28-unified-vram-arena.md) | Scratch alias, fitted stage and decode-stage handoff deployed; later prompt-tail/in-place prototypes not deployed. [Request](unified-arena/request.md), [initial plan](unified-arena/initial-plan.md). |
| [28 Nov: mixed W1](2026-11-28-native-mixed-w1.md) | Restricted rule deployed; all-resident arithmetic change remains separate. [Request](mixed-w1/request.md), [initial plan](mixed-w1/initial-plan.md). |
| [28 Nov: cold expert skip](2026-11-28-cold-expert-skip.md) | Policy d deployed; follow-up f1/f3 rejected on 29 Nov. [Request](cold-skip/request.md). |
| [1 Dec: RDNA3 exact multi-token](2026-12-01-rdna3-exact-multitoken.md) | Gfx1103 W2–W8: routed weight reuse and exact KV/projection experiments. [Measurements](rdna3-exact-engine/experiments.md). |
| [2 Dec: Zen4 + RDNA3 cooperative draft](2026-12-02-zen4-rdna3-cooperative.md) | Compact BF16 WMMA, packed Q5_K and CPU shortlist shipped opt-in; verified Phoenix binary, primary policy remains W1. [Measurements](zen4-rdna3-cooperative/experiments.md). |
