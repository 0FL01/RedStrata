# Goal: Zen4 + RDNA3 cooperative draft execution

Status: active
Source: [user request](zen4-rdna3-cooperative/user-request.md) and [initial plan](zen4-rdna3-cooperative/request.md)
Last updated: 2026-12-02

## Objective

Make DFlash2 and multi-token Inkling faster on Ryzen 7 7840HS plus Radeon 780M `gfx1103` by treating CPU, GPU and shared memory as one execution engine. Integrate and deploy measured winners; keep and explain measured no-ship decisions.

## Frozen contract

| Outcome | Source | Acceptance and primary evidence | Status |
| --- | --- | --- | --- |
| R1: test cooperative BF16 attention and the specialized head first | P1, P2 | Guarded leaf and E2E comparisons on Phoenix, with real weights and proposal activations; same greedy IDs and placed target between before/after arms. Compare CPU/GPU attention with GPU-only, and GPU head with the current head before considering a CPU partition. | verified, [reports](zen4-rdna3-cooperative/experiments.md) |
| R2: follow remaining performance evidence | P3–P5 and execution instructions | Use working hypotheses from CPU small-M, dynamic shortlist, CPU draft/overlap and APU contention; record perf and acceptance decisions, and reprofile after material improvements. Keep this plan and the hypothesis ledger current. | verified, [reports](zen4-rdna3-cooperative/experiments.md) |
| R3: integrate and qualify winners | Final delivery instructions | `origin/main` contains qualified changes; report throughput, acceptance, proposal and verification latency, prefill, long context and memory footprint against relevant controls. | in_progress |
| R4: production on Phoenix | Final delivery instructions | Build and deploy the qualified binary/configuration, check the actual worker executable and complete HTTP inference. Report remaining bottlenecks and production state; do not activate a losing path merely because a leaf kernel wins. | pending |

Constraints: AMD RDNA2/RDNA3 HIP and Inkling only. Guard all measurements; compare token IDs on the same GPU, model, input and greedy settings. Keep the existing default path unless a default change is qualified. At most three subagents concurrently; use `general` for review. Keep raw experiments in the run cache and record reusable evidence in the ledger.

## Change envelope

- Start at `src/poly/dflash2/runtime.hip`, its attention/projection helpers and shared native kernel entry points. Touch the target verifier and production configuration only for measured dependencies of cooperative execution. Keep Qwen and unrelated backends out of the diff.
- Temporary C++/HIP prototypes, full-width replays, real inference, traces and perf counters are in scope. Use `~/.cache/opencode-tmp/opencode/polystrata-runs/zen4-cooperative/`; no weights, tapes or dumps in Git.
- Keep production and unrelated dirty working trees separate from the benchmark sources. Publish task commits to `origin/main` without overwriting existing history.

## Current checkpoint

- Closes: R3 publication and R4 verified binary deployment.
- Next: publish the reviewed request-owned shortlist and verify the bounded opt-in HTTP canary and primary W1 worker. The cleaned release and restored 64K are qualified; W4 still loses to bare W1 at 64K so do not enable speculation by default.
- Use separate same-placement and same-reserve arms. Check ID parity, proposal offers and accepted rounds separately. Bare W1 is a service speed and token-gap reference, not fixed-placement parity.

## Current state

- Phoenix has 8 physical cores (SMT pairs `0/1`, `2/3`, …), 1 MiB L2/core and 16 MiB shared L3. CPUID reports AVX-512 BF16, VNNI, VBMI and VBMI2. Production is initially on the `92da40f54f5c-gfx1103` W1 binary.
- Control source starts at `64b1863b`. Both ordinary checkouts are dirty/diverged; use an isolated checkout and isolated run on Phoenix.
- Prior measured [exact-window results](rdna3-exact-engine/experiments.md): 8K K3 **17.87 tok/s / 148.63 ms p90**, 78/144 accepted, vs bare W1 **17.98 / 56.43 ms**. At 64K the exact K3 path was **11.65 / 188.62 ms** vs W1 **14.45 / 70.62 ms**. ID parity alone did not qualify rollout.
- First P2 A/B: [receipts and interpretation](zen4-rdna3-cooperative/experiments.md#p2-packed-q5_k-head). Identical IDs and acceptance at equal placement; small proposal reduction at 8K, no established throughput win.
- Compact WMMA and packed head reduce 8K proposal **21.74 → 16.04 ms** and reach **18.83 tok/s** at 2,468 resident experts, or **18.87** with 14 more resident experts at the same reserve. At 4K compact WMMA reaches **24.29 tok/s** vs bare W1 **18.32**, but p90 is **139.51 vs 55.44 ms**. At 64K compact W4 remains slower than bare W1 (**12.18 vs 14.36**). [Measurements and limitations](zen4-rdna3-cooperative/experiments.md#p1-compact-gpu-bf16-ring).
- P1/P2 build on `origin/main`: `62fe1629`. Final gfx1103 build is byte-identical to the qualified 4K/8K executable, SHA-256 `ac965b0f1bb2a30f5a929f65cb89b148b62b3b7342044290da8efe622ad52588`. It passed focused attention/MMVQ checks and the nine-case compact-mask witness for startup, saturation, circular wrap and partial rebuild.
- P4 live shortlist (CPU VNNI, 1,316 rows): 8K original **18.66–18.88 → 19.55–19.59 tok/s**, independent 8K code review **22.86 → 23.72**, with the same acceptance and all 128 target IDs on both. At 4K loses one accepted token and pays one extra round but still goes **24.25 → 24.51**. Integrate as a separate opt-in, not a dense-arithmetic replacement or a production policy change.
- Clean release 8K all-off **17.89**, compact/packed dense **18.84–18.88**, compact/shortlist **19.54–19.55 tok/s**, 78/144 and 128 equal IDs in every arm. Independent 8K **22.74 → 23.75** (88/117), 4K **24.24 → 24.49** (89/114 → 88/117), and 64K dense → shortlist **12.12 → 12.35** (68/177 → 67/180). 64K bare W1 **14.37 tok/s / 71.26 ms p90**, shortlist **175.51 ms p90**. [Qualification](zen4-rdna3-cooperative/experiments.md#release-qualification-and-reprofile).

## R&D handoff

- Confirmed by previous work: verifier and residency dominate total cost; compare deployment against bare W1 as well as proposer alternatives against loaded W1. Static prompt shortlist lost useful acceptance. The user's cooperative and specialized-head pilot numbers are reported inputs, not reruns from this checkpoint.
- Check next evidence in Phoenix run `zen4-cooperative/`, using the prior guarded workload and live environment in `rdna3-exact-engine/qualify-whole.sh` and `baseline/live.env`.

## Checkpoint history

- 2026-12-02: isolated gfx1103 build at `64b1863b`; guarded P2 ABBA and 4K holdout complete. Advance P1; do not promote the P2 probe from throughput alone.
- 2026-12-02: first P1 hybrid/WMMA A/B, compact WMMA rerun and head trace complete. Real-head witness exact at K3. P4 serial-tape replay restores paid-round counts with recent committed target top-k; proceed to live challenger.
- 2026-12-02: opt-in compact WMMA and packed head ported to the tracked runtime. `general` found a missing generic gfx11 device macro; both guards now include it. Offline `gfx11-generic` emits WMMA without a trap, and `gfx1031` compiles the FP32 fallback. Guarded gfx1103 release same-placement loaded W1 comparisons match all 128 IDs at 4K and 8K.
- 2026-12-02: real K3 CPU/GPU head leaf matched all 600,174 FP32 GPU logits and all ordered candidates, with 8% split **5.984 → 4.847 ms** at eight cores. P3 CPU VNNI leaves and P5 full CPU DFT1 replay fed the next split/overlap controls. No CPU mechanism shipped from the leaf data alone.
- 2026-12-02: live dynamic shortlist completes on two 8K inputs and the 4K prefix. General's review verified the lifetime of committed logits and pinned input/output. Before promotion, share the capability at request admission and head dispatch, validate config at load and replace the temporary thread-local bridge with explicit request state.
- 2026-12-02: exact P2 head split passes offered-ID and output-ID parity live but stays inside same-binary control variance. P5 W1 overlap pressure decreases target throughput by **7.0%** and increases package J/token by **7.45%**. Neither is a rollout path.
- 2026-12-02: Q/K/V and gate/up independent splits all lose at 8K; CPU branch time alone exceeds the GPU groups. On the full CPU control, 16 SMT threads give **40.05 ms** versus **43.60–44.48 ms** at eight physical threads, still slower than GPU.
- 2026-12-02: reviewed the tracked shortlist port. Generic gfx11 uses a different FP32 reduction than the concrete gfx1103 VNNI match, so admission now requires a concrete gfx1103 code image and rejects generic/mixed generic images. Offline compile verifies the platform fallback.
- 2026-12-02: CPU shortlist release exact same-row top-16 check passed (48/48 GPU pairs at both job counts). Final hardware build SHA-256 `8752a2cd808e3a9243faa6bb561cf9bf79da49a584762d632033d3746e58e25a`; the tested and final gfx1103 binaries are byte-identical. Retained the 64K no-rollout decision after reprofile and same-binary requalification.

## Execution and completion

Profile → hypothesize → temporary experiment → measure → analyze → implement → E2E → commit and push → reset baseline. Keep the plan editable when observations change the next experiment. Stop when no promising falsifiable experiment remains in scope, with all outcomes accounted for and a production receipt in this goal.
