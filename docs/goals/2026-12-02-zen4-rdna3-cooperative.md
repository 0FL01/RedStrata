# Goal: Zen4 + RDNA3 cooperative draft execution

Status: active
Source: [request and initial plan](zen4-rdna3-cooperative/request.md)
Last updated: 2026-12-02

## Objective

Make DFlash2 and multi-token Inkling faster on Ryzen 7 7840HS plus Radeon 780M `gfx1103` by treating CPU, GPU and shared memory as one execution engine. Integrate and deploy measured winners; keep and explain measured no-ship decisions.

## Frozen contract

| Outcome | Source | Acceptance and primary evidence | Status |
| --- | --- | --- | --- |
| R1: test cooperative BF16 attention and the specialized head first | P1, P2 | Guarded leaf and E2E comparisons on Phoenix, with real weights and proposal activations; same greedy IDs and placed target between before/after arms. Compare CPU/GPU attention with GPU-only, and GPU head with the current head before considering a CPU partition. | in_progress |
| R2: follow remaining performance evidence | P3–P5 and execution instructions | Use working hypotheses from CPU small-M, dynamic shortlist, CPU draft/overlap and APU contention; record perf and acceptance decisions, and reprofile after material improvements. Keep this plan and the hypothesis ledger current. | pending |
| R3: integrate and qualify winners | Final delivery instructions | `origin/main` contains qualified changes; report throughput, acceptance, proposal and verification latency, prefill, long context and memory footprint against relevant controls. | in_progress |
| R4: production on Phoenix | Final delivery instructions | Build and deploy the qualified binary/configuration, check the actual worker executable and complete HTTP inference. Report remaining bottlenecks and production state; do not activate a losing path merely because a leaf kernel wins. | pending |

Constraints: AMD RDNA2/RDNA3 HIP and Inkling only. Guard all measurements; compare token IDs on the same GPU, model, input and greedy settings. Keep the existing default path unless a default change is qualified. At most three subagents concurrently; use `general` for review. Keep raw experiments in the run cache and record reusable evidence in the ledger.

## Change envelope

- Start at `src/poly/dflash2/runtime.hip`, its attention/projection helpers and shared native kernel entry points. Touch the target verifier and production configuration only for measured dependencies of cooperative execution. Keep Qwen and unrelated backends out of the diff.
- Temporary C++/HIP prototypes, full-width replays, real inference, traces and perf counters are in scope. Use `~/.cache/opencode-tmp/opencode/polystrata-runs/zen4-cooperative/`; no weights, tapes or dumps in Git.
- Keep production and unrelated dirty working trees separate from the benchmark sources. Publish task commits to `origin/main` without overwriting existing history.

## Current checkpoint

- Closes: R1/R3 qualification of opt-in compact WMMA and packed head; R2 screen of hardware leaves and dynamic shortlist.
- Next: qualify the cleaned opt-in production code and the 64K resume, then commit the GPU wins. Use compact WMMA as the new control. Test the exact VNNI vocabulary split, Q4_K/Q6_K projection leaves and full CPU drafter on the captured real inputs. First live shortlist challenger: 1,316 rows from committed top-128 ×8 plus recent context.
- Compare separate same-placement and same-reserve arms. Revisit service policy only after the long-context and token-gap controls. Bare W1 is a speed reference, not fixed-placement parity.

## Current state

- Phoenix has 8 physical cores (SMT pairs `0/1`, `2/3`, …), 1 MiB L2/core and 16 MiB shared L3. CPUID reports AVX-512 BF16, VNNI, VBMI and VBMI2. Production is initially on the `92da40f54f5c-gfx1103` W1 binary.
- Control source starts at `64b1863b`. Both ordinary checkouts are dirty/diverged; use an isolated checkout and isolated run on Phoenix.
- Prior measured [exact-window results](rdna3-exact-engine/experiments.md): 8K K3 **17.87 tok/s / 148.63 ms p90**, 78/144 accepted, vs bare W1 **17.98 / 56.43 ms**. At 64K the exact K3 path was **11.65 / 188.62 ms** vs W1 **14.45 / 70.62 ms**. ID parity alone did not qualify rollout.
- First P2 A/B: [receipts and interpretation](zen4-rdna3-cooperative/experiments.md#p2-packed-q5_k-head). Identical IDs and acceptance at equal placement; small proposal reduction at 8K, no established throughput win.
- Compact WMMA and packed head reduce 8K proposal **21.74 → 16.04 ms** and reach **18.83 tok/s** at 2,468 resident experts, or **18.87** with 14 more resident experts at the same reserve. At 4K compact WMMA reaches **24.29 tok/s** vs bare W1 **18.32**, but p90 is **139.51 vs 55.44 ms**. At 64K compact W4 remains slower than bare W1 (**12.18 vs 14.36**). [Measurements and limitations](zen4-rdna3-cooperative/experiments.md#p1-compact-gpu-bf16-ring).

## R&D handoff

- Confirmed by previous work: verifier and residency dominate total cost; compare deployment against bare W1 as well as proposer alternatives against loaded W1. Static prompt shortlist lost useful acceptance. The user's cooperative and specialized-head pilot numbers are reported inputs, not reruns from this checkpoint.
- Check next evidence in Phoenix run `zen4-cooperative/`, using the prior guarded workload and live environment in `rdna3-exact-engine/qualify-whole.sh` and `baseline/live.env`.

## Checkpoint history

- 2026-12-02: isolated gfx1103 build at `64b1863b`; guarded P2 ABBA and 4K holdout complete. Advance P1; do not promote the P2 probe from throughput alone.
- 2026-12-02: first P1 hybrid/WMMA A/B, compact WMMA rerun and head trace complete. Real-head witness exact at K3. P4 serial-tape replay restores paid-round counts with recent committed target top-k; proceed to live challenger.
- 2026-12-02: opt-in compact WMMA and packed head ported to the tracked runtime. `general` found a missing generic gfx11 device macro; both guards now include it. Offline `gfx11-generic` emits WMMA without a trap, and `gfx1031` compiles the FP32 fallback. Guarded gfx1103 release same-placement loaded W1 comparisons match all 128 IDs at 4K and 8K.

## Execution and completion

Profile → hypothesize → temporary experiment → measure → analyze → implement → E2E → commit and push → reset baseline. Keep the plan editable when observations change the next experiment. Stop when no promising falsifiable experiment remains in scope, with all outcomes accounted for and a production receipt in this goal.
