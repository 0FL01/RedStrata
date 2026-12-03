# Goal: exact W1 decode speedup on Radeon 780M

Status: active
Source: operator request, 3 Dec 2026: a decode acceleration plan for RDNA3 on the RX 780M, built from
kernel-level profiling and leak measurements of the current implementation; the agent writes the goal and
work; the plan is a route that is reshaped by evidence, not a fixed sequence.
Last updated: 2026-12-03

## Objective

Ordinary serial W1 decode of Inkling-2-Mini GSQ-RCO-IQ3_S on the 780M (`gfx1103`) is at least **10% faster
at 4K** (p50 gap ≤ **45.0 ms** vs 50.2–50.6 ms on `2e03e4fe`) and **not slower at 64K**, with greedy
output IDs identical to the same-day baseline. Each lever tried ends either as a qualified opt-in or as
a recorded negative result.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the
smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or
optional source text. Finish when every required outcome is resolved and affected constraints remain
satisfied. Stop substantive work at a proven external blocker, an approved budget boundary, or when no
remaining in-scope action has a falsifiable expected result; record the exact evidence and smallest unlock.

## Frozen Contract

### Required Outcomes

- R1: 4K decode speed
  - Source: operator request (decode acceleration on the RX 780M); the threshold is the agent's goal choice.
  - Acceptance: same-day ABBA, fresh processes, production env + candidate flags, 4,096-ID prompt
    (`621b3709`), 128 greedy IDs: candidate p50 gap ≤ 45.0 ms, or ≥ 10% below that day's baseline p50.
  - Primary evidence: `probes/decode.sh` `token timing` lines in `runs/` (untraced).
  - Status: pending
  - Evidence:
- R2: exactness on the optimized paths
  - Source: AGENTS.md (compare generated token IDs before/after on the same GPU, model, prompts, greedy).
  - Acceptance: each shipped kernel change is bitwise equal to the stock kernel on real-weight leaf shapes,
    and the candidate's IDs equal the baseline on 4K (128), 8K (128) and 64K (32).
  - Primary evidence: leaf parity line + `ids.txt` comparison; first differing index if any.
  - Status: pending
  - Evidence:
- R3: no long-context regression
  - Source: same request (decode on the 780M service runs to 200K); bound chosen by the agent.
  - Acceptance: 64K, 32 IDs, untraced ABBA: candidate p50 ≤ baseline p50.
  - Primary evidence: `runs/*64k*` token timing.
  - Status: pending
  - Evidence:
- R4: every lever decided and recorded
  - Source: AGENTS.md research findings (update the ledger when a finding changes future decisions).
  - Acceptance: each lever in the route below is marked shipped opt-in (with numbers) or rejected (with
    the leaf/E2E evidence) in this document; reusable findings in the [ledger](ledger.md).
  - Primary evidence: this file's route table and ledger entries.
  - Status: in_progress
  - Evidence: RECON and two ledger entries written 2026-12-03.

### Constraints

- C1: An RDNA3 optimization is opt-in behind an env flag and gated on the measured device
  (`gfx1103`, 12 CU) with a comment; the default path stays byte-identical (AGENTS.md).
- C2: No arithmetic, routing, placement or KV-format change in W1: identical FP32 order, same expert
  CPU/GPU assignment, same Q8_0 KV. A change that alters any of these leaves this goal.
- C3: Hardware runs go through the guard (`guard-v2.sh` / `run_guarded.py`), with the service restored.
- C4: Commits follow the repository's commit-body rules and report the GPU tested.

### Non-goals

- Speculation, drafters, verifier widths, loop-behind or any model-policy change.
- Lower-precision KV or weights, sparse/skipped attention, expert skipping.
- Prefill speed, TTFT/cache policy, RDNA2 builds, deploying to the 780M service (a separate decision).
- Changing the host power profile; record its effect only if the operator asks.

## Change Envelope

- Target: gfx1103 W1 decode kernels and their dispatch.
- Expected paths: `src/poly/inkling2.cu` (controller upload/dispatch), `src/poly/kernels.cu`
  (`gemv_rows_*`), `src/kernels/cuda/iq_kernels.cu` (`slots_of`, `mmvq_slots_kernel`),
  `src/kernels/cuda/native_mmvq.cu` (`iq4nl_ragged_slots`, `kq_kernel`, `segments_kernel`),
  `src/poly/engine.cpp` (dispatch), their parity tests; docs under `docs/goals/` and `docs/RADEON_780M.md`.
- Allowed: new opt-in kernels, load-time BF16 copies of verified BF16-exact tensors, parity tests,
  private probes in the run dir. Forbidden: new dependencies, persistent stores, API changes, default-on
  changes.
- Budget: none given by the operator.

## Route (GPS, reordered by evidence)

Baseline breakdown, ceilings and probe receipts: [RECON](rdna3-decode-speed/recon.md). Gains are
**EST** at engine clocks; each leg has a kill criterion. Re-rank after every E2E result and reprofile once
the token is ≥ 3 ms faster (shares shift).

| # | Lever | Evidence so far | EST ms/token | First falsifiable step | Kill if |
|---|---|---|---:|---|---|
| L1 | BF16 storage of BF16-exact router and loop controllers (`gemv_rows*`, `control_out*`) | 100.00% BF16-exact; leaf bitwise, 16.9→9.8 / 15.3→9.4 / 25.2→9.6 µs | **2.4** | load-time exactness check + BF16 variants; 4K ABBA | E2E < 1.0 ms or any ID differs |
| L2 | Streaming persistent IQ4_NL down slots (contiguous expert ranges, long b128 streams, stock per-row lane/tree) | load-only 154→128 µs dev, 190→139 map | **1.2** | exact leaf vs `iq4nl_ragged_slots<1,4>` on real bytes, dev + map | leaf < 8% on dev |
| L3 | Same streaming core for IQ2/IQ3/IQ1 gate/up, then the exact 4-row lane packing (152 vs 194 µs hot) | stock 270 vs streaming 174 vs hot ALU 194 µs; packing alone loses cold | **2–3** | IQ3_XXS first (14 calls/token) | IQ3_XXS leaf < 10% cold |
| L4 | Dense MMVQ: IQ4_XS (43 GB/s), Q5_K (63 GB/s) incl. the 4.2 ms head | per-call bytes in trace | **~1.5** | leaf per format against streaming reads | < 0.5 ms total |
| L5 | Fewer tiny launches: fuse the ~470 3–7 µs kernels per token where producers stay parallel | 1086 launches, ~1.8 ms untraced idle + ~2.4 ms tiny kernels | **~1** | pick the 2–3 densest chains from the trace | E2E < 0.5 ms |
| L6 | Router round trip (46/token, ~33 µs traced) | prior device routing and HIP graphs were neutral at 56 ms/token | ≤ 1 | only after L1–L3, re-price the gap share | unchanged premise vs ledger |
| L7 | Full-visit attention at 64K+ (76→85 GB/s) | 8 × 1.87 ms at 64K | 2 at 64K, 0 at 4K | only if R3 is at risk or R1 is met early | leaf < 8% |

Out of route (recorded, not goal work): ~150 ms decode-entry stall per request (KV growth +
`hipHostRegister`), which is a TTFT item; the low-power profile caps the GPU at ~2.37 GHz / 30 W.

## Current Checkpoint

- Closes: R4 (L1), progress on R1/R2.
- Smallest next action: L1. At load, verify the 120 controller/router tensors are BF16-exact and keep a BF16
  copy behind `STRATA_PHOENIX_BF16_CONTROL=1` (gfx1103 only); add BF16-weight variants of `gemv_rows_body`
  and `control_out_body` with the same float order; extend a parity test to compare F32 vs BF16 outputs
  bitwise; 4K ABBA plus 8K/64K ID checks.
- Expected evidence: p50 −1.5 to −2.4 ms at 4K, identical IDs.
- Stop or replan if: the E2E gain is under 1 ms (the controllers are then hidden behind something else:
  reprofile before L2).

## Current State

- Resolved: RECON complete; baseline 19.39–19.61 tok/s, p50 50.2–50.6 ms at 4K; 64K traced 66.7 ms.
- Last relevant evidence: `traces/base4k`, `traces/base64k`, leaf receipts in the RECON.
- Blocker: none.
- Next: L1.

## Material Decisions

- 2026-12-03: finish line set by the agent (operator delegated it): ≥10% at 4K, no 64K regression, exact IDs.
- 2026-12-03: exact-only scope; policy levers (speculation, KV/weight precision, skipping) excluded.

## Checkpoint History

- 2026-12-03: RECON. Ceiling 89.6 GB/s; 4K floor ~35 ms vs 50.2 ms measured. Leaks ranked: expert slots
  ~5.4 ms, F32 controllers 2.4 ms (exact fix), dense ~1.5–2 ms, tiny kernels + idle ~2–4 ms, attention 1 ms
  at 4K / ~2 ms at 64K. Slot kernels are bound by request locality, not one instruction class; next L1.

## Completion

- Resolved outcomes:
- Commands and artifacts:
- Constraint and diff-scope check:
- Final status:
