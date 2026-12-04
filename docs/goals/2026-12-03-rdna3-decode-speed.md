# Goal: exact W1 decode speedup on Radeon 780M

Status: unmet (closed 2026-12-04: the 45.0 ms threshold was not reached)
Source: operator request, 3 Dec 2026: a decode acceleration plan for RDNA3 on the RX 780M, built from
kernel-level profiling and leak measurements of the current implementation; the agent writes the goal and
work; the plan is a route that is reshaped by evidence, not a fixed sequence.
Last updated: 2026-12-04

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
  - Status: unmet
  - Evidence: best exact result 4K p50 **46.3–46.5 ms** (TheRock 7.13 + `BF16_EXACT` + `KQ_UNIFORM` + `SLOTS2`) vs
    50.2–50.6 ms baseline (−7.6…−8.0%, 1.3–1.5 ms above the 45.0 ms threshold). The deployed ROCm 10.2 worker with
    `BF16_EXACT` + `KQ_UNIFORM` measures 46.27/46.31 ms ([ROCm 10.2 goal](2026-12-04-rocm102-migration.md#release-receipt)).
    The remaining levers were measured below their cost (device routing ceiling −0.6 ms on 10.2); not forced.
- R2: exactness on the optimized paths
  - Source: AGENTS.md (compare generated token IDs before/after on the same GPU, model, prompts, greedy).
  - Acceptance: each shipped kernel change is bitwise equal to the stock kernel on real-weight leaf shapes,
    and the candidate's IDs equal the baseline on 4K (128), 8K (128) and 64K (32).
  - Primary evidence: leaf parity line + `ids.txt` comparison; first differing index if any.
  - Status: verified
  - Evidence: every shipped kernel bitwise equal on real-weight leaves; IDs equal at 4K/64K/near cap, 4K SAVE
    byte-identical; 8K IDs checked in the ROCm 10.2 qualification (`q1-8k`, equal).
- R3: no long-context regression
  - Source: same request (decode on the 780M service runs to 200K); bound chosen by the agent.
  - Acceptance: 64K, 32 IDs, untraced ABBA: candidate p50 ≤ baseline p50.
  - Primary evidence: `runs/*64k*` token timing.
  - Status: verified
  - Evidence: 64K 66.0–66.3 → 61.9–62.0 ms (7.13 + flags); deployed 10.2 candidate 59.72/59.74 vs 63.77/64.00 ms.
- R4: every lever decided and recorded
  - Source: AGENTS.md research findings (update the ledger when a finding changes future decisions).
  - Acceptance: each lever in the route below is marked shipped opt-in (with numbers) or rejected (with
    the leaf/E2E evidence) in this document; reusable findings in the [ledger](ledger.md).
  - Primary evidence: this file's route table and ledger entries.
  - Status: verified
  - Evidence: route L1–L8 below each shipped or rejected/shelved with evidence; ledger entries H-phoenix-*.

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
| L1 | BF16 storage of BF16-exact router and loop controllers | **Shipped opt-in** `STRATA_PHOENIX_BF16_EXACT=1` (`468607f2`): 4K −1.9, 64K −1.75, near-cap −1.9 ms; IDs, probs, SAVE equal | done | — | — |
| L2 | Routed IQ4_NL down request locality | persistent LDS streaming **rejected** (2× slower: shallow in-flight depth); 2 rows×8 waves **shipped** in `STRATA_PHOENIX_SLOTS2` (map −8%, dev flat) | done | — | — |
| L3 | IQ gate/up slots | ALU-bound (~200 µs hot, DRAM +50); persistent streaming rejected; full-rate sign helpers **shipped** (`8f89cab8`, −0.2 ms); loop shell for IQ3_XXS/IQ2_XXS **shipped** in `STRATA_PHOENIX_SLOTS2` (with L2: 4K −0.55 ms) | — | — | — |
| L4 | Dense MMVQ loads | **Shipped opt-in** `STRATA_PHOENIX_KQ_UNIFORM=1`: IQ4_XS 85→51 µs, Q4_K/Q5_K −4…−7%; 4K −1.18, 64K −1.24 (with helpers), near-cap −1.29 ms. Staged Q5_K rows (head 4318→3721 µs) 4K −0.22 ms | ~0.2 head left | — | — |
| L5 | Fewer tiny launches (~12 per visit, 3–6 µs each + ~2.5 µs boundaries) | sequence mapped per visit; reductions must keep their trees | ~1 | fuse conv_add + mix + add_rms_norm chain exactly | E2E < 0.5 ms |
| L6 | Router round trip + host spin power | 1.27 ms/token traced round trip; each busy core costs ~0.4 ms/token; blocking sync, spin polling, wait env vars rejected; a no-wait kernel chain still keeps the runtime busy (80% of a core) | ~0.5–0.8 | **shelved**: device routing (bit-exact `expf` port, route-reading expert kernels) is days of work for the round trip only, and lost on RDNA2 | needs an operator decision |
| L7 | Full-visit attention at 64K+ | 8 × 1.87 ms at 64K, 76 GB/s; re-chunking SWA/global changes FP32 order (out of C2) | 2 at 64K | only if R3 is at risk | — |
| L8 | Mapped-expert penalty at long context (1/3 of experts mapped near cap) | THP copy recovers gate/up, not down; pinned copy trades reclaimable page cache | 0.5–2 near cap | needs a memory-policy decision, not a kernel | — |

Out of route (recorded, not goal work): ~150 ms decode-entry stall per request (KV growth +
`hipHostRegister`), which is a TTFT item; the low-power profile caps the GPU at ~2.37 GHz / 30 W.

## Current Checkpoint

- Closes: progress on R1 (4K p50 47.2–47.3 ms; target ≤45.0).
- None: closed unmet (see Completion). Production qualification happened in the ROCm 10.2 goal.
- Expected evidence: −0.4 to −0.7 ms at 4K from the head and down kernels; IDs and SAVE equal.
- Stop or replan if: neither leaf beats stock by ≥5% cold, or E2E < 0.3 ms combined.

## Current State

- Resolved: L1, L3 sign helpers and L4 dense loads shipped opt-in and qualified (4K, 64K, near-cap, 4K SAVE).
  4K p50 50.2–50.6 → 46.3–46.5 ms (−3.9 ms, 19.9 → 21.5 tok/s); 64K 66.0–66.3 → 61.9–62.0; near-cap 94.8 →
  90.5 ms; all qualified (IDs, top-8 probs, 4K SAVE). R1 needs ~1.4 ms more.
- Last relevant evidence: `runs/l3q-*`, `runs/l3nc-*`, `runs/l3-save-*`, `runs/l4v-*`; [experiments](rdna3-decode-speed/experiments.md).
- Blocker: none.
- Next: L4 head, L2 down geometry, then L5/L6.

## Material Decisions

- 2026-12-03: finish line set by the agent (operator delegated it): ≥10% at 4K, no 64K regression, exact IDs.
- 2026-12-03: exact-only scope; policy levers (speculation, KV/weight precision, skipping) excluded.

## Checkpoint History

- 2026-12-04: last cheap levers closed: Q6_K staging (slower), 4-row packing (no gain over the shell under engine
  clocks), device routing shelved (runtime keeps spinning without host waits). R1 stands at 46.3–46.5 ms vs 45.0.

- 2026-12-04: staged Q5_K + SLOTS2 qualified (64K −0.8, near-cap −0.94 ms, SAVE equal). Host profile: ROCr spins
  (~1.7 cores); a busy core costs ~0.4 ms/token on this power-shared APU. Rejected: blocking sync, wait env vars,
  wave-level persistent down kernel. L6 re-scoped to device routing.

- 2026-12-03: L2/L3/L4/L6 round ([experiments](rdna3-decode-speed/experiments.md)). Real routes: 13% of 4K picks
  mapped; 1/3 of experts mapped near cap. Persistent LDS streaming loses 2× (in-flight depth); gate/up is
  ALU-bound; THP fixes gate/up's mapped penalty but needs pinned memory. Shipped: exact full-rate sign helpers
  (−0.2 ms) and `STRATA_PHOENIX_KQ_UNIFORM` (−1.18 ms at 4K; with helpers −1.24 at 64K, −1.29 near cap; 4K
  SAVE byte-identical; default kernels instruction-identical). Rejected: spin-polling the router event (+0.15).

- 2026-12-03: L1. Router + 96 controller tensors kept as BF16-exact halves (168 tensors, 67.5 MiB). Kernel parity
  test 60/60 bitwise (`poly_f32_halves_test`); default-path float kernels compile to identical gfx1103
  instructions (segment kernels differ only in three kernel-argument offsets). Matched-placement ABBA (2670/3072
  experts): 4K p50 **50.30/50.41 → 48.47/48.41 ms**, p90 50.69/50.91 → 48.81/48.87; 64K **66.00/66.27 →
  64.42/64.35 ms**; all 128/32 IDs and the 64K top-8 probabilities equal; 4K canonical SAVE after 64 IDs
  byte-identical (165,293,092 bytes). Review found that freeing the arena can move experts (CPU→GPU changes
  bits): `=1` now holds the saved bytes out of placement, `=2` releases them. Bit audit of all other tensors:
  float tensors use 5-bit exponent spans and full 7-bit mantissas (13-bit exact packing, ≤0.5 ms bound), no
  zero blocks or scales in any quantized format; nothing else worth an exact repacking now.

- 2026-12-03: RECON. Ceiling 89.6 GB/s; 4K floor ~35 ms vs 50.2 ms measured. Leaks ranked: expert slots
  ~5.4 ms, F32 controllers 2.4 ms (exact fix), dense ~1.5–2 ms, tiny kernels + idle ~2–4 ms, attention 1 ms
  at 4K / ~2 ms at 64K. Slot kernels are bound by request locality, not one instruction class; next L1.

## Completion

- Resolved outcomes: R2, R3, R4 verified; **R1 unmet** (best 46.3–46.5 ms vs the 45.0 ms threshold).
- Commands and artifacts: [experiments](rdna3-decode-speed/experiments.md), [probes](rdna3-decode-speed/probes/);
  shipped opt-ins `STRATA_PHOENIX_BF16_EXACT`, `STRATA_PHOENIX_KQ_UNIFORM`, `STRATA_PHOENIX_SLOTS2`, sign helpers.
- Constraint and diff-scope check: opt-in, gfx1103-gated, default kernels instruction-identical; low-power profile.
- Final status: unmet, closed. Production (phoenix-nxm) now runs `BF16_EXACT` + `KQ_UNIFORM` on ROCm 10.2 after the
  [ROCm 10.2 qualification](2026-12-04-rocm102-migration.md); SLOTS2 is not used there (no gain under LLVM 24).
  The threshold is left unmet rather than chased with levers whose measured ceilings do not pay.
