# Goal: RDNA3 Exact Multi-Token Execution Engine

Status: complete

Source: [user request](rdna3-exact-engine/request.md)

Last updated: 2026-12-02

## Objective and execution directive

Make Inkling W2–W8 reuse weights, decoded fragments and KV on Phoenix rather than batching W1 work.
DFlash2 is a consumer, not the execution contract. Start with P1; reprofile after wins and follow the
measured bottleneck. Use the user's profile → hypothesis → HIP prototype → measurement → analysis →
implementation → E2E → commit/push → baseline loop. Stop when no materially different promising
hypothesis remains, not after a width sweep. The 8K verifier figures (150 → 125 ms to break even,
~107 ms for 20 tok/s at the previous proposal/acceptance) are guides, not independent speed gates.

## Frozen contract

| Outcome | Acceptance and primary evidence | Status |
| --- | --- | --- |
| R1 — P1 weight-stationary MoE | Real routing and real-weight measurements of IQ2/IQ3 with packed signs and IQ4_NL, IQ1_S and Q2_0; examine multiplicity-specific geometry, ISA/resource use and fusion; integrate deterministic exact wins. | verified, [replay and integration](rdna3-exact-engine/experiments.md#p1-stationary-routed-weights) |
| R2 — P2/P3 shared KV and projections | Inspect existing Group4, port/test on gfx1103; test scaling and W1-compatible small-M projections from the corrected Q8_0 verifier, and report hardware evidence and outcomes. | verified, [P2/P3](rdna3-exact-engine/experiments.md#p2-shared-kv-on-phoenix) |
| R3 — P4/P5 speculative consumer | Test compact proposal/head and scheduling with meaningful acceptance, expert union cost and paid-row cost; quantify decode throughput, pauses, prefill and long context versus bare and draft-loaded W1. | verified, [4K/8K/64K](rdna3-exact-engine/experiments.md#release-qualification) |
| R4 — qualified production rollout | Build gfx1103 production binary, commit/push on origin/main, deploy winning configuration to existing service (independent engine changes if speculation does not pay) and verify actual ELF and inference. | verified, [production](#completion) |
| R5 — research handoff | Keep this goal, results and Hypothesis Ledger current; general subagent review; final summary with results, failures, remaining bottlenecks, SHAs and production state. | verified, [measurements](rdna3-exact-engine/experiments.md) and [ledger](ledger.md) |

Constraints: HIP gfx1103, greedy target IDs checked on the same GPU/model/prompts and placement; changes
to proposer math are allowed but do not relax target exactness. Compare real generated/accepted output,
not committed candidates in isolation. Preserve unrelated checkout edits and other architectures/defaults.
Scope: `src/poly/`, Inkling-relevant kernel/dispatch paths in `src/kernels/`, research harness and docs,
existing Phoenix service/config. Qwen and unrelated backends are out of scope. Raw logs/tensors/builds live
under `~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-exact-engine`, not Git.

## Execution plan and decisions

1. Capture live flags, same-model bare/loaded references and an exact K3 timeline. Replay actual
   routed 32-slot chunks against packed-sign W1 arithmetic; tune multiplicity, pairing and wave geometry.
2. Use that engine for the Group4 comparison. Keep only exact shared global KV and the W1 projection
   trees that win at small M; exercise W2–W8 with the real Q5_K head, Q6_K output and Q8_0 V weights.
3. Use the new verifier cost to price P4/P5. Check reduced draft residency and proposal work against
   useful acceptance, and measure adaptive/lookup and confidence on a separate trajectory. Reject
   shared SWA, grouped Q2_0 and shortlists or schedulers that only win microbenchmarks.
4. Compare actual generation and pauses at 4K/8K and a restored 64K continuation; qualify the release
   and deploy only measured serving gains. Preserve the previous executable and config for rollback.

## Current checkpoint

Closed. The fixed-placement release passed W4 parity and the 64K continuation, and the no-UMA
leg took W1 as intended. Only the two independent W1 flags were deployed and checked over HTTP.
The P4/P5 prototypes stay private. No further width or shortlist sweep is planned.

## Current state

- Started from upstream `1e0e6411` and rebased over the guard update `3f50ec99`. The local and Phoenix
  development checkouts were not used for edits or builds. The original Phoenix baseline `04bd7658`
  ran without DFlash2, Inkling GSQ-RCO-IQ3_S,
  Q8_0 KV, context 200,000, prompt batch 2,048, reserve 3,072 MiB and swaps off.
- [Exact verifier predecessor](2026-12-01-gfx1103-dflash2-verifier.md) isolated Q6_K and then Q8_0
  arithmetic divergence. Its private engine qualified 128 greedy IDs on 4K and 8K, but 8K fixed K3
  only got 14.94 tok/s / 176.44 ms p90, versus bare W1 17.52 tok/s / 58.16 ms p90 in the width screen.
  Its 8K K3 timer reported 2.625 kept rows, 23.49 ms proposal, 149.89 ms target and 0.90 ms commit.
- The prior IQ2/IQ3 ragged prototype uses old `Split` and cannot count the W1 packed-sign gain as a new
  grouped win. The request's IQ4_NL prototype range (1.08–1.40× leaf) is a lead, not a production result.
- Fresh installed W1 at 8K: **261.9 prefill / 17.47 decode tok/s**, gap p90 **58.55 ms**; 2,670 resident plus
  402 mapped experts. Warm loaded W1: **246.5 / 17.18**, p90 **59.14 ms**, 2,506 plus 566 mapped. The
  first overlapping/cold run of loaded W1 read **205.9 / 15.00** and is not the comparison control.
- [P1 and P2 results](rdna3-exact-engine/experiments.md). Integrated arithmetic and P1 reuse reached
  **19.76 tok/s at 4K** and **15.88 at 8K**, all 128 IDs matching the exact loaded reference in both.
  The combined private P1–P3 build reached **21.65 at 4K** and **17.66 at 8K**, with 8K verify at
  **124.26 ms**. The clean release bare W1 is **17.79** at 8K, p90 **57.34 ms**, versus the speculative
  prototype's **149.13 ms**.
- R4 uses only Q2_0 Wave32 and IQ4_NL four-row W1 flags. Exact verifier
  research switches ship separately and require complete GPU expert access/zero swaps. Current
  `04bd7658` remains the rollback target. The pure W1 production decision does not depend on loading
  a drafter or changing the H2 prefill contract.
- Code **`92da40f5`** is on `origin/main`. Fixed-placement release W4 **21.73/17.87 tok/s** at 4K/8K,
  versus bare **18.43/17.98** and loaded W1 **18.11/17.68**, 128/128 loaded-W1 IDs both times. W4
  p90 **148.12/148.63 ms**; bare **54.95/56.43 ms**. At the 64K continuation W4 drops to **11.65 tok/s**,
  bare/loaded W1 **14.45/14.24**, and p90 is **188.62 ms** versus bare **70.62 ms**; all 128 IDs match.
- The first clean release run with production KV growth never dispatched W4: cache growth evicted
  38 previously resident experts by 4K, and the engine only UMA-mapped uncached experts at startup.
  The verifier correctly refused the mixed placement. Fix the qualification fixture, not the guard:
  use `--kv-whole` at a bounded context so the same full GPU-accessible placement holds for loaded
  W1 and W4. Do not silently force that memory policy into the served configuration.

## R&D handoff

- Baseline inputs: Phoenix `rdna3-780m/paths.sh`, `redstrata-recon/prompt-4096.ids`, and
  `rdna3-dflash2-followup/evidence.tar.zst:e2e-pilot/prompt-8192.ids`. Restore `strata.service` after
  each guarded GPU series. Keep the known exact scratch verifier as a replay control.
- First P1 discriminator: use actual repeated pointer counts per slot chunk, not just unique experts
  across a round. A chunk-local reuse win must survive the cost of grouping, singleton dispatch and
  the W1-preserving arithmetic. Reject any leaf speed result that disappears against packed-sign C1.
- The plan is intentionally mutable; keep evidence that changes what to do next.
- General's dispatch review: Q8_0 eligibility is whole same-format segments, Q6_K head retains its W1
  warps family, Q2_0 must preserve native four-wave partial order, IQ1_S must preserve Q8_1 `ds.y`.
  The SWA halo indexes matched serial across saturation and wrap in a CPU mapping screen; HIP is the
  parity gate. The [upstream AngelSpec commit](https://github.com/simplexai-labs/PolyStrata/commit/13a254a3b4840b2bdd8f75e382ab9eb0df3e548d)
  was not in the local refs; it calibrates conditional prefix survival after paying for a proposal.
- Final general review found a mixed-placement mismatch: the same IQ4_NL expert could use the W1
  singleton and Wn slot kernel with different sums. The release fails admission to W1 when any
  expert lacks GPU access or swaps are enabled; it does not claim CPU/mixed parity.
- After the release reprofile, the largest remaining paid target work is routed gate/up and down.
  The shortlist and memory-placement experiments did not turn the proposal into an 8K or long-context
  win. A future gate needs a cheap signal that distinguishes cheap 4-kept rounds *before* proposal;
  the tested lookup/recent-hit features did not do that. Do not retry solely with a different K.

## Completion

- Code in `origin/main`: `92da40f54f5cbc87659781528e9783f0785093f8`. Release HIP build for Radeon 780M
  `gfx1103`, TheRock 7.13. Changed CMake/source file hashes on the build host match that commit.
- Production: `phoenix-nxm`, user `strata.service` active on `127.0.0.1:8080`. Worker PID at check
  `312093`; `/proc/312093/exe` points to `~/.local/libexec/strata/92da40f54f5c-gfx1103/strata-poly`,
  SHA256 `b58833f6de45e58a5917fcc218afaf79caedc1a1bd31f3849632e2a12fb01898`.
- Only `STRATA_RDNA3_Q2_SLOTS=1` and `STRATA_RDNA3_IQ4NL_SLOTS_R4=1` added to live flags. No DFlash2;
  other environment, args, model, KV growth/context and bind unchanged. `/health` says loaded, a
  greedy math smoke returned `4`, and the ~4K HTTP request emitted 128 tokens (4,128 prompt IDs).
- Rollback: original ELF `~/.local/libexec/strata/04bd76588434-gfx1103/strata-poly` and config backup
  `~/.config/strata/inkling2-mini/strata-inkling-2-mini.json.before-exact-multitoken-92da40f54f5c`.
- Evidence: `[run]/qualify/`, `[run]/whole2/`, `[run]/whole-final/` and `[run]/deploy-92da40f54f5c/`
  in the Phoenix campaign directory. GPU guard stop-reason files are empty for the final 64K,
  reprofile, witness and UMA trials. No raw routes, states, model files or logs were committed.
