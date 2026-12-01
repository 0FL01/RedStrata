# Goal: Exact grouped DFlash2 verification on Radeon 780M

Status: complete — correctness verified in the prototype; production promotion rejected

Source: user follow-up after the [Phase 2 grouped verifier experiment](rdna3-phase2/experiments.md#dflash2-scratch-rdna3q5_k-admission-not-deployed): “потом допиливай этот вариант, ищи root cause и чини, это хороший вектор для поднятия decode”
Last updated: 2026-12-01

## Objective and execution directive

Continue after the Phase 2 rollout. Find and fix the arithmetic or state difference that prevents the grouped DFlash2 verifier from matching serial W1 on `phoenix-nxm`. Then measure and reduce the inter-token pauses without losing the decode advantage. Stop only when the qualified result or a measured reason not to ship is recorded; do not enable a faster verifier that still changes target picks.

## Frozen contract

| Outcome | Acceptance and primary evidence | Status |
|---|---|---|
| R1 — root cause and fix | Trace the first mismatching operation on equal input and placement, correct it, and verify equal target picks against loaded W1 on the original witness and a held-out prompt. Include an accepted and a rejected window so `keep()` is covered. Compare aligned logits and state to distinguish a changed distribution from merely matching argmax. | verified in the scratch implementation |
| R2 — useful decode gain | Measure the corrected grouped K3 against loaded and bare W1, stock K3 and the prior grouped K3, with real proposals. Report decode throughput, p90 gaps, accepted/offered and placement. Test a scheduling or width change only after target parity, and leave production on W1 until qualified. | verified, measured no-ship decision |

Constraints: gfx1103 Wave32, HIP/TheRock 7.13, GSQ-RCO-IQ3_S, dense Q8_0 KV, same placement and prompt within an A/B. Explicit opt-in; production W1 path and existing RDNA2 contract remain. Work only on Inkling target verification, routed-slot reuse and the direct DFlash2 proposer/scheduling path. Raw tensors, snapshots and probe builds stay in the isolated run, not Git.

## Current checkpoint

- Closed. The hybrid improved the 4K p90 against fixed K3 but still trails bare W1 by 8K and loads the draft on every request. Keep production W1. Another run needs a different target-verifier cost or proposer-footprint mechanism, not another width or budget sweep.

## Current state and R&D handoff

- Phase 2 stock K3 **20.15 tok/s**, grouped K3 **21.56**, loaded W1 **17.06**, bare W1 **17.36–17.43**. K3 slots had **36%** repeat weight pointers. Same K3 accept count and same 128 IDs whether grouping is on or off. Both differ from loaded W1 at ID 40. Grouped K3 p90 **164.99 ms** versus W1 **58.66 ms**. Grouped K7 loses to K3 in both rate and latency.
- With the first 39 output IDs forced, `STRATA_RDNA3_MMVQ=0` reverses but does not remove the ID-40 split, so it is not a fix. Specific non-equivalent source paths include Q8_0 Wave32 W1 segmented projections vs four-wave multi-column dot, Q6_K column selection, and separate W1/K1 K/V stores and MoE tail. Do not attribute the split to any of them before tracing.
- Existing RDNA2 work isolated router and global chunk arithmetic before qualifying its own path; see the [DVT1 results](../../rdna2-rnd/dflash2/divergence/README.md). Do not carry those first-divergence conclusions across architectures. Phase 2 scratch sources/receipts are in the host archive; the primary production branch still uses W1.
- **Measured first cause on gfx1103:** `rdna3-dflash2-followup/run1/summary.txt`. Same resident slot layout, swaps off, shared prompt logits. At input 4096 all 1,709 common stages and final logits match (the K1 run starts with W1). At input 4097, visit 0 Q/K/V and attention output including Q8_1 bytes still match. First mismatch is the **Q6_K `blk.0.attn_output.weight` projection (3072×2304)**: 1,790/2,304 words, max absolute **4.47e-8**. Those differences grow to max **0.434** over the final softcapped logits, with unchanged top-1 at that position. `verified_window()` forces generic `native_q6_k_mmvq_warps_cols`, unlike W1's `rdna3_mmvq::q6k_kernel` accumulation. It is before `keep()`; rejecting or accepting drafts cannot cause this first difference. The run is a correctness trace, not a throughput sample.
- **Measured second cause:** bypassing forced Q6_K columns restores visit 0 and 1, and exposes visit 2 `blk.2.attn_v.weight` (Q8_0, 2304×1024) at **700/1,024 FP32 words**, max absolute **4.77e-7**. W1 uses Wave32 segmented math, W2 the ordinary four-wave Q8_0 product. The Q6-only fix shrinks the final logit difference to max **0.183**, not zero. With both fixes and the actual W1 Q8_0 kernel run once per verifier row, all **1,661** comparable stages including **200,058** post-softcap logits are exact at input 4097. Receipts `q6-w1-tree/summary.txt`, `q6-q80-w1-tree/summary.txt`. The latter is a correctness control, not a speed result.
- Production design review: preserve non-RDNA3 and the special Q6_K W1 head layout; do not change callers like the drafter. Reuse W1's Q8_0 Wave32 eligibility and same-format packed registry checks, and handle missing K/V activation bytes through the existing rows-sized quant scratch (dedicated W1 K/V buffers each have only one row). A speed implementation must retain the per-column FMA and reduction order, not use a generic Q8 multi-column kernel by type alone.
- Reproduce the first two checkpoints with [the DVT1 adapter](rdna3-dflash2/README.md).
- **Batched fix passes DVT1 and free-running greedy parity:** batched Wave32 Q8_0 reuses the loaded weights without changing any comparable stage or logits at inputs 4096–4097. Corrected grouped K3 matches loaded W1 **128/128 on both 4K and held-out 8K**, whereas the legacy grouped build diverges at output 40. Rejected proposals occurred naturally in both corrected runs. No claim of byte-identical complete SAVE files: the trace checks the comparable convolution and KV boundaries on the aligned witness, and the longer runs check continuation after real acceptance and rejection.

| Fixed placement, 128 outputs | Decode tok/s | Gap p90 (ms) | Accepted / offered | IDs vs loaded W1 |
| --- | ---: | ---: | ---: | --- |
| 4K loaded W1 | 17.42 | 57.28 | — | reference |
| 4K legacy grouped K3 | 21.56 | 164.69 | 91/103 | first at 40, `68120 → 68199` |
| 4K corrected ungrouped K3 | 17.90 | 176.12 | 87/117 | 128/128 |
| 4K corrected grouped K3 | 18.67 | 170.21 | 87/117 | 128/128 |
| 8K loaded W1 | 17.13 | 59.44 | — | reference |
| 8K corrected grouped K3 | 14.94 | 176.44 | 78/144 | 128/128 |

All six arms use production prefill flags, Q4_K-mixed draft at equal reserve and the same 2,506 reported
resident plus 566 mapped experts. Grouping still helps the corrected 4K trajectory (**17.90 → 18.67** and
**176.12 → 170.21 ms** p90), but copying the legacy 21.56 number to the exact verifier would be wrong.
It accepted fewer offers on the corrected trajectory and 39 rather than 35 draft rounds were needed. The 8K
result is a regression even against drafter-loaded W1. Receipts under `batched-q6-q80-exact/` and `e2e-pilot/`.

## Lower-width and round-budget screen

| Corrected grouped arm | 4K decode / p90 | 8K decode / p90 | Correct proposals, 4K / 8K |
| --- | ---: | ---: | ---: |
| Bare W1, same physical reserve, no draft | 17.74 / 56.05 ms | 17.52 / 58.16 ms | — |
| Fixed K2 | 18.08 / 139.36 ms | 15.89 / 144.02 ms | 76/98, 71/112 |
| Budget 155 ms, lookup off | 17.36 / 57.51 ms | 16.94 / 59.46 ms | 1/1, 1/3 |

Every K2 and budget run matches its loaded W1's 128 IDs. Bare W1 has more resident experts at the same
reserve and a different 4K trajectory (first at ID42); it is a service speed control, not the parity reference.
K2 lowers p90 by **31–32 ms** vs the corrected K3 but still loses on 8K. The budget drops back to W1 for
**125/126** rounds at 4K and **124/126** at 8K, bringing normal gaps back but losing the serial speed margin.
The batched Q8_0 kernel matches repeated W1 bitwise for **W2–W8** on the real `blk.2.attn_v.weight` with
seeded activations (W4 **167.2 → 44.1 μs** vs four W1 launches, not vs legacy nonexact multi-column).
Receipts: `latency/` and [leaf](rdna3-dflash2/q80-check.hip).

## Round cost, hybrid and decision

With `--lookup 6 --dflash2-budget-ms 155`, 4K measured **18.07 tok/s / 114.46 ms p90** with 27 lookup and
1 draft round; 8K measured **17.16 / 59.52 ms** with 4 lookup and 2 draft rounds. All 128 IDs remain exact
against loaded W1. Neither arm earns deployment: 8K loses to bare W1 (**17.52**) and the draft's memory
still removes **164 resident experts**, making 8K prompt reading **244.6 vs 256.4 tok/s**. Budgeting is a
rough cost heuristic, not a latency deadline.

The private K3 timer averaged the following over actual W4 rounds, including partial accepts:

| Input | Rounds | Kept rows/round | Propose (ms) | Target verify (ms) | Commit (ms) | Round wall (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 39 | 3.231 | 23.38 | 143.14 | 0.90 | 168.00 |
| 8K | 48 | 2.625 | 23.49 | 149.89 | 0.90 | 174.68 |

Target verification is **85–86%** of the round; commit is under **1 ms**. At the observed 8K acceptance,
matching bare W1 needs an average round around **150 ms** (2.625 / 17.52 s), about **25 ms** less than the
timed round. Even zero proposer time would not beat the bare control at the measured verify and commit
costs. A next design should change verifier cost or accepted rows per paid window, and account for draft
placement and TTFT. Do not spend the next cycle on shaving the commit sync alone.

## Completion

- R1 and R2 resolved. Code changes stay in the reproducible research pilot; no new runtime admission, product
  defaults, or production configuration changes. `/health` loaded on `phoenix-nxm` after the last guard; the
  actual Phase 2 executable hash was still `ad6e88d589049c0a3087228acd0f2000a4f44d6e65f0df4f99eea85e3e837e58`
  and there was no `--dflash2-model` in its arguments.
- Host `polystrata-runs/rdna3-dflash2-followup/evidence.tar.zst` contains the private tapes, aggregate summaries,
  build and run logs. Its SHA256 is `8b67bbd6367cd9f0075ebd8d07ca03675533f172f0430f718961cf9d4cd3f4b7`.
  Keep the single `fixed-grouped-poly` replay ELF (`e7e25a19060b5c1be174beeaea0bbb5862ad6e4b8c62ae1f0807b160c32f7b2a`),
  not the temporary source trees and intermediate builds. General reviewed the dispatch constraints.
