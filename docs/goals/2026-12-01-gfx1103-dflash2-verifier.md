# Goal: Exact grouped DFlash2 verification on Radeon 780M

Status: active

Source: user follow-up after the [Phase 2 grouped verifier experiment](rdna3-phase2/experiments.md#dflash2-scratch-rdna3q5_k-admission-not-deployed): “потом допиливай этот вариант, ищи root cause и чини, это хороший вектор для поднятия decode”
Last updated: 2026-12-01

## Objective and execution directive

Continue after the Phase 2 rollout. Find and fix the arithmetic or state difference that prevents the grouped DFlash2 verifier from matching serial W1 on `phoenix-nxm`. Then measure and reduce the inter-token pauses without losing the decode advantage. Stop only when the qualified result or a measured reason not to ship is recorded; do not enable a faster verifier that still changes target picks.

## Frozen contract

| Outcome | Acceptance and primary evidence | Status |
|---|---|---|
| R1 — root cause and fix | Trace the first mismatching operation on equal input and placement, correct it, and verify equal target picks against loaded W1 on the original witness and a held-out prompt. Include an accepted and a rejected window so `keep()` is covered. Compare aligned logits and state to distinguish a changed distribution from merely matching argmax. | in_progress |
| R2 — useful decode gain | Measure the corrected grouped K3 against loaded and bare W1, stock K3 and the prior grouped K3, with real proposals. Report decode throughput, p90 gaps, accepted/offered and placement. Test a scheduling or width change only after target parity, and leave production on W1 until qualified. | pending |

Constraints: gfx1103 Wave32, HIP/TheRock 7.13, GSQ-RCO-IQ3_S, dense Q8_0 KV, same placement and prompt within an A/B. Explicit opt-in; production W1 path and existing RDNA2 contract remain. Work only on Inkling target verification, routed-slot reuse and the direct DFlash2 proposer/scheduling path. Raw tensors, snapshots and probe builds stay in the isolated run, not Git.

## Current checkpoint

- Closes: R2, whether reducing the verifier width or applying the existing round budget removes the p90 spike without losing to bare W1.
- Run: in host `polystrata-runs/rdna3-dflash2-followup/latency/`, compare corrected grouped K2 and K3 with `--dflash2-budget-ms 155` to bare W1 and the existing corrected grouped K3. Use the same 4K and 8K prompts, production prefill settings, loaded width cap 4, and 128 real greedy IDs. Check the real Q8_0 projection at every width W2–W8 with `q80-check.hip`.
- Expected evidence: retained loaded-W1 greedy sequence, lower p90 than fixed K3, and a throughput gain that survives comparing against bare W1. Use the acceptance and round count to distinguish fewer correct offers from a slower verifier.
- Stop or replan if: the holdout still loses or lowering p90 trades away the throughput margin. The next distinct hypothesis would need a measured breakdown of time in proposal, verification, and commit, not another blind width sweep.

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
