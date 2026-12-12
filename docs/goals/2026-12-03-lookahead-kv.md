# Goal: H-lookahead-kv — hide historical KV delivery behind MoE on Radeon 780M

Status: complete (hypothesis rejected at the oracle ceiling)
Source: operator request, 3 Dec 2026: test the atomic hypothesis that global-attention KV pages can be
predicted two logical visits ahead (`3→5, 9→11, …, 45→47`) and their delivery hidden behind existing MoE/SWA
work. Donor: [MiniMax-M4 technical report](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)
§2.1 (Indexer Lookahead), §3.3.2 and Figure 11 (MFlashKV). Separate from the
[decode-speed goal](2026-12-03-rdna3-decode-speed.md) and its L1–L7.
Last updated: 2026-12-03

## Objective

Decide with measurements whether lookahead-steered KV delivery can give ≥5% E2E W1 decode at long context on
`gfx1103` without a 4K regression, with prediction steering only delivery (no skipped KV, precision, reduction
order, page selection or expert placement change). If even an oracle predictor cannot pay, close it.

## Frozen Contract

- R1 (window): measure the overlap window from V−2's post-attention point to V's attention. **Verified.**
- R2 (predictability): compare page predictors on real Q/K. **Not applicable**: the request makes it
  conditional on a positive oracle ceiling (step 5); the ceiling is below the gate for every predictor, including
  a perfect one, so predictor quality cannot change the verdict.
- R3 (fixed K256 consumer, dense control): **Verified** (64K traces of both on the same ELF).
- R4 (recall/overfetch/cost/wait/hit rate/DRAM contention): **Verified** for the quantities that bound the
  oracle (on-chip retention, translation reuse, DRAM contention, selector cost); predictor recall and overfetch
  are moot for the same reason as R2.
- R5 (oracle ceiling vs gate): **Verified: below the gate.**
- Constraints honored: no engine change, production untouched, power profile unchanged, hardware runs guarded.

## What the donor needs and what the 780M has

M4 computes block selection for layer *n* at layer *n−2* with an index branch **trained** on the pre-MoE
residual x′(n−2), and uses the window of two MoE blocks and one attention block to prefetch selected KV
blocks **from host memory or SSD into HBM slots** that stay reserved until attention consumes them; attention
waits only for late reads. Both preconditions are absent here:

1. **No slower tier in active decode.** Global KV and the K256 index are VMM allocations with
   `CU_MEM_LOCATION_TYPE_DEVICE` (`engine.cpp` `vmm_map`), read directly by the attention kernel from the same
   DDR5. SAVE/RESTORE and parked sessions are not live tiers. Delivery *is* the consumer's own DRAM read.
2. **No cache that keeps prefetched pages until V.** The GPU has a 2 MiB L2 (no Infinity Cache); LDS and
   registers hold only tiles of one kernel.
3. **K256 ranks with V's own query.** `k256_score_kernel` scores page summaries against V's three query
   heads per KV group; a hint from V−2 cannot reproduce that ranking without changing the policy, which is
   out of scope. The selector itself (35 + 10 µs per global visit) stays on the critical path either way.

## Measurements

Phoenix 780M, TheRock 7.13, `main` `2e03e4fe` gfx1103 build (`eaa5c01a`), GSQ-RCO-IQ3_S, production env,
guarded. Probes and raw outputs: [`lookahead-kv/`](lookahead-kv/). Private run dir as in the decode RECON.

**TRACE window** (`window.py`, 32 tokens per trace, exactly 48 attention launches per token, kernels never
overlap, so sums equal unions): V−2 attention end → V attention start **median 1998 µs at 64K and 2031 µs at
4K** (per visit 1677–2190 µs), 92% kernel-busy, 37–53 kernels. The window is context-independent; the consumer
is not: dense global attention **1866 µs** per visit at 64K (142.6 MB, 76 GB/s) vs 148 µs at 4K.

**K256 fixed consumer** (`STRATA_INKLING_K256=1`, 64K, same ELF; first 33 IDs equal dense):
consumer **1174 µs** per global visit (~76 MB selected, ~65 GB/s), selector 0.36 ms/token, p50 **62.19 ms**
vs dense **66.87 ms**. That 7% is the sparse policy's fewer reads, not lookahead, and the policy was already
rejected for service ([H-k256-selector](ledger/kv.md#h-k256-selector--fewer-reads-can-help-near-cap-but-do-not-free-kv)).

**MICRO** (`lookahead_micro.cpp`, `lookahead_m3.cpp`; real IQ3_XXS gate/up and IQ4_NL down experts as the
window's MoE):

| Mechanism | Result |
|---|---|
| L2 retention (M1): prefetch 0.25–4 MiB, then consume | saves ≤ **3.8 µs** with nothing in between; **0 or negative after one MoE pair** (the real window has ~125 MB of traffic) |
| DRAM contention (M2): KV stream concurrent with two visits of MoE (830 µs) | makespan hides **52–150 µs**, only usable with a persistent destination, which does not exist |
| K256-shaped gather consumer (M3): 274 chunks × 8 heads of random 128-row pages, strided K/V planes | **85.3 GB/s** cold, same as a dense stream (85.7–86.3): the page pattern is not a delivery cost |
| Translation-only or data prefetch before M3, then 0/1/2 MoE pairs, `hipMalloc` and VMM (4 KiB grain, 32 MiB pieces) | no effect (±0.5%) |

## Oracle ceiling

A perfect predictor can only move bytes earlier into storage that survives to V. Measured upper bounds per
global visit: L2 ≤ ~28 µs even with perfect 2 MiB retention (measured ≤ 3.8 µs, 0 after one MoE pair);
translations 0; DRAM slack up to ~150 µs per two MoE visits but without a destination. Crediting the
impossible slack case fully, 8 × 150 µs = 1.2 ms = **1.8% of a 64K token** (66.7 ms traced); the physically
available L2 case gives ≤ 0.22 ms (**≤ 0.35%**). The required 5% is ~0.40 ms per global visit. Window, cache
and slack are context-independent while tokens get slower with context, so the ratio falls at 128K/198K; those
lengths were not traced for that reason. Same-DDR staging adds writes and rereads of the same bytes.

**Verdict:** rejected for resident W1 decode on gfx1103 (dense Q8 and K256). Not tested: cold restore and
the K256 index rebuild after RESTORE (centroids of complete pages can be built early there without any
prediction), and hardware with a real slower KV tier.

## Independent review

A separate reviewer read the code, probes and outputs before M3. It agreed to close plain prefetch for
resident dense W1 and pointed out two possible openings, exact K256 packing and translation-only touches;
M3 tested both and found neither. It also corrected the payload (136 MiB, not 143) and the 0.13 s warm-up of
the first micro; M3 used a 1.5 s warm-up, and the first micro's conclusions do not depend on either detail.

## Completion

- Resolved outcomes: R1, R3, R4, R5 verified; R2 not applicable after R5.
- Commands and artifacts: [`lookahead-kv/`](lookahead-kv/) probes, `window-01.txt`, `micro-01.txt`,
  `micro-m3.txt`, `k256-64k-trace.txt`.
- Constraint and diff-scope check: documentation and probes only; production and the engine unchanged.
- Final status: complete; hypothesis rejected at the oracle ceiling.
