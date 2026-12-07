# H-qwen4-prefill-strata-native-i8-gfx1031

Status: active. [Operator request](request.md) · [Ledger](../ledger.md#h-qwen4-prefill-strata-native-i8-gfx1031--the-launch-layout-and-the-arithmetic-are-separate)

## Contract

Improve Qwen4 prefill on Phoenix (RX 6700 XT gfx1031, Ryzen 5700X, 32 GiB RAM, 12 GiB
VRAM, ROCm 10.2 / LLVM 24). Start from the original split
`Qwen4-35B-A3B-UD-IQ3_S-Abliterated-Multilingual-v2`, `q4_lite`, native MTP W2,
trunk/draft Q8_0 KV, 200,000 cells and direct SSD PLE. 1,200 → 1,500 → 2,000+
tok/s are waypoints, not a reason to change arithmetic or budgets. Main workload is English,
code and AgentOps, with little Russian; 32K primary and 64K independent control. No gfx1103
runs, DFlash2, smaller KV capacity, guard exceptions or global FP16 prompt substitution.

Ship only measured wins. Check FP32 intermediate values, routes, teacher-forced target logits,
trunk/draft KV and recurrent state as well as greedy IDs, MTP acceptance, STOP, native turn reuse,
SAVE/RESTORE, vision and long-horizon serving. Hold decode placement fixed when qualifying
prefill; retain the old deployment for rollback. GPU work uses the existing lock and
`rdna2-rnd/scripts/run_guarded.py`. The production worker was inactive at intake; do not
leave an experimental worker running. Qualified code goes to `main` and the live service is
checked with the production ROCm 10.2 build before the service state is restored.

## Starting point and measured limits

- Main at intake: `c07dee2a`; deployed native-turn-cache executable: `82c46a25`. The new
  baseline uses the deployed executable and a 1,792-largest-blob cache budget for the guarded
  replay. This is not a change to the installed cache setting. The supplied 2,560-budget
  RECON crossed the guard (1,454.5 MiB free, floor 1,536 MiB).
- Reused the user's `recon-strata-rdna2.dK3VW0/`, archived real-weight and route captures,
  [affine replay](../H-qwen4-prefill-roofline-1k/dot4-replay.md#q4_kq5_k-affine-correction-isolated-from-dispatch),
  and the local Strata clone. The RECON's stock/typical+ragged results on the *merged T512*
  tapes are ~18.8/18.58 ms (layer 8) and ~18.99/18.61 ms (layer 16), exact down rows.
  This is not evidence from actual T4096 routes or a short append.
- E2E/TRACE: T4096/R384, 32,745 IDs, deployed ELF, 1,019.05 PP and 58.84 TG with
  kernel tracing and diagnostic dumps. W2 accepted 28/35 and emitted 64 IDs. Device time
  summed across queues: MMQ 16.09 s, GDN 2.95 s (recurrence 2.30 s), QSA attention 3.75 s
  plus merge 0.45 s and scoring/selection, FP16 conversion 1.06 s. Types IQ3_XXS,
  IQ3_S, IQ4_XS and Q4_K together take 5.89 s (not an exact MoE-only breakdown).
- MICRO: register-only DOT4/DOT2 roof, 320 workgroups × 256 lanes, 8,192 dot instructions
  per lane, 8 accumulator chains for DOT4 and DOT2C. Median of five launches: 38.98
  INT8 TOP/s (DOT4C), 38.79 (DOT4), 19.47 FP16 TOP/s (DOT2C); two operations per MAC.
  Four chains reach 19.36 FP16 TOP/s for DOT2. Four verified lane outputs per shape;
  no expert decode, LDS loads, or operand traffic in the timed loop. At 1,020 PP the useful
  routed products alone account for about 2.05 TOP/s (`40 × 8 × 3 × 2048 × 512 × 2`
  operations per token), before padding, scale work and dense work. Even eliminating the
  entire 5.89 s category from 32.13 s would move this trace only to ~1,248 PP; a 1.35×
  speedup in that category alone would reach ~1,070 PP (EST, no overlap correction).
- Upstream [#8438](https://github.com/Niko1221/Strata/issues/8438) is not an A/B or a
  measurement of OWN-I8 on this GGUF. The 6800 XT, Strata 0.1.74.1, weight formats, chunking,
  FP16 prompt/KV and 32,768 resident KV cells differ. T1024→8192 and the FP16-KV benefit
  were measured there; no inference about our arithmetic follows.

## Direct-slot arithmetic and admission

Donor `f60fcb314f0e6e58f0609fbcd1b1e83eb263e800` (MIT): `i8_expert.cuh`,
`i8_expert_rule.hpp`, `i8_group.hpp` and their launchers. `a389331b93b491944b18bc710022113bd6611e26`
adds Q4_K down; neither revision supplies exact IQ3_S/IQ4_XS down for our layout. Use the donor's
slot pointers, tiling and decode-once scheduling, not its arithmetic contract. Oracle is
pinned GGML `3cf03257f219afbe7334045ff7c6a06ac68c627d` (combined MMQ), not the legacy
FP16 fallback. The independent arithmetic review established:

| Trunk layers | GU (1024×2048) | Down (2048×512) |
|---|---|---|
| 0–7 | IQ3_XXS, D4 | IQ3_S, D4 |
| 8–23 | IQ3_S, D4 | IQ4_XS, D4 |
| 24–39 | IQ4_XS, D4 | Q4_K, DS4 |

- D4 holds FP32 scales. DS4 holds half2 `(dx,sx)`; `sx` is the original FP32 sum,
  not `dx × sum(codes)`. Both form codes using FP32 `inv=127/amax`, `roundf(x*inv)`;
  DS4 rounds `1/inv` *after* forming the codes and uses `(4,2,1)` XOR reduction for `sx`.
  Consume the stock `[K/128][row]` image before replacing its quantizer.
- IQ uses signed DOT4, FP32 `dw*dx` rounded before the FMA into the accumulator, once per
  32 values. `dw`: `(ls*d+d/2)/2`, `d*(1+2*ls)`, or `d*(scale6-32)` respectively.
  Moving the subscale inside the integer dot changes bits. Q4_K groups two 32-value blocks:
  `sd += dx*float(sc*dot32)`, `sm += sx*float(min6)` in order; form
  `fma(d,sd,-(dmin*sm))` then separately add the pair. Do not split-K, merge partial
  accumulators, or fuse SwiGLU until its output and activation-quantizer bytes match.
- Use only admitted packed rows (e.g. IQ3_S down has 220-byte, not 16-byte-aligned stride),
  whole 256-value blocks, exact destination/stride and tail canaries. Cover repeated source
  rows, small and ragged groups, signed zero, subnormal and nonfinite cases before replacing
  the stock quantizer. Leave W1, unrelated shapes and legacy-MMQ-off fallback alone.
- `native-leaf/` in the run store is the private HIP prototype: 64 weight rows,
  J16/32/48/64, K64/128, direct packed weight slots, unique-token MMQ image,
  stock SwiGLU/down quantizer, original Dm destinations. The first combined layer-8 check
  **failed** (row 0/column 0, `bd7abc4f` vs `bcba435b`). IQ3_S's packed sign nibble
  had to be broadcast before a per-byte mask, not read from the next three sign bytes.
  IQ3_XXS also needs the seven-bit field masked before parity expansion. After the fix,
  separate GU and down on identical inputs match in the sampled first groups; combined
  down matches all 67,108,864 FP32 words per layer for layers 8 and 16, across all seven
  J/K variants. Stock times include grouped weight copy and GU-image expansion; candidate
  excludes both and both use the same SwiGLU/down quantizer. This is GPU-resident replay,
  not scheduled expert uploads.
- The first exact direct-slot tile is a **speed loss**: with J64/K64 the layer-8 chain
  takes 24.35 ms vs 18.51 ms stock, and layer 16 takes 26.19 ms vs 18.68 ms. J16 takes
  52–59 ms; K128 does not help J64. This tile is not an integration candidate. Its
  narrow M=64 redoes activation staging for twice as many row tiles as stock; it also
  uses a padded array-of-struct LDS layout, orders loads token-first, and computes full
  tail tiles. Those are design differences, not yet individually proven causes. Retest
  weight-stationary Wave32 mapping, narrower control-heavy tails and pinned tile direct
  loading, rather than adding this kernel as an opt-in.

## Memory lifecycle: T8192 fits a smaller ring

At cache budget 1,792, the profile produces 2,010 physical slots / 2,911.95 MiB.
`plan_lend` must retain 128 slots. Fixed T8192/R384 prices at 3,184.59 MiB,
above the maximum legal loan of 2,728.48 MiB. The caller deliberately rejects a
halved T4096 plan for explicit T8192, leaving the full cache allocated and trying
owned scratch. This is what “no cache slots to borrow” means. The 826.89 MiB receipt
sampled during allocation/termination, not during a completed prefill.

T8192 scratch is ~1,100 MiB persistent chunk rows/HC/steps plus ~1,190 MiB shared half-layer
scratch (`max(GDN,QSA,MoE)`, with NextN reusing it), ~624 MiB ring, and ~198 MiB
workspace, dequant, grouped weights/IDs and PLE. The ring cannot alias live compute:
the copy stream writes while compute is reading other slots. The picker also includes
64 MiB for already-aliased `bo` plus 8 MiB slack; correcting that alone does not make
R384 lendable. A future hybrid loan can spill only the excess (~462 MiB estimated)
and return it after NextN/stream drains, before publishing rebuilt decode residency.

**Guarded no-code check:** `STRATA_PREFILL_RING=96` at T8192 on the same c1792/q8_0/200K
ELF borrows 1,874 slots (2.65 GiB). Minimum sampled free VRAM was 2,712.98 MiB (T4096
trace 2,797.82 MiB), no guard stop. 32,745 fresh IDs, 4 chunks, 1,049.59 PP;
40,416 expert DMAs vs 76,776. All 64 generated IDs, W2 28/35, sampled residual dump
and verifier-logit dump match byte-for-byte (`cmp`). This was untraced against a traced
control and is **not** a qualified speed gain or full state proof. Benchmark both
unchanged ELF arms untraced; ring size and chunk size independently affect residency.

Donor KV offload pins the full host backing rather than just the tail. For this geometry
32,768 resident cells could save ~1,527 MiB net in PP after staging but add ~2.03 GiB
pinned host RAM beside the 14.45 GiB expert arena, repeated prefix DMA, and possible decode
PCIe misses. Keep Q8_0 resident and fix scratch ownership instead.

## Exact GDN and direct dense path screens

Same c1792/T4096 baseline, no global FP16 prompt. The 32K ABBA for GDN HEAD/PP2/CONVL2
with `NOY=0` gave **970.20/1,072.17** stock vs **1,122.48/1,121.20** candidate PP.
All 64 IDs, W2 28/35, sampled residuals and target-logit bytes match all four arms;
no new guard diagnostics. The low first A and one slow B decode (25.61 TG vs nearby
69–74 TG) show that the full wall delta is not a stable isolated measurement.

A recurrence-only traced pass confirms actual engagement: 240 split-column recurrences
and stock norms sum to **2.630 s** in the control, 240 quad2c recurrences and loop
norms total **1.078 s** on the candidate. 1,019.05 → 1,046.75 PP (one pair), same
sampled residuals, IDs and verifier-logit bytes. The recurrence-only comparison leaves
CONVL2 off so it isolates that change; keep `NOY=0` for signed zero.

Dense direct FP16→Q8_1 on the 4,097-ID traced tape admitted 4,096 instead of 1,024 rows
per slice, removed 2,237 FP16 widening launches (131.42 ms), and used 483 direct D4/DS4
quantizations (84.53 ms). It matches sampled residuals, 16 IDs, W2 4/11 and verifier
logits byte-for-byte; one pair **1,000.76 → 1,072.49 PP**, not a long E2E qualification.
The direct quantizer changes how an existing FP16 dense operand is read, not how the
model represents prompt rows. The Q4 prefill attention from `516a70eb` does not match
our Q8_0 format; current trace uses `attn_chunk_kernel_pre75<1,8,true>`.

## Active route and artifacts

1. Isolate direct-slot leaf GU and down; qualify layers 0/8/16/24 and real T4096 routes.
   Inspect LLVM 24 VGPR/LDS allocation and issue mix, then optimize the fastest exact body.
   Device worklist, double-buffering and GU epilogue may each change performance; measure
   before coupling them. Few-row work stays on the known exact path until a measured cutover.
2. Use the smaller-ring T8192 arm as a memory feasibility result, test T6144 and repeated
   matched controls before changing defaults. Separately compare existing GDN and direct
   dense quantization arms with actual engagement and arithmetic receipts.
3. Integrate and reprofile only a qualified winner. Exercise matched 32K and independent
   64K, then serving/state gates. Remaining QSA/HC/dense work follows attribution, with
   FP32 reduction order and QSA masks, cell budget and tie handling unchanged.

Artifacts under `~/.cache/opencode-tmp/opencode/polystrata-runs/`:
`recon-strata-rdna2.dK3VW0/` (operator RECON), `H-qwen4-decode-roofline/` (donor and
32K/64K tapes), `H-qwen4-prefill-roofline-1k/` (prior replays), and
`H-qwen4-prefill-strata-native-i8-gfx1031/{guard-roof,baseline-trace,t8192-ring96,native-leaf}`.
Receipt paths are relative to that last directory. Guards ran on gfx1031, not the 780M.
No code or deployment changes are qualified yet.
