# Production prefill: first roofline on Phoenix

## Baseline and a diagnostic arithmetic ceiling

The deployed `96e246b9` binary (SHA-256 `265a2078b6df00c5d8b8662363d58e07dc82c22be3e3d50920b4cc407564d5fb`)
ran on RX 6700 XT gfx1031, Ryzen 5700X, PCIe 4.0 ×16, original split UD-IQ3_S, 200,000 cells,
Q8_0 K/V, direct SSD PLE and native W2. The CLI fed the same 65,536 IDs as the earlier cold
serving replay. The first 65,535 run in 128 T512-or-smaller batches; the last is a verifier anchor.
Controls used the production profile/flags and greedy sampling. No profiler in the wall comparisons.

| 64K CLI arm | PP tok/s | Prompt s | First ID s | DMA uploads | Borrowed slots | Greedy output |
|---|---:|---:|---:|---:|---:|---|
| Production | 278.40 | 235.401 | 235.565 | 850,390 | 261 | 36 IDs |
| `STRATA_MMQ_KQ=1` | 398.94 | 164.272 | 164.443 | 850,593 | 264 | 36/36 match |
| `STRATA_DENSE_MMQ=1` | 293.82 | 223.048 | 223.211 | 850,328 | 261 | 27 IDs; first difference at 23 |
| `STRATA_MMQ_KQ=1 STRATA_DENSE_MMQ=1` | 548.93 | 119.388 | 119.555 | 850,761 | 264 | 36 IDs; differs at indices 30 and 34 |

**This is a way past 500 tok/s, not a production replacement.** The combined arm changed expert
and dense arithmetic, plus three lent slots. First differing ID is `220→2972` at zero-based index 30;
index 34 is `13→332`. Almost unchanged expert traffic makes a PCIe-only explanation untenable.
The dense switch saves **12.35 s** without KQ vs **44.88 s** with KQ (difference **32.53 s** in this
single series); the two flag gains cannot be added independently. Both dense-on arms announced
MMQ; matrix-level admission is a separate probe. Expert KQ alone happened to match this 64K tape;
its earlier 32K divergence and layer-17 mismatch remain evidence against exactness. Dense-only
first differs `16→18`, ends earlier and decodes at 18.00 vs 42.83 tok/s; the other arms decode at
40.65 (expert KQ) and 39.57 (combined). Short decode is diagnostic, not a paired throughput claim.

| Target | Budget ms/tok | Remove from 3.592 ms/tok | Remove over this 64K tape |
|---:|---:|---:|---:|
| 500 tok/s | 2.000 | 1.592 | 104.331 s |
| 750 tok/s | 1.333 | 2.259 | 148.021 s |
| 1,000 tok/s | 1.000 | 2.592 | 169.866 s |

The diagnostic combined arm is at 1.822 ms/tok; it still needs 0.822 ms/tok for 1,000. The
production and candidate measurements here are single cold arms, not distribution or quality claims.

## Copy and compute overlap: production binary, 4K diagnostic trace

Separate `rocprofv3` process with HIP API, kernel and memory-copy traces. Do not compare its PP to
untraced arms: the same production binary ran at **204.03** traced vs **273.34 / 279.24** untraced
on this 4,096-ID tape. All 36 output IDs match. Trace window starts at the first trunk embedding
and ends at the final prompt NextN append before the verifier (20.035 s). Expert-copy bytes were
reconstructed by matching each copy on the dedicated stream to its layer between route and combine
and applying `blob_bytes(layer)` from the production manifest; the 51,694 records balance the
engine counter. The ROCm CSV does not carry a bytes field.

| Observation | Result |
|---|---:|
| Packed expert DMA payload | **78.358 GB**, 19.135 MB per trunk token |
| Time in those transfers, interval union | **3.079 s**, **25.45 GB/s** while transferring |
| Copy intervals intersecting trunk kernel intervals | **2.390 s** (77.6% of copy service) |
| Copy intervals outside trunk kernel intervals | **0.689 s** (0.168 ms/tok); not causal stall time |
| Trunk kernel intervals / trunk window | **12.991 / 16.301 s** |
| Separate NextN stream kernel intervals / after-trunk windows | **0.424 / 3.734 s** |
| MMQ expert product kernels | **1.065 s**, 4,988 launches |
| FP16 expert dequant kernels | **1.190 s**, 25,714 each of gate/up and down |
| rocBLAS HS/BS + fixup kernels (trunk) | **9.025 s**, including **4.430 s** outside route-to-combine |
| MMQ activation quant and weight gather kernels | **0.015 / 0.146 s** |
| GDN recurrent kernel; QSA scorer + top-k; QSA attention + merge | **0.213 / 0.022 / 0.396 s** |
| GPU router top-k kernels (projection excluded) | **0.0035 s** |

The product-shaped kernels identify `HSS` and `BSS` rocBLAS solutions, not FP16-out or SGEMM.
Their time is a direct cost in the serialized trunk. The `wait copy` event bucket is **0.768 s**
here, but it includes stream gaps; a full dependency replay would be needed to say what a specific
copy policy eliminates. Likewise occupancy is not inferred from a busy timeline. `rocprofv3`
reports 8 PLE payload copy records, no explicit D2H DMA in that interval: router IDs travel via
a mapped-memory GPU store, not through this copy API. The IDs alone are 5,241,600 bytes at 4K
(`4095×40×8×4`), before mapped grouping uploads. Do not claim zero PCIe D2H traffic. The prior 64K
serving trace on the same token tape recorded **12.602 s** of `wait copy`, and **9.817 s** in the
between-chunk callback including native NextN; it folded the callback into `embed+steps`. Its
GPU phase buckets had HC read **21.500 s**, GDN projection/out **28.693/8.736 s**, QSA projection/
attention/select **13.971/8.462/2.128 s**, PLE **0.816 s** and exposed host PLE gather **24 ms**.
These are different attribution surfaces and must not be added to wall estimates.

### Useful arithmetic vs resource limits

- Routed linear work is **1.007 G MAC/tok** (`40×8×3×2048×512`). Dispatch has 24 layers on
  grouped MMQ (0.604 G signed integer MAC/tok, or 151 M useful dot4 equivalents) and 16 on
  FP16-in/FP32-out (0.403 G MAC/tok). Q4_K down is runtime-gated off: both expert products on
  those layers fall back even though IQ4_XS gate/up has a tile. This is not a lack of native
  signed dot4 on gfx1031. MMQ's useful product throughput on the traced tape is **4.64 TOPS**
  (two operations/MAC over 1.065 s, excluding scales, padding, quantization and copies).
- From original tensor shapes, dense/HC/shared/router/PLE linear work is about **1.802 G MAC/tok**;
  GDN projections account for **1.011 G**, HC **0.338 G**, QSA projections/indexer **0.286 G**
  and shared experts **0.126 G**. The mixed integer/FP linear total is **5.618 G op/tok** with
  two operations/MAC, about **1.56 T useful op/s** at 278.40 tok/s. Excludes recurrence, attention
  scores/values, reductions, elementwise work, lookup, dequant/quant and decode/head. This is a
  derived work count, not a hardware performance-counter sample or an FP FLOPS claim. The
  corresponding dense+fallback FLOP estimate divided by the 4K rocBLAS kernel intervals is
  about **2.00 useful TFLOPS** in these product shapes on the traced run.
- At 1,000 tok/s, the 4K trace's current expert traffic per token would need **19.14 GB/s**
  sustained, vs **25.45 GB/s** during DMA. A shared, imperfectly overlapped link leaves little
  slack. Dividing payload by DMA service rate is an isolated DMA demand, not a time-to-first-ID
  prediction. Reusing the 64K tape's placements, a two-chunk span can ideally avoid at least
  `850390 − 64 × (10240 − 2042) = 325718` copies (38.3%), at least **408.25 GB** at the smallest
  blob size. This is an ideal retention bound with fixed routing, not a measured wall gain.
- Actual 24 MMQ layers use 256-thread Wave32 kernels, 144–256 VGPR in the 4K trace. The zero LDS
  column is static LDS only; the pinned ggml launch allocates **39,584–46,976 B** dynamic LDS
  for the tiles seen in the first chunk. The first T512 route
  witness has 146–192 distinct experts per layer; within routed experts, p50 multiplicity is
  6–8, p90 62–65, and the maximum is 447. A grouped launch sizes its grid to the largest group
  member. Matching all 534 MMQ launches against the captured group sizes gives **115,344 of
  264,744** workgroups with a live row tile (43.57%); only **36.25%** of their matmul lane slots
  are valid routed rows. The other workgroups can exit before the product, so 43.57% must not
  be treated as an arithmetic utilization multiplier or hardware occupancy. The existing
  prefill already quantizes each original input once in
  `quantize_scatter`, then **stores** it per assignment; indexed direct access would remove
  replicated stores/loads, not eight quantizations on the production route.

## 64K route and matrix capture

Separate instrumented builds at the same T512, weights and production settings, never used for
A/B throughput claims. The control reproduces the untraced route counters and all 36 IDs.
It captures all **5,120** `(microbatch, layer)` route histograms with the actual resident bit.
That balances **850,390** streamed and **200,697** resident visits with the unmodified binary.
The routed experts have a full-tape median of **9–10** rows and p90 of **44–49** across the three
format pairs. Max is 509 on one IQ3_XXS expert: wide default tiles suit neither most experts
nor the large group-max skew.

The control's **1,288.054 GB** of expert H2D payload consists of **8,105** distinct `(layer, expert)`
blobs (**12.281 GB**) and **842,285** repeated copies (**1,275.773 GB**). This is actual routed
transfer accounting from the histogram and loaded blob sizes, not a claim that the whole
request could keep only 12.281 GB in VRAM. A fixed-placement, first-touch packed bank reuse
simulation (no reorder of rows, no compute timing) gives:

| Weight reuse span | 128 MiB bank, GB | 256 MiB bank, GB | 384 MiB bank, GB | 256 MiB bank vs no retention |
|---:|---:|---:|---:|---:|
| 512 (control) | 1,288.05 | 1,288.05 | 1,288.05 | Same |
| 1,024 | 975.36 | 713.35 | 697.03 | −44.6% |
| 2,048 | 820.85 | 408.72 | 366.31 | −68.3% |
| 4,096 | 744.32 | 253.58 | 188.60 | −80.3% |

These are replayed *payloads*, not end-to-end predictions. The first 64K production A/B's
guard sampled 2,212 MiB minimum free VRAM, ~676 MiB above the floor; there is room to price a
bounded bank and one extra batch of residual without moving expert placement. The final budget
must be rechecked with all carry/state allocations and the desktop resident.

Using the observed 25.45 GB/s DMA service rate only as a reference, the 64K traffic demands
**0.772 ms/tok** without retention, or **0.428 / 0.245 / 0.152 ms/tok** in the three 256 MiB
simulations. Those are link-service budgets before any residual spill or other traffic, not
exposed stalls. A pair with one spilled batch would add 1.31 MB/tok across 40 layers for a
plain FP32 residual round trip; D2H service, pinning and overlap still need measurement.

The dense capture identifies **550** original-weight `Gemm::native` products per whole trunk
visit: 90 Q5_K (GDN QKV, gate and output), 240 Q6_K (QSA Q/K/V/out, shared GU/down, HC up) and
220 Q8_0 (HC down/inject, GDN alpha/beta). All 550 fall through the disabled dense-MMQ path
in the control and all 550 actually select MMQ with both gates on at T512. BF16 router/indexer,
shared gate and PLE do not go through that native-weight dispatcher. The dense-only arm still
admits Q8_0 but the K-quant gate excludes Q5_K/Q6_K; that explains why the earlier dense-only
screen did not test the major projection families.

## The bottleneck moves on the fast arithmetic arm

These are paired event buckets from the **instrumented** 64K run (269.15 vs 532.15 tok/s),
not the wall-throughput measurements above. The combined arm differs from the control on
the first route histogram, layer 0 (58 experts with changed counts); all 5,120 histograms
differ. The production quality gate is not met even though only two final greedy IDs change.

| Phase / separate host callback | Production arithmetic, s | Combined MMQ, s |
|---|---:|---:|
| Expert GU + down + labeled dequant/gather | 124.898 | 42.587 |
| HC read | 21.490 | 11.455 |
| GDN projections including output | 34.527 | 12.420 |
| QSA projections | 14.061 | 4.869 |
| QSA attention + selection | 10.598 | 10.843 |
| Expert `wait copy` | 12.515 | **19.549** |
| After-chunk host callback (including NextN) | 9.745 | 9.865 |

H2D expert payload is **1,288.054→1,288.553 GB**, essentially flat. Faster products expose
more copy waiting: the labeled bucket grows from **5.1% to 15.9%** and increases in seconds.
That makes retention more interesting *after* compute is accelerated; it does not license
subtracting 19.549 s from wall or claiming the combined arithmetic as qualified. QSA, native
NextN and exposed transfer time must compete for the remaining ~0.82 ms/tok to the 1k target.

## Fixed-T512 stream-all discriminator

Same binary, prompt, T512, 2,303 resident slots with 261 lent, arithmetic flags unchanged.
`STRATA_PREFILL_STREAM_MIN=512 STRATA_PREFILL_RING=32` makes the full 512-row chunks stream-all
while retaining the same 32-slot staging allocation. The final short bulk chunk remains routed.
Routed arms **273.34 / 279.24** PP; stream-all **224.35** PP, uploads **51,694→64,266** (+24.3%),
same 36 greedy IDs and routed resident visits. Do not treat stream-all as weight reuse. Test
larger compute batching separately; 1,024 previously changed rounding and placement.

## Donors: where the mechanisms apply

- PolyStrata [`df2c3ff30`](https://github.com/simplexai-labs/PolyStrata/commit/df2c3ff30):
  `engine/src/poly/engine.cpp` `read()`/`read_groups()` keep call rows and layer state ordered;
  `moe_rows()` and `shared_ahead_` separate stage lifetime from call size. `stage_wide_` borrows
  VRAM during a read and gives it back to decode. The carried-row path uses bounded GPU rows and
  can copy per-layer state at marks; it is not proof of host residual spill or RedStrata W2.
  [`3c82e58d`](https://github.com/simplexai-labs/PolyStrata/commit/3c82e58d) uses native signed dot4;
  [`1bc2de29`](https://github.com/simplexai-labs/PolyStrata/commit/1bc2de29) assigns four weight
  rows per lane to reuse the activation words. Parity was against the donor WMMA INT8 path on
  RX 7800 XT, not RedStrata rocBLAS or a measured RX 6700 XT improvement. The independent DOT4
  review found an additional numerical difference: donor Q4_K/Q5_K use FP32 scaled *code sums*
  for the affine minimum term; Phoenix's pinned MMQ uses a half-scale/half **original FP32** sum.
  Compare the donor, pinned MMQ and production FP16/FP32 as three distinct numerical arms.
  Historical [carry-row grouping](https://github.com/simplexai-labs/PolyStrata/commit/38e07b3e4)
  cut a **30,954-ID** Inkling read from **456 to 683 tok/s** on an RTX 4070 Laptop with 1,144
  resident experts; the ungrouped trace had spent 27 of 71 s waiting for the bus.
  [Double-buffer staging](https://github.com/simplexai-labs/PolyStrata/commit/5bddf3729) improved
  RTX 4060 Inkling from **534–539 to 607–612 tok/s** at 2K; 512 did not engage, HIP was unmeasured.
  [PR 269](https://github.com/simplexai-labs/PolyStrata/pull/269) kept the HIP peer guard. These
  leave a testable one-card mechanism, not a Phoenix throughput prior.
- Strata [`781d7d55`](https://github.com/Niko1221/Strata/commit/781d7d55): the streamed/staged
  floor and fused-only entry are shape and device dependent (`stream_floor_rule.hpp`); the good
  short-prompt staged-fused data is on Windows gfx1151. Its layer-major superchunk merges expert
  rows and has different accumulation/checkpoint constraints. A previous 2× A4000 result did
  not generalize to 2× A6000: chunk-major read 32K **37–55% sooner** with IQ3_S/MTP/three tiers,
  so the default was reverted (`engine/include/strata/core/sm120_series.hpp`).
  [`43881f14`](https://github.com/Niko1221/Strata/commit/43881f14) reported **436→757** tok/s at
  4K on RX 6900 XT Swift IQ3, with divergent long greedy output; it requires whole 256-element K
  tiles and covered types. [`8f949956`](https://github.com/Niko1221/Strata/commit/8f949956) replaced
  weak HS/BS with FP32 widening+SGEMM, **312→452** on RX 6800 Coder IQ1_M; not bitwise exact,
  and the prior Phoenix blanket SGEMM arm lost overall.
- llama.cpp [`7a7142b20`](https://github.com/ggml-org/llama.cpp/commit/7a7142b20):
  `mul_mmq.comp` uses independent weight/activation LDS tiles with short register lifetimes;
  expert dispatch gets the actual tile/expert pair from `RowMap`. The narrow-N recipes in
  [#31990](https://github.com/ggml-org/llama.cpp/pull/31990) are coopmat shapes, not gfx1031
  performance data. [#28528](https://github.com/ggml-org/llama.cpp/pull/28528) implemented
  stream-K for scalar and cooperative shaders but enabled it only for coopmat2. These are
  tiling/scheduling ideas, not a Vulkan port or proof that splitting K pays on Wave32.

## Fixed-T512 retained-weight arithmetic replay

Replayed eight consecutive real T512 microbatches from the captured 64K tape, layer 8 (IQ MMQ)
and layer 16 (FP16/FP32 fallback). Original packed bytes, resident bits and per-expert
rows; same compute in both arms. Kept a fixed ≤256 MiB bank allocation even in the controls,
with a 32-slot reuse ring and 8 pending uploads. No host routing, attention, NextN, or residual
spill in this leaf. All routed FP32 down output bytes match for each arm. ABBA elapsed wall
for all eight batches, including uploads and kernels:

| Layer / reuse span | Control ms (two arms) | Retained ms (two arms) | Expert payload MiB |
|---|---:|---:|---:|
| 8 / 1,024 | 91.43 / 90.88 | 71.00 / 71.65 | 1,744→973 |
| 8 / 2,048 | 90.75 / 92.40 | 65.37 / 66.19 | 1,744→530 |
| 8 / 4,096 | 92.09 / 91.15 | 61.96 / 61.99 | 1,744→293 |
| 16 / 1,024 | 356.70 / 357.62 | 371.14 / 369.91 | 2,028→1,121 |
| 16 / 2,048 | 356.35 / 357.13 | 369.51 / 369.83 | 2,028→691 |
| 16 / 4,096 | 355.99 / 355.87 | 369.17 / 369.16 | 2,028→499 |

Real copy reduction **buys wall on the faster MMQ leaf** (about 22–32%) but not on the
slow FP16/FP32 fallback (about 3–4% slower). The cause of the latter slowdown is not isolated;
do not equate removed bytes with saved wall. The initial leaf attempt was stopped at 1,410 MiB
free because the service was up. The exclusive retry stopped/restarted the service and passed
the unchanged 1,536 MiB guard. Neither replay has model-level evidence or a production rollout.

## Next falsifiable engine prototype

Use the independent `general` review's schedule-only control at span 1,024, followed by the
same schedule and bank allocation with retention enabled. Keep the original calls at T512 and
the 2,042 normally available resident slots. Span 1,024 needs only **16 MiB** of extra FP32
residual for the second batch, not another GEMM scratch. Avoid mixing this with arithmetic
changes or buying the bank by evicting experts. Test host spill/double buffering separately.

The first 64K harness measured chunk-major twice and failed the engagement assertion. The
private native-W2 admission included `o.prompt_cache_every == 0`, but its default was 16,384
and the inherited production argv did not override it. The two 64K rows **229.353/230.440 s**
are both controls and give no evidence for or against layer-major. In the corrected harness
all measured arms use `--prompt-cache-every 0`; requesting the mode without it is a separate
negative smoke that must fail before a `PP` record. The other smoke arms cover the original
T512 partition, all three GPU-resident spans, copy/hit counters and v2 SAVE bytes, before
launching 64K. The corrected 4,097-input smoke (4,096 trunk rows plus the verifier anchor)
passed on gfx1031. All arms used T512, 200,000 cells, Q8_0 KV, 2,303 resident slots with
261 lent, and the same two IDs, native draft counts, live trunk/draft hashes and v2 SAVE bytes.

| Private smoke arm | Actual expert uploads | Retained hits | Extra GPU residual + bank |
|---|---:|---:|---:|
| Chunk-major | 51,637 | 0 | 0 |
| Span 1,024, bank disabled | 51,637 | 0 | 16 + 256 MiB allocated |
| Span 1,024, retained | 28,563 | 23,074 | 16 + 256 MiB |
| Span 2,048, retained | 16,221 | 35,416 | 48 + 256 MiB |
| Span 4,096, retained | 9,898 | 41,739 | 112 + 256 MiB |

The requested span with default checkpointing produced `ERR private layer-major: requires
single-GPU native W2 live serving and --prompt-cache-every 0`, without a PP record. All smoke
counts matched the first-touch prediction from the captured production routes. The guard
sampled at least 2,337 MiB free in the smoke series. This proves dispatch and that the 368 MiB
span-4,096 allocation can fit on this tape without giving up extra resident slots; it does not
measure a throughput gain, near-capacity headroom, STOP, vision, or cross-arm RESTORE.

### Engaged 64K slice prototype: separate arithmetic lanes

Guarded one pass per row on the RX 6700 XT, no rocprof or phase timing. Same private build,
65,536 inputs, T512 chunks (65,535 trunk rows and one verifier anchor), original UD-IQ3_S,
200,000 cells, Q8_0 KV, direct SSD PLE and native W2. Each lane keeps its fixed 2,303 resident
slots; the exact lane lends 261 and the combined-MMQ lane lends 264 in every row. The bank-off
span allocates the same bank and carry as its bank-on pair but never uses the bank.

| Traversal | Exact wall s / PP tok/s | Exact uploads | Combined MMQ wall s / PP tok/s | Combined MMQ uploads |
|---|---:|---:|---:|---:|
| Chunk-major | 243.190 / 269.48 | 850,390 | 126.927 / 516.33 | 850,761 |
| Span 1,024, bank off | 244.305 / 268.26 | 850,390 | 135.350 / 484.20 | 850,761 |
| Span 1,024, retained | 240.227 / 272.81 | 469,713 | 123.318 / 531.44 | 470,171 |
| Span 2,048, retained | 258.209 / 253.81 | 266,931 | 116.990 / 560.18 | 267,052 |
| Span 4,096, retained | 226.277 / 289.63 | 163,295 | 123.953 / 528.72 | 163,256 |

Within each lane, all five runs matched all 36 IDs, native W2 (16/18), live trunk and draft
hashes, and complete v2 SAVE bytes; all copy/hit predictions matched. The exact SAVE digest
also matches the earlier private chunk-major MMQ control (`c214e7f8…`). Across lanes the fast
arithmetic still changes IDs at zero-based indices 30 and 34 and the SAVE bytes differ. Guard
minima were 1,889 MiB exact and 2,006 MiB fast, with no new kernel incidents or guard stops.

The pair at span 1,024 isolates the bank under the same traversal: 4.077 s less on exact and
12.032 s less on fast arithmetic. However the best span varies by lane: the observed exact
4,096 row is +7.47% over its control, fast 2,048 is +8.49%, and exact 2,048 regresses 5.82%
despite removing 68.6% of copies. Results are one pass each, not a selected default. The best
fast row leaves **0.785 ms/tok** to 1,000 (65.536 s on this tape), before the separate quality
decision. It did not hit 750 or 1,000. First token follows the measured prompt wall by 61–68 ms
in these arms.

The prototype calls `run_impl` once per layer and microbatch, with repeated setup and end
fences and no PLE lookahead. Neither absolute wall nor non-monotone span results settle the
architecture. The next discriminator is one submission loop with one QSA step upload per
span, restored SSD read-ahead, and a bank lifetime event between layers. Port only qualified
results, after repeated 64K runs and the serving/state checks that this cold tape omits.

The 16 MiB physical transfer micro, with disjoint pinned host and device buffers, measured
**24.6–27.9 GB/s H2D**, **28.2 GB/s D2H**, and **1.194–1.195 ms** per H2D+D2H pair on one
stream vs **1.195–1.205 ms** on two streams. This does not show simultaneous bidirectional
speedup on this memory-copy submission path. Graph/compute overlap was not measured in that
micro. Host spill is secondary to pricing **368 MiB** of GPU-resident carry + bank at span 4096.

An engine reorder must retain fused HC norm state, not only residual; the GDN, QSA append →
score → attend, and PLE history steps must visit the original subchunks causally. Preserve
absolute positions, vision's projected rows and M-RoPE, the final verifier anchor, and the
ordered NextN callbacks. Never publish a partial span on STOP. Production W2 uses a sealed
paired prefix, not old periodic checkpoints; keep SAVE/RESTORE v2 identity/layout compatible.
Check trunk/draft live bytes, including QSA cursor, around the 2,051/2,052 pooling boundary
and on long warm appends (the current 491-fresh-ID warm tap never uses two T512 chunks).

Artifacts: `polystrata-runs/H-qwen4-prefill-roofline-1k/{p0-first,p0-64k,p1-engagement-v2,probes}`
on Phoenix. `p1-engagement-v2/{exact,fast}/pair.json` identifies the guarded rows above.
`p0-first/roofline-4k.json` is the matched interval reduction; raw CSV and temporary probes
are not part of RedStrata. No replacement has passed the exact/quality gates yet.
