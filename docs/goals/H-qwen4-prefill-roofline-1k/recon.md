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
  derived work count, not a hardware performance-counter sample or an FP FLOPS claim.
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

## Next falsifiable prototype

The independent `general` review recommends real adjacent T512 tapes from layer 8 (MMQ) and
layer 16 (first fallback), unchanged expert/row order, packed weight retention only, and the
same layer schedule with retention off as a control. Span 1,024 needs only **16 MiB** of extra
FP32 residual for the second batch, before saved norm/carry intermediates, not another GEMM
scratch. The retained bank itself must fit without reducing the 2,042 normally available
resident slots; a raw layer is 306–416 MiB. Compare 1,024/2,048/4,096 with bounded staging;
measure exposed waits and host spill separately rather than subtracting copy times.

An engine reorder must retain fused HC norm state, not only residual; the GDN, QSA append →
score → attend, and PLE history steps must visit the original subchunks causally. Preserve
absolute positions, vision's projected rows and M-RoPE, the final verifier anchor, and the
ordered NextN callbacks. Never publish a partial span on STOP. Production W2 uses a sealed
paired prefix, not old periodic checkpoints; keep SAVE/RESTORE v2 identity/layout compatible.
Check trunk/draft live bytes, including QSA cursor, around the 2,051/2,052 pooling boundary
and on long warm appends (the current 491-fresh-ID warm tap never uses two T512 chunks).

Artifacts: `polystrata-runs/H-qwen4-prefill-roofline-1k/{p0-first,p0-64k,probes}` on Phoenix.
`p0-first/roofline-4k.json` is the matched interval reduction; raw CSV and temporary probes
are not part of RedStrata. No replacement has passed the exact/quality gates yet.
