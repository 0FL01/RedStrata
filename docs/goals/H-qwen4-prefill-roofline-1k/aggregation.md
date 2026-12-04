# Expert-major span: keep the original router sum

## What the real tape predicts

Recomputed the operator's SIM from all 5,120 combined-MMQ `combined.routes` records, at
fixed placement: merge the counts of each expert within each `(span, layer)` and count each
nonresident expert once. `valid J32` is true routed rows divided by the summed 32-row live
tile capacity. Neither that fraction nor distinct-copy bytes are measured GPU speed.

| Weight/row span | Mean rows per active expert | Valid J32 row slots | Union expert H2D GB |
|---:|---:|---:|---:|
| 512 | 19.94 | 47.81% | 1,288.553 |
| 1,024 | 36.75 | 65.08% | 697.413 |
| 2,048 | 69.79 | 79.33% | 366.528 |
| 4,096 | 135.39 | 88.80% | 188.671 |
| 8,192 | 266.04 | 94.17% | 95.938 |

An expert-major group does not need to hold all distinct missed weights at once. Stage each
group into the existing bounded ring and gather original blocks, then release them at their
last reader. This separates weight lifetime from carry size and avoids a 256 MiB first-touch
bank simply to retain weights for the same layer's subsequent smaller products.

## Contract and falsifiers

1. Keep T512 embeddings, PLE, HC, causal QSA/GDN and router (including original picked IDs,
   K rank and weight) on the original positions. Park the quantized input once per original
   token, the per-row HC injection and shared contribution. Layer 1 PLE and final NextN commits
   still follow original microbatch order. The donor at `067c61cde`, `run_layer_major`, is a
   precedent for the phase split only. Its group-order accumulation changes rounding.
2. Bucket the original row identities by expert across the span. Feed the original activation
   bytes, preserve the per-product K order, and write FP32 down contributions back to the
   original route slots. Use the original `moe_combine4` K-order `fmaf` loop and shared term;
   do not pre-sum by expert. The first fixed-J32 probe uses original weights and eight captured
   real layer inputs (IQ layer 8 and IQ4_XS/Q4_K layer 16), compares every output bit to pinned
   T512 MMQ in the original slot, then separately permits the pin's J chooser. The layer-16
   leaf uses pinned MMQ on those captured inputs, not the production FP16/FP32 fallback. Its
   first capture is on production routes; the follow-up captures combined-lane ranks and inputs.
   Offline review fixed the packed-gather arguments and split the controls: rectangular T512
   J32 vs rectangular merged J32, ragged vs rectangular at the same span and J32, then the auto
   J chooser vs fixed J32 at the same layout. Archived `Context::run` remains the bit oracle.
   The test separately checks activation bytes against original T512 `quantize_scatter`.
   The test passes on gfx1031; see the independent controls below.
3. Keep GU/H and associated quantized/group buffers bounded, independent of span. The first
   replay caps them at 4,096 routed rows; its full FP32 contribution buffer is shared with the
   correctness oracle, not a proposal to allocate full-span GU/H in the engine. Without ordered
   prefix retirement a 4,096-token × 8 × 2,048 FP32 down slab is 256 MiB; only 224 MiB is extra
   over a T512 slab, but it is still real storage. The actual-rank replay below prices how many
   non-prefix contributions remain pending; do not replace FP32 contributions with low precision.
   Applying this exact group cut to the full 64K combined routes changes 0/0/4/280 span-layer
   groupings at span 512/1,024/2,048/4,096 and rejects none. At 8,192, **89 span-layer pairs**
   contain **131** individually oversized experts (max **7,180** rows), requiring a bounded
   split or another plan. Union traffic at 8,192 remains a payload bound, not a launch plan.
4. Choose spans only after exact-output checks and guarded GPU timings, then measure copies and
   whole-model wall on the 64K tape with separate exact and fast arithmetic controls. Out-of-order
   layer progress must not publish a reusable prefix. Validate STOP, cross-arm SAVE/RESTORE,
   QSA boundary/tail, short warm/tool, a warm append with multiple microbatches, and vision.

## Guarded merged-row replay on gfx1031

Eight consecutive real T512 microbatches, per-group GU/H/Hq up to 4,096 routed rows. For each
layer and candidate all **67,108,864** FP32 down words matched archived T512 MMQ in the original
expert-sorted slots. Gathered Q8 activation bytes also matched the original T512
`quantize_scatter`. All four GPU guard runs passed. Each row averages two event timings and
includes device weight/Q8 gather, GU, SwiGLU, down quantization and down; all weights are already
in VRAM, descriptor tables are preuploaded, and router, PCIe, combine and phase-cut costs are
not included. Layer 16 runs MMQ on real production inputs, **not** legacy FP16/FP32 fallback.

| Fixed J32 rectangular | T512 control, ms | Span 1,024, ms | Span 2,048, ms | Span 4,096, ms |
|---|---:|---:|---:|---:|
| Layer 8 IQ3_S → IQ4_XS | 48.61 | 34.00 | 26.19 | 22.15 |
| Layer 16 IQ4_XS → Q4_K | 45.67 | 31.41 | 24.51 | 20.44 |

At span 4,096, keeping J32 and turning on ragged alone gives **22.17→21.66 ms** and
**20.63→19.98 ms** on the two layers (separate controls). The pin's automatic J64 at span
4,096 buys more than ragged: rectangular **22.15→19.34 ms** / **20.49→19.04 ms**.
The same auto policy at T512 loses vs fixed J32. Choose J with measured shape-local wins; do
not use the number of skipped workgroups as a speed claim. Start the engine split on layer 8
and span 1,024 with ordered combine and no retention bank. See `aggregation-probe/{8,16}-{rect,ragged}-guard/`.

## Bounded contribution storage with real router ranks

A guarded 64K combined-MMQ capture reproduced the saved histogram **byte for byte** and recorded
the original eight expert IDs per token. For ascending experts cut into the same ≤16-expert,
≤4,096-row groups, the CPU planner releases only a token's newly available **consecutive**
K ranks after each group. Its pool also has to hold *all* rows of the arriving group until
the first reduction of that group. A scalar `fmaf` witness produces `1.0` with the stock and
pooled order and `0.0` in expert order. This validates the planner rule, not a GPU reduce path.

| Span | Peak pending rows p50/p90/max | Max FP32 Dm MiB | Span/layer pairs that fit the existing 32 MiB pool |
|---|---:|---:|---:|
| 512 | 2,194 / 2,590 / 3,576 | 27.9 | 5,120 / 5,120 |
| 1,024 | 4,329 / 5,060 / 6,543 | 51.1 | 732 / 2,560 |
| 2,048 | 8,598 / 10,061 / 12,504 | 97.7 | 0 / 1,280 |
| 4,096 | 17,080 / 19,430 / 22,611 | 176.6 | 0 / 640 |

At span 1,024 a fixed **64 MiB total Dm** fits even without prefix retirement: use it for the
first engine proof and call unmodified combine. Later, at 4,096, a preflight capped **192 MiB**
pool covers all recorded pairs; it needs the ordered prefix reduction and an admission/fallback
plan for other prompts. Reuse 32 MiB from the existing region only after verifying its aliases.
These are Dm-only bytes, not total VRAM. Ranked capture includes real route-slot maps, FP32
weights, shared buffers and combined outputs for two layers (`p1-aggregate-64k-capture/`).
The host checker joins all **65,536** captured ranks to the original `(token, expert, Dm slot)`.

A CPU check reorders the same groups without changing any token's K sequence. Greedily
minimizing the immediate peak worsens span-4,096 coverage at a 128 MiB cap (**228→13 of 640**).
Prioritizing prefix retirement improves it to **339/640**. Choosing the best of both orders
and ascending IDs per layer/span gives **420/640**, but still does not guarantee 128 MiB: the
worst case needs 19,594 rows (**153.1 MiB**). Do not add a dynamic group scheduler to the first
engine proof for this partial-capacity win. The CPU receipt is `group-order.txt` in the same capture.

The private engine proof splits only production layer 8 (GGML type IDs **21/23**) in complete
1,024-token spans. It parks the first microbatch's ordered inputs, reuses the bounded packed
staging ring and group scratch, then applies stock combine and HC write twice at T512. Tail
uses the original path. Its smoke uses the same no-bank traversal in both arms. Engine parity
and scheduling wall are not inferred from the resident leaf.

### Layer-8 engine proof on gfx1031

RX 6700 XT `gfx1031`, ROCm 7.13 SDK of the `96e246b9` deployment, original split UD-IQ3_S,
Q8_0 KV, direct SSD Engram, native W2, 200,000 cells, `--prompt-cache-every 0`. Both arms run
the same private build and the same layer-major span-1,024 traversal with bank off
(`STRATA_ROOFLINE_RETAIN_MIB=0`) and stock J chooser and combine; only
`STRATA_ROOFLINE_AGGREGATE` differs. Guard: no stop, only the historical boot-time page faults.

- **Smoke, 1,029 input IDs** (one merged span plus a 4-row stock tail): the first layer-8
  span drops **292→168** copies, exactly as the route tape predicted (124 copies, 180.8 MB).
  The scheduler's dispatch log, group count, peak group rows (2,178) and resident/DMA split
  match a host recomputation from the control's captured routes. The 8 IDs, W2 counts, live
  hashes, placement (2,303 slots, 261 lent) and v2 SAVE bytes (`b7b4397c…`) match. In the merge
  arm, STOP during a 3,067-ID prompt cancels it and the following SAVE is refused with no
  file left behind; RESTORE of the control session then re-SAVEs to identical bytes.
- **64K, 65,536 input IDs, one pass per arm:** all 36 IDs, W2 16/18, live hashes, placement and
  v2 SAVE bytes match control. Layer 8 runs 63 merged spans and a 1,023-row stock tail.
  Copies **850,390→841,543** (−8,847, **12.90 GB** H2D). PP **284.79→286.15 tok/s**
  (230.12→229.03 s). With one of 40 layers merged, this pair is within noise; it is a parity
  result, not a speed result.

The prototype's merged path stages each group's misses and waits for them before the
products, with no cross-group or cross-layer lookahead, and still did not lose time on layer 8.
Next: the same proof on all original IQ MMQ layers except the last (`STRATA_ROOFLINE_AGG_LAYERS=all`,
23 layers: 0–15 and 32–38). Layer 39 is excluded because its deferred first-microbatch write
would land after the chunk outputs read that residual. That build compiles but has not run
on the GPU. Receipts: `p1-aggregate-engine-{smoke,64k}/{case/results.json,guard}`; the
prototype diff is kept locally as `aggregate-engine-all-layers.patch`.

## Ragged worklist, independently measured

Wave32 compact dispatch kept the original K tile body and actual J choice. After fixing a host
launcher-table index that incorrectly assumed J=56 existed before J=64, both guarded gfx1031
runs passed every output bit and untouched canary for **208 products** on the real tapes.
These leaves launch **83,448→43,152** workgroups; **34.19%** of their live tiled MAC slots are
useful (same padding). Sum of event means over the products (average of two arms each):
**44.348→43.251 ms** with worklists already uploaded (−2.47%); **46.927→48.463 ms** fresh-list
wall (+3.27%) when rebuilding and synchronously uploading a descriptor table on each call.
Neither is an E2E scheduling result. Don't add a standalone worklist upload for this path;
check it once merged rows are qualified, preferably with the table carried by the existing
ordered metadata upload and no extra host wait. The full 64K offline estimate removes 44.4% of
rectangular launches but does not reduce padded rows in surviving tiles.

## Exact dense discriminator

The corrected real-input rocBLAS solver harness orders the output canary fill before GEMM
on the same stream and uses the engine's exact dequant scratch, first via `Gemm::native` and
then `Gemm::f16`. At **T512 × N8192 × K2048**, actual `ldy=8192`, direct rocBLAS default matches
every FP32 bit with and without a caller workspace. Of two admitted solutions, only **−550**
matches; stable product time is ~4.6 ms and its timing is within this screen's spread.
Native dequant+GEMM is **4.79/6.24 ms** for Q5_K GDN / Q6_K QSA. The `ldy=8200` canary arm also
matches and has no convincing gain. This rules out the tested solution switch as the dense
lever; inspect actual rocBLAS ISA before the exact DOT2/decode-tile discriminator.

The independent offline ISA check matched the full P0 symbols to the deployed rocBLAS
`5.4.0.ad84daa81c` gfx1031 `.hsaco` entries. Traced HS GSU1/GSU3 (Tensile 539/544) use
`v_fma_mix_f32`, not DOT2. BS GSU1/GSU3 (555/560) widen BF16 then use FP32 FMAs. The captured
T512 dense shapes match HS 539 (rocBLAS explicit solution `-550`), which steps through K in
ascending order from `((output_column / 64) & 15) * 128`, wrapping at 2,048. There are FP16
subnormals in the captures; preserve FP16 round-to-nearest-even weight conversion and denorm
behavior. Do not copy GSU1 order to GSU3, which uses three rotated K16 partials and a fixup sum.
First bit-check the ordered FMA against **two full-K output tiles of the original full shape**,
then fuse weight decode without changing the order. Treat hardware DOT2 as a separate arm;
its offline pair-sum models do not match sequential FMA, and the instruction has not run here.
The disassemblies and CPU replay are under `dense-dot2-probe/`. `compile-order-offline.sh`
also compiles and disassembles the two-output-tile discriminator (`order.cu`), which emits
the intended `v_fma_mix_f32` and `v_dot2_f32_f16` arms. The admission comparison and the
single-accumulator rounding witness remain unrun on the device.

## Independent NextN projection replay

The offline `general` review separated stateless projections from chronological publication
in `NativeNextn::append_prompt`. Batch inside its existing 64-cell staging loop: row zero
uses the sealed `previous`, and later rows use the preceding target residual, including
across projection tiles. Keep per-row K norm, RoPE, Q8_0 K/V and index writes ordered on the
same stream; copy only the final target residual and publish after the existing fence.
W2 proposal and accepted-token paths are separate. PolyStrata's `draft_input_q4`,
`block_rows`, `draft_rows` illustrate the split, not the numerical path (`lin()` can switch
to MMQ).

`nextn-rows-probe/` is CPU-validated, built against the pinned q4_lite archive, and ready
for guarded gfx1031 testing when the GPU pause is lifted. It compares 16 planes bitwise for
projection widths 1–8: Q4_K e/h (4096→2048), HC down/inject/up (8192→256, 8192→4, 256→8192),
K/V (2048→512 each), and BF16 index K projection (2048→128). Default inputs are real Q5_K
embeddings and two SAVE residuals, not a contiguous prompt; `pair-dump.py` accepts matched
unrounded FP32 text captures. Prior two-cell e/h-only replay was **75.4–76.0→61.1–61.2 µs**
bitwise. The larger probe has not run on the GPU. Use `STRATA_NEXTN_PROMPT_CHUNK=1` as the
baseline and check committed K/V/index/residual, W2 counts, v2 SAVE and fresh cross-mode
RESTORE on text, image, odd and unaligned boundaries after the projection leaf qualifies.

Local receipts: `probes/{aggregate-bound.py,aggregation-go.sh,64k-aggregate-capture.sh}`,
`aggregation-probe/`, `ragged-probe/{exact,timing}-guard-j64`, and `p3-dense-exact-v3/`.
