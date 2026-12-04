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
3. Keep GU/H and associated quantized/group buffers bounded, independent of span. The first
   replay caps them at 4,096 routed rows; its full FP32 contribution buffer is shared with the
   correctness oracle, not a proposal to allocate full-span GU/H in the engine. Without ordered
   prefix retirement a 4,096-token × 8 × 2,048 FP32 down slab is 256 MiB; only 224 MiB is extra
   over a T512 slab, but it is still real storage. A rank-aware lifetime simulation of the actual
   router order will price how many non-prefix contributions remain pending before the unchanged
   K-order reduction; do not infer this from counts or replace FP32 partials with low precision.
4. Choose spans only after exact-output checks and guarded GPU timings, then measure copies and
   whole-model wall on the 64K tape with separate exact and fast arithmetic controls. Out-of-order
   layer progress must not publish a reusable prefix. Validate STOP, cross-arm SAVE/RESTORE,
   QSA boundary/tail, short warm/tool, a warm append with multiple microbatches, and vision.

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

Local receipts: `probes/{aggregate-bound.py,aggregation-go.sh,64k-aggregate-capture.sh}`,
`aggregation-probe/`, `ragged-probe/{exact,timing}-guard-j64`, and `p3-dense-exact-v3/`.
