# RDNA2 grouped DOT4: replay against the existing products

## First real expert groups

RX 6700 XT gfx1031, guarded HIP replay. Used the preceding [mixed-MMQ capture](../qwen4-prefill-gfx1031/p1-mmq.md)
of original FP32 inputs, route order, and down activations, and original GGUF bytes. 16 experts
per group. Gate/up uses 1,024 output × 2,048 input; down uses 2,048 output × 512 input. The donor
is PolyStrata `df2c3ff30` (including `1bc2de29` after `3c82e58d`); device disassembly contains
signed `v_dot4c_i32_i8`. The reference dequantizes to FP16 and uses rocBLAS with FP32 output,
normalizing its interleaved gate/up output layout before comparison.

| Layer / product | Type | Routed rows / max | Pinned MMQ quant + product, µs¹ | Donor quant + product, µs | Dequant + rocBLAS, µs² | Donor rel. RMS vs FP32-out | Donor vs pinned MMQ |
|---|---|---:|---:|---:|---:|---:|---|
| 0 GU | IQ3_XXS | 393 / 76 | 271.30 | 232.47 | 2,952.80 | 0.599% | Bitwise |
| 0 down | IQ3_S | 393 / 76 | 140.85 | 129.88 | 1,042.57 | 1.035% | Bitwise |
| 8 GU | IQ3_S | 213 / 82 | 298.75 | 181.46 | 2,795.04 | 0.491% | Bitwise |
| 8 down | IQ4_XS | 213 / 82 | 124.13 | 93.91 | 1,012.15 | 0.910% | Bitwise |
| 24 GU | IQ4_XS | 273 / 99 | 277.90 | 190.80 | 2,870.20 | 0.462% | Bitwise |
| 24 down | Q4_K | 273 / 99 | 178.50 | 100.36 | 710.22 | 0.946% | 1.925% rel. RMS; 1/559,104 bits equal |

¹ Sum of separate MMQ leaf event averages, not a joined timer. The grouped replay pre-gathers
activations to exercise the same data in both quantizers; actual MMQ quantizes once per input row
and scatters. Packed GU/down weight gathering is not timed into either INT8 arm; it separately
costs 60.56/62.12/67.58 µs for the three groups. ² Does not include the one activation FP16 cast.

The five IQ products match **2,141,184** pinned-MMQ output elements in total. Both integer
paths are still approximate relative to FP16/FP32. Q4_K donor versus pinned MMQ is a separate
contract: original FP32 activation sums vs scaled quantized-code sums in the affine minimum
term, plus scale precision. Pinned MMQ relative RMS versus FP32-out was **2.128%** on that
replay, so the donor's difference is not evidence that it is less accurate. Layer 24's down
tape uses the old MMQ gate/up result as input; this does not qualify behavior when only down
changes on the deployed FP16 path.

## Decisions

- First engine discriminator: the original 24 IQ layers only, leave the 16 fallback layers
  unchanged. Use indexed source rows and the same grouped weight gather and placement. Do not
  claim that the leaf speeds transfer to the live indexed path. Compare same-build 64K wall,
  routes and committed state before considering a replacement. No new production mode.
- Price Q4_K down separately from IQ4_XS GU, then the combined path including actual SwiGLU.
  This would change production arithmetic; greedy parity on one tape is insufficient. Capture
  exact production down input, logits, routing and grades before asking to change policy.
- For dense, replay a real T512 Q5_K GDN input and Q6_K QSA input with FP16 input bits as
  consumed by production. Compare pinned MMQ, DOT4 and FP32-out with the same output stride.
- Read learner-facing results in [RECON](recon.md); raw micro receipts and the ISA extraction
  are in the Phoenix run directory under `p2-dot4/`. Private donor/probe files are not tracked.
