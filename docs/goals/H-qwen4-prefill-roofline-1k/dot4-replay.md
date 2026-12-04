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

## First dense replays from the 64K tape

The probe captured the FP16 input bits actually passed to `Gemm::native` at T512 and read
the original Q5_K GDN QKV split and Q6_K QSA Q tensor from GGUF. Both shapes are `8192 × 2048`,
with output stride 8,200 in the replay so the last eight values of every row are checked
for writes. No stride canaries changed. Events include dequant + GEMM for production and
the FP16-to-FP32 conversion, quantization and product for each INT8 arm.

| Projection | Production, ms | Pinned MMQ, ms | Donor DOT4, ms | Rel. RMS vs production, MMQ / DOT4 | DOT4 vs MMQ |
|---|---:|---:|---:|---:|---|
| Layer 0 `attn_qkv` Q5_K | 4.969 | 1.365 | 1.296 | 0.713% / 0.302% | 0.654% RMS, 6/4,194,304 bitwise |
| Layer 3 `attn_q` Q6_K | 6.394 | 1.650 | 1.124 | 0.195% / 0.195% | <0.5 ppm RMS, 670,605/4,194,304 bitwise |

This compares two real products at a controlled stride, not an engine dispatcher or exact
dense replacement. A separate FP32-output solution search on the same captured activations
tests whether the current accumulation contract can be kept profitably.

## First whole-model IQ-only screen: not qualified

Private same-build guarded 64K T512 serving pair, deployed placement and numeric flags. The
donor uses indexed input rows on just the 24 existing IQ MMQ layers. The other 16 layers retain
production fallback. The control completes at **281.20 PP tok/s**, all 36 reference IDs and
native W2 16/18, with both live hashes and a saved v2 state. The candidate confirms all 24
first-chunk dispatches but never emits a generated ID: the last completed PP frontier is
**54,784** (194.559 s, 281.6 tok/s to that point), then the engine watchdog aborts at layer 31
while waiting for attention/router completion. It reports 7,430 MiB of process swap at the
stall. No fresh kernel fault was captured; the guard reports command failure. There is no
completed candidate throughput, parity or SAVE result. The indexed version is not a
replacement. Resolve the stall before a repeat; the historical [KFD pressure investigation](../2026-11-28-rdna2-expert-upload-stall.md)
is a lead, not attribution of this outlier. The earlier product wins excluded indexed source
access, so a separate indexed-vs-contiguous replay remains necessary even if the stall is external.

### KFD/HIP attribution replay

All three 64K T512 serving arms completed on the same RX 6700 XT and binary, with the same
2,303 resident slots, 261 lent slots, 850,390 copies, 36 generated IDs, W2 16/18, live hashes
and v2 SAVE bytes (`c214e7f8…`). DOT4 still dispatched on only the 24 original IQ MMQ layers.
The third arm sets `GPU_PINNED_MIN_XFER_SIZE=1048576` and `HSA_USERPTR_FOR_PAGED_MEM=0`
before HIP initialization; the watchdog and guard thresholds were unchanged.

| Diagnostic arm | PP tok/s | USERPTR allocations (process lifetime) | KFD SVM / USERPTR evictions in request | KFD restore retries | Longest in-request HIP wait / overlapped eviction |
|---|---:|---:|---:|---:|---:|
| Pinned MMQ, stock memory policy | 241.90 | 148 (535 MB) | 108 / 104 | 408 | 1,926 / 1,869 ms |
| IQ DOT4, stock memory policy | 246.72 | 145 (534 MB) | 114 / 122 | 519 | 2,860 / 2,503 ms |
| IQ DOT4, reclaim mitigation | 263.40 | 0 | 80 / 0 | 202 | 1,194 / 1,136 ms |

KFD emits boot-time timestamps, HIP waits and protocol use monotonic. The single suspend on this
boot preceded the series; the measured offset was **23,995 s**. Correcting it exposes queue
eviction/restore overlap in **both** stock compute backends. Process VmSwap was zero at the
250 ms samples in all three reruns, unlike the earlier abort. System PSI, swap and major-fault
counters were still active; the mitigation does not prevent SVM evictions. The historical 60 s
watchdog did not recur, so its specific trigger remains unknown. Traced, serial, unrepeated PP
under changing reclaim pressure is not a DOT4 or runtime-policy speed qualification. A fair
compute retry would use the same host-memory policy in both arms, without the interposers.

Receipt: `p2-dot4-kfd/{report.txt,*/{clock.jsonl,pressure.jsonl,engine.log,result.json,guard}}`.

### Reclaim policy on the deployed ELF, cold 64K ABBA

Production `96e246b9` binary (SHA `265a2078…`) on the RX 6700 XT, untraced, cold 64K, order
stock → mitigation → mitigation → stock. The mitigation is the same pre-HIP environment as
above (`GPU_PINNED_MIN_XFER_SIZE=1048576 HSA_USERPTR_FOR_PAGED_MEM=0`). The guard and watchdog
were unchanged and the guard did not stop.

| Arm | PP tok/s |
|---|---:|
| Stock | 283.31 |
| Mitigation | 283.37 |
| Mitigation, repeat | 280.40 |
| Stock, repeat | 284.06 |

All four arms make 850,390 copies and produce the same 36 IDs, W2 16/18, live hashes and v2 SAVE bytes
(`c214e7f8…`). The policy is exact on this tape and gives no throughput gain (stock mean
283.69, mitigation 281.89). Keep it as a stability option only if a stall recurs; do not
claim speed from it. Receipt: `p0-reclaim-qualification/{pair.json,worker.sha256,guard}`.

## Q4_K/Q5_K affine correction isolated from dispatch

Guarded gfx1031 replay, same original weight bytes, captured activations, grouping and DOT4
tile. First replace only the affine sum with the pinned half-rounded sum of the **original**
32 FP32 inputs. Next round the Q8 scale to half as well. Finally use the pin's two-block
epilogue: independent scaled dot and min sums over adjacent 32-value blocks, then apply the
GGUF super-block scale and min scale, and accumulate in the original order.

| DOT4 arithmetic arm | Q4_K down bits equal pinned MMQ | Q5_K GDN bits equal pinned MMQ |
|---|---:|---:|
| Donor code sum + FP32 scale | 1 / 559,104 | 6 / 4,194,304 |
| Replace affine sum only | 35 / 559,104 | 416 / 4,194,304 |
| Replace sum and scale | 92,496 / 559,104 | 531,333 / 4,194,304 |
| Same activation image and pinned epilogue | **559,104 / 559,104** | **4,194,304 / 4,194,304** |

All code bytes match in every arm; the pinned epilogue arm also matches all 4,368/32,768
activation sums and scales for down/GDN respectively. With it, Q4_K down quantize + product
takes **116 µs** (pinned quantization ~5 µs, product ~177 µs separately in that arm). Exact Q5_K
is **1.470 ms** including prep versus pinned **1.382 ms** on the strided dense fixture and
does not beat it. The Q4_K comparison is to *pinned MMQ*, not the production 16-layer FP16
dequant/FP32-out fallback. In this fixed-input replay the unmodified donor arithmetic is
closer to that fallback (0.946% relative RMS vs 2.128% with the pinned contract); it is a
separate quality hypothesis, not a reason to call it exact or promote it.

Receipt: `p2-affine-v1/guard/command.log`. The arithmetic leaf suggests prioritizing Q4_K down
in the fast lane, not changing Q5_K dense dispatch to this exact kernel. Finish same-build
live IQ attribution and account for GU/down preparation and the 64K numerical gate before
combining paths.

### Live down-only fast-lane test

The private engine leaves pinned IQ4_XS gate/up, SwiGLU, all dense products and chunk-major
traversal unchanged. It replaces only Q4_K down in the 16 eligible layers with the adapted
contract and stages its activation image in that group's already-consumed GU scratch. A
4,097-input smoke verified all 16 dispatches before the guarded 65,536-input T512 pair. Both
use the combined-MMQ arithmetic, original weights, 2,303 resident slots with 264 lent, 200,000
cells and native W2. Both 64K arms upload 850,761 blobs, return all 36 identical IDs and W2
16/18, and have identical live hashes and v2 SAVE bytes (`ece10bf4…`).

Prompt time **145.079→129.500 s** (**451.73→506.07 tok/s**); first ID **145.143→129.555 s**.
This is one uninstrumented, fixed-placement pair. Its control is slower than earlier controls
in the same arithmetic lane, so do not ascribe the full 15.58 s difference to this kernel or
add the difference to the layer-major benchmark. The result qualifies exactness on this
tape *against combined MMQ*, not production arithmetic or model quality. Repeat a paired
comparison under comparable pressure and reprofile the combined candidate before promotion.
Receipt: `p2-q4-down-fast-64k/{fast-smoke,fast}`.

## Decisions

- First engine discriminator: the original 24 IQ layers only, leave the 16 fallback layers
  unchanged. Use indexed source rows and the same grouped weight gather and placement. Do not
  claim that the leaf speeds transfer to the live indexed path. Compare same-build 64K wall,
  routes and committed state before considering a replacement. No new production mode.
- Price Q4_K down separately from IQ4_XS GU, then the combined path including actual SwiGLU.
  This would change production arithmetic; greedy parity on one tape is insufficient. Capture
  exact production down input, logits, routing and grades before asking to change policy.
- For dense, follow the captured Q5_K/Q6_K results with a bit-exact FP32-out solution search;
  do not infer IO or output precision from the `STRATA_DENSE_MMQ` flag alone.
- Read learner-facing results in [RECON](recon.md); raw micro receipts and the ISA extraction
  are in the Phoenix run directory under `p2-dot4/`. Private donor/probe files are not tracked.
