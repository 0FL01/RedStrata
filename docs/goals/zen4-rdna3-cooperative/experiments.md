# Zen4 and Radeon 780M cooperative draft experiments

Artifacts: `phoenix-nxm:~/.cache/opencode-tmp/opencode/polystrata-runs/zen4-cooperative/`. Base
`64b1863b`, Release/TheRock 7.13 `gfx1103`, Ryzen 7 7840HS, GSQ-RCO-IQ3_S with a raw Q5_K
head, Q4_K-mixed DFlash2, fixed whole Q8_0 KV budget at 12,288 positions, 3 GiB reserve and no
swaps. Unless noted, `--lookup 0`, greedy, production prefill flags, exact W4/K3, 128 generated IDs.
Bare W1 is a speed control; its different placement is not a parity control. Raw tensors and logs
stay on Phoenix.

## P2: packed Q5_K head

The probe reuses the verifier's `native_rdna3_q5_head` wrapper with 32,256 bytes of dedicated
activation scratch. It packs the same Q8_1 codes, scale and exact integer sum-of-eight used by
the incumbent Q5_K Wave32 path. Selector, correction order, and FP32 output layout are unchanged.
Width one, RDNA2 and non-Q5_K paths keep their original dispatch. General reviewed the scratch
size, alignment, same-stream ordering and fallback; no blocking issue found.

Guarded `p2-abba`, same binary with packed head off/on, same 2,468 resident experts for speculative
arms (bare W1 has 2,631). Times below are medians over actual rounds except the decode/prefill rate
and token gap p90. Profiling logs were the same in A and B; no ROCm tracer in these arms.

| Input, arm | Prefill tok/s | Decode tok/s | Gap p90 ms | Proposal / verify / commit ms | Accepted / offered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K bare W1 | 256.0 | 18.05 | 56.11 | — | — |
| 8K A1 | 249.0 | 17.48 | 149.42 | 22.86 / 120.94 / 0.81 | 78/144 |
| 8K B1 | 248.1 | 17.99 | 146.43 | 22.71 / 121.26 / 0.81 | 78/144 |
| 8K B2 | 247.6 | 17.77 | 146.82 | 22.68 / 121.23 / 0.80 | 78/144 |
| 8K A2 | 247.9 | 17.99 | 146.88 | 23.00 / 121.08 / 0.81 | 78/144 |
| 4K B | 254.9 | 21.90 | 147.07 | 22.88 / 119.19 / 0.80 | 87/120 |
| 4K A | 255.6 | 21.99 | 146.41 | 22.76 / 119.39 / 0.80 | 87/120 |

All 128 greedy IDs match within each prompt. The 8K proposal reduction is about **0.15–0.32 ms**,
much smaller than the reported leaf gain; total throughput overlaps the two controls and no positive
4K change was measured. Bare W1 retains much shorter inter-token gaps. Next discriminator: confirm
packed dispatch and raw FP32 exactness on real head inputs and isolate the kernel/packing with a
trace or same-activation event timing. Do not equate older W3 leaf timings with this E2E result.

Follow-up trace: six 4K K3 launches on the draft stream at 2,468 slots measured **5.913 → 4.986 ms**
head median with **0.002 ms** median for packing. Both kernels used 64 VGPRs and no scratch/LDS.
In an 8K compact-WMMA pair at 2,482 slots, head off/on improved proposal median **16.97 → 16.04 ms**,
decode **18.72 → 18.87 tok/s**, p90 **141.32 → 140.34 ms**, fixed acceptance and IDs. This supports
the separate opt-in packed head; the whole-model improvement is smaller than the head leaf gain.

In `release-check/split*`, the Zen 4 VNNI kernel uses the actual GPU-produced Q8_1 bytes and
reproduces the gfx1103 FP32 lane arithmetic and reduction tree. At both four and eight physical
cores, CPU-only equals the full GPU **600,174/600,174** FP32 words, and combined splits from 2–16%
CPU equal **48/48** ordered top-16 ID/score pairs. On repeated real hidden and real Q5_K weights,
including pinned publication, projections, local top-k and merge:

| Cores | GPU-only p50/p90 | Best split p50/p90 | CPU-only p50/p90 |
| --- | ---: | ---: | ---: |
| 4 | 6.667 / 7.409 ms | 16% CPU: 5.317 / 6.483 ms | 22.771 / 25.889 ms |
| 8 | 5.984 / 6.802 ms | 8% CPU: 4.847 / 5.680 ms | 13.287 / 14.076 ms |

At eight cores, GPU-only vs 8%-CPU effective joined payload bandwidth is **53.0 → 65.4 GB/s**.
The 8% split reduces the same-sized GPU suffix's effective rate **2.6%**; at 12% it drops **13.7%**
and the joined time rises to **5.217 ms**. These rates are logical payload divided by elapsed time,
not DRAM counters. Keep the 8% and 16%/four-core arms for live testing; do not extend the split
blindly or use a freshly quantized CPU Q8_K input as an exact substitute.

## P1: CPU/GPU attention versus GPU BF16 WMMA

The cooperative prototype uses CPU-visible coherent BF16 K/V for the CPU groups. K stores pairs of
dimensions across 16 key lanes, so the BF16 CPU dot produces scores for 16 keys without horizontal
reduction. V stores adjacent key pairs across the head dimension. GPU publishes only newly committed
rows. Each layer queues one mapped Q/ephemeral K/V publish and a system-release HIP event, then the
other GPU groups. Eight physical-core workers sleep between jobs. CPU vector softmax uses FP32
exponent/denominator and BF16 probabilities for PV; both matrix products accumulate FP32. Outputs
rejoin before the original projection. This is a new implementation, not a byte claim about the user pilot.

The GPU WMMA prototype uses the gfx11 Wave32 fragment mapping from upstream Strata `d31256b7`, but
BF16 QK and PV. It processes 32-key LDS tiles, distributes 256-key chunks over workgroups and merges
FP32 softmax state. It initially rounds the original FP32 committed ring on read. Against the FP32
oracle on actual 4K proposal inputs (two anchors × five layers), relative L2 was **0.00140–0.00184**
for the six-CPU-group hybrid and **0.00172–0.00235** for WMMA. The Q5 head witness, on those actual
hidden rows, matched all **600,174** FP32 words at width three on both arms.

| 8K arm, packed head held constant | Prefill tok/s | Decode tok/s | Gap p90 ms | Proposal / verify / commit ms |
| --- | ---: | ---: | ---: | ---: |
| FP32 GPU A | 247.6 | 18.15 | 145.90 | 21.80 / 121.04 / 0.80 |
| 6 CPU / 2 GPU, 4 query rows per CPU tile | 247.3 | 18.34 | 143.99 | 20.03 / 121.19 / 0.83 |
| 6 CPU / 2 GPU, 8 query rows per CPU tile | 247.0 | 18.46 | 143.19 | 18.69 / 121.58 / 0.84 |
| 8 CPU / 0 GPU, 8 query rows per CPU tile | 246.6 | 18.37 | 144.72 | 19.68 / 121.43 / 0.84 |
| GPU BF16 WMMA | 247.0 | 18.77 | 140.89 | 16.63 / 121.70 / 0.81 |
| FP32 GPU B | 246.5 | 18.04 | 146.30 | 22.07 / 121.51 / 0.81 |

All six `p1-first` arms match 128 greedy IDs and **78/144** acceptance, with 2,468 resident experts.
The CPU work-and-join median per layer drops **1.041 → 0.711 ms** with 8-row vs 4-row tiles (240
samples per arm) and rises to **0.948 ms** when CPU takes all groups. The event wait metric includes
the previously queued GPU projections (**~1.6 ms**); it is not a readback-only estimate. Append/commit
increases only **~0.04 ms** in this series. Whole-process package RAPL (load + prefill + decode) spans
**1,268–1,277 J** in controls, **1,269 J** in the best hybrid, **1,266 J** in WMMA. This is a package
counter, not isolated draft energy or dGPU power, and the long prefill dominates it. Process peak RSS
is **11,546,592–11,547,012 KiB** in FP32, **11,579,936 KiB** in CPU6 tile8, and **11,547,672 KiB** in
WMMA. The six-group host shadow itself is 30 MiB. The hybrid helps but loses to the tested GPU-only
path. For the next pass, separate WMMA arithmetic from the choice of persistent BF16 ring placement.

## P1: compact GPU BF16 ring

For GPU WMMA, grouping BF16 K/V by head and storing committed rows on append avoids rounding the
same rows each proposal. FP32 remains for the raw Q/ephemeral K/V at the interface, score scale,
online softmax and chunk merges. A fixed-placement arm raises reserve from 3,072 to 3,112 MiB
to offset savings; a separate same-reserve arm allows new resident target experts.

| Arm | Resident experts | Prefill tok/s | Decode tok/s | Gap p90 ms | Proposal / verify / commit ms | Accepted / offered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K FP32 + packed head | 2,468 | 244.1 | 18.14 | 146.29 | 21.74 / 121.07 / 0.80 | 78/144 |
| 8K WMMA reads FP32 ring + packed head | 2,468 | 248.3 | 18.80 | 140.41 | 16.58 / 121.14 / 0.81 | 78/144 |
| 8K compact WMMA + packed, fixed placement | 2,468 | 247.1 | 18.83 | 140.52 | 16.04 / 121.46 / 0.81 | 78/144 |
| 8K compact WMMA + packed, same reserve | 2,482 | 246.9 | 18.87 | 140.34 | 16.04 / 121.20 / 0.81 | 78/144 |
| 4K bare W1 | 2,631 | 266.5 | 18.32 | 55.44 | — | — |
| 4K WMMA reads FP32 ring + packed head | 2,468 | 255.0 | 24.16 | 139.53 | 16.61 / 119.70 / 0.81 | 89/114 |
| 4K compact WMMA + packed, fixed placement | 2,468 | 254.5 | 24.29 | 139.51 | 16.02 / 119.34 / 0.81 | 89/114 |

All 128 greedy IDs match within each context. At 4K WMMA also changed draft offers and useful
acceptance (the all-FP32 packed arm in the first P2 series was 87/120); part of the 4K speedup is
due to paying fewer rounds. Compact storage restores **14 resident experts** at fixed reserve
and saves **40 MiB** of allocated draft rings, not total APU DRAM. The diagnostic 4K trace measured
**7.64–7.98 → 1.62 ms** of draft-attention GPU kernel time per round. The part kernel uses 26,112 B
LDS and 168 VGPRs with no spills. The target's routed gate/up alone still totals about **40 ms/round**
in that trace and its head about **5 ms** per launch. Do not add device timings to round wall.

Guarded `compact-64k`: restore the previously checked 63,488-token prefix, feed the same 2,048 new
prompt IDs and emit 128 tokens. All IDs match loaded W1, **68/177** acceptance in W4. Same-run bare,
loaded and compact speculative rates **14.36 / 14.19 / 12.18 tok/s**, wire p90 **70.97 / 72.04 /
180.57 ms**, fresh-tail prefill **140.25 / 140.10 / 139.91 tok/s** (bare/loaded/W4). Compact W4 is
faster than the previous release receipt at **11.65**, but still loses to current bare W1 even if a
few more milliseconds of proposal are removed. Resident experts: bare **2,311**, loaded and W4 **2,160**.

Cleaned release source (no round/witness probes), `release-check`: 8K both flags off/on **18.07 → 18.88
tok/s** and **146.91 → 139.84 ms p90** with equal 78/144 accepts and 128 IDs. The flags-on worker
holds 2,482 experts; both flags off holds 2,468 at the same reserve. At those same 2,482 slots, loaded
W1 rates **18.08 / 17.69 tok/s** at 4K/8K, p90 **56.15 / 57.41 ms**. Candidate W4 rates **24.39 /
18.88**, p90 **139.59 / 139.84 ms**, and **89/114 / 78/144** acceptance. W4 matches loaded W1's
128 IDs at both lengths. The 8K flag-off IDs also match the pre-change control.

## P3: native CPU small-M projections on captured input

`cpu-leaves/p3.txt` uses real gates/up activation and post-SwiGLU down input from the 8K draft,
pinned on Phoenix physical cores. The CPU arms share its ggml-native Q8_K input and compare against
native CPU dot; this is **not** float equality with the GPU Q8_1 path. All 55,296 Q4_K gate and 18,432
Q6_K down outputs match every bit for AVX2, YMM VNNI and ZMM VNNI, on live and seeded input.

| Matrix, cores | ggml | Decode-once AVX2 | YMM VNNI | ZMM VNNI |
| --- | ---: | ---: | ---: | ---: |
| Q4_K gate, 4 | 0.848 ms | 0.723 ms | 0.625 ms | 0.577 ms |
| Q4_K gate, 8 | 0.461 ms | 0.391 ms | 0.332 ms | 0.311 ms |
| Q6_K down, 4 | 0.845 ms | 0.654 ms | 0.581 ms | 0.570 ms |
| Q6_K down, 8 | 0.457 ms | 0.384 ms | 0.331 ms | 0.342 ms |

Q8_K conversion on the captured gate/down was **22.6/114.0 µs**, outside the above timed regions;
GPU/CPU publication and join are also excluded. ZMM wins for gate, not for eight-core down. The
current draft has only Q4_K/Q6_K/Q8_0 backbone weights; VBMI IQ codebooks do not apply to this GGUF.

## P5: full CPU-only draft control

`cpu-leaves/p5-{4,8}.txt`: replay of a real 2,048-tap DFT1 history ending at 8,192. Real GGUF, full
five-layer FP32 attention with native CPU quantized projections and Q5_K × Q8_K head, K3. At
4/8 physical cores, full proposal median **85.54/45.52 ms** and p90 **89.54/47.56 ms**; CPU FP32
attention **39.83/21.59 ms**, head **18.42/8.10 ms**. Both CPU configurations made the same three
offers (two match the target continuation prefix at this anchor). This is a true CPU-only control,
but not a BF16 CPU proposer or a live acceptance test. Eight-core RSS: **90,496 KiB anonymous**,
**605,292 KiB file-backed**. K/V was **80 MiB** and bulk work buffers **6.89 MiB**, with no GPU
allocations in the control itself. This does not yet measure recovered resident experts during
live execution. The CPU-only control cannot compete with the **16.04 ms** GPU draft as executed;
do not infer potential BF16/sparse combinations by summing unrelated leaf wins.

## P4: dynamic vocabulary admission on real proposal tapes

`captures/` replays identical full FP32 head outputs and selector inputs on 126 real serial anchors
at each context. NumPy reproduced **all** recorded full-head offer sequences and re-ran the exact
top-16 ordering and sequential predecessor correction for each restricted set. Target rows come
only from committed positions (the newest row predicts the current anchor, not a proposed token).
The diagnostic run reads back dense logits and runs serial target; its speed is not an E2E estimate.

| Admission, max IDs | 4K first correct / anchors | 4K simulated closed-loop accepted / offered | 8K first correct / anchors | 8K simulated closed-loop accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| Dense | 112/126 | 87/120 | 94/126 | 78/144 |
| Static prompt, 1,316 | 108/126 | 86/123 | 89/126 | 74/156 |
| Committed context, 1,316 | 110/126 | 88/117 | 89/126 | 74/156 |
| Committed top-32 ×4 + context, 1,316 | 111/126 | 88/117 | 92/126 | 77/147 |
| Committed top-128 ×8 + context, 1,316 | 112/126 | 87/120 | 92/126 | 78/144 |

The last policy restores the dense paid-window count in both traces (40 and 48), but changes some
offers (125/126 fully equal at 4K, 111/126 at 8K). At 938 IDs it pays two extra 8K rounds. A larger
limit averages 1,711 admitted rows at 8K and gains one first hit but no paid round. This is evidence
to try the 1,316 cap live, not proof it generalizes. Its live costs include gathering prior committed
top-k, producing only admitted logits, and correction; do not time the indexed dot alone.
