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

Live `p2-live-ab` did not carry that gain. On 8K, two packed-GPU controls **18.76 / 18.83 tok/s**
versus 8% split **18.84 / 18.82** and 16%/four-core split **18.83**. Proposal medians **16.02–16.10**
vs **16.02 / 16.02 / 15.78 ms**, 8K p90 **140.34–141.57 ms** over every arm. At 4K **24.16 → 24.24**,
proposal **16.11 → 15.92 ms**, one pair. All emitted IDs and **all recorded offered IDs** match, with
fixed 2,482 slots and 78/144 (8K) or 89/114 (4K). The packed GPU suffix in live has to start after the
actual backbone/readback; at 8% CPU took ~1.5–1.6 ms and host still waited ~3.7–3.8 ms for GPU local
top-16/copy. At 16%/four cores, CPU took ~4.2 ms and residual GPU wait was ~0.94 ms. These are host
stage averages; they do not prove a specific DRAM- or clock-level cause of the leaf/live gap. Keep
the exact GPU head in release; do not promote the split from a leaf win or noise-level E2E gain.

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
The 59-round diagnostic means are **16.16 ms** proposal, **160.51 ms** verification and **0.85 ms**
commit. At the observed 127 advanced rows over 59 rounds, even removing proposal time entirely
would cap this fixed acceptance trajectory around **13.3 tok/s**. A long-context serving win needs
fewer discarded verifier rows, cheaper verifier work or a different admission policy.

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

Live `p3-hybrid-pic`: scope is all five proposal layers, with compact BF16 WMMA/packed Q5 retained.
The host receives pinned FP32 inputs on a side stream while the main stream runs Q or up, packs
and runs Q4_K CPU projection, and joins before RoPE or SwiGLU. The timings are sums across the
five layers, measured per proposal from input ready to outputs joined and summarized by median.

| Assignment | Q/K/V join ms | Gate/up join ms | 8K decode tok/s | Gap p90 ms |
| --- | ---: | ---: | ---: | ---: |
| All GPU controls A/B | 1.22–1.24 | 2.64–2.66 | 18.88 / 18.79 | 139.90 / 140.83 |
| CPU K+V, eight physical cores | 2.96 | 2.65 | 18.55 | 142.63 |
| CPU K+V, four physical cores | 3.88 | 2.64 | 18.41 | 143.87 |
| CPU gate, eight physical cores | 1.24 | 6.89 | 18.32 | 144.16 |
| Both splits, eight physical cores | 3.18 | 6.36 | 18.06 | 147.04 |

All 128 IDs and **78/144** acceptance match, fixed 2,482 resident slots. CPU K+V takes **2.16 ms**
over five layers even before the join, versus **1.22–1.24 ms** for the *entire* GPU group. CPU gate
alone takes **6.29 ms** versus **2.64–2.66 ms** for both GPU branches. The fast hot leaf was not a
good predictor of rotating weights with GPU kernels active on the shared APU. The leaf result still
holds against ggml; neither live projection split is worth dispatching just to reduce GPU work.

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

### Independent CPU/GPU overlap pressure

`p5-overlap-fresh`: W1 at 8K with stable placement and the CPU-only proposer replaying the first
real DFT1 anchor only while W1 generates. The CPU and target use disjoint physical cores (four each);
the CPU output is not fed into the verifier. ABBA, same 128 W1 IDs, 100% GPU-accessible experts:
**18.02 / 17.96 → 16.74 / 16.72 tok/s** (mean **−7.0%**), p90 **56.35 → 61.41 ms**. Package
energy per emitted decode ID **1.697 → 1.823 J** (**+7.45%**), with package draw still **30.49–30.54 W**.
Reported GPU SCLK median drops from **2,329–2,357 to 2,123–2,133 MHz**; reported MCLK stays **800 MHz**.
Concurrent CPU proposals are **206–214 ms** median versus **85.5 ms** in the separate isolated
four-thread control. The host uses `powersave`/`power`; sysfs frequencies are estimates, and the
package counter cannot assign joules to CPU versus GPU. This rejects treating background
CPU work as free. A same-sequence proposal additionally depends on the committed target taps; no
proof of a useful cross-round asynchronous schedule came from this test.

`p5-smt/` repeats the native CPU-only DFT1 control with pinned affinity. Four physical cores were
**109.44 ms** in this series; the same four cores with eight SMT threads were **70.06 ms**. Eight
physical cores (one thread/core) measured **43.60–44.48 ms**, and 16 threads across those eight
cores **40.05 ms**. SMT helps the FP32 attention-heavy CPU control, but eight physical cores beat
eight threads squeezed onto four cores. All offers match. User CPU counters were readable; the
reported events cover the process including initialization/DFT1 warmup, so they do not establish
DRAM bandwidth or per-proposal L2/L3 hit rates. Package energy above comes from sysfs RAPL, not perf.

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

### Live sparse head

The private `p4-live-ab` overlay uses exact Q8_1 Q5_K arithmetic on selected rows, CPU top-16 and
the unchanged sequential selector. Compute admission while the GPU queues/runs the backbone,
read back **7,776 B** of normal Q8_1, and publish **384 B** of top-16 before selection. No rank
score from a rejected row is retained. The target verifier and placement are unchanged; all eight
arms have 2,482 resident experts and no swaps. The independent 8K code-review input is tokenized
from the draft kernels/policy and guard/test sources with a task suffix; it is not the 4K prefix
of the usual documentation prompt. The 4K and usual 8K prompts share a prefix.

| Workload, head | Decode tok/s | Gap p90 ms | Proposal / verify / commit ms | Accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| 8K dense A/B | 18.66 / 18.88 | 142.69 / 140.34 | 16.01–16.04 / 121.34–121.42 / 0.80–0.81 | 78/144 |
| 8K shortlist, 1 CPU job | 19.55 | 135.35 | 11.79 / 120.67 / 0.81 | 78/144 |
| 8K shortlist, 4 CPU jobs | 19.59 | 134.33 | 11.28 / 121.10 / 0.81 | 78/144 |
| 4K dense → shortlist, 1 job | 24.25 → 24.51 | 139.54 → 134.64 | 15.98 → 11.83 / 119.99 → 118.96 / 0.81 → 0.80 | 89/114 → 88/117 |
| 8K code review dense → shortlist, 1 job | 22.86 → 23.72 | 144.26 → 138.63 | 16.08 → 11.59 / 125.64 → 125.31 / 0.80 → 0.81 | 88/117 → 88/117 |

All 128 greedy IDs match for each workload. The 8K 1-job/4-job head-plus-top-k CPU time averaged
**1.024/0.500 ms** over 48 proposals, ranking about **0.16 ms per committed target row**. The
**9.5 ms** measured input wait includes queued backbone kernels, not 9.5 ms of copying. Prefill
in the eight arms stays within **245.6–248.6 tok/s** at 8K, **254.8–255.2** at 4K. The dense fallback
still has all GPU weights and logits scratch: sparsity saves work, not target allocation. The
1,316 selected rows touch about **2.08 MB** of raw weights: too large for one 1 MiB L2, within the
16 MiB shared L3, and about 0.52 MB/job at four jobs. This is footprint arithmetic, not measured
cache residency; the rows are not contiguous and OS placement can change. The unknown target
distribution still needs a dense policy control; this does not prove broad
acceptance stability. The 4K acceptance change is a measured counterexample to offer parity.

### Release qualification and reprofile

The tracked port replaces the probe's thread-local bridge with explicit request state, created
only when K3 is selected. It shares runtime/ISA admission, validates jobs at load, and keeps the
original dense fallback. The concrete gfx1103 head and CPU leaf both use the same DPP tree;
generic gfx11 code uses a different reduction and is excluded from shortlist admission.

| Workload, release mode | Prefill tok/s | Decode tok/s | Gap p90 ms | Accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| 8K stock FP32/no pack | 244.1 | 17.89 | 148.60 | 78/144 |
| 8K compact/packed dense controls | 242.1 / 245.9 | 18.88 / 18.84 | 140.00 / 140.37 | 78/144 |
| 8K compact/shortlist, four jobs | 246.2 / 246.9 | 19.54 / 19.55 | 135.40 / 135.48 | 78/144 |
| Independent 8K code review, dense → shortlist | 244.9 → 245.7 | 22.74 → 23.75 | 144.96 → 138.34 | 88/117 in both |
| 4K compact dense → shortlist | 254.5 → 254.4 | 24.24 → 24.49 | 139.64 → 134.73 | 89/114 → 88/117 |
| 4K loaded W1, shortlist flag set but no K3 | 254.1 | 18.02 | 56.28 | — |

`shortlist-release/` matches all **128** IDs within each workload, including 4K matched-placement
loaded W1. It reports 48 sparse calls in each main 8K arm, 39 in the code-review and 4K arms, and
no archive/calls in loaded W1. Stock holds 2,468 resident experts; fixed-reserve compact arms
all have 2,482. The **17.89 → 19.54–19.55** bundled speed comparison includes the footprint change;
the dense/shortlist ABBA comparison does not.

In the six-round post-change GPU trace, the draft stream has no dense head or top-k launches.
It spends about **7.32 ms/round** in M8 Q4_K/Q6_K projections and **1.73 ms** in WMMA attention
including merge. Target routed gate/up and grouped IQ4_NL down remain about **40.38 and 24.89 ms**
of GPU kernel time per draft round. These and the ~121 ms E2E verifier call measured earlier
put the next large opportunity in target work and paid-row efficiency, not the shortlist head.

The final concrete gfx1103 executable is byte-identical to `shortlist-release/strata-poly` after
the generic-image check. `shortlist-final/` runs the **linked release CPU implementation** on
the captured Q8_1 and 1,316 real rows at position 8,192. All **48** ordered `(ID, FP32)` candidates
match the packed GPU head restricted to the same rows, at one and four jobs. This proves selected
row arithmetic, not equivalence to the unrestricted full head's candidate set. The HIP release
build and existing focused attention/MMVQ checks passed on gfx1103. Offline RDNA2 gfx1031 build
and generic gfx11 admission checks passed; no RDNA2 device benchmark in this series.

### Final 64K resume

Same release binary, one read-only 63,488-token prefix, 2,048 new prompt IDs and 128 generated IDs.
All 128 greedy IDs match across bare W1, loaded W1, compact dense W4 and compact sparse W4.

| 64K arm | Fresh tail prefill tok/s | Decode tok/s | Wire p90 ms | Accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| Bare W1 | 142.0 | 14.37 | 71.26 | — |
| Loaded W1 | 137.1 | 14.20 | 72.08 | — |
| Compact dense W4 | 137.7 | 12.12 | 182.12 | 68/177 |
| Compact shortlist W4 | 139.4 | 12.35 | 175.51 | 67/180 |

The shortlist saves enough proposer work to improve the compact W4 arm despite paying one more
round. It does **not** close the 64K gap to bare W1, and its pauses at 4K/8K also stay more than
twice as long as W1's. Keep speculation off in the primary interactive service. Use the three
optional acceleration flags together in a fixed-placement experiment; do not silently change the
service KV allocation or target verifier policy.
