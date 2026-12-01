# Radeon 780M Phase 2 experiment results

Host: `phoenix-nxm`, 12-CU `gfx1103`, TheRock 7.13, model `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` and Q8_0 KV.
Receipt paths below are members of `evidence.tar.zst` in `~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-phase2/` on that host.
See [the goal](../2026-12-01-rdna3-native-phase2.md) for the frozen contract and next action.

## First P1/P3 screen after P0

4,096 prompt IDs (`621b3709ac2a9d609d8bcd19bea4757417e43d5ddd2a3ba95e1a685dbf036eb3`), 2,048 prompt batch,
64 greedy outputs, 2,670 resident plus 402 mapped experts, zero swaps. Every leg started the same diagnostic ELF.
One timed leg per setting is a screening result, not a promotion decision.

| Switch on top of P0 | Prefill tok/s | First difference vs P0 greedy |
|---|---:|---|
| Stock selector and attention | 251.5 | reference |
| Cap grouped MMQ selector at J64 | 258.2 | none, 64/64 |
| Cap at J96 | 252.0 | none, 64/64 |
| Staged classes 32,64,96,128 | 250.9 | none, 64/64 |
| Early prefetch + kernel copies | 249.6 | none, 64/64 |
| Lane-owned FP32 probabilities on gfx11 | 250.7 | none, 64/64 |
| Lean FP32 with far-key specialization | 249.0 | none, 64/64 |
| Packed-half dot2 H2 on gfx11 | 260.1 | ID 42, `11 → 13` |
| Donor-based gfx11 WMMA over native two-plane Q8_0 | 248.9 | ID 40, `68120 → 68139` |

All serial rates were 17.07–17.15 tok/s on these 64-output legs. H2 changes QK and PV products; evaluate the
precision and speed of SWA/global separately. FP32 lane/lean paths are exact by these IDs but did not improve 4K.
The WMMA pilot holds the K and transposed V tiles in LDS, converts to FP16, uses high/low Q and P, interleaves
gfx11 accumulator rows, and uses an online max/denominator with the projected sink. It fails the existing
attention test's `1e-4` max-relative gate (typical **2.2–4.7e-4**; one dominant key at 190K **1.92e-3**).
It also lost the 4K performance screen. Do not promote this design. Unit-test times for the pilot's 512-row
calls: SWA at 8K **5.49 ms**; full at 4K **23.52 ms**; full at 32K **244.57 ms**. These times are not against
stock flash. Receipts: `p1p3/` (`wmma-parity.guard/stdout`, logs and IDs).

The 96 routing histograms contain 10,322 nonempty resident groups (median 80, p10/p90 11/281, max 2047),
1,564 nonempty staged groups (median 76, p10/p90 10/299, max 2048). Real routing is not approximately uniform.
For well-filled J128, dropping to J64 can reload weights and raise dispatch count without reducing padded
columns. The pilot only asks for J64 where the sum of padded rows falls by at least 12.5%, excluding small
and very thin launches, then checks the device configuration and dynamic shared-memory limit.
For Q2_0 the ggml workgroup changes from **256 threads/I128 at J112–128** to **128 threads/I64 at J64**,
so this is not a pure J test. Rocprof CSV LDS is the static amount, not the dynamic LDS used by ggml MMQ.

P0 short prompt control, one 256-token batch, 32 greedy IDs: **102.6 → 112.1 tok/s** prefill, **19.05 → 19.02**
decode; CPU expert time **3.7 → 4.2 ms/token** as reported across the request. Below the stage-ahead threshold,
batching can use host experts even though W1 can use mapped cold experts. First greedy split is at ID 2
(`150925 → 198`); this was not a task-quality comparison.

## P2/P4/P5 real-weight leaf: register reuse and pointer placement

16 real down matrices per format, `blk.0` Q2_0 and `blk.2` IQ4_NL, `1152 → 2304`. Bench leaf compares
ggml grouped MMQ to a zero-LDS gfx11 int8 WMMA with one Wave32 per output tile: decode each weight K32 fragment
once for TG × 16 token columns. Activations are seeded synthetic floats; each path prequantizes to its own Q8_1
layout outside the timed GEMM. Baseline MMVQ in the initial leaf launched per expert, **not** the engine's
slot-batched verifier. Do not interpret that column as measured verifier speedup.

| Per-expert loads | Q2_0 grouped → best GTT (ms) | IQ4_NL grouped → best GTT (ms) | TG2 device → mapped (Q2_0 / IQ4_NL ms) |
|---|---:|---:|---:|
| 16 uniform | 0.344 → 0.360 | 0.382 → 0.511 | 0.363 → 2.370 / 0.584 → 2.442 |
| 32 uniform | 0.893 → 0.507 | 1.190 → 0.667 | 0.591 → 2.593 / 0.736 → 2.609 |
| 64 uniform | 1.934 → 1.084 | 1.186 → 1.198 | 1.318 → 5.097 / 1.322 → 5.188 |
| 128 uniform | 3.977 → 2.013 | 3.775 → 2.306 | 2.116 → 10.344 / 2.365 → 10.460 |
| Skewed, 1,299 total, max 250 | 4.327 → 1.367 | 3.937 → 1.589 | 1.496 → 7.504 / 1.628 → 7.766 |

The best workgroup was 64 or 128 threads depending on load/format. TG4 helped wide/irregular loads but not all
small loads. Relative L2 vs the grouped reference was **~2.0–2.1e-4**, with the same error across workgroup and
pointer modes. Direct mmap `hipHostRegister` is not a win for this MMQ kernel: the weight savings at the cache
boundary do not offset the roughly 4–5× kernel slowdown for the large groups. The cause of the slowdown beyond
the placement dependence was not isolated. Compare staging on the critical path before spending more time on
mapped MMQ. In the gfx1103 code object TG1/2/4 used **66–67 / 79–80 / 95–96 VGPRs**, zero allocated LDS and
no scratch spills. Disassembly shows `v_wmma_i32_16x16x16_iu8`, `v_perm_b32` and `ds_bpermute_b32` (wave-layer
scale shuffles, not a per-block LDS allocation). Raw receipt `p2.guard/stdout`; [replay source](wmma-down.hip).

Rebuild after `strata-poly` in the gfx1103 Ninja build (set `$tree`, `$build`, `$rocm`, `$model` to the checkout,
build, TheRock root and GGUF; use the same ROCm library environment as the engine, with competing GPU work off):

```sh
cd "$build"
c="$rocm/llvm/bin/clang++"
"$c" --offload-arch=gfx1103 -std=c++20 -O3 -mllvm -amdgpu-early-inline-all=true \
  -I"$tree/src/poly" -I"$tree/include" -x hip -c "$tree/docs/goals/rdna3-phase2/wmma-down.hip" -o wmma-down.o
"$c" --offload-arch=gfx1103 --hip-link wmma-down.o libstrata_poly_mmq.a libstrata_kernels.a \
  ggml/src/libggml-cpu.a ggml/src/libggml-base.a "$rocm/lib/libhipblas.so" libstrata_core.a -latomic -o wmma-down
./wmma-down "$model"
```

## Second screen: same-layout RCO down, adaptive tiles, and H2 at 8K

Same 4K input, 128 greedy IDs, `v2/`: P0 **252.9** tok/s; histogram-based J64 **257.0**, fixed cap **256.8**;
TG4 RCO down **249.9**, adaptive+TG4 **254.0**. All four keep **128/128** P0 IDs, including the RCO kernel
reading the existing D4 quantization with no new staging, scratch or activation conversion. The direct-source
copy flag `STRATA_POLY_DIRECT_STAGE=1` gave **248.7**, 32/32 IDs. None of these moves W1 decode beyond the
control spread. Retain the adaptive candidate, not the RCO down transplant. Leaf speed did not survive the
real resident + staged launch shapes. Independently reviewing the D4/scatter port confirmed the layout and
scale order; it did not predict timing.

8,192 prompt IDs, separate rocprofv3 v2 pair with `max-new=1`: stock FP32 vs gfx11 H2 **230.2 → 246.3 tok/s**.
SWA kernel sum **3382.70 → 2289.03 ms**, global **2814.20 → 1808.78 ms**, inference span **35.43 → 33.10 s**.
The first ID matched; a one-output profile says nothing about the rest of the greedy sequence. H2's original
test build still applied the FP32 threshold on RDNA3; the logged worst error was **8.67e-4** (dominant key at
190K), within the existing H2 threshold **1e-3**. The clean candidate makes the test detect the same gfx11
admission as the engine and keeps that threshold unchanged. H2 is a precision opt-in, not an exact path.

Next distinct RCO experiment: gate/up, not another width sweep of the losing down port. IQ2_XS and IQ2_S
need distinct K16 scales; IQ1_S also needs the DS4 activation sum and an affine weight term. This is separate
from exact slot reuse for the DFlash2 verifier and from the SWAR packed-sign W1 experiment.

## Clean release qualification of P1 + P3

Independent fresh runs, same `c1ea220e` code and compiler. Reference 4K IDs as before; 8K is the first 8,192
IDs of the prior `rdna3-780m/prompt-65536.ids`. 128 outputs in each leg.

| Arm | Prefill tok/s | Decode tok/s | Greedy comparison |
|---|---:|---:|---|
| 4K all new flags off | 189.2 | 17.46 | 128/128 vs original production benchmark |
| 4K P0 | 243.2 | 17.39 | 128/128 vs earlier P0 leg |
| 4K P0 + adaptive | 255.4 | 17.36 | 128/128 vs P0 |
| 4K P0 + adaptive + H2 | 267.2 | 17.37 | First vs P0/adaptive at ID 42 (`11 → 13`); first vs all-off at ID 40 (`68199 → 68120`) |
| 8K P0 + adaptive | 239.8 | 17.17 | 8K control |
| 8K P0 + adaptive + H2 | 256.7 | 17.18 | First at ID 5 (`161554 → 150721`) |

The compiled release exercised H2 in `poly_inkling_attend_test` and passed its existing 1e-3 threshold on
gfx1103; all 57 existing `poly_mmq_tiles_test` cases passed. No new default or DFlash2 path in this build.
Disassembly of the actual gfx1103 H2 object shows both `v_dot2acc_f32_f16` and VOPD
`v_dual_dot2acc_f32_f16`, not an emulation with scalar FMAs. The native Q8 H2 kernel has **176 VGPRs**,
**10,432 bytes static LDS** and no scratch allocation. The V4 compact-suffix variant was not enabled.

## Third screen: RCO gate/up, dense WMMA, and ragged verification

On the 4K P0+adaptive baseline (`v3/`, H2 off), the two controls were **259.0/254.9 tok/s** prefill. The RCO
TG2 gate/up port covered IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S using existing DS4/D4 activations
and the correct K16 scales and affine correction. It fell to **243.2 tok/s**, all 64 checked IDs exact.
Combined diagnostic trace attributed **4.66 s** across 288 launches to these kernels. Keep ggml MMQ; a leaf's
register reuse does not replace CTA-level reuse of activations and weights on the actual 2048-row batches.
Neither a gain in the leaf nor a lower register count is evidence of E2E gain.

The 16×16 gfx11 controller/relative projection probe used three FP16 WMMA products per K16 to approximate
FP32 products with high and residual halves. The single screen gave **263.5 tok/s** and 64/64 IDs. This is a
prefill result, not a W1 controller acceleration; the fused W1 controller still uses its existing rank-64
per-output FP32 products. The exact upstream fusion [`b983ed45`](https://github.com/simplexai-labs/PolyStrata/commit/b983ed45)
instead loads both rank-64 matrices and fuses their epilogue, measured there on gfx1201. It is a different
mechanism; any future transplant needs to match the local TheRock/hipBLAS reduction order.

The W1 slot probe spreads sign bits into byte lanes (SWAR) and replaces shuffle reductions with permlane/DPP
in the same descending XOR order. It retains native dot4 and the stock lookup tables, not an LDS grid.
Exhaustive host check against all pinned entries and 16 sign masks confirmed the packed identity; all five
tables contain strictly positive magnitudes. Initial A/B/A decode **17.43 / 17.69 / 17.36 tok/s**, exact
128 IDs; corresponding token-gap p50 **56.138 / 55.225 / 56.273 ms**.

Clean `04bd7658`, all prefill wins enabled, slot flag A/B/B/A: decode **17.42 / 17.73 / 17.71 / 17.37 tok/s**;
prefill **268.8 / 268.8 / 267.1 / 267.5 tok/s**. All 128 IDs match both controls. With all Phase 2 flags off,
**190.3/17.46 tok/s** and all 128 IDs matched the original production ELF. The 32-interval trace saw slots
**24.25 → 22.79 ms/token** and kernel union **55.00 → 53.70 ms/token**, with uncovered time **8.85 → 8.87 ms**.
Counts stayed at **96 slot launches/token**. After that change the remaining serial GPU costs were **22.79 ms**
slots, **21.94 ms** projections/controllers/norm/quant (broader than the earlier Iter 7 category), **4.53 ms**
head, **3.37 ms** attention and **1.07 ms** other kernels. Trace overhead is included; use untraced tok/s to
compare throughput. [Trace summarizer](trace-prefill.py) supports `--decode` to exclude prefill.

Eight real 2304×2304 gate/up experts of each type, seeded synthetic residual, event average over 60 launches:

| Type | Stock (ms) | Packed (ms) |
|---|---:|---:|
| IQ2_XXS | 0.651 | 0.550 |
| IQ2_XS | 0.671 | 0.561 |
| IQ3_XXS | 0.443 | 0.425 |
| IQ3_S | 0.382 | 0.355 |
| IQ2_S | 0.331 | 0.263 |

The **92,160 output floats** match byte for byte. `iq_multi_parity` has zero failures. General review also
enumerated every pinned magnitude and applicable sign pattern and checked the Wave32 reduction order. The
gfx1103 kernel text shrank by **23–34%** across the five types; IQ3_S went from **53 to 47 VGPRs**, and
IQ2_XS and IQ2_S kept their VGPR count. A
separate rank/relative split in the scratch engine measured **267.7** control, **275.3** rank-only,
**265.9** relative-only and **275.6 tok/s** combined at 4K. All arms matched all 32 IDs. The relative-only arm
does not qualify and was dropped. Clean rank-only qualification at 4K **266.8–269.7 → 276.4–277.8 tok/s** with
128 IDs exact, but the held-out 8K **256.0 → 264.6** pair first differed at ID 49 (`151632 → 220`). At 37
synthetic rows and a real 4608→64 weight the relative L2 was **2.997e-5** (predeclared limit **1e-5**), so
the first version did not qualify. Its 576 controller kernels took **362 ms** total; the GPU union fell
**15.43 → 14.89 s** at 4K. Actual code shows `v_wmma_f32_16x16x16_f16`, **66 VGPRs**, no LDS or scratch.
Scaling residuals by 1024 and accumulating their two terms separately from the principal product lowered
relative L2 to **1.462e-5** (max abs **7.01e-5**) on that same real-weight fixture, still above **1e-5**.
Stopped there rather than tuning the gate or rerunning the holdout. Neither variant ships. Reproduction
source and patch are in the host archive (`pilot-ctrl-check.hip`, `ctrl-scaled.patch`, against `04bd7658`).

Reproduce the packed sign leaf in the same build and variables as above:

```sh
"$c" --offload-arch=gfx1103 -std=c++20 -O3 -I"$tree/include" -x hip \
  -c "$tree/docs/goals/rdna3-phase2/iq-slots.hip" -o iq-slots.o
"$c" --offload-arch=gfx1103 --hip-link iq-slots.o libstrata_kernels.a libstrata_core.a -latomic -o iq-slots
STRATA_RDNA3_IQ_PACKED_SIGNS=0 ./iq-slots "$model" off.f32
STRATA_RDNA3_IQ_PACKED_SIGNS=1 ./iq-slots "$model" on.f32
cmp off.f32 on.f32
```

### DFlash2 (scratch RDNA3/Q5_K admission, not deployed)

Same prompt and target, adaptive on / H2 off, Q4_K-mixed draft at 4K, 2,506 resident + 566 UMA experts,
zero swaps and 128 greedy IDs. The ragged kernel groups repeated weight pointers at each 32-slot dispatch,
retaining row destinations and the same per-column sum order with `Split<T>::load/apply`. It handles the five
IQ2/IQ3 gate/up types, not all down formats. In K3, **50,300 slots → 32,174 unique weights** in 1,665 calls
(36.0% duplicates); max 4 columns. K7 has 37.1% duplicates and max 5 in this trace. The runtime currently caps
`--window` at 8. The 16-column-per-expert leaf was not a W16 target verifier run.

| Arm | Decode tok/s | Gap p90 (ms) | Accepted / offered | Greedy vs loaded W1 |
|---|---:|---:|---:|---|
| Bare W1 same pilot | 17.36–17.43 | 57.15–57.45 | — | all 128 |
| Loaded W1 | 17.06 | 58.66 | — | reference |
| K1 stock verifier | 17.05 | 111.21 | 61/65 | first at 40, `68120 → 68199` |
| K3 stock verifier | 20.15 | 175.80 | 91/103 | same first split |
| K3 grouped IQ verifier | 21.56 | 164.99 | 91/103 | same first split; all 128 vs stock K3 |
| K7 grouped IQ verifier | 19.67 | 267.88 | 103/159 | all 128 vs stock K3 |

Grouping improved K3 by **7.0%** with the same accepted count and verifier trajectory. It did **not** make
verification agree with W1 or solve bursty delivery. No production DFlash2. Next checkpoint would have to
isolate the first verifier operation changing target logits at a fixed history, not tune acceptance again.
Read `v3/{loaded-w1,k1,k3,k3-grouped,k7-grouped}.guard/{stdout,stderr}` for the full receipts.

General review identified a specific arithmetic difference before expert routing or rollback: W1's grouped
Q8_0 Q/K/V/gate products use one Wave32 per output; ordinary multi-column Q8_0 MMVQ combines four waves.
The installed GGUF has one Q8_0 K and seven Q8_0 V matrices, so this is not just a theoretical code path.
Most widths also see some Q6_K dense matrices; the verifier forces a separate Q6_K column kernel. These
are suspects, not an attribution of ID 40. `STRATA_RDNA3_MMVQ=0` is a broad diagnostic, not a way to
disable only Q8 segments. The separate W1 Q8 K/V store and tail fusion remain possible differences.

A forced replay fixed the first 39 output IDs in both arms. Normal W1 preferred **68120 (0.053183)** over
68199 (0.050016); normal K1 inverted them, **68199 (0.055194)** over 68120 (0.049906). Turning off the
RDNA3 MMVQ family **still split at ID 40**, with the opposite direction: W1 picked 68199 (0.053160) and
K1 picked 68120 (0.054673). That rules out the gfx11 MMVQ family as the sole cause. Don't trade away its W1
speed to fix this. A distinct future test should compare intermediate state or the first mismatching
projection/KV row at fixed history, not sweep more proposal widths on these logits.

Donor review: [PolyStrata `13a254a3`](https://github.com/simplexai-labs/PolyStrata/commit/13a254a3) uses confidence
calibration and measured verification cost (AngelSpec D-cut) plus next-draft launch before verify completion;
it makes latency a scheduling problem, not an arithmetic fix. [`dc5468a0`](https://github.com/simplexai-labs/PolyStrata/commit/dc5468a0)
screens a **Q8_0** proposal head from a separate 2-bit copy, then rescores exact top rows; not directly usable
with this Q5_K head or this memory budget. [`a61959b0`](https://github.com/simplexai-labs/PolyStrata/commit/a61959b0)
fixes oversize draft ring appends and validation in their implementation. Local `f98ad12d` changes post-RESTORE
readiness only. These commits do not demonstrate exact or burst-free execution on this hardware.

A correction to the previous RECON's proposed GQA lever: the current `decode_q8_kernel` already loads K/V
once for a K/V head and shares the decoded elements across its three query heads (one Wave32 per group).
Long-context next steps must change the chunking, cache traffic or score/value arithmetic, not re-add that reuse.
The shared raw Q5_K head is already about **4.49 ms** in the old trace. Its 318 MB weight read alone costs
roughly **4.0 ms** at the prior measured **79.6 GB/s** leaf ceiling; multiplying the same bytes differently is
not a likely multi-millisecond W1 win.

After the Phase 2 packed-sign change, the W1 projection/controller/norm/quant buckets still contain **687
kernels/token** in the 32-interval profile. For an exact serial speedup beyond the packed-sign change, measure
fusing actual adjacent producers and consumers (with the same FP32 sums) before trying another full graph or
an approximate vocabulary screen. The roughly **8.9 ms/token** outside the union of kernel intervals includes
copies/CPU work and stalls; it is not a measurement of one particular HIP API or the CPU expert path.

## Production rollout

Code `04bd765884340d3165e16e3f7374df986024983a`, release ELF SHA256
`ad6e88d589049c0a3087228acd0f2000a4f44d6e65f0df4f99eea85e3e837e58`. `cmp` verified the running
`/proc/233430/exe` against the release. User service `strata.service`, existing launcher and loopback port;
installed `~/.local/libexec/strata/04bd76588434-gfx1103/strata-poly`. Only the `exe` and `env` config keys
changed. Added `STRATA_RDNA3_Q2_0_MMQ`, `STRATA_RDNA3_MMQ_ADAPTIVE`, `STRATA_INKLING_LANE_PROB`,
`STRATA_INKLING_FLASH_H2` and `STRATA_RDNA3_IQ_PACKED_SIGNS` at `1`. All prior flags including UMA,
Q8_0 KV, reserve 3072 MiB, batch 2048, zero swaps, 200K configured maximum and CPU vision sidecar stayed.
DFlash2, controller WMMA and the rejected RCO paths aren't enabled.

| Measurement | Fresh input / output | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| Original historical 4K CLI | 4,096 / 128 | 188.5 | 17.37 |
| Clean `04bd7658`, Phase 2 flags off | 4,096 / 128 | 190.3 | 17.46 |
| Clean `04bd7658`, deployed flags (two CLI legs) | 4,096 / 128 | 267.1–268.8 | 17.71–17.73 |
| Before deployment, served 4,128-token request | 4,118 / 128 | 172.2 | 17.7 |
| After deployment, same served request | 4,118 / 128 | 255.0 | 18.2 |
| After deployment, served 65,548-token request | 65,538 / 128 | 185.0 | 13.9 |

HTTP pairs reuse just ten template tokens, not the document. The document source was the host's public
`docs/DETAILS.md` (SHA256 `16a9e65a31fa04457fc65c519d79d9df26603e9341241ce043cebf78aee56439`).
`/health` loaded; OpenAI arithmetic smoke returned `4`. In both document requests 128 tokens were generated;
the 128-token cap fell within the reasoning channel, not a scored long-context answer. The 64K request
proves this service ingested and generated at that length, not quality or the configured 200K limit. The host
guard logged only an earlier boot memory fault and a minimum **13,061 MiB** available RAM in 195 samples.

Rollback: the same directory as the active launcher JSON keeps `strata-inkling-2-mini.json.before-phase2-04bd76588434`.
Restoring it and restarting the user service selects the untouched prior binary. The first launch was rolled back
because a suffixed filename made the server treat the Poly ELF as Strata and add `--vision`. A versioned directory
and exact `strata-poly` basename fixed the launch without changing vision or HTTP code.

Host artifact: `evidence.tar.zst` (11 MB), SHA256 `2e7ea163d07502a19810c7ff5334810dc684dc2a55956ca9c9ad3b1127959298`.
The host retains both the archive and `deploy/{process.txt,http.jsonl,journal-rates.txt}`. Scratch build trees,
uninstalled executables and duplicate overlay directories were removed. Replay scripts in this directory and the
pinned ggml build reconstruct the useful measurements; no GGUF, private snapshot or raw trace is tracked.
