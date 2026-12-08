# Radeon 780M / 760M (Ryzen 7040 / 8040, gfx1103): build from source on Linux

## Updating an existing Qwen launch

The experimental two-group verifier and both `--spec-split` and `--no-spec-split` have been removed.
When replacing an older `strata` executable, remove either option from the server's `engine_args`
and from any wrapper command in the same deployment. Both old options now fail as unknown arguments;
there is no compatibility alias. The verifier processes the whole proposed window, as the previous
default did. This does not change `--batch-groups`, layer splits, native MTP or the session format.
Keep the running service's configuration paired with its current executable until that deployment.

## Inkling 2 Mini on Radeon 780M

RedStrata's `strata-poly` accepts all RDNA3 targets (`gfx1100`–`gfx1103`) on its baseline HIP path. Build it by hand
for your GPU; Inkling is not in the installer, and does not need `STRATA_EXPERIMENTAL_GFX1103`. RDNA2-only kernels
remain gated to RDNA2. The Radeon 780M (`gfx1103`) is the RDNA3 card tested here; the discrete variants were not run.

On a Ryzen 7 7840HS with Fedora 45 and kernel `7.3.6-300.fc45.x86_64`, use the TheRock
`7.13.0a20260515` wheels from `https://rocm.nightlies.amd.com/v2/gfx110X-all/` (`rocm[libraries,devel]`).
Build the `strata-poly` target with `STRATA_ENABLE_HIP=ON` and `CMAKE_HIP_ARCHITECTURES=gfx1103`.
Put the `gfx110X-all` library directory before the ROCm development library directory on `LD_LIBRARY_PATH` if
the latter was used with a different GPU family. The 7.14 nightly
`7.14.0a20260612` crashed in ROCr initialization on this host. No architecture override or kernel change was used.

With `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, Q8_0 KV, a 200,000-token limit, eight CPU threads, 3 GiB GPU memory
reserve and no expert swaps, a fresh 4,096-token prompt read at 94.8 / 116.1 / 138.1 / 151.6 tokens/s at prompt
batch 256 / 512 / 1024 / 2048 respectively (two starts each at 1024 and 2048, one at the other sizes). All sizes
gave the same 16 greedy token IDs in the first round. Batch 2048 was selected for prefill; at 4K it decoded at
about 12.1 tokens/s versus 13.9 at batch 1024. This uses the existing `STRATA_INKLING_FLASH=1` and
`STRATA_INKLING_DECODE=1` paths, without RDNA2-specific tuning or an RDNA3-specific Inkling kernel.

At batch 2048, one fresh run read 65,536 tokens at **108.8 tokens/s** and generated 128 greedy tokens at
**10.64 tokens/s**. Peak GTT use was 10.7 GiB. The server advertises the 200,000-token limit; the benchmark does
not establish throughput or stability at that limit.

For images, build the separate [CPU vision helper](../tools/vision/INKLING.md). The Qwen results and installer
switches below are inherited; they are not Inkling results.

### Opt-in batched Q2_0 experts

`STRATA_RDNA3_Q2_0_MMQ=1` enables grouped prompt products for Inkling's `1152 → 2304` Q2_0 routed down
matrices on gfx110x. It also brings those layers' gate/up products onto the batched path. In a same-binary
4,096-token pair on Radeon 780M, with the GSQ-RCO IQ3_S model, Q8_0 KV and prompt batch 2048, prefill went
from **189.1 to 250.6 tok/s**; serial decode went from **17.43 to 17.42 tok/s**. The first 39 greedy IDs
matched; ID 40 differed. Leave the switch unset when you need the original prefill arithmetic. See the
[Phase 2 run](goals/2026-12-01-rdna3-native-phase2.md) for profiling and run conditions.

For skewed expert loads, `STRATA_RDNA3_MMQ_ADAPTIVE=1` lets grouped Inkling launches take narrower tiles
without changing the original results in the tested 128 greedy IDs. `STRATA_INKLING_LANE_PROB=1` plus
`STRATA_INKLING_FLASH_H2=1` enables packed-half Q8_0 prefill attention. H2 changes the arithmetic; do not
enable it for exact FP32 flash comparisons. On the same measured card with P0 and adaptive MMQ, H2 moved
prefill **255.4 → 267.2 tok/s** at 4K and **239.8 → 256.7 tok/s** at 8K. W1 stayed within run-to-run variance;
the first different greedy ID was 42 at 4K and 5 at 8K versus H2 off.

`STRATA_RDNA3_IQ_PACKED_SIGNS=1` reduces the sign expansion and wave reductions in the IQ2/IQ3 expert
slots, without changing their dot products. With the above prefill switches on, 4K greedy W1 went from
**17.37–17.42** to **17.71–17.73 tok/s**; all 128 generated IDs and all floats in the real-weight slot check
matched. It does not enable a drafter.

`STRATA_RDNA3_MMQ_IQ_SIGNS=1` is the separate prompt switch. On gfx1103 it applies packed byte negation to
the IQ2/IQ3 grids in the grouped `2304 × 2304` gate/up product. With the pinned ggml loader and codebooks it
keeps the weight bytes, activation quantizer, tile shapes, scales and accumulation order. Unset the switch
to run the original kernels. Down, ungrouped projections, serial slots and verification do not use it.
Builds with unqualified ggml headers keep the original prompt path. See the
[native prefill goal](goals/2026-12-02-rdna3-native-prefill.md) for the controls. On Phoenix's 780M with
GSQ-RCO-IQ3_S, batch 2048 and Q8_0, clean-build A/B/B/A averaged **267.3 → 279.6 tok/s** at 4K and
**256.4 → 265.9** at 8K. All 128 greedy IDs matched each control and the flag-off build; W1 decode did not change
outside the run-to-run spread.

`STRATA_RDNA3_H2_PRESTAGE=1` is an opt-in for long dense Q8_0 prompt batches on gfx1103. It needs flash,
H2 and lane probabilities enabled. For a 2,047- or 2,048-row batch starting at or above 49,152 and ending
at or below 67,584, it converts the far K/V tiles to the same half operands once per visit. It needs a
264 MiB temporary device workspace, released after the batch. With insufficient headroom, with sparse or
V4 KV, or outside this shape, the existing reader runs. It does not change decode. On Phoenix's 780M,
with packed prompt signs on in both arms, restoring 63,488 tokens and appending 2,048 increased fresh
prefill from **143.86 to 149.85 tok/s** in ABBA with 128 identical greedy IDs. See the
[qualified release results](goals/rdna3-native-prefill/experiments.md#scoped-h2-release-qualification).

### Opt-in batched NVFP4 gate/up

`STRATA_RDNA3_NVFP4_MMQ=1` enables grouped W4A8 prompt products for Inkling's joined `2304 × 2304`
NVFP4 gate/up on gfx1103. On Tideglass Ablit49 this also admits the matching IQ4_NL and Q5_1 down
products to the batched path. It does not change the weights, enable the RDNA2-specific NVFP4 kernels,
or change the W1 kernels. The default still uses the original fallback. Grouped prefill quantizes and
accumulates differently; subsequent greedy output need not be identical.

On the Radeon 780M with ROCm 10.2, Q8_0 KV, a 2,048-token prompt and comparable expert placement,
the clean Release with the flag went from **36.2–37.0 to 277.2–278.9 prefill tok/s**. The first different
greedy ID on that prompt was **31**; the two flag-on repetitions agreed. See the
[Ablit49 goal](goals/2026-12-04-ablit49-gfx1103.md) for the controls and production qualification.

### Short prompt continuations

For short text appends with dense global Q8, `STRATA_PHOENIX_MICRO_Q8=1` shares raw K/V reads across
ordinary prompt queries. The measured gate is gfx1103 with six reported WGPs, at least 8192 historical
rows, and 2–31 query rows. It retains the whole batch's splits, not each query's W1 splits. W1, SWA
and wide Flash H2 are unchanged. At 198K, 29 fresh tokens (28+1) went from **2.39 to 1.92 s wire TTFT**
in a same-binary ABBA on the 780M. [Measurements and limitations](goals/2026-12-03-native-agent-continuation.md).

`STRATA_PHOENIX_MICRO_MOE=1` shares weight fragments for repeated GPU picks in the ordinary
16–31 row path on that same 780M. It preserves CPU placement, the expert order and the weight formats.
It does not change MMQ or W1. On a fixed-share 64K tape, grouping the supported IQ gate/up and IQ4_NL
down products cut 32-fresh prefill from **1.58 to 1.44 s** with identical generated IDs and saved state.
Do not treat this as a task-time or general model quality result.

`STRATA_PHOENIX_PAIR_W1=1` pairs joined IQ gate/up work for 2–8 GPU slots during ordinary
one-token decode on the same 780M. It leaves prompt prediction, the verifier, unsupported
formats and routing unchanged. On the same release ELF, 64-ID adaptive decode fell from
**4.027 to 3.938 s** at 64K and **5.893 to 5.816 s** at 198K with identical greedy IDs.
It is off by default; a serial decode gain does not imply a gain in time to complete a task.

`STRATA_PHOENIX_TRIM_HEADROOM=1` defers advice on clean file mappings for resident experts
on Linux Phoenix UMA only while sufficient RAM remains. It keeps normal cleanup with expert
swaps, explicit RAM limits, locked experts or low headroom. It does not change KV, cache quotas
or expert placement rules. At 64K + 17 fresh with 2 GiB background memory, later-turn TTFT was
**1.156→0.735 s** in the release ABBA; at 4 GiB background, both candidate legs used stock trim.
All eight canonical SAVEs and greedy sequences matched. This is a warm-turn result, not a bulk-prefill
or decode-rate improvement.

`STRATA_PHOENIX_UNMAP_BASE=1` (opt-in, Linux Phoenix only) measures the wait for returned VRAM after an expert-cache
shrink from a free-memory reading taken before the unmaps. On the 780M, `hipMemGetInfo` counts unmapped and released
VMM pages as free at once (ROCm 7.13 and 10.2, 128 and 960 MiB), so the old reading, taken after the unmaps, did not
reach its target (not within 300 ms in the probe) and every measured shrink slept the full 100 ms. With the flag a 272 MiB shrink in a real OpenCode task took
19–20 ms instead of 128.8 ms; at 4K the decode-entry growth drops ~107 ms. Placement, KV policy and greedy IDs are
unchanged (4K ABBA, same ELF). KV trims already wait once from a reading taken before the unmaps when
`STRATA_INKLING_BATCH_KV_RELEASE=1` is set. The event is rare in serving: the production log on this host shows three
UMA refreshes after load (a lower bound on shrinks). Memory another process takes or frees between the earlier
reading and the check can end the wait earlier or later than before.

### Compact SWA and packed checkpoints

Set `STRATA_INKLING_COMPACT_SWA=1` to keep 1,024 rows per local-attention visit in W1 rather than
3,071 at prompt batch 2048. On this 780M with dense Q8_0 and GSQ-RCO-IQ3_S, the same engine and expert
placement used **170 MiB less resident GTT** at 4K and 64K. Both arms still used the scoped H2 workspace
on the 64K append. Greedy IDs matched; full state matched in fixed CPU/GPU-share comparisons. Prefill and
decode did not consistently change in speed.

For disk checkpoints, `STRATA_INKLING_STATE_PACK=1` and `STRATA_POLY_DIRECT_STAGE=1` together borrow
the existing expert stage. With the same compact worker and UMA experts enabled, a 63,488-row
disk RESTORE followed by SAVE took **4.308 → 3.933 s**, including file I/O, with identical checkpoint bytes.
A pinned copy through a separate CPU buffer was slower on Phoenix. See the
[Phoenix SWA and state-transfer runs](goals/rdna3-swa-hot-replay/experiments.md) for conditions and rollback.

### Hot session replay on Phoenix

With dense Q8_0 and the above switches, the measured short-session profile used `--hot-cache`,
`--conversation-cache-mib 4096`, `--conversation-cache-slots 4`, `--conversation-cache-l2-mib 2048`,
`--conversation-cache-min-free-mib 3584`, `--swa-delta-every 256` and `--prompt-cache 8`. The graded 4K
HTTP fixture read about **9,000 fewer prompt IDs** than with parking off, and the parked return went from
**20.7 to 5.0 s** to the first streamed output. Native full-tip and rollback checks matched saved bytes.

The stabilized mixed-workload profile on the same host keeps 4096 MiB logical parking and D256, with
`--conversation-cache-l2-mib 1536`, `--conversation-cache-slots 6` and `--conversation-cache-min-free-mib 6144`.
That last setting is an admission threshold, not reserved RAM. At 32K with a 2 GiB background RAM proxy,
1536 MiB L2 kept the same reuse and sampled writes as 2048 MiB; 1024 MiB L2 cut peak worker anonymous RSS by
332 MiB but wrote 561.5 MB. Separately, `STRATA_INKLING_SCRATCH_ALIAS=1` with `--vram-reserve-mib 3474`
freed **402 MiB resident GTT** without changing the 2,670 resident experts at startup on this model and host.
The actual 128K OpenCode return used 130,983 cached and 22 new IDs, but deep spill and cold title prefill
remain. See the [hot replay evidence](goals/rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

### Wave32 routed slots and opt-in multi-token verification

`STRATA_RDNA3_Q2_SLOTS=1` keeps the Q2_0 down slot's original sum order while moving the partials
into one wave. `STRATA_RDNA3_IQ4NL_SLOTS_R4=1` reads each IQ4_NL down activation once for four output
rows per wave instead of two. Both switches are for Inkling-shaped `1152 → 2304` slots, not prompt MMQ.
They do not load a drafter.

For research on gfx110x, `STRATA_RDNA3_EXACT_MULTI=1` admits DFlash2 with a raw Q5_K target head,
dense Q8_0 KV, `STRATA_INKLING_DECODE=1` and RDNA3 MMVQ enabled. DFlash2 still requires an explicit
`--dflash2-model` and does not change the RDNA2 gate. Verifier windows need swaps off and all routed
experts accessible to the GPU (resident or UMA-mapped); otherwise decoding stays W1. On Phoenix,
use `--kv-whole` with a context limit that fits for a fixed-placement experiment. Growing KV can
evict experts that were resident at load and therefore have no UMA mapping.
`STRATA_RDNA3_RAGGED_MOE=1` reuses repeated
IQ2/IQ3/IQ1_S gate/up and IQ4_NL down matrices; `STRATA_RDNA3_MULTI_QUERY=1` shares dense global K/V
within a verifier cohort. The [gfx1103 study](goals/2026-12-01-rdna3-exact-multitoken.md) records
the measured W1 parity, accepted output rates and latency. These are not default serving switches.

`STRATA_DFLASH2_WMMA_BF16=1` enables Wave32 BF16 draft attention and stores the five committed draft
K/V rings in BF16 rather than FP32. It saves 40 MiB of draft KV. QK and PV use BF16 inputs, while
the softmax state and matrix accumulators are FP32. This changes proposal arithmetic; the target
verifier is unchanged. `STRATA_DFLASH2_Q5_HEAD=1` also lets the drafter use the existing packed
Q5_K head at widths 2–7. It packs the same quantized activation bytes and leaves width one alone.
Both flags require the opt-in RDNA3 DFlash2 path; they do not enable speculation by themselves.
See the [Phoenix cooperative draft study](goals/2026-12-02-zen4-rdna3-cooperative.md) for measured
rates, acceptance and token gaps.

On a concrete gfx1103 build with AVX-512 VNNI, `STRATA_DFLASH2_CPU_SHORTLIST=1` is an additional K3 experiment. It
scores up to 1,316 vocabulary rows on the CPU, selected from the most recent committed target top-128
lists and recent context IDs. The full head remains the fallback for other widths and unsupported
hardware. `STRATA_DFLASH2_CPU_SHORTLIST_THREADS=4` uses four jobs from the existing CPU worker pool
(default one; limited by `--threads`). The shortlist changes proposals, so use the dense head when
you need the original acceptance behavior. It does not change the target verifier or free the head
weights. The study also reports why Phoenix's primary service stays W1.

### Inkling serial decode trace and drafter pilot

Same 7840HS, Fedora and ROCm as above, RedStrata `326e648f`, GSQ-RCO IQ3_S target with its raw Q5_K head.
Each untraced CLI run was a fresh process, with a 4,096-token prompt from the repository documentation,
128 greedy output tokens, the profile above, and `--lookup 0`. Drafter runs used `--window 4` and left
the memory reserve fixed (expert slots can differ). `K` is the maximum guesses, not necessarily the width used.
The prompt ID CSV SHA-256 was `621b3709ac2a9d609d8bcd19bea4757417e43d5ddd2a3ba95e1a685dbf036eb3`.

| Engine run | Decode (tokens/s) | Token gap p90 (ms) | Accepted / offered | First different greedy ID vs bare W1 |
|---|---:|---:|---:|---:|
| Bare W1, two starts | 13.46 / 13.36 | 74.7 / 75.2 | — | none |
| W1, `STRATA_INKLING_ROUTE_DUAL=1` | 13.33 | 75.6 | — | none |
| DSpark loaded W1, K=0 | 13.36 | 75.7 | — | 40 |
| DSpark K=1 | 12.15 | 76.3 | 5 / 5 | 40 |
| DSpark K=3 | 12.14 | 76.7 | 5 / 5 | 40 |
| DFlash2 prototype, bare W1 | 13.33 | 75.2 | — | none |
| DFlash2 loaded W1, K=0 | 13.12 | 77.2 | — | 40 |
| DFlash2 K=1 | 12.71 | 147.9 | 59 / 66 | 40 |
| DFlash2 K=3 | 12.76 | 244.2 | 86 / 119 | 40 |

DSpark (`dspark-Inkling-2-Mini-Q8_0-F16-head.gguf`) displaced 165 of the 2,543 resident experts.
Both speculative runs also differed from DSpark loaded W1 at ID 49. Route-dual matched all 128 IDs but
didn't improve speed in its single comparison.

DFlash2 (`Inkling-2-Mini-DFlash2-Q4_K-mixed.gguf`) was tested in a separate `gfx1103` build. The scratch patch
admitted RDNA3 at both architecture checks and let the runtime borrow the target's raw Q5_K head rather than
requiring Q6_K. It did not change the proposal kernels or verifier. Bare W1 on that build matched all 128 IDs.
Attaching the drafter displaced 155 resident experts. Relative to its own loaded W1, both speculative widths
first differed at ID 49, with zero placement replays reported and swaps off. The cause of the divergence was
not isolated. Neither drafter was deployed. These are one-workload CLI results, not a long-context or task-quality gate.

**TRACE:** A separate timing build matched the original IDs and accept counts at each width. Host wall time
per draft round (mean of 66 / 40 rounds) was 29.4 / 36.1 ms for proposals, 113.3 / 203.7 ms in target
verification, and 1.1 / 1.5 ms elsewhere at K=1 / K=3. This times whole calls, not individual kernels.
Verification was about 79–84% of draft-round time; a cheaper proposer alone would not fix W1 parity or the
long token gaps.

**TRACE:** rocprofv3 1.3.0 captured HIP, kernels and copies for 32 serial gaps; all 33 boundaries were logits
copy blits, and all 33 generated IDs matched bare W1. Per token: 84.83 ms wall, 68.54 ms kernel union,
16.29 ms not covered by a kernel or recorded copy. Kernel categories: routed-expert matvecs 27.60 ms
(IQ4_NL slot dispatch alone 12.30 ms), other projections 23.96 ms, Q5_K output head 5.87 ms and attention
4.08 ms. Host synchronize durations overlap device work and are not extra time; the uncovered portion
is not an attribution to CPU experts. Traced decode ran at 11.78 tokens/s, so these are trace costs,
not an untraced speed prediction.

Keep bare W1 on this profile. For a first decode optimization on this model, measure an exact IQ4_NL
expert-slot change using the actual weights and routed row shapes, then repeat untraced W1 with the same
expert placement. The RDNA2 [mixed-W1 results](goals/2026-11-28-native-mixed-w1.md) are a method to reuse,
not an RDNA3 speed estimate. Before retrying speculation, isolate the W2 versus loaded-W1 divergence;
check Q5_K head/verify cost, decode throughput and token gaps separately on held-out coding/tool and chat inputs.

## Qwen4-35B-A3B GSQ-RCO on Radeon 780M

Build Linux HIP `gfx1103` with `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_PREFILL_MMQ=ON` and the audited ggml
MMQ sources at `3cf03257`.
Use a complete native split and a new `tools/iq_pack.py --compat-bf16` pack: GSQ's BF16 PLE convolution
needs F16 in the pack, but the expert weights and Engram table are not requantized. `--ple-gguf` selects the
SSD Engram table independently of the embedded NextN drafter. Keep `--ple-io direct` and the paired native
W2 settings. The tested split uses the GSQ trunk and the original UD-IQ3_S IQ4_NL shard as its companion.

| Opt-in | Path on the tested build |
|---|---|
| `STRATA_MMQ_IQ1_M=1` | Native Q8_1/INT8 WMMA for the routed IQ1_M gate/up product. With admitted direct GGUF roles this also enables their batched prompt path. FP16 fallback arithmetic is different. |
| `STRATA_PHOENIX_GSQ_W2=1` | Reuse owner8/LDS gate/up for GSQ's two additional IQ3_S role pairs in direct W2; the measured profile already enables `STRATA_RDNA3_IQ_W2_OWNER8=1` and `STRATA_PHOENIX_ROLE_LDS_Q8=1`. |
| `STRATA_PHOENIX_GSQ_GDN_PAIR=1` | Two outputs per wave for qualifying Q4_K/IQ4_XS GDN W2 projections, preserving the original per-output reduction. |
| `STRATA_PHOENIX_GSQ_Q8_HC=1` | A four-wave exact W2 layout for Q8_0 HC-up at `256 × 8192`; this is unrelated to the Engram quantization. It is not selected with B6 or TSUM. |

The decode flags leave the tested greedy IDs and MTP counts unchanged. Native IQ1_M can change later IDs
versus the FP16 fallback; don't reuse saved state across those arithmetic modes. The installer does not set
these GSQ flags. See the [780M qualification](goals/2026-12-08-qwen4-gsq-rco-780m.md) for rate and task results.
The [unified memory budget](goals/2026-12-08-qwen4-gsq-rco-780m.md#unified-memory-budget-on-the-laptop)
separates registered expert pages, CPU/GPU views, physical context and the SSD-backed PLE cache.

---

The Radeon 780M (Phoenix / Hawk Point, RDNA3, `gfx1103`) runs PolyStrata through the same HIP backend as the Radeon
cards in [AMD_HIP.md](AMD_HIP.md). **Status: experimental and opt-in** (`STRATA_EXPERIMENTAL_GFX1103=1`): the port
is measured on one machine (the numbers below), the maintainers have not run one, and the chip is not Strix Halo.
Everything here was measured on a Ryzen 7 8745HS (8 cores, AVX-512), Radeon 780M (12 CUs), 60 GB DDR5, GTT at
50 GiB, Ubuntu kernel 7.0.0-38, `cwsr_enable=0`, engine 0.1.43 built from this tree by hand, Qwen3.8-Flash-Next
GSQ-RCO Q2_0 with the MTP draft layer, 32K context, Int8 KV.

## 1. What the port changed

- **Native dot4.** gfx1103 was outside the `dp4a` guard in `hip_compat/intrinsics.hpp`, so every quantized dot
  product ran a four-step byte loop instead of `v_dot4_i32_iu8`. gfx1103 now compiles the native instruction
  (decode +55% measured: 8.70 -> 13.44 tok/s at a 32K prompt, same greedy token ids as before).
- **gfx11 WMMA kernels.** gfx1103 was outside the `__gfx11xx__` list of the prompt attention, block scorer,
  prompt GEMMs and prompt experts, so those fell back to hipBLAS / portable kernels. It is now in the list and
  the parity tests run on it (`hip_prefill_wmma_gemm_parity`, `hip_prompt_attn_wmma`, `hip_prefill_fused_moe`,
  `hip_prefill_fused_iq`, `qsa_*`, `hip_gemm_f16_io_parity`, `hip_prefill_mmq_parity`).
- **A hipBLASLt table** for gfx1103 + hipBLASLt `100401`: `tools/hip/gfx1103-hipblaslt-100401.txt` (section 3).
- **The gfx1103 exact speed switches** (section 4), written into the config's `env` by setup for the opt-in install
  (the engine keeps gfx1103 out of its arch defaults, as it does for gfx1150). Whether the chip leaves the
  `STRATA_EXPERIMENTAL_GFX1103=1` opt-in is the maintainers' call; the numbers here are what they need to make it.

## 2. Toolchain and build

ROCm 10.1 (`rocm/dev-ubuntu-24.04:10.1.0-full`) is what this build and the table were tested with: HIP
7.16.26385, hipBLASLt 1.4.1 (`100401`), clang 24. Its hipBLASLt carries gfx1103 kernels. setup's TheRock index
for `gfx110X-all` has no 10.x (its newest is 7.14.0a20260612); the gfx1103 opt-in keeps setup's nightly pin, and
the wheel route was not exercised by the numbers below - they come from a hand build.

By hand, the steps of [STRIX_HALO.md](STRIX_HALO.md) with the architecture and the paths changed:

```sh
cmake -S . -B build-780m -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_PREFILL_MMQ=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1103 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  "-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/lib/llvm/amdgcn/bitcode"
cmake --build build-780m -j 12
ctest --test-dir build-780m
```

`ctest` on this machine: 57 passed, 2 skipped (`hip_prefill_hcd_exact_parity`, `hip_prefill_hipblaslt_gemm` -
they run and pass with the table set), 2 environmental failures (`ple_parity` needs the `bench/micro` fixtures,
`platform_memory_test` needs a memlock limit above 8 MiB; this host's hard limit is 8 MiB).

The model: a GSQ-RCO Q2_0 pack (`tools/iq_pack.py`, the experts read from the GGUF in place), the PLE table on
the SSD (`--ple-io direct`), `--mmap-experts --expert-cache 24576`, `--prefill auto`, MTP from
`tools/mtp_fetch.py` + `mtp_pack.py` + `mtp_rt.py`. GTT must be raised for this model (`ttm.pages_limit`; setup
changes no host setting).

## 3. The hipBLASLt table

```sh
export STRATA_HIPBLASLT_TUNING=$PWD/tools/hip/gfx1103-hipblaslt-100401.txt
```

setup hands it over automatically when the installed hipBLASLt reports 1.4.1. It was calibrated with
`tools/hip/tune_hipblaslt` over the gfx1150 table's 144 GEMM cases at T = 64..16384 (the same case list the 890M
run used), two passes, 32 MiB workspace, each row the solution with the lowest median of all six repetitions: 143
rows (the `bf16 N=1 K=2560 T=64` shape has no candidate faster than plain hipBLAS and is left out), 1.05-23.30x per
GEMM, geometric mean 4.95x. `hip_prefill_hipblaslt_gemm` reports `fallbacks=0`; `hip_prefill_hcd_exact_parity`
skips because the table picks no 1176 / 1177 for the HC down GEMM (the gfx1150 table gets the same skip).

## 4. The exact speed switches

With `STRATA_EXPERIMENTAL_GFX1103=1` setup writes the 17 exact switches below into the config's `env`, the same way
it writes the hipBLASLt table; turning the opt-in off takes them out again. The engine keeps gfx1103 out of its
arch defaults (`arch_default_env("gfx1103")` stays empty, checked by `arch_defaults_test`). Measured on the 780M:
+13% to +15% prompt with the table (183-186 -> 211-212 tok/s at 4K) and +3.2% decode (16.63 -> 17.17 tok/s, 640
greedy tokens, 3 of 3 pairs), with the greedy token ids unchanged. They are the gfx1151 table less
`STRATA_HCD_EXACT` (which needs hipBLASLt solutions 1176 / 1177; the gfx1103 table picks others).

| Switch | What it does |
|---|---|
| `STRATA_GDN_HEAD`, `STRATA_GDN_PP=2`, `STRATA_GDN_CONVL2`, `STRATA_GDN_NOY`, `STRATA_CVEC_FUSE` | the prompt's gated-delta-net recurrence and the steered layer's fused write |
| `STRATA_PF_PAD` | padded GEMM row strides (acts with `STRATA_PF_GEMM`; inert without it) |
| `STRATA_Q8_PACKED`, `STRATA_MMVF_ROWS`, `STRATA_ATTN_LANECELL` | decode layouts and kernels (packed Q8_0 weights, 4-row BF16 GEMV, one-cell-per-thread attention scores) |
| `STRATA_EXPERT_V2`, `STRATA_TSUM`, `STRATA_LFUSE`, `STRATA_GDN_SPLIT`, `STRATA_QFUSE`, `STRATA_PLE_BATCH`, `STRATA_SH_STREAM` | grouped decode experts, butterfly warp sums, fewer launches, the GDN step over four blocks per head, producer-written activation images, batched PLE projections, the shared expert on its own stream |

## 5. Opt-in switches (they change bits)

Opt-in, and the measured wins are below. The prompt levers need the table to pay: with the table, the WMMA set
read 248 tok/s at 4K against 186 without it, and at 32K 272 against 178. No KL was measured on this chip.

```sh
export STRATA_HIP_WMMA=1      # prompt attention on matrix cores
export STRATA_PF_GEMM=1       # the prompt's FP16 projections on the WMMA GEMM
export STRATA_PA_FAST=1       # prompt attention with single FP16 q and p
export STRATA_SELECT_WMMA=1   # the block scorer on matrix cores
export STRATA_PF_FUSED=1      # the prompt experts on matrix cores (neutral at 4K here: 246 vs 248)
export STRATA_HC_UPMIX=1      # the hyper-connection up projection with its epilogue
```

## 6. Engine flags

`--spec 2` is the best MTP window on this chip: 15.65 tok/s decode at a 4K prompt against 14.18 at `--spec 4` and
11.16 at `--spec 6` (greedy, 256 tokens, medians of three interleaved restarts). `--lookup-chain 4` adds +2.3% (3
of 3 pairs, byte-identical greedy answers) and setup's `--spec-min-p 0.5` is 4.5% slower here than the default;
`--mtp-q4` is neutral and `--mtp-window 4096` measured +2% at 32K in two pairs (weak). The raw runs are in the
results folder.

## 7. Measured

bench/bench_vs_llama.py, 256 tokens out, temperature 0 and 0.7, interleaved; each cell one round (medians need
more rounds - treat these as one-machine samples):

| arm | cell | prompt tok/s | decode tok/s | TTFT s |
| --- | --- | ---: | ---: | ---: |
| plain (no table, no opt-ins) | 4K | 90 | 13.1 | 44.9 |
| plain (no table, no opt-ins) | 32K | 90 | 13.1 | 351 |
| table + all opt-ins | 4K | 277 | 13.9 | 14.6 |
| table + WMMA set | 32K | 272 | 14.3 | 118 |

A context ladder on the shipping configuration (131K context, `--spec 2 --lookup-chain 4`) with fresh prompts from
this checkout's own documentation, 128 greedy tokens each: prefill holds ~310 tok/s to 32K (276.7 at 4K, 314.3 /
314.6 at 8K / 16K, 308.7 at 32K), then 258.2 at 64K, 215.5 at 96K and 198.5-221.4 at 128K across two runs - that is
the average over the full read, and the last ~14K tokens at 128K depth read at ~206 tok/s with the prefix cached.
Decode holds ~16 tok/s to 32K, then 12.1 at 64K and 9.8-9.9 at 96-128K (draft acceptance stays ~70%, so it is
context cost, not the drafter). Memory stays flat: 38.1 of 50 GiB GTT at 131K. Raw:
[bench/results/2026-10-12-community-gfx1103](../bench/results/2026-10-12-community-gfx1103/README.md).

## 8. Not tested

- The TheRock-wheel install for gfx1103 (the hand build above is what was measured).
- The opt-in set beyond one round; KL of any bit-changing switch; other models; contexts past 131K.
- CUDA and SYCL were not built here (no toolchains on this box); the added gfx1103 macros are undefined for them.
- Reset stability looks good but is one machine: a 2 h 07 m soak (`tools/serve_load.py`, 924 requests) and the
  reset-prone combination from 7.10 (partial expert cache + `STRATA_IO_PREFETCH=1` + the adaptive tier) both ran
  with zero `amdgpu` resets in the kernel log. The known 780M issue ([DETAILS.md](DETAILS.md)) was seen on ROCm
  7.10; with `cwsr_enable=0` and this stack it did not reproduce.

## Exact profile configuration

The qualified Linux gfx1103 / q4_lite / ROCm 10.2 build rejects `STRATA_UMA_MOE_WMMA=1`.
Remove that old FP16 UMA override. Exact mapped role MMQ and ordinary CPU/VRAM fallback keep their
separate arithmetic and session identities; generic WMMA consumers outside this qualified profile remain.

That exact profile also rejects `STRATA_ATTN_Q4_WMMA=1` and uses the existing packed-Q4 exact attention.
The ordered `phoenix_q4_attention_wmma=0` SAVE identity entry remains; removing a zero entry would change
the fingerprint. Older approximate sessions remain incompatible. Other qualified-shape consumers of generic
WMMA attention retain their dispatch outside the exact Phoenix policy.

Nonzero `STRATA_GDN_CHUNKED` is rejected in the same exact profile. Normal quad2c variant5 and its FP32-writing
norm remain the qualified default; the ordered `phoenix_gdn_chunked=0` identity slot is unchanged. Generic WY
recurrence for other retained profiles remains available. Explicit HEAD/PP/NOY/REC_HEADS settings retain their
existing meaning: an explicit zero is not normalized into an absent variable.
