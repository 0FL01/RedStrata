# Inkling-2-Mini: RDNA2 native mixed-quant MoE decode

Status: complete for the measured W1 improvement and local rollout. Source: [original request](mixed-w1/request.md), [copy of the frozen initial plan](mixed-w1/initial-plan.md), 2026-11-28.

## Finish line and initial plan (frozen before implementation)

Improve **time per generated token**, not nominal GEMV throughput, on the RX 6700 XT and the unmodified Tideglass-OrcaRouter-Inkling-2-Mini-UD-IQ4_XS-Ablit49 GGUF. Work on the smallest unresolved outcome; replan when a measurement changes the critical path. Do not ship a benchmark-only win.

| Outcome from the request | Acceptance / primary evidence | Status |
|---|---|---|
| R1. RECON, upstream and previous experiments | Identify the executed W1 chain and component times on this model, distinguish upstream formats and devices from ours. | Verified below |
| R2. Prototype, measure, review, iterate | Test competing device and hybrid execution hypotheses; compare same-prompt greedy IDs and uninstrumented decode. Record negative results and the next falsifiable experiment. | Verified; selected restricted dispatch below |
| R3. Commit, push and deploy successful changes | A repeatable E2E win at comparable placement, qualifying coding/long or prefix-return runs, reviewed HIP Release, tested production and rollback. No new binary in production without evidence. | Verified on RX 6700 XT; `afc2c6e9` |

1. Start from `3be84557`, the installed `0db4d974` text worker, production settings and private replay inputs. Trace W1 separately from prefill. Compare moving and fixed placement. Freeze the cache and total expert+KV budget for greedy comparisons.
2. Compare real routing and projection shapes to Strata's dedicated engine. Measure scale domain, memory traffic versus unpack/dot, ISA/resources, and a fused resident producer with unchanged mixed down. Do not assume SF4 and native NVFP4 have the same layout or math.
3. Use the exposed branch to select the next experiment (resident arithmetic, host misses, placement or overlap). Compare a candidate and stock in mirrored order; time without tracing. Repeat on a longer prefix/tool continuation. Use a general agent for independent review.
4. Integrate only a qualified change, gate across the RDNA2 family, rebuild, test and compare IDs, push to main and roll out with a rollback. Reprofile before the next experiment. Preserve GGUF, KV/session formats, other backends and serving auth.

Envelope: `strata-poly` and directly used HIP/host kernels, qualification notes and goal. Raw weights, traces, profiles, private sessions and experimental binaries stay outside Git. Guard serial GPU work with `rdna2-rnd/scripts/run_guarded.py --warn-amdgpu-faults`; independent writable files in `~/.cache/opencode-tmp/opencode/polystrata-runs/mixed-w1-20261128/`.

## Starting evidence

The last two code rollouts targeted [prompt MMQ](2026-11-28-native-nvfp4-mixed-prefill.md) and [ROCm host memory](2026-11-28-rdna2-expert-upload-stall.md), not W1. The earlier [slot-select campaign](2026-11-24-inkling2-decode-implementation.md) covered a different GGUF, including NVFP4 down. Its select switch is not set in the Ablit49 production config. The [donor campaign](native-donor-recon/kernels.md) already rejected promoting a Q4 projection DPP leaf win and found multi-row reuse required actual shared expert rows. Neither is a W1 result on Ablit49.

## What the 5090 does, and what the Radeon actually runs

Donor: [Strata public source `4560d037`, v0.2.23](https://github.com/Niko1221/Strata/tree/4560d03793482ef367294cfbd86a4df8d5679e72/engine/src/inkling2). Do not compare default-policy speculative throughput to one-token decode. On the desktop 5090 the resident W1 fast path uses device top-eight, FP16 input, direct gate/up+SiTU, direct down, then reduction+ShortConv. FP4 tensor-core execution at `M=1` is not the default. Native FP4 conversion gave [179.0 → 203.2 tok/s fast, 139.4 → 153.5 exact](https://github.com/Niko1221/Strata/commit/4ee366e7152aabbad553591b5b78d8bf263e3d1c) drafter-off; the commit does not identify an Ablit49 GGUF. Selected graph edges [helped](https://github.com/Niko1221/Strata/commit/a5aa58b1ba2d06136e3857c287f93def3c07430e); starting every successor early hurt. On hybrid CUDA visits the device publishes cold jobs to the host after top-eight. Upstream HIP still synchronizes for host routing data on hybrid visits. Splitting CPU work by rows helped upstream [SQ-10 on R9700](https://github.com/Niko1221/Strata/commit/6cb548ffb1bf8c4589812802045b7089b5bdeae6); PolyStrata already does that.

`ink_gguf_loader.h` interleaves gate/up and separates codes and scales for SF4. The lossless adapter requires **both** joined GU and down to be NVFP4. `hip/ink_hip_codecs.hip.h`'s raw table does not cover NVFP4 and Q5_1. Fallback conversion to S_K on HIP or SF4 on CUDA changes weights. Its RDNA2 tiled `B >= 96` path is not W1. A separate lossless GU representation with unchanged down is possible here; below we measure rather than assume it needs slots, a loader or a new GGUF.

Ablit49 visits layers 0–5 once, 6–17 three times, then 18–23 once. The 48 visits share 24 physical layers' weights, not recurrent state. In `Engine::moe` the host waits on the router event; dual GEMV has already written scores and normalized FP32 input to mapped RAM. Host sigmoid, bias and top-eight decide route and normalized weights. `L.slot[e]` chooses the backend. The GPU uses a shared Q8_1 input, 16 lanes per output row for multi-resident NVFP4, multiplies gate/up by their expert scales **before** SiTU and packs 32 values per Q8_1. Down is IQ4_NL on 31 visits, Q5_1 on 17. In particular W1 `vec_dot_q5_1_q8_1` computes its min term from the **quantized codes**, not `ds.y`; do not borrow prompt MMQ's half-sum reasoning. CPU misses take ggml Q8_0 input for NVFP4; down uses CPU Q8_0 or Q8_1 according to its type. The CPU pool submits the resident branch as task zero of its GU batch. The tail joins the ordered resident outputs and the separate ordered mapped CPU sum. Moving an expert changes arithmetic even at identical top-eight.

## RX 6700 XT / Ryzen 7 5700X measurements

ROCm 7.13, production Ablit49, eight CPU threads, greedy. Fresh workers with independent copies of the same profile. `cold2048` is a **slice** of a saved coding conversation, not a graded task. Time between first and last wire ID excludes the prefill prediction. ROCm traces and host clocks below are diagnostic runs, not throughput samples.

| 2K baseline | Untraced (96 steps) | GPU hit share | Traced kernel sum / step | NVFP4 multi-slot GU | Gap immediately before MLP `conv_add`, summed / step |
|---|---:|---:|---:|---:|---:|
| Frozen swaps, 4800 MiB expert+KV cap | 26.86 tok/s | 54.5% | 14.04 ms | 2.02 ms | 20.61 ms |
| Moving slots, 2600 MiB reserve | 30.84 tok/s | 85.5% | 15.84 ms | 2.88 ms | 9.03 ms |

Frozen IQ4_NL/Q5_1 multi-slot down: 1.16/0.53 ms per token; SiTU/pack: 0.124 ms. In a separate 48-step moving run host NVFP4 GU+SiTU+launch callback occupied 6.16 ms/step, other GU 0.87, IQ4_NL and Q5_1 down+sum 2.61 and 1.12. These phases overlap the GPU. The gap includes driver/submission/scheduling; it is **not** a CPU FLOP count. A fully resident fusion cannot collect all of it.

### Memory, arithmetic and wave32

Full byte census (`scale-scan.json`): **849,346,560** GU scales, across all 20 physical NVFP4 tensors × 128 experts, all between 76 and 126 inclusive. This verifies the affine normal shortcut for **this file**, not the loader's general input. The exact path must handle exponent zero, `0x7f` and high bits according to the existing codec.

Seven-slot synthetic joined GU, 2304×2304, median of 31 HIP event samples (µs); useful weight payload 20.90 MB. The 192 MiB flush touches disjoint lines; not a hardware cache-miss counter.

| Control / full projection | Hot | After flush |
|---|---:|---:|
| Read/fold packed words | 30.12 | 69.80 |
| Unpack and signed dot, no FP32 weighting | 35.08 | 70.20 |
| Full branch / select | 44.04 / 40.48 | 74.24 / 70.72 |
| Affine, exceptional bytes checked | 39.00 | 70.64 |
| Shift into half, share ×128 in the activation scale | 37.48 | 70.52 |
| Unchecked normal affine (ceiling only) | 36.20 | 70.24 |
| SWAR sign application in place of permutes | 48.92 | 72.12 |

The GPU oracle checked all 256 scale encodings, 65,536 unpack inputs and 16,128 output words per full synthetic arm. Shifted-half uses subnormals and explicitly handles `0x7f`. In this leaf: select → shared-half 205 → 189 static instructions, 49 → 44 VGPR, zero scratch; SWAR 24 → 8 permutes but 62 VGPR and slower. The production L16 branch and old select kernels are different: 401 / 341 instructions and 37 / 62 VGPR. Hot loads leave room for shortening the arithmetic; after a flush the quickest full projection is within 1 µs of the read control. The controls change code generation and are not additive.

**Real weights and activations.** `layout.cu` reads all 128 joined matrices of physical layer 0. For each of 64 captured activation rows it routes eight experts; four candidates each matched all **1,179,648** stock FP32 words. The new direct RDNA2 decoder uses packed byte selects, signed dot4 and the original L16 accumulation order. A separate equal-size layout aligns 16 code bytes for each K/32 and stores the two scale bytes in a trailing plane. Down and GGUF are untouched. Median µs over six mirrored samples of 128 dispatches:

| Eight slots | Stock L16 | Raw, exact | Raw, normal only | Planes, exact | Planes, normal only |
|---|---:|---:|---:|---:|---:|
| Same eight | 71.41 | 41.45 | 36.92 | 39.11 | 35.00 |
| Rotate across 128 | 83.09 | 73.56 | 73.15 | 72.53 | 72.31 |
| Captured routes | 75.81 | 53.74 | 51.17 | 51.79 | 49.75 |

Pack once on GPU: 3.45 ms for the 128 matrices. Captured routing here repeatedly accesses **one** layer, not 48 visits of a forward pass. This does not justify paying repack on every cache insertion. Screen the exact raw path in the worker first.

**Quant vs quant, matched geometry:** `formats.cu`, eight slots, real weight tensors from Ablit49 and `Inkling-2-Mini-Q4_0.gguf`. Same captured routes and activation input; for down use the first 1152 values of different captured rows, not actual SiTU output. This compares runtime only, not prediction quality or different models end to end. Median µs, alternating order:

| Weight access | Joined GU stock NVFP4 / exact raw / Q4_0 | Down IQ4_NL / Q5_1 / Q4_0 / Q4_1 |
|---|---|---|
| Same eight | 71.52 / 41.57 / 35.92 | 66.32 / 39.90 / 24.34 / 27.06 |
| Rotate 128 | 83.00 / 73.50 / 73.35 | 70.04 / 57.22 / 40.39 / 46.76 |
| Captured routes | 75.74 / 53.65 / 53.33 | 67.54 / 44.41 / 26.11 / 32.47 |

In the rotating test the **gate/up** gap to Q4_0 is small with the exact raw decoder; the **IQ4_NL down** gap is still large. This motivates a mixed-path test with a different down dispatcher, not a second GU-only unroll. The control uses an explicit HIP stream (the native Q4 dispatcher rejects the default stream).

### Whole-chain screens

- **Selective spill of a CPU miss**: one reusable 6 MiB device slot, copy one authoritative registered host expert on visits with ≥3 misses, keep permanent slots unchanged. Fixed control/candidate/candidate/control mean ms/step: **38.20 / 45.99 / 34.77 / 37.18**. Both candidate runs first differ at ID index **96** of 97. A resident/host split changes dot and sum order. Rejected for production.
- **Fused resident `NVFP4 GU → scaled SiTU → Q8_1`**: 256- and 512-thread CTAs produce complete 32-channel blocks, share activation loads and pass standard Q8_1 directly to unchanged down. 43/63 VGPR, 256 B LDS, no scratch versus 37 VGPR and no LDS for stock L16. Same-binary A/B/C/C/B/A with frozen slots: **36.135 / 35.749 / 36.058 / 35.689 / 35.736 / 35.677 ms/step**. Same 97 IDs and 20,570 resident rows. The faster-looking 256-thread path lost against the second control: removing one dispatch does not resolve the join.
- **Expert-ready CPU down**: pack each GU tile and let a CPU expert's down tiles start before other experts finish GU; keep original route-rank sum. Both down types, 216 CPU-only visits, 497,664 FP32 outputs exact. Frozen A/B/B/A **36.281 / 35.765 / 36.115 / 36.436 ms/step**, 97 IDs exact. Small effect; must hold with live placement, not just the low-hit case.
- **Exact raw RDNA2 GU alone**: at fixed 4800 MiB expert+KV cap, moving slots, 2K, deterministic prefill (`--stage-ahead 0 --cpu-share 0`, prompt prefetch off), three control/candidate pairs: **26.594/26.574, 26.734/26.490, 26.737/26.456 ms/step**. All 193 IDs and 58,949 resident rows equal. Much smaller gain than the isolated leaf. Hold out real task prompts and hot returns before considering a rollout.

Run root and specific artifacts: `mixed-w1-20261128/{guard-*,layout.cu,layout_build.py,raw.py,bench.py,diag.py,probe_spill.py,fused/,host/,tasksbench.py}`; standalone controls and disassembly: sibling `nvfp4-w1-micro.4vk9/`. The architecture and implementation review used independent general agents. Their proposed join, donor and arithmetic hypotheses above are distinguished from measured wins. No candidate in these screens requires changing weights on disk or the KV/session format.

**Holdout decision, raw GU:** moving slots, 4300 MiB cap, same stable prefill, four workers in A/B/B/A order. Mean ms per step on independent 16K source-review: **32.466/32.210/32.052/32.483**; on the following 160-token append (16,383 rows reused, 161 fresh): **33.428/35.098/34.237/34.228**. Python: 26.691/26.074/26.393/26.317, logic: 26.050/26.296/25.598/25.821, tool-result replay: 29.131/29.033/29.079/29.864. All 455 greedy IDs per arm matched (97 each on four requests, 67 on the last). The append is a captured token slice, not a graded tool workflow. The raw GPU path alone is **not** a deterministic production win across these workloads.

**Host holdouts:** enabling expert-ready down for *every* eligible miss sped up 16K review from 32.712/31.738 to 31.239/31.532 ms/step, but Python got slower, 26.218/26.084 → 26.580/27.302. The short Python, logic and tool-result prompts contain 56, 49 and 94 tokens; their fixture names do not denote context size. All 455 IDs matched. A simpler two-batch variant let the GU tile pack its own CPU Q8 block and streamed down by route rank into 32- or 64-row output stripes. Both widths matched the 497,664-word CPU leaf. Frozen 2K A/B/C/C/B/A: **35.449/35.328/35.138/37.430/36.662/35.498 ms/step**. Reject stripes: both apparent gains reversed. `DONE` expert counts include the final prompt row; they are not a per-visit placement fingerprint.

Restricting the ready-chain to ≥3 misses removed the Python regression in this series (27.181/26.645 → 25.535/25.285 ms). But the append took 33.137/33.525 → 32.368/**35.505** and the short tool result 28.545/29.387 → 28.054/**30.739**. Do not deploy by selecting the best run. An exact AVX2 paired GU dot with 5.7 KiB of prepared activation improved four hot CPU experts (143–144 → 119–120 µs), but not two rotating through 91 MiB (99–103 → 100–111) or five through 171 MiB (340–343 → 341–343). Reusing activation loads does not remove the cold weight reads. A sample across all 20 GU tensors (4 experts × 32 rows per tensor) had nibble entropy 3.968 bits, scale entropy 4.373 bits and a magnitude-7 code in every group of 16. Simple per-symbol packing would leave ~94% of the bytes even before indices; this is **not** a bound on context-dependent compression.

**Where overlap can pay:** in the moving 48-step trace, correlate host `PHASE` clocks with same-stream router, GU, down and first MLP tail (`join_bound.py`). Of 2,304 visits, 864 had no miss, 657 one, 783 two or more. Even erasing all pre-GU idle after the previous dependency while holding CPU completion fixed would advance the join by at most **0.465/0.212/<0.001 ms per token** from these groups. Host completion was **6.25 ms/token** later than the resident producer across the trace (sum of positive differences). That is why an unconditional early-launch or full-layer graph is not the first implementation. It does not exclude improving cold-expert execution itself.

**Replan to both GPU projections:** for the 1152→2304 IQ4_NL down, let one wave own two complete rows and reuse its activation loads. Decode the signed IQ4 table with packed byte selects; do the original four signed dots and ordered partial adds. Three lane-strided rounds substitute for the original cross-wave LDS handoff. No inter-block handoff, new weight storage or host-visible scratch. `iqbench.cu` compared 1/2/4 rows per wave, with 1,179,648 exact output words per arm. Stock → two rows, same eight / rotating 128 / captured routes: **66.32→26.57 / 70.52→41.07 / 67.62→27.89 µs**. Single/four rows took 42.51/44.91 µs rotating. The separate W1 Q5_1 path stays unchanged. Use the independently faster down as a control against the pair, not a reason to deploy unmeasured GU code.

## Qualification of the two-projection path

The scratch GU kernel uses 46 VGPR / 12 SGPR / 0 LDS, versus 37/14/0 for stock. Two-row down uses 59/10/0 versus 45/19/768 B. The measured native format pairs per token are NVFP4/IQ4_NL ×27, NVFP4/Q5_1 ×17, Q5_K/IQ4_NL ×2, Q4_K/IQ4_NL ×1, IQ4_XS/IQ4_NL ×1. Dispatch per projection: do not lose the four non-NVFP4 visits when considering IQ4_NL down. These numbers alone are not occupancy or throughput measurements.

Fresh workers, moving slots at 5000 MiB matched expert+KV cap, stable prefill, `--no-draft --lookup 0 --window 1`, 719 greedy IDs per arm, no mismatches. Mean over the 713 actual ID gaps on six requests was **28.881/28.371/28.179/28.906/29.328/28.604 ms** in stock/down/both/both/down/stock order. Both projections beat both controls on the 2K slice (26.140/26.314 → 24.859/25.313), short Python (28.271/29.117 → 27.839/27.749), and logic (25.940/26.475 → 25.099/25.465). The same test did **not** establish a win at 16K: source review 31.979/31.213 → 31.962/32.610, append 31.561/30.517 → 31.247/33.201. Hence the next test is complementary blocks in the same trajectory, not pooling unlike requests as independent samples. [Wire summary](mixed-w1/wire_summary.py) reads the `mix-*` directories and checks prompt hashes before comparing gaps.

Frozen 4800 MiB cap, 2K then a saved/restored 161-fresh continuation, diagnostic worker **not timed**: same 66 greedy IDs, all 52,815,312 bytes of full FP32 logits, 3,168 ordered route/weight/slot-offset signatures and 129,093,352-byte session matched (`cmp`). State SHA-256 `b2f682a893250d1c4c87d3dfc88c7460e89346f7abeab38f67d484bf544d5496`; logits `22c6ea6fa1ba0404a6dd62c9bed5f5faa7e2a3576ed1f8e7e480f3dbc19f19cd`. Distinct writable files in `receipt-A` and `receipt-B`.

Authenticated loopback SSE with the installed text-serving settings (2048 MiB reserve, adaptive prefill, live swaps), independent profiles and caches: 34,359-token lookup → unrelated request → parked tool return, 34,358 tokens reused and 1,653 fresh. The actual tool call and returned `cobalt-73` passed in all four workers. Stock / both / both / stock time to the correct answer was **48.056 / 46.640 / 46.869 / 46.191 s**. Return generation alone was **27.79 / 25.54 / 24.65 / 26.60 ms per emitted ID** from the engine log. Output lengths on the return were 47/46/51/47, so this is a serving check with live placement, not a same-work GPU comparison; the closing control beats both candidates on total time. No whole-workflow speedup claimed.

**Clean dispatch and critical path:** reviewed independent of the scratch launch, built the device unit for gfx1030–gfx1036, ran only on gfx1031. The clean kernels use 44/57 VGPR, zero LDS and no scratch. Matched moving placement (1087 initial experts; cap 4900 MiB, 2200 MiB reserve, fixed prefill; 64 swaps), 192 actual W1 steps each: 2K slice **29.024/24.466/24.752/25.158 ms** off/on/on/off; fresh 4K source review **34.452/32.021/32.080/32.532**. The opening control included a 396 ms 2K stall; even the faster closing control was slower on both prompts. All 386 IDs matched. A different, complementary eight-token crossover with low **frozen** residency did not improve: 384 matched positions, **38.4025 → 38.4018 ms**. A moving crossover with different starting slot counts (1101–1109) diverged as early as ID 11 on the append and cannot be used for paired timing. A frozen 4096-token test without headroom for the next KV page was refused, not counted. The guard stopped a separate series on `journalctl`'s null rendering of an 8160-byte unrelated host coredump message, not a GPU fault; `acfb82ed` reads full text and still fails closed.

Clean off/on 32-step trace with the same 1536 visits and miss histograms: NVFP4 **2.944 → 2.544 ms/token** (1392 launches), IQ4_NL **1.672 → 0.984** (977), Q5_1 **0.786 → 0.780**, device kernel union **16.066 → 14.943**. The traced wall clock did *not* fall (31.996 → 32.342); compilation on this host overlapped part of this diagnostic series. Summed CPU completion beyond GPU was 7.76 → 8.98 ms/token. The unaffected dense segments (~3.2 ms) and the host experts at ≥2 misses remain expensive. Do not add the saved device time to E2E throughput. Test a narrower dispatch only where zero or one host expert is selected.

**Remaining Q5_1 down:** real 8-slot leaf with exact code-sum contribution, not `ds.y`. Two rows share each activation partial and its signed code sum, retaining the stock lane order; all 1,179,648 FP32 words matched. Stock → prototype hot **39.90 → 27.77 µs**, rotating **57.24 → 52.40**, captured **44.43 → 34.43**. In the earlier moving host trace **all** Q5_1 down took 0.806 ms/token; even a 20% reduction on every launch would move the join by at most **0.097 ms/token** at fixed CPU completion. Keep Q5_1 down on stock rather than interpreting a cache-hot leaf as a W1 rollout.

**Unrestricted Release checks:** four authenticated parked tool-return workflows, same capped initial 1098 slots and independent profile copies, all delivered the correct tool call, switch answer and final card. Stock/on/on/stock time to correct: **48.589/47.452/48.146/48.676 s**. The candidate won both orders, but return ID counts differed (47/51/47/75) and the cold lookup decode was slower; the workflow result is not a same-work or parity claim. In a separate Release diagnostic relink with identical frozen placement, all logits, SAVE, routes and 66 greedy IDs matched; digests are also identical to the scratch receipt above. Unrestricted binary SHA-256 `f96e11f9dce64283773812261d9df545f185685b9ef83c95f938137d2bc58ee3`.

**Held-out 64K:** save one full 65,536-token source-review request, stop the writer, restore the same 1177 MiB state in six fresh workers, append 129 fresh tokens, generate 161 IDs. Same 1087 initial slots, cap 4900 MiB, actual 44,931/61,824 GPU expert rows and all greedy IDs matched. Stock / both / both only with ≤1 host miss / restricted / both / stock: **32.902 / 33.287 / 32.264 / 32.257 / 32.152 / 32.417 ms per step**. The unrestricted arm split. The restricted arm won both pairs but by only 0.5–2.0%; it does not demonstrate a large long-context improvement. This rule uses the actual host branch of this visit, not context length or an approximation to routing. Independent review found no new evidence to reopen CPU affinity: the earlier [197K matched-placement pairs](2026-11-25-adaptive-global-kv/hybrid-decode.md) did not win. Measuring helper scheduling delay on critical visits would be the prerequisite, not pinning threads by default.

The repository replay of the clean kernels on actual Ablit49 weights, seeded activations (not SiTU outputs), matched **9,437,184 FP32 words** over the two projections and hot/rotating policies. Stock → clean hot/rotating µs: GU **71.531 → 40.545 / 82.890 → 73.090**; IQ4_NL down **66.219 → 26.488 / 69.996 → 41.066**. Rotating useful weight payload per elapsed second rose from **288 to 327 GB/s** for GU, **171 to 291 GB/s** for down. These are not DRAM hardware counters. To repeat, build the manual `mixed-w1-replay` target. From the HIP build environment:

```sh
cmake --build build-poly-hip --target mixed-w1-replay
python rdna2-rnd/scripts/run_guarded.py --warn-amdgpu-faults --output "$RUN/guard-leaf" -- \
  python rdna2-rnd/mixed-w1/replay.py --binary build-poly-hip/mixed-w1-replay --model "$MODEL"
```

`--smoke-only` compares outputs without timing. By default it resolves actual GGUF tensors and uses 64 seeded Q8_1 inputs, all 128 experts, 128 dispatches and six counterbalanced event samples per policy. Optional `--routes`, `--gu-q8` and `--down-q8` take little-endian records of 8 distinct int32 IDs, one packed 2304-value Q8_1 row, and eight packed 1152-value rows. This is not a server benchmark. For the end-to-end source-review input use [`task_prompts.py --long-code`](arch-decode-recon/task_prompts.py) at `3be84557` (65536-ID CSV digest `b83d79a34d78766602988d9a2ec65f45d942465ab1f044dee296d0a3d7ee4d6d`). The first 4K screen was a source *slice* `[39424:43456] + [-64:]`, retaining the question tail, not a whole chat template. Raw case inputs, IDs, profile, resolved argv and env are retained privately, not embedded in this document.

## Selected rule and final W1 comparison

Dispatch per projection **only when the current routed visit has at most one CPU expert**. The decision uses the partition already made by `Engine::moe`; no route prediction, migration or synchronization. In the final series the actual run order was restricted / unrestricted / installed / installed / unrestricted / restricted. No profiler. Production worker settings with stable prefill (`--cpu-share 0 --stage-ahead 0`, prompt prefetch off), 4950 MiB expert+KV cap, 2048 MiB reserve, 64 swaps. For the two independent 4K/8K code-review slices keep the first and last 64 template/source tokens. 64K is the restored series described above, not the same start or cap. Numbers are the reciprocal of the arithmetic mean of both runs' actual ID gaps; pair gains are shown separately.

| Prompt / generated steps per run | Stock → restricted ms/step | Stock → restricted tok/s | Gain in throughput (two pairs) |
|---|---:|---:|---:|
| 2K coding-history slice / 192 | 25.636 → 24.919 | 39.01 → 40.13 | **+2.88%** (+2.03 / +3.74%) |
| 4K source review / 192 | 33.606 → 32.952 | 29.76 → 30.35 | **+1.99%** (+1.83 / +2.15%) |
| 8K source review / 192 | 27.280 → 26.429 | 36.66 → 37.84 | **+3.22%** (+3.00 / +3.45%) |
| restored 64K review + 129 / 160 | 32.660 → 32.261 | 30.62 → 31.00 | **+1.24%** (+1.98 / +0.50%) |

All **740 greedy IDs** (193/193/193/161) matched on each comparable arm, as did the counts of resident expert rows per request. On 8K the unrestricted arm lost the closing pair (27.276 vs 27.139 ms); the restriction was not chosen from the best leaf result. Timings include the real engine, CPU misses, joins, sampling and wire delivery, but not first-token latency. They do not measure time to solve arbitrary coding tasks. Raw per-request outputs are under `build-*` and `len64-*`. Independent review verified both the paired result and that the CPU worker joins before the callback's captures go out of scope. The restricted Release `strata-poly` host `.text` and `.hip_fatbin` sections match the timed C worker byte for byte. Targeted conversation-memory, hot-cache and Inkling SWA layout checks passed.

**Reprofile after the change.** Final Release, off → on, 32 moving W1 steps at 2K: new GU launches **0 → 842**, new IQ4_NL down **0 → 532**. Time for all multi-slot GU (including fallback) **2.898 → 2.668 ms/token**, all IQ4_NL slots **1.650 → 1.209**, Q5_1 unchanged at **0.779**. Device kernel union **15.928 → 15.253**. The unchanged dense segments alone took 3.20 ms; the host-join evidence above explains why GPU-only improvements cannot remove the full gap between elapsed time and this union. A diagnostic relink of the final restricted build repeated the full-logit/route/SAVE receipt and the restored continuation with zero differences, including against the original control digests.

## Serving limit, rollout and closure

**No whole HTTP workflow gain.** With the **selected** rule, four private 34K lookup → switch → 36K parked tool-return workflows all produced the correct structured call and final `cobalt-73`, reusing 34,358 tokens. Stock / on / on / stock time to correct was **47.220 / 47.506 / 47.656 / 47.071 s**: the candidate was about **0.9% slower** on average. Return SSE p90 was 29.0 / 31.9 / 29.0 / 30.3 ms. Return lengths were 47/46/47/46 IDs under live placement. The rollout is for the replicated **time per decoded token**, including 4K/8K source reviews and the matched restored continuation, **not** a claim that a prefill-dominated tool transaction gets faster.

- Implementation `afc2c6e9` pushed to `origin/main`. Installed `strata-poly-afc2c6e9`, SHA-256 `a77a765b12befefd4a307b5c000de2b9a099f70a19293ad33435d6550bacfe42`. Only `exe` and `env.STRATA_INKLING_MIXED_W1=1` changed in the local deployment. No default change for other installations. Same GGUF, profile, 2048 MiB reserve, swaps, KV, vision and serving policy.
- Guarded activation → actual rollback to the previous config and inactive unit → reactivation. Verified the live worker's executable and flag, authenticated model access and unauthenticated rejection, plus two live lookup/switch/tool-return smokes. Each last turn reused **2858** rows and read **124** fresh before returning `cobalt-73`. Unit running on **127.0.0.1:8080**; its pre-existing boot enablement was not changed. Rollout guard minimum sampled free VRAM **1854 MiB**, no stop reason.
- Previous worker `strata-poly-0db4d974` retained. Private config backup beside the installed config: `before-mixed-w1-afc2c6e9.json.bak` (mode 0600). On this host `python "$RUN/install_release.py" afc2c6e9 rollback` restores the prior config and original unit state; no key or private traffic is in Git. After all experiment writers stopped, ran `~/.local/bin/polystrata-dedupe mixed-w1-20261128` without sudo.
- No further candidate from this campaign meets the rollout gate. To reopen host scheduling, first show a recoverable helper wake or run-queue delay **on CPU-limited visits**, separated from the HIP callback and actual DRAM reads. To reopen placement/staging, show equal-budget avoided critical-path time and preserve the reference arithmetic across backend changes. The measured Q5_1 bound and the unrestricted fusion, scheduler and staging reversals above are reasons not to repeat their leaf screens alone.
