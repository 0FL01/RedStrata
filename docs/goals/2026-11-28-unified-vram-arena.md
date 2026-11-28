# Inkling-2-Mini: unified VRAM arena and phase-aware expert residency

Status: active. [User request](unified-arena/request.md) · [initial plan](unified-arena/initial-plan.md) · [previous baseline](2026-11-28-native-mixed-w1.md).

| Requested outcome | Acceptance and primary evidence | State |
|---|---|---|
| R1. Current allocations, phase lifetimes, upstream and history | Reconciled RX 6700 XT footprint, execution paths and previous lending costs | Verified below |
| R2. Reduce CPU-limited decode on Ablit49 | Paired E2E decode and CPU critical-path evidence at comparable physical budget; check same-placement parity separately from changed placement, prefill/TTFT and real tool continuations | Verified for the two load-time flags |
| R3. Roll out successful changes | Rebuild, commit, push and deploy only a repeatable E2E win; verify serving and rollback, reprofile | Pending qualification |

Scope: Inkling `src/poly/` on HIP RDNA2, matched GGUF and session settings; no Qwen, model conversion or new serving protocol. Private inputs, binaries and logs live in `~/.cache/opencode-tmp/opencode/polystrata-runs/unified-arena-20261128/`. Work on the smallest unresolved measurement and replan when it changes the case for deployment. A CPU lifetime simulation is not a HIP dependency test. More placements can change arithmetic; do not report changed trajectories as bit-exact.

## Where the 12 GiB goes

RX 6700 XT (gfx1031), eight threads of a Ryzen 7 5700X, ROCm 7.13, unmodified Ablit49, Q8 KV, compact SWA, 200,000 maximum context, 2048 prompt batch and 2048 MiB reserve. Baseline `662170fe` / installed `afc2c6e9`. The model visits 24 physical layers 48 times per token. Its 3072 expert bodies have four slot sizes: 4,313,376, 4,479,264, 4,976,928 and 5,143,248 bytes. A slot includes padding and is an integral number of blocks of each projection type. Do not divide bytes by a single average slot size to report a measured slot count.

| Baseline at READY, 4900 MiB expert + charged KV cap | Requested / mapped MiB | Lifetime and evidence |
|---|---:|---|
| Dense weights / recurrent state / fixed SWA | 1142.69 / 3.66 / 85.00 | All phases. SWA and global KV belong to the conversation; the three visits through a physical layer cannot share recurrent state. |
| Model scratch | 1033.06 | Includes a 934.46 MiB FP32 slab, expert and dense quantized rows and tables. `fbuf` counts then binds, rounding slices to 256 bytes. |
| Expert staging | 627.75 | Fixed allocation on HIP. Uploaded weights for prompt MMQ, checkpoint packs, **not** a second copy of resident weights for ordinary W1. |
| Global KV mappings / expert mappings | 68 / 4832 | 32 / 76 maps respectively. Reserved virtual addresses for a 200K context are not resident VRAM. On growth, `cover` may reclaim the tail of the expert arena. |
| Per-process DRM resident VRAM | 7977 | Includes runtime/driver and rounding; excludes other desktop processes and the unspent free-memory reserve. Read `/proc/<worker>/fdinfo` after READY, not the profiler's PID. |

Host `hipMalloc` calls in this census took ~0.59 ms in total, not including first touch. KV and expert map calls took 4.39 and 3.33 ms. This is load-time evidence, not a justification for remapping on every tool return. Actual routed work in a deterministic `--cpu-share 0 --stage-ahead 0` trace:

| Fresh MMQ rows per visit | Expert rows over 48 visits | Rows in permanent slots | Useful staged payload total / largest round |
|---:|---:|---:|---:|
| 2047 (2K prompt, final predictor separate) | 786,048 | 515,624 | 15.406 GiB / 465.91 MiB |
| 95 (short continuation) | 36,480 | 25,862 | 9.468 GiB / 324.63 MiB |

`prof-4900` counts actual `stage()` payload and routed rows, not bus transactions or DRAM counters. In this trace each MMQ expert row writes 2304 FP32 gate/up values, 1152 activated values and 2304 down values: 360 MiB of logical writes at 2048×8 rows, 16.70 MiB at 95×8, per visit without CPU sharing. GU and activated rows feed subsequent kernels; down rows survive to the weighted sum. Serial W1 uses neither the batch GU/HX/DX nor prompt staging: a visit has eight selected experts and at most eight 2304-wide GPU down rows (72 KiB), plus the separate mapped CPU sum. Attention writes 3072 Q, 1024 K and 1024 V floats per active row before attention; plain, flash and chunked W1 do not all consume the same score buffers. These are useful extents, not physical traffic. The follower may still upload weights during W1.

## Design and alternatives

- The new scratch arena keeps the maximum, not the sum, of three views: attention/head/control plus dense quantization, routed MMQ, and routed MMVQ. `st_` orders last consumer before overwrite. Keep the convolution halo, residual, normalized expert input, CPU/GPU join output, depth banks and persistent KV separate. The CPU pool can submit the GPU branch but joins before the next visit. `up_` and `swap_st_` transfer **weights**, not these activations. No new HIP calls on phase changes. Preserve the old layout with the opt-in off.
- Right-size the **initial** stage from the ranked resident prefix which fits even when charging a full stage and a mapping grain. Reserve space for packed state and at least one expert. Allocate once, re-query free VRAM, then place permanent slots in layer order as before. `plan_ahead` and `moe_rows` already support multiple rounds if later KV growth or swaps enlarge the complement. No new `shrink_cache`/`grow_cache` at prefill→decode. Explicit stage sizes keep their old meaning.
- Why not simply impose a much smaller stage? At comparable combined budget, stock staging 627.75/320/160 MiB gave 1087/1156/1192 slots. With production prefill scheduling, one 4K first-token screen took 4592/4604/4889 ms, 2K took 1959/2034/2284; the 97-fresh return took 627/586/597. More slots did not buy back the extra cold rounds. On single-card HIP, looped Inkling bypasses `widen_stage()` in `read()`: the earlier lending/refill penalty is **not** paid on each stock append. Explicit shrinking reorders/trades the tail and growing has to reload real weights. Keep KV growth separate from phase changes.
- [Strata `4560d037`](https://github.com/Niko1221/Strata/tree/4560d03793482ef367294cfbd86a4df8d5679e72/engine/src/inkling2) still uses HIP ready/done events around prefill double buffers and a separate decode ring. Its HIP promotion policy waits deterministically; its CUDA tier invalidates, copies and publishes within size classes. Neither proves same-body reuse on this GGUF. Here cached MMQ can already run `[gate|up|down|padding]` at `L.slot_bytes` stride, while `stage()` writes GU and down planes. Changing a pointer alone does not convert the layout.
- Trace replay of 528 observed visits on Ablit49 (see `stage/{replay.py,replay.json,REPORT.md}`): reuse in 127 fixed canonical slots at the **old 627.75 MiB budget**, invalidate slots overlapped by state packing, keep resident/CPU choices fixed. Estimated H2D over 64/128/256/512/1024 appends: 23.129 → 19.503 GiB (−15.7%); per append −20.0/23.5/15.9/13.8/12.4%. Only 100.1 of 1608.9 MiB of subsequently admitted resident payload was already staged. Wide batches need 8.12–8.50 GiB beyond the existing permanent set to eliminate all repeated copies in the sample. Variable-size packing needed up to 510 MiB of compaction; 2.366 of 2.486 s of DMA already overlapped compute on an earlier 8K trace. Do not equate saved bytes with latency, or extrapolate this simulation to a smaller fitted pool.

## Equal-budget result

Release `strata-poly`, no profiler. Independent writable copies of the same expert profile. ABBA: installed vs `STRATA_INKLING_SCRATCH_ALIAS=1 STRATA_INKLING_FIT_STAGE=1`. Benchmark **only**: `STRATA_INKLING_EXPERT_KV_MIB=4900` vs `5460`, so the second arm may spend the freed space. No draft/lookup, window 1, 64 swaps; prefetch, stage-ahead and CPU prefill sharing off for repeatability. Do not use these diagnostic caps as a service setting.

The new 2048-row scratch views need **453,021,696 instead of 866,216,448 bytes** (−394.05 MiB). With placement held at 1087 slots, the stage shrank from 627.75 to 475.72 MiB and READY DRM fell **8168588 → 7603352 KiB (−552 MiB)**. Reinvested, the stage was 461.00 MiB, READY averaged **7977 → 7971 MiB**, and slots went from **1087 → 1213 (+126)**. The 64K restore consumes KV and reduces slots in both arms; these are not 1213 permanent slots at every context.

| Served greedy request, 160 gaps/run | Mean wire ms/step, old → new | tok/s, old → new | Throughput gain | Mean TTFT ms, old → new | First different ID, zero-based |
|---|---:|---:|---:|---:|---:|
| 65,536 restored + 129 fresh | 31.95 → 29.95 | 31.30 → 33.38 | +6.67% | 1198 → 1153 | 50 |
| 4096 source-review slice | 34.10 → 32.90 | 29.32 → 30.39 | +3.65% | 5574 → 5511 | 12 |
| 2048 coding-history slice | 27.64 → 26.67 | 36.18 → 37.49 | +3.64% | 2647 → 2607 | 97 |
| Same history + tool-like suffix, 97 fresh | 26.11 → 24.64 | 38.30 → 40.59 | +5.98% | 841 → 783 | 100 |

Each arm repeated its own IDs. These are free-running sequences, **not** placement-neutral math. At identical frozen placement, 3168 route signatures (ordered picks, FP32 weights, slot offsets and masks), 52,815,312 bytes of logits, 129,093,352 SAVE bytes, and all 66 greedy IDs over the history and restored continuation were identical; logits SHA-256 `670a69fb026f1c65c1fd5ae1411f9a3f3ef36706f143ce77e84a2851e8001551`. Moving an expert between the CPU ggml and GPU Q8 activation/dot/sum paths intentionally changes rounding. No kernel or GGUF arithmetic changed in the two selected flags.

**Reprofile on a fixed token trajectory.** Use `--follow` with the earlier independently recorded 193 IDs so a faster answer cannot change the subsequent input tokens. Separate `rocprofv3` kernel trace and monotonic CPU GU/down completion receipts at 2K: over 9216 decode visits, zero/one/multiple CPU misses went **3100/2408/3708 → 3773/2465/2978**. CPU expert rows **13,705 → 11,278 (−17.7%)**. Sum per token of positive CPU finish minus last resident expert kernel end (router end when all miss) **5.333 → 4.195 ms (−21.3%)**; median 3.887 → 2.874. This is the exposed branch on a diagnostic run, not all host work or a throughput timing. The earlier 6.25 ms sample had a different placement/length.

On the uninstrumented forced 2K/4K/8K trajectories, the two stock runs measured **39.96–39.98 / 35.69–36.78 / 37.78–38.32 tok/s**; the two fitted-arena runs **41.26–41.75 / 38.46–38.74 / 40.86–40.91**. A separate *single-request* shadow prototype put follower admissions into unused stage bytes without evicting a permanent expert; no extra H2D just to fill a loan. Another 102–103 slots, **43.02–43.32 / 40.02–40.20 / 42.34–42.36 tok/s**. It forbids MMQ/checkpoints/resize with a live lease. A single-request win does not qualify that prototype for service.

## What the agent actually finishes

Private authenticated loopback servers, real tools, production settings including **adaptive** prefill and lookup, no experimental VRAM cap. Independent profiles/slot stores. The old worker started with **1268/1269** resident experts; the candidate **1403/1403**. Both candidates fitted a 431.89 MiB stage. No change to model, prompt batch or context. Prefill and the model's variable number of generated tokens dominate the full transaction.

| Agent, two stock / two candidate runs | Stock | Scratch alias + fitted stage |
|---|---|---|
| 34,359 cold lookup → unrelated request → parked tool return (time to correct) | 45.377 / 46.497 s | 46.175 / 46.123 s |
| Actual 36,011-token return | 34,358 reused, 1653 read in 3136 / 3103 ms | Same reuse; 3086 / 3065 ms |
| C++ debug: read log and source, grade fix | 2/2; 8.24 / 6.23 s | 2/2; 5.78 / 6.55 s |
| DevOps debug: read status and config, grade fix | 2/2; 7.03 / 7.05 s | 2/2; 5.78 / 5.62 s |
| Multi-turn billing: read source/contract, test expression, grade | 0/2, 1105 tokens each, ~25 s to failure | 1/2; one 1700-token failure (39.74 s), one 1153-token solution (27.57 s) |

All HTTP runs dispatched the expected `lookup_card` and returned `cobalt-73`. The intervening answer varied from 70 to 121 tokens. **No demonstrated improvement in time to correct for this whole prefill-heavy transaction**, and two repair trials cannot establish a quality rate. The debug/repair cases use `tools/inkling_weights/tideglass_quality.py`'s task and grader, seed 42 and low reasoning. A long failure is not a solved task. The rollout decision is for the repeated wire decode and CPU join improvement, not a universal agent throughput gain.
