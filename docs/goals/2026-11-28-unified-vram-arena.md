# Inkling-2-Mini: unified VRAM arena and phase-aware expert residency

Status: complete. Production worker: `0c929bae`. [User request](unified-arena/request.md) · [initial plan](unified-arena/initial-plan.md) · [previous baseline](2026-11-28-native-mixed-w1.md).

| Requested outcome | Acceptance and primary evidence | State |
|---|---|---|
| R1. Current allocations, phase lifetimes, upstream and history | Reconciled RX 6700 XT footprint, execution paths and previous lending costs | Verified below |
| R2. Reduce CPU-limited decode on Ablit49 | Paired E2E decode and CPU critical-path evidence at comparable physical budget; check same-placement parity separately from changed placement, prefill/TTFT and real tool continuations | Verified for the load-time arena and the serial decode lease |
| R3. Roll out successful changes | Rebuild, commit, push and deploy only a repeatable E2E win; verify serving and rollback, reprofile | Verified for `a2e5506a` and `0c929bae` |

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

The new 2048-row scratch views need **453,021,696 instead of 866,216,448 bytes** (−394.05 MiB). With placement held at 1087 slots, the stage shrank from 627.75 to 475.72 MiB and READY DRM fell **8168588 → 7603352 KiB (−552 MiB)**. Reinvested, the stage was 461.00 MiB, READY averaged **7977 → 7971 MiB**, and slots went from **1087 → 1213 (+126)**. Worker DRM after the 64K return averaged 7994 → 8003 MiB, after the following 4K/2K/append 8026 → 8019 MiB. These are snapshots, not a peak sampler. The 64K restore consumes KV and reduces slots in both arms; these are not 1213 permanent slots at every context.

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

## First rollout and post-rollout screens

`a2e5506a` pushed to `origin/main`. Versioned production Release worker SHA-256 `3da7e9f7932682eb0d5958f5f0d41dbb5ed8b2a9b924e6bcdf45e71cda8be782`. Changed only the executable and the two opt-ins in the host config. Guarded activation → actual rollback to `afc2c6e9` and the original inactive unit state → reactivation. Checked worker executable, its environment, authenticated requests and rejection without a key, `127.0.0.1:8080`, and two live lookup/switch/return answers (2858 reused, 124 read, correct code). Lowest sampled free VRAM 2000 MiB. The private `before-unified-arena-a2e5506a.json.bak` beside the config has mode 0600. `python "$RUN/install_release.py" a2e5506a rollback` restores the original config and unit state; the old binary remains installed.

- **Arithmetic:** on the 193 identical forced 2K tokens, changed placement changed argmax twice (indices 95 and 96); the new winning IDs ranked 2nd and 10th under the old logits. Placement drift is not necessarily a tie between two neighboring logits. Enforcing a fixed final addition order would not by itself reconcile different input quantization, per-expert products and routing at later visits.
- **Why prioritize multi-miss visits?** In the fitted 2K trace, one-miss visits exposed 0.149 of 4.195 ms/token; two or more misses exposed 4.046. Doubling the follower recency credit for experts in multi-miss W1 visits was not a general win. Forced 4K improved (stock 37.97/38.81 vs 39.18/39.15 tok/s), but forced 2K lost (41.82/42.16 vs 41.37/41.83); trades rose 1069 → 1340 and 958 → 1261. Do not increase churn merely because the current visit was expensive.
- **Keeping just displaced victims:** a CPU replay reproduced all 74,112 observed W1 membership bits including the prompt tail. A simulated FIFO of the last victims using the same 461 MiB stage would recover only 690 of 11,278 CPU rows, 184 on already cheap one-miss visits. Even unlimited storage of all earlier victims could recover only 4521. This is a bound on this *specific* policy/input, not a limit on admission of new experts. It does not charge D2D copies and events.
- **Single-turn vs multi-turn leases:** a second HIP prototype drained the follower and consumers, unpublished all temporary owners and invalidated the stage before prompt, checkpoint or cache resize. No mass host refill. Immediate admission improved 4K decode (32.92/33.10 → 31.88/31.33 ms/step) but raised next append TTFT (784/782 → 800/795 ms); an already-hot short history went from 22.02/21.96 to 22.38/22.90 ms/step. One live 34K transaction took 46.039 s, and all three graded calls solved once (including billing in 12.27 s). Neither one solved repair nor single-request speed makes the restored cost disappear.
- **Real canonical MMQ:** kept backend assignments fixed (`--expert-swaps 0`, frozen, default-size CPU share, 5460 cap). First used a zero guard between the native GU and down packets and a second guard after down. Stock affine MMQ uses sorted slot addresses and empty bounds for holes, not one launch per expert. All 288 measured short visits executed the new path. Complete logits (102,429,696 bytes), SAVE (129,093,352 bytes) and greedy history/restore matched across stock, contiguous packets and retained packets. On the five 64–1024 appends, GPU submission counts translated to 39.605 → 36.699 GiB of weight H2D, 687 hits and 11,589 holes. TTFT means by size: **553/662/833/1096/1615 ms** stock; **579/692/869/1135/1632** contiguous without retention; **554/666/843/1109/1615** retained. Despite real avoided H2D, separate guard writes and empty channels consumed the saving. No rollout of this version.
- **Remove the per-expert guard writes:** used `[GU|down|tail]` and one masked tail clear per visit on the 2304-wide input. At frozen placement the five first-token times improved by 16–30 ms. Direct DMA from nonregistered GGUF spans failed with `invalid argument` on moving placement. Retested using the existing two fenced pinned host buffers for these spans, with stock fallback when over a quarter of the selected weights were unregistered. In the moving, fixed-CPU-share comparison the logits and SAVE matched; just **91/288** measured visits used canonical packets. 145 hits; staged H2D **29.979 → 29.343 GiB**. With actual adaptive sharing and swaps the two stock 64/128/256/512/1024 TTFTs were **435/551/715/1005/1686** and **488/590/806/1075/1674** ms; retained packets **428/540/718/994/1687** and **514/536/718/1010/1686**. Only 128 improved in both nearest pairs. Wide TTFT did not improve. Keep normal MMQ staging: neither the CPU replay nor the frozen GPU screen predicted this result.

## Keeping the hot owners at handoff

Dropping the lease at a tool boundary also dropped experts just admitted while the answer was written. Waiting for 40 serial decode calls kept ordinary short turns on the stock path, but without a handoff the next restored answer still slowed from **26.04/26.54 to 27.64/27.53 ms/step**. Instead, drain the existing follower and compute stream, rank temporary and permanent owners within each equal-size class, and retain only the temporaries that would beat a permanent owner under the existing `2 × cold_recent + 2` rule. Copy those bodies directly on the card; invalidate the rest. The next MMQ or checkpoint owns the whole stage again. No new virtual mappings or host refill. The prototype moved 26–81 bodies (119–376 MB) at a boundary, not the whole arena. Bindings remain coordinator-owned: a follower cannot publish into an expired lease because it is joined **before** handoff.

Release screen against **the first deployed release**, same 5460 MiB cap, 160 wire gaps, repeated on/off/off/on. `return64`, `source4k`, `coding`, and `append96` are the same requests as above. `history` and `restored` are the subsequent 33-ID history and SAVE/RESTORE checks in the same worker, so they can inherit a different placement.

| Request | tok/s first release → handoff | Change | TTFT off / on, ms (both runs) | First ID difference |
|---|---:|---:|---|---:|
| 64K + 129 fresh | 33.42 → 33.70 | +0.83% | 1157,1157 / 1216,1146 | 68 |
| 4K | 30.41 → 32.11 | +5.60% | 5499,5501 / 5482,5480 | 45 |
| 2K | 37.48 → 40.17 | +7.20% | 2604,2608 / 2607,2604 | 96 |
| 97 fresh | 40.02 → 41.04 | +2.55% | 790,781 / 779,779 | 1 |
| History, 1 fresh | 45.26 → 45.13 | −0.28% | 47,43 / 48,43 | equal |
| Restored, 161 fresh | 38.70 → 38.03 | −1.74% | 899,900 / 900,893 | 5 |

All six ID streams repeated within each arm. Improving sustained W1 does **not** mean every short restored answer improves. Results and logits are from distinct tests; changing a placement is not a numerical parity claim. The largest cold TTFT difference (59 ms on one 64K restore) was absent on repeat.

The reprofile on the same forced 2K trajectory counted **3773/2465/2978 → 4181/2415/2620** zero/one/multiple-miss visits. CPU rows **11,278 → 10,022** (−11.1%); exposed CPU finish **4.242 → 3.700 ms/token** (−12.8%; median 2.971 → 2.568). The first release reproduced its previous ordered picks and placement masks on every visit. With handoff, the first changed visit was at decode step 39 (zero-based); the set of eight experts then differed on 3209/9216 visits overall, despite identical **input tokens**. This is why a fixed-route simulation cannot establish quality, or predict the exact number of misses. At 4K after the 64K restore the two workers occupied 8018.4 and 8018.5 MiB of DRM VRAM. No new weight space was allocated for these admissions.

On the uncapped production policy, 34K lookup/switch/return completed correctly four times: **45.562/46.226 → 46.394/46.148 s**. Same 34,358 reused + 1653 fresh; the return prefill took **3047/3082 → 3101/3089 ms**. Two C++ repairs solved in **7.68/7.05 → 6.44/6.86 s** and two DevOps repairs in **5.75/6.09 → 6.27/6.30 s**. Billing succeeded once per arm (34.65 → 22.42 s for the successful trials; 24.35 vs 34.25 s for the failures). No general improvement in agent success rate or time to correct. The point of the handoff is sustained serial decode; the number of tokens needed for an answer matters more on some tasks than the milliseconds per token.

**Direct three-way release comparison at actual service settings:** original → fitted stage + alias → fitted stage + alias + decode handoff → reverse order, no diagnostic budget or scheduling overrides. Two independent workers per column; restore was not mixed into these three requests. 160 wire gaps each. No lookup proposals in this sample, despite leaving the normal policy enabled.

| Request | Original tok/s | Fitted + alias tok/s | With handoff tok/s | Total throughput gain vs original |
|---|---:|---:|---:|---:|
| 4K source review | 40.96 | 41.07 | 41.89 | +2.27% |
| 2K coding history | 36.69 | **39.84** | 39.18 | +6.78% |
| 97 fresh tool-like suffix | 41.66 | 42.68 | 44.08 | +5.82% |

For those three requests respectively, mean original → handoff time to first token was **4240 → 4174 / 1954 → 1951 / 551 → 518 ms**. Time through completion of the 161-token answers was **8146 → 7994 / 6314 → 6035 / 4392 → 4148 ms**. All six uncapped workers used **8782 MiB** of process-resident VRAM at READY (rounded). Original / fitted / handoff initial expert counts **1269 / 1403 / 1403**. After the 4K turn, DRM read **8827 / 8806 / 8806 MiB**; after the append, **8760 / 8739 / 8739 MiB**. The extra permanent experts and the temporary lease did not require more physical VRAM here.

At 4K the last two versions generated **identical IDs for the whole answer in both trials**. At 2K the first difference was index 95; the original vs last at 4K differed at 7. Adaptive append IDs were not repeatable even within the original build (first difference 3; fitted 1; handoff 96). Do not multiply the fixed-budget gains to predict this result. Against the already fitted release the extra handoff gained 1.99% on 4K and 3.29% on the append but **lost 1.67% on 2K**. The deployment decision is based on repeated served decode and less exposed CPU at equal memory, not on a claim that every configuration or workload wins.

Private `audit-0` read back **every** temporary slot before unpublishing it and every promoted destination after D2D. Four handoffs contained 104/104/104/103 additional resident experts and promoted 26/53/81/59 respectively. Compared 2,937,903,984 bytes (gate, up and down against their own GGUF expert, then all slot tail bytes against zero). No mismatches. The release does not read these weights back or hash on the generation path.

**Second rollout:** `0c929bae` on `origin/main`; rebuilt HIP Release SHA-256 `ef0063a0a7c15246376087f72fd43837126d0e8d5d23d8ea5193a2cf4e5f11a1`, identical to the qualified worker. Kept the GGUF, KV, reserve, batch, lookup and earlier opt-ins; changed only the versioned executable and `STRATA_INKLING_DECODE_STAGE=1`. `guard-handoff-rollout`: activate → restore the active `a2e5506a` → reactivate. Each of the three live smokes dispatched the lookup and returned the correct code, 2858 reused / 124 fresh. Verified the service child executable and flags, authentication and loopback bind. Both binaries remain installed. Roll back this step with `python "$RUN/install_handoff.py" 0c929bae rollback`; the copy beside the config is `before-unified-arena-0c929bae.json.bak` (0600).

## Spending the unused tails of prompt buffers

With observed 2K routes held fixed, the follower replay predicted **9929 CPU rows** with a 461 MiB lease, **9691** at 569 MiB, and **9467** at 677 MiB. Actual 461 MiB execution above gave 10,022, not 9929. More space has diminishing returns even before counting the handoff or changing routes.

Tested this on the GPU without adding VRAM: ten disjoint `r_`, `fo_`, `xn_`, prelude, depth and bank slices held more canonical bodies during serial W1 after the fitted stage filled. Left 32 full rows untouched at the start of each slice; excluded aliased head/SWA scratch, drafts and speculative paths. `audit-1` observed **139–144 temporary experts vs 103–104**, using 156–169 MiB in the ten tails. All tested expert bytes and padding survived W1, including the weights copied back at handoff. But in two release runs vs the stage-only lease:

| Request | tok/s stage only → stage + prompt tails | Relative change |
|---|---:|---:|
| 64K return / 4K source | 33.79 → 34.14 / 31.92 → 32.26 | +1.03% / +1.07% |
| 2K / 97 fresh | 40.36 → 39.57 / 40.84 → 40.50 | −1.94% / −0.82% |
| Subsequent short history / restored | 45.13 → 44.93 / 38.10 → 37.95 | −0.46% / −0.38% |

The 97-fresh append TTFT also rose 775/779 → 785/786 ms. First ID differences by table order: 68, 47, 99, 1, equal, 5. Each arm repeated its IDs. This was real reuse, not a failed allocation; it still did not pay across the workload. Leave the ten-slice allocator private.

## Removing a materialized prompt intermediate

Tested a second way to spend prompt memory which does **not** borrow anything during decode. Each MMQ SiTU output can overwrite its **own** gate value after it has read gate and up; the input and output must retain the original `2 × ff` row stride. Packing rows densely in the same array would clobber other workgroups' inputs. The half-sum guard and down quantizer already accept a leading dimension. Down outputs, route destinations and quantized weights do not move. This removes `hx_` as a separate full-batch slice, not the need to evaluate the activation.

With the 2048 batch, head view = 339,270,144 bytes, MMVQ = 67,534,848; MMQ fell **453,021,696 → 377,524,224** (−72 MiB). This reduction reached the physical allocator: at frozen 1213 slots READY DRM fell **8,162,056 → 8,088,328 KiB**. Across six append/receipt probes and a restore, all **128 IDs, 102,429,696 bytes of logits and 129,093,352 bytes of SAVE** matched. Under uncapped placement, **1403 → 1419** initial resident experts; this changes the arithmetic just as the first round of reinvestment did.

The uncapped adaptive release ABBA (against the deployed handoff, starting from the 64K restore) gave **35.27 → 35.62** tok/s on 64K, **34.25 → 34.91** on 4K, **41.80 → 41.24** on 2K, **42.64 → 45.04** on 97 fresh, **45.82 → 47.42** on short history, but **42.15 → 40.10** on the short restored continuation. The last regression was present in both pairs. TTFT for 64K rose from 904/914 to 917/1027 ms. First cross-arm ID differences were 22/6/96/26/equal/7. Apart from short history, even stock did not reproduce these adaptive IDs exactly on repeat. The 72 MiB memory measurement is reliable; free-running aggregate speed alone is not enough to justify changing service placement again. Even eliminating more routed workspace in this layout could release at most another **36.48 MiB** before the head becomes the largest live view.

Replayed the earlier 193 identical tokens, reinstating deterministic prefill and allowing the candidate to spend its 72 MiB (5460/5532 MiB caps). Stage-only → in-place rates, two runs each: **43.04/42.92 → 43.06/42.84** at 2K, **39.44/40.15 → 39.93/40.26** at 4K, **41.54/41.71 → 41.99/41.73** at 8K. No clear 2K gain; the 4K/8K effects were under 1% on average. More stringent than comparing VRAM or choosing the best free-running answer. Keep the shipped worker unchanged on these results.

Final uncapped agent check, control/candidate twice: C++ **1/2 → 2/2**, DevOps **2/2 → 2/2**, billing **1/2 → 1/2**. The successful billing run went from **14.77 s / 598 tokens to 36.30 s / 1584 tokens**. The failed runs took **24.10 vs 30.57 s**. This is neither a stable improvement in task time nor enough data to infer a quality rate. Keep the in-place prototype outside production: the small same-trajectory gains and freed VRAM did not overcome the measured short-restore regression.

## Evidence and remaining limit

The final handoff trace still exposes **3.700 ms/token**, of which **0.143 ms** is on visits with one CPU expert and **3.557 ms** on visits with at least two. In particular, 2/3/4 misses cost 0.886/0.891/0.766 ms per generated token summed over such visits. This favors eliminating groups of simultaneous misses, not just increasing overall hit rate. Any new policy has to beat the cost of trades and placement drift already measured here. For whole 34K agent transactions, cold prefill and the number of tokens the model writes remain separate limits; a faster serial step alone is not sufficient.

No one physical layer accounts for most of this wait: layers 7/12/0/6 (the largest four) account for 0.217/0.210/0.206/0.195 ms per token, **22.4% combined**, despite layer 0 being visited once and the other three being visited three times. A policy tuned to just a layer index or to one-miss rate would miss most of the measured branch.

How much does future knowledge matter? On the last 128 steps of that trace the actual follower missed **6706** expert rows. Given the permanent budget **plus** the whole 461 MiB stage, a static set ranked by observed uses per byte in the *preceding* 64 steps missed **15,675** on the holdout, even before paying to move weights. Ranking by uses on the *future holdout itself* missed only **2399**, but that set requires knowing the answer's future routes and differs from the seed placement by 2.71 GiB of bodies. `prior_holdout.py` keeps the observed router choices fixed. This illustrates the value of prediction, not a speed claim or a viable reason to refill on every turn.

Reproduction artifacts under the run directory named above: `releasebench.py`, `abba.sh`, `diag-final.sh` and `cpu_join.py` (physical budget, full-logit parity and join); `tasks.py` and `agent_probe.py` (graded tools and authenticated switch/return); `stage/replay.py`, `canonical.sh`, `deep-stage.sh` (canonical MMQ); `release-handoff.sh`, `service-screen.sh`, `hole-screen.sh` (later placement and byte audits). Compare `metrics.jsonl`, `ready.json`, `engine.log` and guard stop reasons. Inputs, profiles, complete logits, saves and host configs stay private.

**Closure:** the load-time arena and fitted stage, then the decode lease with hot handoff were built, pushed and installed separately. Other tested policies remain private. After the last `compact-screen.sh` / `last-screen.sh` probes, `guard-final-svc` verified the authenticated live lookup and parked return (2982 tokens, 2858 reused, 124 fresh). The active worker is `strata-poly-0c929bae` on `127.0.0.1:8080` with all three selected flags. Release/rollback guards finished without stops. `poly_hot_cache_test`, `conversation_memory_test` and `poly_inkling_swa_layout_test` passed; the GPU evidence here is from gfx1031, not all RDNA2 devices. After stopping the experiment writers, ran `polystrata-dedupe unified-arena-20261128` without sudo.
