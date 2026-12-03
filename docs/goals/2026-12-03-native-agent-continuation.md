# Native agent continuation and decode acceleration on RDNA3

Status: active. Started 2026-12-03. [Operator request](native-agent-continuation/request.md).

## Finish line

Measure whether native execution reduces time to a correct agent result against **installed adaptive D2**, not against the original pre-UMA worker. On Phoenix only: GSQ-RCO-IQ3_S, gfx1103, growing dense Q8 KV, 200,000 configured context. Keep prompts, weights, client, and model policy intact. Report regressions and unsolved tasks; shorter failed answers do not count. Use unchanged OpenCode as a consumer. Native multi-session, draft models and the approximations excluded in the request are not candidate paths.

| Outcome (source) | Acceptance / primary evidence | State |
|---|---|---|
| R1 (P1) | Real warm appends over the specified 8–256 fresh-row grid at different depths. Price global attention, small-M MoE and dispatch; bit-check candidates against **their ordinary prefill** arithmetic; reprofile after changes. | In progress |
| R2 (P2) | On-device no-drafter W2/W3/W4 costs and suffix admission on request histories; distinguish sampled distribution, greedy parity and RNG. Compare useful committed work and wall time vs ordinary decode, or document the measured rejection. | Pending |
| R3 (P3) | Explain switched short-session miss with identical native tapes and threshold-only control. Evaluate public prompt ends, rollback reach, admission bytes/cost as well as saved prefill. | In progress |
| R4 (P4 and workflow) | Price remaining W1 visits and launch gaps; qualify winners on same model/GPU/input IDs and real graded tasks. Direct cumulative pair vs D2, p50/p90, TTFT, reasoning count, time to correct result, installed gfx1103 binary receipt or explicit non-promotion. | Pending |

## Initial plan (revisable)

1. Verify worker and prior results. Independently replay the short miss with the existing flag while tracing the P1.1 arithmetic and studying FlashInfer. Serialize hardware experiments with the common guard/lock.
2. Measure the installed D2 at threshold crossings, using actual prompt and committed-row counts. Prototype raw shared reads without changing global split boundaries, FP32 reductions, causal tails, packed attention output or scratch budget. Test geometry in a leaf, then in a full append; reject a leaf-only win.
3. Use the resulting visit breakdown and routing histogram to select GU/down, mixed per-expert grouping, dispatch or exact cache lifecycle. Compare policies on identical tapes; reprice W1 and run real reasoning, coding, debugging and tool/repair tasks. Preserve adaptive placement as a separate test from fixed arithmetic witnesses.
4. Price model-free verification with actual admissions and rejected rows, bounded cross-request consensus on completed responses, and a matched no-lookup worker. Reject guesses that are only attractive offline. Investigate remaining decode bottlenecks from the updated trace; don't repeat prior negatives without a changed premise.
5. Commit and push qualified changes to main, build and verify the deployed worker and compare the combined result directly to D2. Preserve artifacts and ledger decisions at each checkpoint. Continue until the finish line, not just the first win.

## Change envelope and handoff

Native Inkling runtime, attention, routed projections/dispatch, speculative verification, exact session/cache policy and Phoenix-only qualification/configuration. Temporary prototypes, raw tapes, states, traces and executables stay private in `phoenix-nxm:~/.cache/opencode-tmp/opencode/polystrata-runs/native-agent-continuation/`. No changes to client settings or helpers which shorten requests. Use `rdna2-rnd/scripts/run_guarded.py`; production can be stopped, then restored and verified.

**Current checkpoint:** ordinary shared attention qualified opt-in. Next price the now-dominant routed slots, the observed post-DONE trim, clean-build grades and direct cumulative E2E; no automatic enablement from a leaf. Price the model-free verifier separately after confirming its actual allocation and admissions. Start worker: `uma-0984ac4b2a83-gfx1103/strata-poly`, reserve 3474 MiB, cache 4096/1536 MiB and 200000 context. Baseline provenance and placement warning: [D2](2026-12-02-phoenix-native-uma.md).

## Installed D2: micro-prefill baseline

`sweep-d2-01`: one disk RESTORE per depth, followed by cumulative GEN requests using the tail of that real chat archive as new input; 1 output until the last turn (32 outputs). No forced CPU share. These are native worker times, not OpenCode client timings. All 45 requests confirmed the expected committed prefix and fresh count on DONE. Each column starts at its stated depth; the history grows by 537 rows before the last request. One sweep, not steady-state percentiles.

| Fresh IDs | 65,536 TTFT ms | 131,072 TTFT ms | 198,000 TTFT ms |
|---:|---:|---:|---:|
| 8 | 790 | 1151 | 1666 |
| 16 | 1119 | 1236 | 1424 |
| 17 | 1132 | 1338 | 1506 |
| 24 | 1442 | 1727 | 2036 |
| 26 | 1493 | 1845 | 2175 |
| 29 | 1620 | 2030 | 2376 |
| 31 | 1718 | 2110 | 2532 |
| 32 | 1735 | 2153 | 2628 |
| 33 | 1523 | 1565 | 1883 |
| 37 | 1410 | 1608 | 1834 |
| 42 | 1467 | 1634 | 1882 |
| 50 | 1647 | 1885 | 2236 |
| 64 | 1658 | 1949 | 2358 |
| 128 | 2261 | 2842 | 3220 |
| 256 | 3168 | 3978 | 6327 |

Last-turn decode gap p50/p90: **63.51/64.09, 78.12/78.91, 93.82/94.68 ms**. `main.cpp` keeps the final prompt token separate for logits. Thus fresh=32 still goes through M31 slot MMVQ, fused controllers and decode attention; fresh=33 takes M32 MMQ, wide controllers and Flash H2 before W1. A blanket threshold change changes arithmetic and placement, not just occupancy.

`trace-d2-01`: 65,536 restored, 17 fresh. [Per-visit breakdown](native-agent-continuation/visits.py) of the M16 phase: eight global attention visits including fold **236.26 ms**, 40 SWA **24.23**, routed slots/SiTU/sums **324.89**, projections **69.49**, other kernels **15.08**. Including terminal W1 and setup: **1061.2 ms** wire, device kernel/copy union **764.3 ms**. Six `hipHostRegister` calls summed to 142.05 ms, mostly inside one 145.9 ms idle interval; do not attribute every request's idle time to this first coverage update. The 33-fresh trace instead has 48 flash visits (184.84 ms) and 356 MMQ launches (471.92 ms) including dense projections. Eight subsequent decode intervals: 528.0 ms wall, 496.0 ms device union, 131.73 ms Q8 attention kernel sum; HIP event waits overlap the device, not 377 ms of removable host work.

## Shared attention screen

`leaf-run-02`: exact D2 source, stock ordinary M-row call as oracle, the **same** `q8_chunk(pos+M,512/M)` passed to each query tile. Compare the written split FP32 scratch, final FP32 and packed Q8_1; 0 differences at positions 31/8192/63488/131072/198000 and widths 2/3/4/7/8/16/24/31. Default 12 preferred chunks. HIP events including dispatch and fold, median of five interleaved samples, no flush (long backing exceeds cache). At pos=63,488 M16: stock **28.13 ms**, W2/W3/W4 (2 KV groups), W8/W16 (1 group), W4 (1 group) **18.28/21.89/18.17/17.52/20.54/17.55 ms**. At 198K M16: **88.95 → 59.62/74.76/60.74/59.43/71.06/58.56 ms**. W16 launches more waves per workgroup but doesn't buy more useful throughput; W2 also handles odd sizes with at most one stock tail row. No DDR traffic counter claim.

[FlashInfer `b3ebfaa`](https://github.com/flashinfer-ai/flashinfer/tree/b3ebfaa02b87d09064aadbd7327ad9ce665dcf94): `TwoStageHolisticPlan` in `include/flashinfer/attention/scheduler.cuh` separates packed-query tile selection from causal KV range scheduling; `persistent.cuh` stages a range for several queries. Use that separation, not the CUDA persistent CTA, MMA arithmetic or normalized LSE merge. The native kernel shares **raw** K/V codes and scales; leave the row's causal/relative tail, score/shuffle tree, split buffer offsets and single final sink/gate/quantization fold intact. The verifier chooses splits from each W1 span and is not the prefill oracle.

## Short cache miss

The cache measurements below use the original ELF, not the new attention kernels.

`cache/{A1,B1,B2,A2,live}`: [replay](native-agent-continuation/cache.py) of rows 4–7 from D2 `phoenix-uma-native/integrated-client-01/E/native-ids.jsonl`. Same prompts, marks, output budgets, adaptive ELF/argv, no teacher forcing in any selected leg. The 923-row request emits 60 but **commits 59**; the next two title segments interrupt before the 1,012-row continuation. Min 1024/982/982/1024: whole four-request cycle **22.181 / 18.094 / 17.998 / 22.163 s**, return TTFT **5.391 / 1.334 / 1.333 / 5.422 s**; B parked 982 in 149–151 ms, restored it, zero evictions, 114,069,504 logical bytes. No-switch control (1024) reached 982 with 1.355 s TTFT. This proves admission caused this miss, not that 982 is the best general cutoff. All four emitted the same antecedents; B's return first differed at generated ID 4 (150238→150409), same visible CHECK value but the fixed 38-token budget ended before its closing markers. No blanket quality or time-to-correct claim.

`cache-tip-01`: [disk-state control](native-agent-continuation/cache-tip.py). Prepare one 982-row disk SAVE, 109,974,880 bytes. RESTORE it into two new workers; one proceeds directly, one runs both intervening title requests and parks/restores. After 30 fresh rows and before feeding the output token, the entire 1,012-row SAVE is byte-identical (`d71ed978418218896c0ea06a5b9a81c08e0eda964a81f5cbf702b7cd3b9f202c`). No evidence that parking corrupted this state. Test real uncapped task completion rather than forcing identical generated length. The earlier [64K public-end result](rdna3-swa-hot-replay/experiments.md) was a different failure: a valid 66,099 mark pruned in favour of a later **ineligible** continuation mark, no eviction. Do not expect lower `park_min` to fix it.

## First integrated results

`attn-ab-01` was an unexposed control. Although KFD reports 24 SIMD / 2 per CU, `hipGetDeviceProperties` reports **6** multiprocessors (WGPs), not 12. The trace contained zero shared dispatches. Do not count those timings as a negative result for sharing.

`attn-ab-02`: corrected clean gfx1103 build, stock vs `STRATA_PHOENIX_MICRO_Q8=1`, off/on/on/off, same chronological inputs. Eight shared dispatches on the 65,536+17 trace. Global M16 attention including folds **236.26→166.79 ms** vs the D2 trace; SWA **24.23→24.28** and routed kernels **324.89→326.89 ms**. At 64K, mean wire TTFT for fresh=17/29/32 **1157→1064 / 1643→1484 / 1747→1592 ms**. At 198K, **1507→1268 / 2394→1920 / 2600→2110 ms**. Fresh=33 isn't eligible except across internal checkpoints that make smaller pieces. All six request outputs matched across all four legs at both depths, including 16 generated IDs after the last append. No W1 dispatch change; on the 198K last turn p50 93.3–93.5 ms, p90 93.5–94.3 ms. First 198K control fresh=8 included a large outlier; not used for a speed claim. With the nondefault **160** preferred chunks and fixed CPU share the full 64K multi-append/32-output canonical SAVE matched (`f225fd04…`). Attention unit target passed. Reproduce via [guard.sh](native-agent-continuation/guard.sh), `append.py DIR DEPTH --widths 8,17,24,29,32,33 --last-outputs 16 --bin ELF`.

`oc-16k-01`: actual unchanged OpenCode client fixture from `integrated-client-01`, stable project, identical automatic title configuration in both arms, 2 GiB background proxy. Original D2 vs rebuilt worker at min=768 but with the **unexposed** attention gate. Both completed the two real reads and return. First task **87.63→83.60 s** (different completions/number of turns); short tool task **21.62→17.46 s** (return 0→995 reused, 1025→30 fresh); parked return **4.24→4.26 s**. Do not attribute this to an attention change or combine it with subsequent pairs.

`w1-run-01`: same 12 Q8 splits/fold, one query, redistribute eight KV heads across workgroups of 8/4/2/1 waves. All tested partials/floats/packed bytes matched. Median of 15 HIP-event samples at 64K **1.889/1.922/1.899/1.927 ms**; 198K **5.379/5.358/5.374/5.426 ms**. At 8K every smaller workgroup lost. No credible W1 win; do not dispatch a new geometry. Timing uses resident synthetic data; this is not W1 end-to-end.

## Price the routed and host work

`moe-series-01/routes`: record actual GPU picks **after placement** in ordinary M16 and M25 evaluations on the restored 64K tape, split the cohorts into the runtime's 32-slot launches before looking for duplicates. Across 1,864 adjacent query-row pairs, **3.316** of the eight expert IDs overlapped on average (GPU-accessible picks only). Multiplicity 1/2/3/4/5/8 within each launch: **6290/2094/983/495/2/2** distinct groups. 311 picks ran on CPU in this capture; an aliased or missing weight is not free to move to a new backend. Keep the CPU assignment and the per-slot sum order untouched. Reuse joined gate/up operands only on supported IQ shapes and reuse IQ4_NL down bytes with the existing four-output-row geometry. Q2_0 and singleton-only chunks still have their independent readers. Do not equate group histogram with bytes fetched from DDR5.

`moe-series-01/{0,1,2,3,3-rev,0-rev}`: 65,536 restored, fixed CPU share; attention path unchanged (old WGP gate), down only / GU only / both vs stock. For the M31+1 request, prefill **1584.9 / 1519.8 / 1487.7 / 1435.6 / 1436.5 / 1573.5 ms** in run order. M28+1 both vs stock mean **1461.9→1327.2 ms**. All four emitted streams and the entire independent final SAVE were equal for all six (`f3b98591…`). This is not a new MMQ arithmetic for rare experts. At 32+ the stock MMQ activation layout, accumulator, and adaptive CPU route are different; the earlier [B4 counterfactual](2026-12-02-phoenix-native-uma.md) and [real-weight WMMA screens](rdna3-native-prefill/experiments.md) rule out treating cross-backend per-expert dispatch as a lossless relabeling. The final opt-in is narrower than the measuring overlay: M16–31 only; no speculative/W1 or wide-prompt changes.

`TRIM` diagnostics on the same worker: after returning DONE for these turns, `Engine::trim` selected **1,168** resident experts and took **180–305 ms**, almost all after sorting. The following request can already be waiting. This is not the measured in-generation `hipEventSynchronize` time. Check whether scanning selected file pages costs less than repeatedly advising their process mappings; do not remove real pressure relief or just move it outside the timer.

`combined-e2e-01/profile` confirms the shipping predicates actually run: eight shared global calls, 186 paired IQ gate/up launches and 174 grouped IQ4_NL down launches in the M16 phase. Kernel sum for the routed work **326.89→264.01 ms** against the attention-only trace, with global attention **166.79/167.22 ms**. The first 17-fresh request under tracing took **1.061 s** installed D2, **1.001 s** attention only, **0.946 s** combined (separate single traces, not clean latency). The two fixed-share native `current/fixed` arms tested 17/24/29/32 fresh, 32 outputs at the end, and matched their entire final SAVE (`b0277ab9…`). The final work still spends more on routed projections than attention at 64K/M16.

**Do not promote the package from these numbers.** `grades-ab-01` solved both short reasoning/coding fixtures in both arms. Billing repair solved both but task time **41.06→72.76 s**, generated IDs **720→1331**, reasoning IDs **444→1021**; first two turns have identical hashes/lengths and the third has 83 fresh IDs. At 128K, installed D2 solved both (**27.42/33.18 s**), candidate missed C++ in 73 IDs and solved DevOps in **36.47 s**. Both C++ first inputs were the same IDs, 42 fresh, ordinarily M41+1. The fast paths do not directly run for a wide batch of that shape. B4 / run-to-run placement is a candidate explanation, not established by this pair. Isolate same-ELF flag-off/on both orders, fixed producer arithmetic witness and cross-placement replay before deciding rollout. Do not mix the grade loss with a shorter successful turn.

**Donor cross-check, not measurements on D2:** [ik_llama `24152da`](https://github.com/ikawrakow/ik_llama.cpp/blob/24152da2357bbf849558d698f567f5c8616008e8/ggml/src/iqk/iqk_mul_mat.cpp#L953-L1034) maps rows per expert and can fuse CPU gate/up; [upstream llama.cpp `ff37ac7`](https://github.com/ggml-org/llama.cpp/blob/ff37ac728ed3f09440f090ae189f782d97297a6d/ggml/src/ggml-cuda/mmvq.cu#L254-L265) uses format-specific routed MMVQ batch caps, not measured D2 group multiplicities. [Strata `03bb4f4`](https://github.com/Niko1221/Strata/blob/03bb4f48bad58361bd44a3a5b360fa20ab0de6a8/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L14109-L14126) buckets experts across tree nodes; [rdna-boosts `d30530c`](https://github.com/stew675/llama-cpp-rdna-boosts/blob/d30530c6eb7d187a038b51689f47c31eb449c15e/archive/work/decode-host-overhead/RESOLUTION.md) measured a pinned-input ring, bounded removal scan and sampling prefilter on multi-R9700 MTP. Neither removes 780M W1 KV reads. The existing Q5_K vocabulary projection still consumes real GPU time; ID-only transfer alone can remove at most the small exposed result-handoff gap, not the head matvec.
