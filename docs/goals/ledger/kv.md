# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## KV, state and memory capacity

### H-lossless-kv — cross-pass similarity did not yield useful exact capacity

- **Verdict:** rejected.
- **Conditions:** layout-1 full Q8 KV, five Tideglass mixed snapshots from 2K to 199,999 rows; exact codes and FP16 scale bits, including metadata/fallback.
- **Result:** **MICRO** exact sampled round-trips passed. **EST** best practical aggregate savings **2.63%→0.80%** with length, far below 20%; matched allocation model only **0.78% near-cap**. A claimed 96→40 MiB difference disappeared to **40→40 MiB** under equal arena grouping.
- **Why:** cross-pass entropy remained high; scales rarely matched; raw anchors and reference-chain/fallback costs consume the apparent similarity.
- **Revisit:** genuinely different redundancy or layout with full accounting. This screen did not build a GPU codec or disprove all future lossless representations.
- **Evidence:** [codec results](../arch-decode-recon/kv/README.md), [independent extraction/denominator review](../arch-decode-recon/review-kv.md).

### H-controller-hoist — immutable bank work has a small measured budget

- **Verdict:** partial.
- **Conditions:** serial fused controller path, immutable banks across each core pass; separate live depth, norms and gain/forget dependencies.
- **Result:** source analysis identifies hoistable bank RMS/query/message work. **TRACE** full controller-input dispatch **0.312/0.323 ms/token** at 2K/64K; even free removal gave **EST +0.86/+0.80%** on that traced wall. GPU hoist prototype/parity and E2E gain were not measured.
- **Why:** bank-only hoisting leaves current RMS and dependent rank/controller work; splitting adds launches. Separately reducing message rank and then adding it changes FP32 order.
- **Revisit:** enough measured bank-only cost or an exact producer fusion; do not use this bound to price deleting a whole core pass or changing loop semantics.
- **Evidence:** [dependency graph](../arch-decode-recon/loop/loop-dependency-graph.md), [cost/handoff](../arch-decode-recon/loop/README.md).

### H-compact-swa — reclaim duplicate storage without changing the operator

- **Verdict:** accepted.
- **Conditions:** exact Q8 compact SWA with per-visit ring `1023+t`, phase-preserving contiguous stage; borrowed scratch only after its last consumer; same backend placement for parity.
- **Result:** **E2E** fresh 64K resident saving ~**170 MiB**; near-cap IDs and full SAVE matched under fixed decisions; DSpark Q8 gate **111/111**, later FP16 **35/35**, sampled deployment pairs **1,955/1,955 IDs**. General speedup was not established.
- **Why:** one 1024 ring corrupts partial acceptance at width≥2; tree phase must survive gathering. Freed VRAM can fund experts, but CPU→GPU reassignment changes logits even when greedy IDs agree.
- **Revisit:** qualify every new batch/verify/rollback geometry separately; distinguish byte-exact storage reclamation from changed-placement quality/performance.
- **Evidence:** [ring invariants and gates](../2026-11-25-exact-swa-memory-compaction.md), [production decision](../2026-11-25-adaptive-global-kv/production.md).

### H-phoenix-compact-swa — the same exact ring releases resident GTT

See also [Phoenix context-shrink qualification](../2026-12-02-rdna2-ports-phoenix.md#evidence): releasing 32 global KV planes on the 780M incurred 32 capped waits. Waiting once preserved refill count and warm-return SAVE bytes; the actual shrink turn's mean native TTFT fell **7.209 → 3.532 s**. This does not accelerate W1 token production. The same wait can land mid-response when a reasoning budget starts a second native GEN.

- **Verdict:** accept on the measured Phoenix W1 settings as a capacity win, not a throughput win.
- **Conditions:** Radeon 780M `gfx1103`, TheRock 7.13, GSQ-RCO-IQ3_S, dense Q8_0, batch 2048, no swaps, same `cf7071304157` ELF with packed signs and scoped H2.
- **Result:** **E2E** resident GTT **−170.00 MiB** after 4K and 64K GEN and at the sampled 64K H2 peak, no increase in experts. Fresh 4K/8K and restored 64K greedy IDs matched; fixed CPU-share canonical state, rollback and cross-layout SAVE also matched. W8 partial-keep/cancel tapes matched. **TRACE** 40 gather + 40 commit cost 5.27 ms per long append; both arms ran all eight prestaged H2 visits. No clear prefill/decode change.
- **Revisit:** use saved GTT headroom for UMA capacity policy, not as evidence to reserve additional VRAM or change expert placement blindly. Keep cold, restored and adaptive timing comparisons distinct.
- **Evidence:** [Phoenix P1](../rdna3-swa-hot-replay/experiments.md#p1-existing-worker-compaction-only).

### H-phoenix-packed-state — borrow existing stage; do not add pinned bounce

- **Verdict:** accept the existing packed pair on Phoenix (`STATE_PACK` + `DIRECT_STAGE`); reject the tested mapped bounce.
- **Conditions:** same gfx1103 release with compact SWA, Q8_0 and same placement; RESTORE then immediate canonical SAVE, separate untraced/trace runs. Both 4,127- and 63,488-row files round-tripped exactly.
- **Result:** **E2E** long RESTORE+SAVE **4.308→3.933 s**, SAVE **1.917→1.659 s**; one short restore stalled in storage/parse before any GPU transfer. Matching 64 greedy IDs and full continued SAVE. **TRACE** host copies cut to 69 from 2,273 restore / 2,320 save; D2D work and phase fences remain. **MICRO** a warm 68 MiB coherent mapped owner needs **2.09/2.07 ms** save/restore but adding the pageable owner's copy costs **28.32/13.18 ms**; allocation/mapping alone costs 65 ms.
- **Revisit:** ownership change only if it removes an existing allocation/copy and preserves L2/L3 reclaimability. Do not equate pageable `hipMemcpyAsync` with independent DMA overlap.
- **Evidence:** [Phoenix P2](../rdna3-swa-hot-replay/experiments.md#p2-save-and-restore-including-file-io).

### H-phoenix-hot-swa — keep agent sessions alive across side requests

- **Verdict:** accept for the measured short Phoenix workload; interval and deep-memory sizing still open.
- **Conditions:** gfx1103 same W1 200K-cap worker with P1/P2 flags; authenticated loopback 4K protocol pilot plus isolated actual OpenCode v2.2.5 (about 1K) and native exact replay. 4096 MiB parking, 2048 MiB L2, floor 3584 MiB, four slots, D256, eight checkpoints.
- **Result:** **E2E** 4K pilot eliminated **8,490 fresh prefill rows**, A-return TTFT **18.688→1.154 s** vs parking off; hot matched legacy reuse but wrote 0.43 MB vs 1,135 MB. That pilot failed the answer grade. A second bounded-effort hot fixture solved the task; actual OpenCode two-session return solved with **1,079 reused + 22 fresh**. Native full-tip, pinned branch and same-slot delta rollback compared exact conv/SWA and global bytes.
- **Revisit:** do not use visible reply lengths as exact native prefix lengths after tool JSON/hidden-reasoning canonicalization. The guarded 128K and near-198K HTTP cases solved, but A returned from 112,640 at 128K (19,689 fresh) vs 198,578 near cap (576 fresh). Check per-slot exact LCP and retained mark semantics; neither long case is an actual OpenCode client or a parking-off speed comparison.
- **Evidence:** [Phoenix P3](../rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

### H-phoenix-long-mark-reach — keep useful long-turn rollback boundaries

- **Verdict:** causal pin and fixed-share bounded prototype win; left off in production when R&D stopped on request.
- **Conditions:** hot D256, 4096 MiB total, 2048 MiB L2, four slots, eight coarse marks; tracked worker input/output IDs, real serving renderer and tool flow. No pressure proxy in this test.
- **Result:** **E2E** A return restored 53,248 despite LCP 66,101 in the actual parked slot. Full-tip capture at 66,794 pruned the eligible public prompt mark at 66,099 (7.49 MB incremental), leaving the newest continuation mark 66,165 too late. No full eviction at first return. 128K had a similar time gap, near-198K did not.
- **Single-pin result:** the same mark 66,099 restored; return went **13,497→721 fresh** and **87.7→9.39 s**; late edit saved another 12,851 reused IDs. Both 11/11, but adaptive greedy diverged at A.open output index 4 before the pin. Root rollback still missed.
- **Bounded prototype:** same 18 native input tapes and 1,281 emitted IDs; fresh −37,981, A.return 88.38→7.62 s and root rollback fresh 12,280→1. Peak anon −738 MiB and sampled writes 120.5→37.5 MB at 64K with the 2 GiB proxy. Both 11/11.
- **Release boundary:** the clean HIP build and host test passed; native SAVE/RESTORE and actual server setting A/B were stopped on request. No source/ELF replacement or config enablement. Keep quota and pressure trim unchanged; no larger logical budget needed for this miss.
- **Evidence:** [Phoenix P3](../rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

### H-phoenix-browser-pareto — budget live RAM without losing useful parked reuse

- **Verdict:** 8K short knee 1280/1024; selected mixed 4096/1536, six slots, floor 6144 deployed with guarded 8K replay.
- **Conditions:** rebuilt gfx1103 production ELF, host-only 2 GiB proxy, six slots, 6144 MiB admission floor, D256; four guarded single-pass 8K arms, all 11 grades passed.
- **Result:** **E2E** 1536/1024 and 4096/2048 both reused 64,328 IDs and wrote essentially nothing, with the same ~1209 MiB peak anon RSS. 4096/768 saved only ~22 MiB RSS at 8K but wrote 47 MB; 1024/768 dropped 1,804 B reuse and B TTFT rose 1.18→7.96 s. The floor did not bind. No claim about actual browser interactivity.
- **Follow-up:** 1280/1024 also matched 64,328 at 8K without spill. At 32K, 4096/1024 and 4096/2048 reused the same 229,785; 1024 cut peak worker anon by 332 MiB and had essentially equal TTFT but wrote 561.5 MB per 11-request fixture versus ~0 MB.
- **64K actual client:** 4096/1024 with the proxy reused 65,437 +22 fresh on A return, 6.70 s client wall, but wrote 2.53 GB for the task/title/return sequence. A lower L2 quota is not a hard cap on working set or total RSS.
- **32K midpoint:** 1536 L2 retained all 229,785, 11/11 and only 53,248 B of writes. Peak RSS stayed within 2 MiB of 2048, so the smaller cap limits growth but did not reclaim 512 MiB in that workload.
- **Live:** on→off→on verified same ELF and protected alias; final 8K passed 11/11 and B return 4094+17 in 1.304 s, total 64,328 reused. The live test does not remeasure physical proxy RAM.
- **Actual 128K client at 4096/1536 with alias and proxy:** return 130,983+22 in 9.62 s; peak worker anon 4098 MiB, min host available 8635 MiB and sampled writes 2.147 GB. Guard passed. Cold title independently read 130,369 fresh. No claim that 1536 caps total worker memory or eliminates deep spill.
- **Revisit:** compare faster warm returns and physical spill at deeper working sets with the current profile. 1–1.5 GiB total cannot cover the proved deep-session footprint. Retain scratch headroom rather than spending on experts; pressure floor is not a RAM reservation.
- **Evidence:** [Phoenix P3](../rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

### H-phoenix-inkling-prefix — pin multi-message system/tool prefixes

- **Verdict:** graded reuse win in both 32K pairs; exact gate not passed, opt-in and off in production.
- **Conditions:** release serving codec, Phoenix production Inkling tokenizer/template, same tools/system in A and B.
- **Result:** **E2E** `sys_at=2292` gained 4,584 B reusable rows across two requests at 32K; B.open TTFT 16.32→7.34 s and both arms passed 11/11. A-return reused the same 32,747 with TTFT 9.28→9.76 s. First greedy difference index 6 (189951→162519) on the same cold A.open IDs.
- **Fixed-share confirmation:** identical 17 native input tapes, same extra 4,584 reused rows, all grades pass. Cold A.open and the first ten native segments have exact emissions; first divergence at segment 10, output index 28 (150166→170289) on the same 33,990 input IDs.
- **Revisit:** isolate the first differing equal-input segment with saved-state and a baseline A/A before selecting a production change. Do not use the first-user fix to hide the independent recent A-tail gap or change the RAM policy on this evidence.
- **Evidence:** [Phoenix P3](../rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

### H-phoenix-scratch-alias — distinguish reclaimed bytes from additional slots

- **Verdict:** accept protected headroom; exact on the rebuilt ELF, deployed and measured in production.
- **Conditions:** same gfx1103 compact/packed worker, native 4K W1, diagnostic 7800 MiB expert+KV cap in both arms, 2614 resident + 458 UMA and `--cpu-share 0`.
- **Result:** **E2E** scratch payload −397.43 MiB and physical worker GTT **−402.00 MiB**, both at READY and after GEN. Compact+alias together saved **572.00 MiB** at fixed placement. All 64 greedy IDs and canonical SAVE matched. The 64K trace kept exact 32 IDs, full SAVE and all eight H2 prep/consumer pairs with alias. No supported timing gain.
- **Live:** reserve 3072→3474 protected all **402 MiB** at READY on the rebuilt worker, still 2670 resident +402 UMA. 4K native exact repeat and both live 11/11 grades, verified rollback. This is spare UMA capacity, not an extra expert budget.
- **Revisit:** `FUND_EXPERTS=0` with unchanged reserve let 135 experts consume almost all recovered GTT; adding funding loaded 58 more with no supported 4K speed gain. At 67K the geometry-correct +378 MiB kept both long states, greedy IDs and measured placement; at 200K geometry the +402 MiB protects headroom with no expert cost in the 4K trial. Do not copy the reserve increment to other geometries unmeasured.
- **Evidence:** [Phoenix P4](../rdna3-swa-hot-replay/experiments.md#p4-holding-and-spending-uma-headroom).

### H-phoenix-vmm-switch — same-address session banks

- **Verdict:** graph correctness at fixed VA proven on the leaf; reject using the recovered ~0.56 GiB to replace general hot parking.
- **Conditions:** gfx1103, two initialized HIP VMM handle banks, fenced readers, one captured graph over the stable VA, eight alternating swaps.
- **Result:** **leaf** 68 MiB/32 handles switched in a median 3.64 ms and 1,088 MiB/512 handles in 59.13 ms, every word verified. Unmapped retained handles still charged raw HIP free; release recovered both banks at once. No production lifecycle result.
- **Revisit:** use only for a small, bounded GPU-owned prefix/slot if a later trace shows the best existing host path still spends more on transfers than remap plus loss of available GTT. Larger parked state remains reclaimable L2/L3.
- **Evidence:** [Phoenix P4](../rdna3-swa-hot-replay/experiments.md#p4-holding-and-spending-uma-headroom).

### H-recent-only-kv — fast fixed windows failed real tool trajectories

- **Verdict:** rejected.
- **Conditions:** dense vs W8K/W32K global attention, actual tool tasks at 129K/197K, not only repeated mixed text.
- **Result:** **E2E** dense **6/6**, W8K **0/6** despite faster TG; W8K exhausted first-turn caps without a call. W32K variance task **8.30→12.93 s** even as TG improved. **TRACE** repeated text pages did not imply identical KV rows.
- **Why:** old attention mass mattered during tool arguments, and even current-only failures prevent attributing all damage solely to inaccessible archive facts. Less per-token work can cause longer reasoning or no useful action.
- **Revisit:** workload-specific approximation with real retrieval/agent gates; neither a top-1 match nor a physically smaller ring qualifies a general policy.
- **Evidence:** [long-context tasks](../2026-11-25-adaptive-global-kv/long-context-tasks.md), [physical backing vs scans](../2026-11-25-adaptive-global-kv/physical-table.md), [wall decomposition](../2026-11-25-adaptive-global-kv/wall-time.md).

### H-k256-selector — fewer reads can help near-cap but do not free KV

- **Verdict:** partial.
- **Conditions:** resident full-history Q8, P128/K256 query selection on eligible W1 visits; prompt predictors/prefill remain dense; individual near-cap pairs, not release qualification.
- **Result:** **E2E** 199K mixed **20.481→24.384 ID/s**, 129 equal IDs; current tool task **9.721→8.579 s**, 143 equal IDs. Index costs ~**48.8 MiB**, not a KV capacity saving. Later held-out reasoning could fail to finish despite higher TG; service left selector off.
- **Why:** selection reduces reads, not full backing. Stronger task/mass signals differ across query/head groups; fixed IDs do not establish logits/retrieval equivalence. Cold 64K pair had almost no cadence saving.
- **Revisit:** more independent near-cap tasks, cold/index-rebuild cost and whole-request qualification; do not extrapolate repeated mixed throughput to success rate.
- **Evidence:** [direct Q8 pairs](../2026-11-25-adaptive-global-kv/selector-near-cap.md), [cold pair](../2026-11-25-adaptive-global-kv/selector-cold.md), [deployment rejection](../2026-11-25-adaptive-global-kv/production.md).

### H-v4-global — capacity savings and reader speed have different signs

- **Verdict:** partial.
- **Conditions:** full-history V4-refit, Q8 K, Tideglass v2.1; fixed-placement reader vs reinvested expert budgets distinguished; K256 combo separate from dense V4.
- **Result:** **E2E/TRACE** near-199K backing saved **769.5 MiB**, but dense V4 global cost **10.667→13.259 ms/token** in one held-placement trace. Combo screens helped selected tasks; broader natural combo+H2 stayed 3/4 and lost a different case. Separately, cold **64K TTFT** was **76.95→152.43 s**, installed native control→K256 + V4 + funded SWA with the bounded mixed reader—not isolated V4 prefill time.
- **Why:** unpack/instruction cost can outweigh bandwidth savings; funded whole experts reduce CPU-late work, while a different trajectory can dominate total time. Affine lower operator error did not recover lost grades and cost capacity/RESTORE time.
- **Revisit:** a faster reader plus matched budget, cold prefill, warm tools and independent quality gates. Service retained dense global Q8, not the headline experimental combo rate.
- **Evidence:** [physical measurements](../2026-11-25-adaptive-global-kv/physical-table.md), [codec comparison](../2026-11-25-adaptive-global-kv/hybrid-kv.md), [production outcome](../2026-11-25-adaptive-global-kv/production.md).

### H-kv-quant-v3 — codec error and projected speed do not qualify quality

- **Verdict:** partial.
- **Conditions:** real 197K Tideglass KV captures, WHT/known-norm V and K codec screens, isolated RDNA2 readers; native seal/prefill/verifier not integrated.
- **Result:** **MICRO** 199K Q8 reader **1.338 ms**, LM6 **1.224**, LM4 **1.097**. **EST** V6 ~+4%, U4 ~+6–7% near-197K before integration; near-zero at 64K. **E2E** pooled controls **37/48**, V4 **14/24**, Fisher ~0.1: not established quality harm or safety. V6R remains a design, not a deployed codec.
- **Why:** K needed roughly one more bit than V; WHT reduced V tail error and known norm removed scales. Teacher-forced KL did not rank downstream task outcomes. Small cohorts cannot bound a ten-percentage-point pass-rate loss.
- **Revisit:** integrated native path and adequately powered free-running quality test (report estimated ~200 runs/arm), with same-day controls and storage-integrity checks.
- **Evidence:** [codec, quality, reader and integration sections](../2026-11-26-kv-quant-v3.md).

### H-hot-cache — full-tip parking removes recomputation, not decoder work

- **Verdict:** accepted.
- **Conditions:** Tideglass v3 dense Q8 + exact compact SWA; full committed tips, semantic anchors, delta checkpoints, RAM tier and spill headroom; same-placement exactness gates separated from natural service tests.
- **Result:** **E2E** 12-step suite TTFT sum **74.57→27.69 s**, hard suite **100.96→37.74 s**. Deep 197K return **3,780→1,023–1,106 ms** vs old spill, not 350×; **320–350×** compares with **357.5 s cold prefill**. Nine bounded GPU gates and full-state checks passed as specified in the source.
- **Why:** retain committed assistant tip and nearby rollback state, deduplicate shared prefixes/SWA, pack chunks that fit narrow stage and avoid eager spill. Emitted-but-unfed or rejected rows are not committed state.
- **Revisit:** measure actual L2 pressure and first post-decode SWA-save stall; lossy parking synergy remains EST and must not leak into the exact cache contract.
- **Evidence:** [state geometry, gates, suites and deployment](../2026-11-27-hot-session-cache-swa-replay.md), [current parking rules](../../INKLING2.md#conversation-parking).

### H-scratch-arena — spend disjoint lifetimes before lowering the stage blindly

- **Verdict:** accepted.
- **Conditions:** Ablit49, head/MMQ/MMVQ scratch alias and one-time fitted stage; equal physical-budget diagnostics separate from uncapped adaptive production. Four actual expert size classes, not one average slot.
- **Result:** **E2E** scratch **−394.05 MiB**, reinvested **1,087→1,213 slots**, READY DRM **7,977→7,971 MiB** in matched-budget tests. **TRACE** forced 2K CPU rows **13,705→11,278**, exposed finish **5.333→4.195 ms/token**. Frozen logits/routes/SAVE and 66 IDs matched; reinvestment changes arithmetic.
- **Why:** allocation uses the maximum of disjoint live views, not their sum; stage is sized once with safe fallback rounds. Simply shrinking stock stage **627.75→160 MiB** raised 2K TTFT **1,959→2,284 ms** despite more slots.
- **Revisit:** new lifetime/consumer changes need HIP dependency and state gates, not only CPU byte simulation. No phase remapping or repeated host refill was part of this selected design.
- **Evidence:** [design and equal-budget results](../2026-11-28-unified-vram-arena.md#equal-budget-result), [actual-agent limits](../2026-11-28-unified-vram-arena.md#what-the-agent-actually-finishes).

### H-decode-stage-lease — retain hot owners at the boundary, not the whole lease

- **Verdict:** accepted.
- **Conditions:** Ablit49 serial W1 lease after 40 decode rows, drained follower/compute before prompt/checkpoint/resize; rank/promote equal-size hot bodies via D2D using existing recency rule. No new physical weight space.
- **Result:** **TRACE** fitted→handoff CPU rows **11,278→10,022**, exposed finish **4.242→3.700 ms/token**, **3.557 ms** still on ≥2-CPU visits. **E2E** uncapped original→final gains **2.27/6.78/5.82%** on 4K/2K/97-fresh; vs already fitted, 2K **lost 1.67%**. No general time-to-correct improvement on full agent transactions.
- **Why:** dropping all temporary owners loses recently useful experts; hot D2D handoff avoids host refill. Follower must be joined before lease expiry. Fixed-route simulation cannot predict changed live routes/quality.
- **Revisit:** optimize co-miss groups without added churn; four worst physical layers explain only 22.4% of residual wait. Single-request gains do not qualify multi-turn lifecycle behavior.
- **Evidence:** [handoff design, service A/B and audits](../2026-11-28-unified-vram-arena.md#keeping-the-hot-owners-at-handoff), [residual limits](../2026-11-28-unified-vram-arena.md#evidence-and-remaining-limit).

### H-canonical-stage-retention — real avoided DMA did not repay native staging overhead

- **Verdict:** rejected.
- **Conditions:** Ablit49 MMQ canonical packet/retention prototypes, old stage budget and fixed-backend parity first, then moving/adaptive sharing. Not the accepted serial lease.
- **Result:** **SIM** predicted −15.7% H2D; **TRACE/E2E** real retained packets **39.605→36.699 GiB**, but no steady TTFT win. Removing guards and using fenced host buffers improved only append128 in both nearest adaptive pairs; wide TTFT did not improve.
- **Why:** guard/empty-channel and staging costs consumed saved copies; directly DMA'ing unregistered moving spans failed. A canonical expert body is not the native staged GU/down layout by pointer substitution.
- **Revisit:** enough exposed transfer savings under actual adaptive CPU share and registration, including conversion/guard costs. Do not extrapolate the old-budget simulation to the smaller fitted pool.
- **Evidence:** [design alternatives](../2026-11-28-unified-vram-arena.md#design-and-alternatives), [real canonical MMQ and follow-up](../2026-11-28-unified-vram-arena.md#first-rollout-and-post-rollout-screens).

### H-more-workspace-reuse — verified extra capacity still regressed short restores

- **Verdict:** rejected.
- **Conditions:** follow-ups to deployed Ablit49 stage lease: ten prompt-buffer tails; separately in-place SiTU with original row stride. Neither was deployed.
- **Result:** **E2E** tails admitted **139–144 vs 103–104** temporary experts but lost **1.94% 2K / 0.82% append**. In-place activation freed a measured **72 MiB**, exact frozen state/logits/IDs, yet short restored continuation **42.15→40.10 tok/s**; forced 4K/8K gains <1%, none clear at 2K.
- **Why:** additional capacity changes placement/trajectories; memory reduction does not establish net latency or quality. In-place SiTU must preserve `2×ff` row stride or clobber other workgroups' inputs.
- **Revisit:** materially different live-view or admission economics with same-trajectory controls and restore/agent gates; at most another **EST 36.48 MiB** remained before head scratch dominated that layout.
- **Evidence:** [prompt tails](../2026-11-28-unified-vram-arena.md#spending-the-unused-tails-of-prompt-buffers), [in-place activation and rejected rollout](../2026-11-28-unified-vram-arena.md#removing-a-materialized-prompt-intermediate).
