# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## Prefill and serial compute

### H-phoenix-small-f32 — restrict the RDNA2 microtile to measured Phoenix batches

- **Accepted, 780M:** `2304→24/32`, `4608→64`, rows 2047/2048, same FP32 FMA order. At 4K, 320 dispatches fell from 622 to 354 ms summed GPU time; 31,973,760 output words matched. Real-model [fresh and live HTTP qualification](../2026-12-02-rdna2-ports-phoenix.md#completion): +1.40%/+2.84% prefill at 4K/8K, −1.05% HTTP TTFT at 7750 input IDs. No evidence for shorter batches, other gfx11 devices or serial decode.

### H-gfx1103-q2-mmq — one missing down type disabled the whole batched expert layer

- **Verdict:** accepted opt-in, not exact to slot prefill.
- **Conditions:** Radeon 780M `gfx1103`, TheRock 7.13, Inkling-2-Mini GSQ-RCO IQ3_S, Q8_0 KV, 4,096 prompt IDs in two 2,048-row batches, 2,670 resident plus 402 UMA experts, no swaps, 128 greedy W1 IDs.
- **Result:** **E2E** final binary flag off/on **189.1 → 250.6 tok/s** prefill, **17.43 → 17.42** serial, CPU expert time rounded to **0.0 ms/token**. Off matched the installed 128 IDs. On was repeatable but first diverged at ID 40 (`68199 → 68120`). **TRACE** slot matvecs **6.03 s → 42 ms**, Q2_0 MMQ **122 ms**, combined other MMQ **8.46 → 8.78 s**, end-to-end GPU span **22.44 → 16.83 s**.
- **Why:** down `Q2_0` failed admission; all gate/up slot calls of three physical layers fell back with it. The pinned grouped kernel restores batch reuse for both products. `K=1152` needs two extra Q2_0 blocks (36 bytes) readable with finite scales; cached/staged weights provide the zero tail. MMQ uses a different activation layout and arithmetic; keep it opt-in.
- **Revisit:** use the measured P0 build as the new prefill control, separately checking narrow batches, staged placement, and long-context quality. Do not expect a W1 kernel gain from this change.
- **Evidence:** [RDNA3 Phase 2](../2026-12-01-rdna3-native-phase2.md#rd-handoff).

### H-gfx1103-mmq-skew — J64 pays for padding, not for uniform occupancy alone

- **Verdict:** accepted opt-in adaptive MMQ; rejected a blanket staged split and the tested raw-register down transplant.
- **Conditions:** Radeon 780M/12 CU, TheRock 7.13, GSQ-RCO IQ3_S, Q8_0 and P0 on, 4K with two 2048-row batches, 2670 resident experts.
- **Result:** **E2E** pilot auto/adaptive/fixed J64 **252.9/257.0/256.8 tok/s**, all 128 IDs match. Clean off/on **243.2/255.4** in a separate pair. Staged classes 32,64,96,128 and early prefetch/KCOPY were neutral to slower. Same-D4 TG4 register reuse **249.9** vs **252.9** despite leaf wins; exact 128 IDs.
- **Why:** resident loads span p10/p90 **11/281** and staged **10/299**. J64 lowers wasted token columns for skew but can reload weights and raise dispatch count. Q2_0 also changes I and workgroup between J64 and J112/128; a register count in isolation does not settle the policy.
- **Revisit:** use full-expert real distributions, adjacency and current tile costs before selecting I/J/K or splitting launches. With the tested register kernel, large mapped expert groups are 4–5× slower than GTT; do not generalize W1 mapped performance to MMQ.
- **Evidence:** [Phase 2 tile, placement and RCO experiments](../rdna3-phase2/experiments.md).

### H-gfx1103-prefill-h2 — packed halves beat both tested FP32 and WMMA attention paths

- **Verdict:** accepted precision opt-in; the tested gfx11 WMMA attention port did not qualify.
- **Conditions:** Radeon 780M, GSQ-RCO IQ3_S, Q8_0; final clean P0+adaptive off/on for H2, 2048 batch. Timings are fresh, not prefix cached.
- **Result:** **E2E** prefill **255.4 → 267.2** at 4K and **239.8 → 256.7 tok/s** at 8K, W1 rates unchanged within noise. Greedy changes at IDs 42 and 5 vs P0+adaptive. **TRACE** at 8K SWA **3.38 → 2.29 s**, global **2.81 → 1.81 s**. Existing H2 check passes (**worst 8.67e-4**, gate **1e-3**). First Q8_0 WMMA port **248.9** vs **251.5** stock at 4K and **1.92e-3** worst error on the 190K dominant key fixture. Lane/lean FP32 were not faster at 4K.
- **Revisit:** for a new WMMA design, demonstrate better Q8 dequant/layout, FP16 error at a dominant key and long-context gain on both attention kinds. Do not copy the gfx12 FP16 cache layout unchanged.
- **Evidence:** [Phase 2 attention experiments](../rdna3-phase2/experiments.md).

### H-gfx1103-iq4-lds-routing — fast narrow leaves do not dominate prompt time

- **Verdict:** no production win from the tested shared K64 IQ4_NL tile.
- **Conditions:** Phoenix Radeon 780M/12 CU, TheRock 7.13, GSQ-RCO-IQ3_S, production Q8_0 and batch 2048. Leaf replays used the installed GGUF bytes, seeded inputs and eight recorded routing distributions; E2E used the actual model and 2,670 resident plus 402 UMA experts.
- **Result:** **MICRO** staged captures 39/65 **4.090→1.556 / 4.831→2.126 ms**, bitwise float outputs. Medium resident shapes flat, K128 often slower. **E2E** ABBA 4K **271.0→271.5**, 8K **257.45→258.05 tok/s**; 32 IDs matched at each length. **TRACE** total IQ4_NL **1.834→1.742 s**; the untouched larger cached paths still took ~1.42 s. This is not a repeatable prompt improvement.
- **Why:** pinned MMQ already uses signed INT8 WMMA with K32 D4 scaling. Local staging changes weight/activation reuse, not matrix throughput per instruction; the largest leaf wins overstate savings on the actual staged launches. Tile-map time was only 1.4 ms, so optimizing it cannot recover the missing gain.
- **Revisit:** select a different mechanism for the large resident groups, or establish a real end-to-end benefit under equally fixed placement before porting the narrow specialization. Do not widen with a 48-byte decoded weight bank (2.67× IQ4_NL storage; recoding did not pay in the measured leaf).
- **Evidence:** [native prefill checkpoint](../2026-12-02-rdna3-native-prefill.md#checkpoint-history).

### H-gfx1103-prefill-far-wmma — the long global tail alone does not rescue the port

- **Verdict:** no production win from the tested layouts; retain H2.
- **Conditions:** same Phoenix/GSQ-RCO-IQ3_S/Q8_0, restored 63,488 + 2,048 fresh, batch 2048, W1, original packed-half H2. Eight global visits spent 6.908 s, 40 SWA visits 0.613 s in the control trace.
- **Result:** **E2E** pure far K16 WMMA with stock H2 tail **142.61→133.41 tok/s**, six-wave 32-key layout **147.57→124.66**; same 32 greedy IDs, not quality qualification. Exact chunk-major H2, 32-query workgroups and packed Q8 unpack showed no supported trace gain.
- **Why:** first port reached 256 VGPRs; second reduced that to 184 but used 34 KiB LDS plus extra barriers. Their far kernels alone took 7.234 and 8.731 s, before the unchanged-H2 relative tail. Chunking and dequant changes alone did not move the traced bottleneck.
- **Revisit:** substantially different K/V feeding or a low-resource score/PV split, with an isolated long-run leaf plus the restored model fixture. Do not rerun the same donor variants simply at a wider prefix.
- **Evidence:** [Phoenix restore screens](../rdna3-native-prefill/experiments.md#exact-and-native-wmma-global-attention).

### H-gfx1103-mmq-panel-feeding — lower pack cost and fewer barriers did not improve MMQ

- **Verdict:** reject paired K128 panels and indirect gate/up activation gather in the tested schedules.
- **Conditions:** Phoenix Radeon 780M/12 CU, TheRock 7.13, GSQ-RCO-IQ3_S, batch 2048, Q8_0 and W1, 2670 resident + 402 UMA experts; 32 IDs matched at 4K and 8K.
- **Result:** **E2E** paired panels **269.3→210.9** at 4K, indirect gather **268.7→240.5 tok/s**. **TRACE** respective MMQ totals **8.422→12.766 / 10.469 s**. Gather reduced quantization **566→347 ms**. Pure WMMA **14.48 TOP/s I8** / **13.01 TFLOP/s F16**, ~65 GiB/s contiguous device copy on the same host's low-power profile.
- **Why:** doubling panels adds LDS and changes scheduling; removing routed copies replaces contiguous panel reads with indirection. Neither result isolates instruction stalls from residency. The packed instruction peak is not total model throughput.
- **Revisit:** maintain contiguous activation feeds and test a different useful-compute mechanism; calibrate on warmed real-weight and routing captures, not first-call timing or pure matrix-issue throughput.
- **Evidence:** [MMQ feeding measurements](../rdna3-native-prefill/experiments.md#mmq-activation-feeding).

### H-gfx1103-batched-iq-signs — remove sign expansion without changing the matrix math

- **Verdict:** accept opt-in for the measured gfx1103 grouped gate/up geometry.
- **Conditions:** Phoenix 780M, TheRock 7.13, GSQ-RCO-IQ3_S, Q8_0 KV, reserve 3072 MiB, batch 2048, same 2670 resident + 402 UMA experts, no draft or swaps.
- **Result:** **E2E** clean A/B/B/A 4K **267.25→279.60**, 8K **256.40→265.85 tok/s**. Fresh 32K **221.5→227.0** (single pair), restored 63,488 + 2,048 **142.06→144.47** (ABBA). Exact IDs on all four workloads (32 at 32K, 128 elsewhere); decode and memory stayed within run spread. **TRACE** at 4K five types **4.162→3.611 s** with 360 calls; all MMQ **8.422→7.913 s**. Eight global H2 visits still cost **6.962 s** on restore.
- **Why:** pinned IQ2/IQ3 grid bytes never equal zero, so adding a packed one after a selected complement cannot carry. Both integer WMMA and the per-K16/K32 FP32 scales retain the original recurrence. The alternate kernels do not touch W1 slots.
- **Revisit:** largest remaining single MMQ family is IQ4_NL down (~1.87 s at 4K); see the separate packed-staging rejection. Only test another way to keep the WMMA fed if it removes work rather than deferring it.
- **Evidence:** [clean packed-sign qualification](../rdna3-native-prefill/experiments.md#packed-signs-for-batched-iq2iq3), [production rollout](../rdna3-native-prefill/experiments.md#production-qualification-and-rollout).

### H-gfx1103-iq4-packed-lds — delayed decode does not repay smaller LDS

- **Verdict:** reject this staging change on the tested routed shapes.
- **Conditions:** gfx1103, actual `blk.2.ffn_down_exps.weight` bytes, seeded D4 data, 20 captured shapes, nonidentity scatter; stock vs raw nibble staging vs same kernel with unused padding.
- **Result:** **MICRO** all float outputs bitwise equal. Three high-volume cached J64 samples slowed to **0.64–0.74×** stock; select larger-J shapes reached **1.06–1.09×**. Padding back to stock did not recover the J64 loss. Staged controls had warm-up drift; no engine rollout.
- **Why:** smaller LDS alone is insufficient; the replay does not isolate delayed nibble decode from compiler scheduling or residency.
- **Revisit:** require a cost deletion, not just moving unpack to the consuming wave; don't propagate this change to IQ3 based on the footprint alone.
- **Evidence:** [packed-IQ4_NL replay](../rdna3-native-prefill/experiments.md#packed-iq4_nl-lds-staging).

### H-gfx1103-h2-half-workspace — do not repeat dense far-KV conversion for every query block

- **Verdict:** accept batch-scoped two-plane staging as opt-in on the qualified dense 64K append; V-only is a smaller gain. Both fused scores-only WMMA layouts lose.
- **Conditions:** Phoenix 780M, GSQ-RCO-IQ3_S, dense Q8_0 H2, 63,488 restored + 2,048 new rows, packed routed signs in both arms. Same expert placement in a given pair.
- **Result:** **E2E** K+V staging **145.46→151.80 tok/s** (+4.36%, 264 MiB), V-only **147.61→150.16** (+1.73%, 132 MiB); 128 IDs match on each. **TRACE** whole global stage + consumer **7.095→6.246 s** and **6.833→6.593 s**, respectively. Scores-only WMMA **141.29→135.48 tok/s**, global **6.994→8.304 s** (256 VGPRs, 140 B scratch/thread). Moving Q into LDS removed private scratch but not the 256 VGPRs; global **6.881→9.899 s**, **141.46→118.01 tok/s**.
- **Why:** the transient half workspace removes redundant code/scale conversion and transposes V once. It leaves the score, online softmax, and ordered `fdot2` numerator alone. The comparison does not isolate cache layout from instruction reduction, nor prove what dominates the remaining H2 time.
- **Release:** H2 off/on on the same clean ELF **143.86→149.85 tok/s**, global **6.911→6.238 s** including prep, 128 identical IDs. Two shapes have bitwise output parity; workspace is released at the batch boundary.
- **Revisit:** global H2 still dominates restored append. Do not extrapolate this gain to short prompts, low free memory or other devices. Avoid persistent allocation past the eligible batch or approximate scores under this switch.
- **Evidence:** [far H2 workspace measurements](../rdna3-native-prefill/experiments.md#far-h2-workspace), [scoped release](../rdna3-native-prefill/experiments.md#scoped-h2-release-qualification).

### H-gfx1103-iq3s-serial — start with expert slots, not attention, at 4K

- **Verdict:** partial; traced priority, no new kernel gain measured.
- **Conditions:** Radeon 780M / TheRock 7.13, IQ3_S, bare W1 with 4K history; 32 logits-copy-anchored gaps.
- **Result:** **TRACE** 68.54 of 84.83 ms/token covered by kernels: routed-expert matvecs **27.60** (IQ4_NL slots **12.30**), other projections **23.96**, Q5_K head **5.87**, attention **4.08**. The uncovered gap is not a CPU-work measurement. **E2E** route-dual matched all 128 IDs but its **13.33 tok/s** did not beat W1 **13.36–13.46** in one comparison.
- **Revisit:** use actual IQ4_NL blocks and routed shapes for exact leaf parity, then check held-out W1 with fixed placement; profile longer history separately before ranking attention there.
- **Evidence:** [Radeon 780M decode trace and drafter pilot](../../RADEON_780M.md#inkling-serial-decode-trace-and-drafter-pilot).

### H-growing-kv — charge actual history before sacrificing expert residency

- **Verdict:** accepted.
- **Conditions:** initial UD-Q4_K_XL, 200K capacity, Q8 KV; final bundle also changed batch 32→512, MMQ and trained profile.
- **Result:** **E2E** cold 2K PP **30.9→248.4 tok/s**, forced short TG **14.37→21.98**; resident experts roughly **292→1,004**. These are bundle results, not the isolated effect of growing KV.
- **Why:** allocating whole 200K KV on a short sequence needlessly displaced expert weights; larger batched MMQ separately amortized work.
- **Revisit:** account for real KV growth, mapping grains and resulting slots at each length; short-context residency does not predict near-cap performance.
- **Evidence:** [final paired results](../2026-11-21-inkling2-rdna2-throughput.md#final-paired-results).

### H-flash-direct-stage — optimize attention and host weight delivery separately

- **Verdict:** accepted.
- **Conditions:** early UD-IQ4_XS, final flash + batch 2048 + registered direct staging vs batch 512 baseline; Q8 KV.
- **Result:** **E2E** cold PP **2.54× at 2K / 3.55× at 8K**, short TG **−2.9%**. **TRACE** baseline 8K attention was 24.8 of 34.4 summed GPU seconds; after flash, 1.31 of 1.74 GPU-idle seconds occurred between staging copies. Direct registration pinned about **8.2 GiB** of file cache and hurt the first tiny request.
- **Why:** `mmap→pinned` host copies, not DMA bandwidth alone, became exposed after attention accelerated. Compensation in the attention denominator mattered for dominant-key error.
- **Revisit:** separate first registration, cold/hot file cache and actual scheduling. No full-200K E2E qualification came from the early 8K series.
- **Evidence:** [prefill evidence and completion](../2026-11-21-inkling2-prefill-attention.md#checkpoint-history).

### H-prefill-pipeline — earlier upload paid more than a faster isolated activation

- **Verdict:** accepted.
- **Conditions:** UD-IQ4_XS, 22 Nov uncached prefill ABBA, independent profiles, warmup; final bundle vs `ab8507f1`, not one isolated patch.
- **Result:** **E2E** PP 2K/8K/16K/32K/64K **763.6→991.9 / 736.2→937.4 / 695.0→883.1 / 628.4→779.8 / 517.7→627.7 tok/s**; HTTP 8K TTFT **12.654→9.789 s**. **TRACE** early uploads changed 8K kernel/DMA overlap **8.4→2,106.6 ms** with similar work. Separate state trim/packing/first-touch gains apply to other request phases, not extra steady-state percentages.
- **Why:** upload before router submission hid delivery behind existing compute. Down-tail zero skipping, selective FP32 GEMM and exact OWNED16 flash provided smaller independent wins. A SiTU→D4 leaf **0.988→0.587 ms** instead caused **2.4–3.2% E2E loss** and was rejected.
- **Revisit:** actual overlap and host scheduling on new workloads. Checkpoint cadence made last-chunk rebalancing a no-op in 1,479,981 CPU cases; fewer kernels or smaller resource counts alone did not predict speed.
- **Evidence:** [final measured account](../2026-11-22-inkling2-prefill-e2e.md#final-measured-account), [mechanism and rejected experiments](../2026-11-22-inkling2-prefill-e2e.md#checkpoint-history).

### H-phoenix-nvfp4-mmq — grouped gate/up removes the Ablit49 fallback on the 780M

- **Verdict:** accept explicit `STRATA_RDNA3_NVFP4_MMQ=1` for the tested `gfx1103` joined shape; keep the default off. Do not read the IQ4_XS filename as the routed gate/up type.
- **Conditions:** Radeon 780M, Ryzen 7 7840HS, ROCm 10.2, low-power, exact Ablit49, dense Q8_0 KV, batch 2048, same initial expert counts. 44/48 visits use NVFP4 gate/up with IQ4_NL or Q5_1 down.
- **Evidence:** trace at 512: **12.640 s** expert slots (including **8.683 s** NVFP4) before grouped admission; none of batch 1024, reserve 3072 MiB or 12 threads recovered the loss. Clean Release 2K ABBA **36.2 / 277.2 / 278.9 / 37.0** tok/s. Off matches the previous binary; on repeats agree, first off/on difference at output 31. Real-weight D4/DS4 product oracle passed; same candidate completed cold **197,399 input IDs at 112.8 tok/s**, vision and tool return. No demonstrated W1 speedup.
- **Revisit:** use the post-change grouped-product/overlap trace, not the fallback trace. Do not assume equal short and near-limit throughput or identical outputs after changing dispatch. [Controls and qualification](../2026-12-04-ablit49-gfx1103.md).

### H-nvfp4-mmq-eligibility — restore the existing batched path before tuning kernels

- **Verdict:** accepted.
- **Conditions:** unmodified `Tideglass-OrcaRouter-Inkling-2-Mini-UD-IQ4_XS-Ablit49.gguf`, 28 Nov, same ELF off vs MMQ+lean+scale-bits; explicit→auto separately qualified.
- **Result:** **TRACE** `Mmq::fits()` rejected NVFP4 gate/up on **44/48 visits** without opt-in, despite compiled kernels. **E2E** 2K **141–142→1,094–1,098 tok/s**, 10,865 fresh **139–143→953–956**; 34K tool workflow **418.91→46.17 s** to correct. Explicit-on→auto matched **72 IDs and full STRSESS** at frozen placement.
- **Why:** automatic RDNA2 eligibility restored existing W4A8 MMQ, not a newly faster W1 kernel. Ablit49 down is IQ4_NL/Q5_1, not NVFP4. <32-row calls still fall back; registration and hot append scheduling remain separate costs.
- **Revisit:** inspect actual dispatch before new kernel work; adaptive small-batch launchers, disabling CPU share and lower thresholds did not qualify. Auto means env unset; explicit `STRATA_HIP_NVFP4_MMQ=0` still forces off.
- **Evidence:** [cause and restored baseline](../2026-11-28-native-nvfp4-mixed-prefill.md#production-cause-and-restored-baseline), [agent and rejected kernels](../2026-11-28-native-nvfp4-mixed-prefill.md#agent-result-via-the-loopback-api).

### H-initial-decode-bundle — launch, attention and misses were simultaneous limits

- **Verdict:** accepted.
- **Conditions:** early UD-IQ4_XS, flash/direct stage fixed; new decode path plus swaps 0→64 and reserve 3072→2048 MiB.
- **Result:** **E2E** forced short **21.76/21.97→38.47/38.36 tok/s**, 16K **18.02/17.45→31.81/30.65**. **MICRO/TRACE** mix **21.9→4.8 µs**, launches **2,703→1,830/token** in stage 1. On-path checks then used bounded top-1/probability tolerances, not today's full-bit contract.
- **Why:** register-resident reductions, split-key attention and a warmer expert set removed different bottlenecks. The final 1.76× cannot be credited to one kernel.
- **Revisit:** use a current model/baseline; early 190K attention leaf timings did not establish early 200K decode performance.
- **Evidence:** [final pair](../2026-11-21-inkling2-decode.md#final-pair), [checkpoint history](../2026-11-21-inkling2-decode.md#checkpoint-history).

### H-dense-grouping — fuse independent projections, not dependent outputs

- **Verdict:** accepted.
- **Conditions:** early IQ4_XS and later Bartowski Q4_0; shared-input projection segments preserve their dot/reduction semantics.
- **Result:** **E2E** early grouped projections/head median gains **4.8% short / 4.7% 16K**. Later Q4_0 four-row slots plus grouped dense direct final A/B **47.930→51.325** short, **37.206→38.140** restored 64K. These are different series, not additive gains.
- **Why:** fewer launches amortize small independent projections. Attention output `o` depends on attention; Tideglass front Q8 projections were already grouped, leaving only **EST +0.56%** even if singleton work and adjacent pauses disappeared for free in one trace.
- **Revisit:** only on an actually ungrouped compatible shape; do not infer new work from historical launch counts. Packed duplicate Q8 weights saved a leaf but cost ~540 MB and were rejected.
- **Evidence:** [early dense completion](../2026-11-21-inkling2-dense-decode.md#completion), [Q4_0 direct A/B](../2026-11-24-inkling2-q4-0-decode.md#direct-end-to-end-comparison), [Tideglass dense no-go](../arch-decode-recon/dense/README.md).

### H-edge-residency — account for once-visited edges, not only core frequency

- **Verdict:** accepted.
- **Conditions:** early IQ4_XS follower; 12 once-visited physical edge layers vs repeatedly visited core, ordinary live swaps.
- **Result:** **TRACE** edges caused ~80% of 3.1 ms/token CPU wait while core held ~1,200 of ~1,330 slots. **E2E** edge weight ×2 alone screened **39.07→40.15** short and **30.87→32.65** at 16K; PP **679.7→662.2** in that single-pass screen.
- **Why:** repeated core use biases ordinary recency toward already-resident layers; one more hit there can be cheaper than avoiding an edge co-miss.
- **Revisit:** remeasure with current model and memory budget. Later ×1/×4/×8 alternatives were not consistently better than ×2; this is not proof of an optimal static weighting.
- **Evidence:** [decode-stalls checkpoints](../2026-11-21-inkling2-decode-stalls.md#checkpoint-history), [historical policy reconstruction](../arch-decode-recon/historical-experiment-map.md).

### H-coalesced-attention — repair access layout before adding read-ahead

- **Verdict:** accepted.
- **Conditions:** early Q8_0 decode attention on gfx1031; FP16 remained on its old path.
- **Result:** **MICRO** cold full 16K **1.061→0.438 ms/visit**, 190K **6.733→2.197**. **E2E** one 16K series gained ~13% over its stage-1 baseline; final mixed patch set gained 14.2% short / 23% 16K but lost 3.1% PP. The 190K result was a leaf, not full-engine timing.
- **Why:** eight lanes per key replaced strided KV reads. V read-ahead alone improved some long shapes but worsened 200-key timing **0.043→0.061 ms**.
- **Revisit:** validate actual layout and key count. Later DPP/rolling leaves and raw-ring wins did not automatically improve the live staged engine.
- **Evidence:** [decode-stalls history and final account](../2026-11-21-inkling2-decode-stalls.md#checkpoint-history), [later H2 tests](../native-donor-recon/kernels.md).

### H-core-pinning — routing waits are not all removable host idle

- **Verdict:** rejected.
- **Conditions:** IQ4_XS short serial decode; pin two/four core layers, with CPU or device router; ordinary and matched 5,600 MiB arena series kept separate.
- **Result:** **E2E** no stable gain; matched-cap four-layer device path **33.55–33.76** vs ordinary **34.63–35.62 tok/s**. Core already held ~97–105 of 128 experts per chosen layer. **TRACE** a 4.46 ms router-event wait included preceding GPU work.
- **Why:** pinning consumed general cache slots to remove few misses; device routing did not remove the queued work before the event.
- **Revisit:** substantially different residency or a measured removable dependency, not merely a long host wait marker.
- **Evidence:** [three-way MoE test](../2026-11-21-dspark-decode-speed.md#the-three-way-moe-test).

### H-host-memory — warm operator speed is not the cold expert critical path

- **Verdict:** accepted.
- **Conditions:** early IQ4_XS file-cache experiments and later Q4_0 CPU expert tests on 5700X.
- **Result:** **E2E/TRACE** with ~0.7 GB of GGUF missing from cache, **37.7 tok/s / 8.3 ms CPU span** vs **46.7–47.3 / 4.1–4.2 ms** after reading it. **MICRO** later Q4_0 CPU payload **44.7 GB/s** vs checksum read **46.0 GB/s**. Paired/fused/warm AVX2 leaf changes did not establish repeatable engine gains.
- **Why:** RAM bandwidth, concurrent packing/DMA and co-miss count matter more than a hot single-expert instruction win. CPU-worker increases did not reliably improve these memory-bound paths.
- **Revisit:** compare cold/warm weights and full registration, major faults, CPU-share policy and concurrent GPU production; do not attribute cache-state improvements to a kernel patch.
- **Evidence:** [page-cache effect](../2026-11-21-inkling2-decode-stalls.md#checkpoint-history), [Q4_0 CPU tests](../2026-11-24-inkling2-q4-0-decode.md#checkpoint-evidence), [64K rejected leaves](../2026-11-25-tideglass-exact-64k-decode.md#evidence-and-next-checkpoint).

### H-launch-fusion — preserve producer parallelism, not just arithmetic

- **Verdict:** partial.
- **Conditions:** 23 Nov IQ4_XS launch-bound cycle; norm+pack, cached sum in conv and router pinned-copy fusions vs their parents; no graph integration.
- **Result:** **E2E** direct all-off→all-on 16K **41.84→42.81 tok/s** (+2.3%); short patch gains of 1.48/0.57/0.67% form a composite, not a separate direct +2.7% A/B. **TRACE** launches **1,105→960.7/token**. Exact P2d (both mix+norm and controller+norm fusions) instead added **0.53 ms GPU busy/token**, **44.32→43.80 tok/s**.
- **Why:** successful fusions removed small boundaries; larger fusions serialized producers or reduced parallelism. Pinned spin cut isolated round trip **41.5→22.2 µs** but worsened token p10. Different empty-graph probes disagreed and did not establish an engine win.
- **Revisit:** only an exposed dependency with equivalent reduction/FMA semantics and retained parallelism; verify untraced timing, not launch count alone. Desktop stalls were observed, but MES/preemption as their cause remains UNVERIFIED.
- **Evidence:** [experiments and direct comparison](../2026-11-23-inkling2-decode-launch-bound.md#experiment-log), [throughput-cycle rejected conv fusion](../2026-11-23-inkling2-decode-throughput.md#experiment-log).

### H-lean-flash-h2 — distinguish exact scheduling from lower-precision arithmetic

- **Verdict:** partial.
- **Conditions:** 23 Nov IQ4_XS prefill donor-vector cycle, 32K engine timing, longer attention leaves; selected paths opt-in.
- **Result:** **MICRO** exact lean flash 32K **160.1→131.7 ms**, then H2 **131.7→87.9 ms**; corresponding separate 32K E2E time reductions **4.9% / 9.2%**. H2 mean KL **0.00345**, top-1 **98.4%** on that comparison; it is not bit-exact. Full selected flag set reduced 32K prefill **43.28→~36.0 s**.
- **Why:** schedulable DPP/far-loop instruction reduction preserved bits; packed-half QK/PV changed arithmetic. Forced occupancy, tile-local scaling and several unroll/branch variants regressed. A 196K attention speedup was not a full-200K engine result.
- **Revisit:** precision-change quality gates separate from exact scheduling. H2's error was comparable to the measured FP32 reorder, not smaller than all residency noise; do not promote it as exact.
- **Evidence:** [session-3 implementation](../2026-11-23-inkling2-fork-vectors.md#session-3-log-implementation-newest-last-each-kept-step-is-the-next-baseline), [final account](../2026-11-23-inkling2-fork-vectors.md#final-account-session-3).

### H-nvfp4-mmq-scale-bits — optimize the measured dot phase without adding resource costs

- **Verdict:** accepted.
- **Conditions:** 23 Nov J64 NVFP4 batched gate/up and down-tail, same real inputs; separate from later serial scale-select and 28 Nov eligibility repair.
- **Result:** **MICRO** gate/up **10.920→9.583 ms**, down-tail **~5.75→~4.88 ms**, bit checks passed. **E2E** final Release vs its immediate baseline 32K **34.912→34.470 s** (−1.27%, ABBA+BAAB), eight 32-ID sequences matched. Same-day 199K builds **385.164→374.381→369.126 s** were sparse per-build observations, not repeated statistical estimates.
- **Why:** scale-bit handling reduced conversion work; aligned LDS reads alone improved a leaf but regressed combined with the accepted variant. Dot-phase timing ablation is diagnostic, not a directly removable fraction of wall time.
- **Revisit:** new MMQ shape/format with exact output and engine checks; do not join the 580.5 s historical baseline to every later change as one matched series. Historical vs same-day token hashes differed even on the unchanged old binary.
- **Evidence:** [checkpoints and 199K qualifications](../2026-11-23-inkling2-next-levers.md#checkpoint-history).

### H-nvfp4-scale-select — preserve arithmetic while simplifying scale selection

- **Verdict:** partial.
- **Conditions:** UD-IQ4_XS/NVFP4, Q8 KV, reserve 2 GiB, 64 swaps, no speculation; opt-in `e72e40d7`.
- **Result:** **E2E** 2K+512 forced **45.91→46.29 tok/s** (+0.81%, 3/4 pairs); mirrored 1,006-position gain **0.65%**, interval **−0.09…+1.51%**. Four fixtures matched 96 greedy IDs each. **TRACE** NVFP4 slots **5.009→4.819 ms/token**. 64K effects were mixed.
- **Why:** scale selection reduced static instructions 401→341 and EXEC branches 15→4 while preserving dot/FMA/tree. A separate VOP3/fixed-width leaf win did not improve E2E.
- **Revisit:** a new NVFP4 shape or demonstrably exposed slot path; do not transfer this small bounded win to raw Q4_0 or Ablit49.
- **Evidence:** [implementation checkpoints and completion](../2026-11-24-inkling2-decode-implementation.md#checkpoint-evidence).

### H-sampler-avx2 — exact full-vocabulary sampling is a separate optimization

- **Verdict:** accepted.
- **Conditions:** Tideglass v2.1 sampled HTTP, T=1 seed42, 65,536 input IDs, fixed actual placement/inputs; scalar remains the code-path default, AVX2 enabled in that service.
- **Result:** **MICRO** masses, IDs and RNG matched in 2,808 cases per setting. **E2E** review **32.58→33.39 ID/s**, wall **89.087→88.633 s**; coding **35.41→36.30**, wall **141.854→140.189 s**. All **409/2,288** sampled IDs matched, p90 improved in both orientations.
- **Why:** full-vocab draw accelerated, not greedy or cold prefill. The earlier 21 Nov sampler change preserved distribution but not necessarily same-seed IDs; do not conflate the contracts.
- **Revisit:** active full-vocab settings on the actual workload; a greedy timing cannot measure this path, and truncated coding output did not establish patch correctness.
- **Evidence:** [sampled decode and whole requests](../2026-11-25-tideglass-agent-mode.md#checkpoint-sampled-decode), [earlier sampler](../2026-11-21-inkling2-dspark.md#checkpoint-history).

### H-exact-64k — several plausible leaf wins did not beat the live baseline

- **Verdict:** rejected.
- **Conditions:** Tideglass v2.1 exact greedy W1, 64K mixed/code, fixed 5,050 MiB cap, live swaps, 256 intervals; ≥1% gain beyond A/A required.
- **Result:** **E2E** A/A spreads **1.19/1.32%**; no tested candidate qualified. Non-temporal staging leaf saved ~0.8 ms at 12 swaps, but engine **32.61→32.22 / 35.17→34.81 ID/s**, p90 worse. Early-down/SIMD had opposite signs by workload.
- **Why:** **TRACE** exposed CPU-not-ready **8.96/6.01 ms/token**, mostly ≥3 CPU experts; sampled swap DMA finished before settlement. A presumed 0.41 ms sync gap mostly came from trace flush. The remaining opportunity is not proven removable by these leaves.
- **Revisit:** a same-trajectory critical-path mechanism that survives untraced mirrored A/B; huge-page backing never reached the required representative condition, so its effect is unverified, not rejected.
- **Evidence:** [evidence and closure](../2026-11-25-tideglass-exact-64k-decode.md#evidence-and-next-checkpoint).

### H-mixed-w1 — speed GPU products only where the CPU join can expose them

- **Verdict:** accepted.
- **Conditions:** Ablit49, raw NVFP4 GU + two-row/wave IQ4_NL down, `STRATA_INKLING_MIXED_W1=1`; **2–8 resident, ≤1 CPU expert** per serial visit. Q5_1 down, single expert and grouped/verify paths retain stock dispatch.
- **Result:** **MICRO** 9,437,184 FP32 words matched. **E2E** matched-moving wire gains **2.88/1.99/3.22/1.24%** at 2K/4K/8K/64K restore, all **740 IDs** equal; frozen full logits/routes/SAVE also matched. Full 34K HTTP workflow was **~0.9% slower**, not a universal agent win.
- **Why:** IQ4_NL reuses activation loads and removes inter-wave LDS while preserving arithmetic. ≥2 CPU-expert visits hide almost all faster GPU production; unrestricted kernels, selective spills and CPU-down rescheduling did not qualify. Q5_1 needs code sum, not a substituted `ds.y` term.
- **Revisit:** different exposed join groups, with real formats and live backend checks; faster all-resident or CPU-affine leaves do not justify broadening the selected rule.
- **Evidence:** [qualification and selected rule](../2026-11-28-native-mixed-w1.md#qualification-of-the-two-projection-path), [final W1 and service limit](../2026-11-28-native-mixed-w1.md#selected-rule-and-final-w1-comparison).

### H-cold-expert-skip — removing one small cold contribution is a policy change

- **Verdict:** accepted.
- **Conditions:** Ablit49, policy d (`dacc440e`), serial decode only, no draft/exact verifier: with ≥2 cold experts skip at most one whose normalized route share is **strictly <12%**, no renormalization. Opt-in, not exact arithmetic.
- **Result:** **E2E** served decode gains **8.0/15.8/12.3/10.4/6.9/16.7%** on 64K return/4K/2K/append/history/short restore; full 34K workflow **45.8→45.3 s**. Same eight-seed graded set **263/280→267/280**, not established quality improvement. **TRACE** 2K/8K exposed wait **3.960→2.677 / 4.089→2.709 ms/token**.
- **Why:** skip before CPU admission removes work entirely; 2→1 cold also enables restricted mixed W1. Follower still sees original routing. KL tail exceeded placement jitter despite similar top-1; this is not exact or free quality.
- **Revisit:** new tasks/long contexts need independent quality and latency controls; keep no-renorm and strict threshold semantics. Deployment guard tested activate/rollback/reactivate, then left the unit inactive/disabled as found—not a continuously running service claim.
- **Evidence:** [mechanism and measurements](../2026-11-28-cold-expert-skip.md#measurements-so-far-rx-6700-xt-gfx1031-ryzen-7-5700x-8-threads-rocm-713-ablit49-q8-kv), [rollout](../2026-11-28-cold-expert-skip.md#rollout-r4), [request/model pin](../cold-skip/request.md).

### H-cold-skip-followup — more conservative or more aggressive is not automatically better

- **Verdict:** rejected.
- **Conditions:** follow-up against shipped d on Ablit49; f1 adds a second skip on ≥4-CPU late visits, f3 lowers early-visit threshold to 8%; late-only, renorm and broader skipping screened separately.
- **Result:** **E2E** f1 forced 2K/4K/8K **+1.3/+0.1/+0.5% vs d**, below 2% gate; f3 **−1.3/−1.9/−1.7%**. f1 holdout KL p99 **0.043 vs 0.035**, 64K/tasks unverified; f3 calibration incomplete. No replacement deployed.
- **Why:** extra work removal worsened error tails or offered too little speed; conservative early thresholds surrendered d's gain. Exact output-norm selection requires the contribution already computed, defeating the admission saving.
- **Revisit:** a new selection mechanism with both material net speed and bounded quality, not another threshold chosen from a favorable short run. Later final table supersedes the earlier note that f1 speed was unmeasured.
- **Evidence:** [closed next iteration and final report](../2026-11-28-cold-expert-skip.md#next-iteration-closed-2026-11-29-no-candidate-beat-d).
