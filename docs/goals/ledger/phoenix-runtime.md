# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## Phoenix runtime

### H-phoenix-early-coda — stock-history agreement is not a shallow model grade

- **Conditions:** gfx1103 780M, GSQ-RCO-IQ3_S, dense Q8 KV, W1, greedy, low effort, bounded 2K fixture. Existing six coda layers and full output head; no contrastive guidance.
- **TRACE:** on 140 aligned rows (logic, Python, first tool call), pass 1/2 predicted the full-depth top ID on **117/140 and 109/140** with canonical KV/conv history. On their own histories, forced to the very same inputs, **104/140 and 98/140**. All canonical logits and final state bytes matched uninterrupted stock at the three checkpoints.
- **E2E:** truncating both prompt and generation to 1/2 passes solved **0/3** at 192 IDs/turn (all capped), vs **3/3** at depth 3. Not a statement about unlimited-budget quality or about deferred depth. A higher depth did not monotonically improve this quant's canonical-history agreement. Test full-prefill and age-specific K/V publication before inferring the value of deferred work.
- **Evidence:** [native pilot and scope](../2026-12-02-rdna3-loop-behind.md#p1--what-the-next-token-actually-used).

### H-phoenix-diagonal-history — the useful return path is not a shared weight alone

- **Conditions:** same short cold gfx1103 GSQ-RCO-IQ3_S suite, full-depth prefill, no wrap. Oldest-first LB3 with visit-specific conv and P1 readout.
- **Result:** **E2E** with private K/V, all 576 emitted IDs matched dropping the two deferred passes. Sharing just V solved 1/3 vs stock 3/3; sharing just K or both solved 0/3 under the prompt contract and cap. **MICRO** real W2/W3 route/weight replay saved **19/20%** matrix time (grouped-policy vs independent, flat fallback included). That did not qualify the LB policy.
- **Revisit:** exploit the strong historical **SWA V** signal without requiring a continuously accurate P1 coda; price grouped MoE separately from target quality. [Crossover and measured wavefront](../2026-12-02-rdna3-loop-behind.md#p2p3--a-working-native-wavefront-and-the-history-it-needs).

### H-phoenix-middle-block — a cold grade doesn't price historical publication

- **Conditions:** one cold short-context series, Radeon 780M GSQ-RCO-IQ3_S, full native prefill, 42 executed visits on folded decode. Substitute P1's first block for P2's first half but compute P2's second half and all of P3. Greedy, fixed placement.
- **E2E:** 7/7 natural tasks, **69.88→60.92 s**. A separate cache-correct eager replay on warm turns reversed to **64.01→66.33 s**; held-out billing went from solved to capped without testing. Reject production rollout on the 7/7 result. An exact W2 that reuses the anchor's 18 early visits kept all pilot IDs, but the benefit depended on acceptance (tool **2230→2025 ms**, Python **3259→3440**).
- **Revisit:** charge the full replay or exact verifier, use an independent tool-repair trajectory, report time to correct graded output. [P4/P5 and native receipts](../2026-12-02-rdna3-loop-behind.md#p5--which-part-of-the-middle-pass-earns-its-cost).

### H-phoenix-diagonal-projections — weights batch, historical attention does not have to

- **Conditions:** Radeon 780M, GSQ-RCO-IQ3_S, LB3 with V sharing, dense Q8 and independent conv. Pack the three rows around the distinct logical attention histories; run the physical projections together.
- **E2E:** grouped output alone vs grouped Q/K/V plus output: **22.09 → 24.39 tok/s**, all 477 generated IDs equal. **1/3 tasks correct** both ways; not a replacement for full-depth W1. On actual mixed-pass routes W3 grouped dot4 took **507 vs 664 µs** for separate calls on the sampled matrices. A 16×16 int8 WMMA did not beat grouped dot4 on the canonical diagonal down weights.
- **Revisit:** share physical projections in a policy with demonstrated quality, not just favorable widths. [Checkpoint and raw route receipts](../2026-12-02-rdna3-loop-behind.md#qualification-checkpoints).

### H-phoenix-readout-fit — lower pre-coda error did not restore free decoding

- **Conditions:** frozen GSQ-RCO-IQ3_S, gfx1103; full native prompt and first prediction. Fit a two-vector P1→P3 transform on a separate W1 source tape; pass 1 and coda then accumulate their own history.
- **Result:** held-out hidden MSE **28.52 → 8.93**, yet the rank-128 ridge arm capped on **7/7** graded tasks (38.05 tok/s). Stock solved **7/7**. The first token and the placement were controlled; reducing hidden MSE alone was not a task-quality gate.
- **Revisit:** use evidence on free trajectories or target-verifier cost, rather than optimizing teacher-forced hidden MSE on this tape. [Fit and grades](../2026-12-02-rdna3-loop-behind.md#qualification-checkpoints).

### H-phoenix-paid-prefix — recycle actual P1 work; shortlist only its proposal

- **Conditions:** Radeon 780M, dense Q8, all experts GPU-accessible on a bounded 8K allocation. P1 proposes, the complete target verifies; old suffixes can widen W2 to W4. Only the weak head uses the 4096-row shortlist.
- **E2E:** on an unseen multi-turn frame-reader repair with parking after SWA wrap, **22.875 → 21.086 s** vs the installed executable under the same workload settings. All **225 IDs** and the three warm reuse frontiers matched. P90 gaps **54.46 → 136.37 ms**. This measures a warm task win, not the behavior of 200K growing KV or disk sessions. On short controls, omitting head rows changed margin decisions on 4/114 sampled proposal positions; it didn't change verified IDs.
- **Live qualification:** deployed separately for bounded greedy. Explicit growing-KV 200K profile, short warm repair **23.048 → 22.033 s**, all IDs equal, but p90 **54.49 → 146.05 ms**. At the 64K continuation all 32 IDs and the re-saved state matched, but the live expert/backing checks admitted **zero** guesses. Do not count fallback time as verifier throughput. Revisit a long-context default only with a W1-compatible mixed-placement verifier and actual admitted work. [Service decision](../2026-12-02-rdna3-loop-behind.md#growing-kv-service-qualification).
- **Actual W1 routes at 64K:** [same restore, two allocation-matched traces](../phoenix-ports/routes.md): **566 CPU-only / 11,904 picks**; every one of the 31 decode inputs used CPU. This is not a static guard refusing an otherwise GPU-only workload. Checking fewer table entries alone would not have admitted the refused positions.
### H-phoenix-uma-return — GPU-readable weights need not refill resident slots

- **E2E (prototype):** Phoenix 780M, GSQ-RCO-IQ3_S, 63,488-row disk restore → two short requests → parked return. Deferred registration plus skipping mapped refill vs original policy on one ELF, ABBA: total **17.350 / 16.103 / 15.793 / 17.041 s**. Four ID streams equal. First TTFT worsened, return TTFT fell in both pairs, post-short resident GTT fell 1029 MiB. This is not a measurement of freed physical RAM or long bulk prefill speed. [Series and integration checkpoint](../2026-12-02-phoenix-native-uma.md#checkpoints).
- **Integrated:** original production vs `STRATA_RDNA3_UMA_LIFECYCLE=1`, corrected release, mean cycle **17.022→15.792 s**, initial decode **13.85→14.74 tok/s**, all 66 switch IDs equal. Initial TTFT **1.043→1.245 s**. Two 32K graded tasks on the first integration solved in every ABBA leg, task wall **56.27→51.06 s**, with different lengths. On a 2K append to 63,488 rows, attention kernels took 6.85 s and all H2D copies 0.13 s under rocprof: investigate MMQ/backing and historical reads, not H2D in isolation.
- **Verifier retest at changed placement:** D2 with growing KV at 64K admitted 57 actual W4 rounds, unlike the CPU-denied case above. 128/128 IDs equal, 69/171 accepted. Bare W1 **14.24 tok/s / 70.36 ms p90**, loaded W1 **14.27 / 71.76**, W4 **11.98 / 187.26**. Do not optimize the old refusal or turn on W4 merely because the files are now addressable. [Release and retest](../2026-12-02-phoenix-native-uma.md#checkpoints).
- **MICRO backing:** for 182.25 MiB real IQ4_NL on Phoenix, rotating 16 experts/launch, identical Wave32 read kernel and checksums, registered file **75.13** vs device allocation **78.41 logical GB/s**, indirect M=4 **76.11 vs 77.86**. Close, not identical; cannot infer batched model performance from pointer accessibility. [Setup costs and conditions](../2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **Placement changes free trajectories:** on the 131,072-row controlled chat fixture D2 solved 2/2 vs original 1/2. At 198,000 rows this reversed: **0/2 vs 1/2**, despite 8.06→9.82 tok/s on the first DevOps turn. Output first differed at ID 77 and D2 made no tool call. Neither a blanket improvement nor a measured safe cutoff. Real 32K OpenCode with 2 GiB proxy passed both ordered tasks/return in each arm; original/D2 first task 312.97/298.71 s including separate cold titles. Keep client/snapshot grades distinct. [Deep and real-client receipts](../2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **Auxiliary work vs kernel speed:** on actual OpenCode v2.2.5 / original Phoenix ELF, keeping the full 32,480-token agent request but excerpting its independent title attachment cut the title from 32,064 to 1,884 tokens. Correct first task **300.76→163.81 s** with a 2 GiB proxy; no win on the short task or return. Preserve full-input titles as the default. [Scoped plugin and pair](../2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **Bounded file-backed W1 tier:** on 780M, keeping a 2 GiB hot copy reduced 64K resident GTT by 4.69 GiB vs D but cost ~2.5% decode. At 32K both solved both tasks with identical IDs in **51.765 vs 53.587 s** (D vs tier); at 198K adaptive explicit W1, **1/2 vs 0/2**. Do not select by memory alone. [Hot tier and grades](../2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **198K elastic parking:** on adaptive 780M with a 2 GiB proxy, borrowing within the existing 4096 MiB quota cut post-first-GEN worker-attributed writes from 1.94–1.95 GB to 36,864 bytes and return TTFT from 5.68–6.71 to 2.00–2.01 s; 66 IDs equal. Initial disk restore was much slower before either elastic park, so the complete cycles lost in this ABBA. Under a raised floor the policy still spilled. Do not equate return latency with full task time. [Admission and bounds](../2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **Deployment boundary after B4 recheck:** combined lifecycle+pack+elastic missed the same 128K C++ tool call on both orderings (2/4 tasks complete); original and the actual prior adaptive D2 were each 4/4. The 39.8% cumulative client win applies to the combined attachment workload, not primary qualification. Restored D2; its own paired 32K OpenCode sum with the optional scoped title hook was **313.01→201.09 s** (35.8%). [Reversed grades and live rollback](../2026-12-02-phoenix-native-uma.md#checkpoints).
- **B4 causal replay (198K):** on the same restored first C++ turn, fixed-quarter vs adaptive placements first differed at logical visit 1, router weights at 2, ordered routes at 3 and generated ID at 5. Replaying only the quarter prefill assignments into adaptive with either pack mode reproduced all 80 IDs and the missed tool call. Replaying adaptive into a quarter worker reproduced 74 first-turn IDs and it completed both ordered reads. This is a local placement/trajectory contract, not CPU/GPU bit parity. [Counterfactual](../2026-12-02-phoenix-native-uma.md#current-checkpoint).
- **B4 cost admission:** 447 mixed observations on 12 ungraded 64K requests qualified only 3/8 format classes. The frozen shape-cost table repeated every ID and solved 2/2 at 128K in 59.80–59.82 s, but at 198K it twice failed DevOps without a tool. Same experimental ELF with table off passed both depths (198K 65.68 s for both tasks). Reject the table, not the existence of placement effects. [Fit, thresholds and receipts](../2026-12-02-phoenix-native-uma.md#deployment-decision-and-b4-results).
- **64K grade vs fixed wire latency:** on a valid 65,536-row chat SAVE, original vs selected D2 each solved 2/4 across both adaptive orders. Original solved DevOps twice only; D2 solved neither in the first pair and both in the reverse (55.624 s). Do not advertise matching IDs on the separate synthetic switch as a correctness guarantee on tool work. [Final production record](../2026-12-02-phoenix-native-uma.md#production-result).

### H-phoenix-short-continuation — distinguish a parked tip from recomputing its tokens

- **E2E (worker wire):** On installed adaptive D2, replaying the same four short OpenCode native requests in ABBA, changing only `--conversation-cache-min-tokens` 1024→982 changed the return from 0 to 982 reused (1012→30 fresh). TTFT **5.391/5.422 → 1.334/1.333 s**; parking charged ~150 ms and 114,069,504 logical bytes. No-switch at 1024 already reused 982. No disk-backed approximation, no prompt edits.
- **Qualification boundary:** the first three generated tapes matched; the return differed at ID 4 in both B legs. Both rendered `violet-41`, but the replay's fixed output limit truncated B's terminators. Starting from the **same 982-row disk state**, direct vs title-switch/restore gave byte-identical complete SAVE after 30 fresh rows. Equal input IDs and equal prefill state are different claims. [Fixture and receipts](../2026-12-03-native-agent-continuation.md#short-cache-miss).

### H-phoenix-micro-q8 — share historical loads, not the verifier's splits

- **E2E, gfx1103:** same release off/on/on/off on adaptive D2 settings. For 29 fresh at 64K/198K, wire TTFT **1.64→1.48 / 2.39→1.92 s**. The first 28 queries keep the ordinary batch's chunk layout; one W1 still produces logits. Equal greedy outputs in the six-request tapes and equal canonical 64K SAVE under a 160-chunk stress setting. M32+ Flash H2 and SWA unchanged.
- **Negative W1 control:** keeping splits fixed and distributing KV heads across 1/2/4 waves rather than eight did not materially cut 64K/198K single-query attention. A shared multi-query win is not a serial decode win. [Trace and leaf](../2026-12-03-native-agent-continuation.md#first-integrated-results).

### H-phoenix-micro-slot-reuse — group repeated picks after placement

- **E2E (worker):** 780M, GSQ-RCO-IQ3_S, 64K restored and fixed CPU share; 32 fresh IDs, M31+1. Down/GU/both grouping gave **1.52/1.49/1.44 s** prefill, stock **1.58 s**. All six full canonical SAVEs and emitted tapes matched. Adaptive 64K M16 trace with shared attention already on: routed GPU time **326.89→264.01 ms**. Keep unsupported shapes, W1, CPU rows and wider MMQ unchanged.
- **Qualification boundary:** native arithmetic and a targeted latency win qualified opt-in. The first combined engine/cache trial lost a 128K tool grade and took more reasoning steps on a short repair. Do not equate exact all-GPU slot reuse with timing-independent adaptive CPU/GPU placement. [Receipts and live gate](../2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).
- **128K B4 counterfactual:** both tapes run M41+1, ineligible for both micro flags. Visit 30 changed from six to seven CPU experts, then visit 31 changed routes and weight bits. Four replays on the same ELF forced the initial miss/solve trajectory regardless of flags and matched the entire first-turn IDs of their respective tape. This narrows the cause in that fixture; it does not prove a task-wide improvement or pin later placement decisions.

### H-phoenix-public-end-recheck — pressure and arithmetic are separate gates

- `public-reach-01` on clean combined gfx1103 build tagged only a single public end. Branch restored **65,696→65,730**, read **51→17** with equal 16 output IDs, no eviction and TTFT **1.712→1.052 s**. This follows the earlier public mark pruning result; it is a native synthetic quota/tape witness, not a fresh 12K reuse or an HTTP grade. [New checkpoint](../2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).

### H-phoenix-cache-only-982 — qualify the short-tool return separately

- 780M/ROCm 7.13, installed adaptive D2 ELF (unchanged), actual OpenCode with 16K A and 2 GiB background proxy. On threshold-only 1024/982/982/1024 ABBA all reads/long returns passed. Short return reuse **0/987/1007/0** and prefill **5.254/1.121/1.113/5.219 s**; short task **20.68→16.33 s** mean, total **107.42→102.34 s** mean. Keep host floor, quota and engine path. This authentic workload does not use a frozen prompt/answer tape; do not claim cross-policy canonical ID parity or generalize the effect to 0K, where the fixture found a different shared prefix and no benefit. [Exact cache cause and client results](../2026-12-03-native-agent-continuation.md#short-cache-miss).
- **First rollout on Phoenix only:** verified live argv min982, unchanged ELF `0984ac4b…`, loopback health at 200,000 and correct greedy HTTP. Config diff adds only the threshold flag/value; the later trim rollout keeps it. [Receipts and rollback](../2026-12-03-native-agent-continuation.md#production-and-closure).

### H-phoenix-model-free-alloc — a verifier-loaded W1 can already be different

- `suffix-price-01`: no model drafter, growing Q8, adaptive D2 at 65,536+24, 96 output IDs. Loading W4 changed 2337/735 resident/mapped to 2335/737 before first decode. With zero paid rounds, greedy still matched but same-seed sampled first changed at ID 78. A matched-allocation verifier cost may still be useful, but cannot claim to preserve installed D2 merely because no guess ran. [Control and interpretation](../2026-12-03-native-agent-continuation.md#no-drafter-verifier-allocation-is-a-policy-change).
- Same-allocation paid diagnostic: on the oracle tape W2/W3/W4 cost **1.41/1.91/2.27×** W1 with **0.41/0.91/1.27** extra kept guesses per paid round needed to break even. All 96 IDs matched loaded W1 for greedy and same-seed sampled; p90 went **64→92/123/146 ms**. On a real 8K capture, installing even unloaded-arm W1 versus verifier-loaded W1 already diverges at greedy ID 28. [Hardware price and admission boundary](../2026-12-03-native-agent-continuation.md#no-drafter-verifier-allocation-is-a-policy-change).
- **Natural W2, same loaded slots:** 8K OpenCode local **29/32** and consensus **1/3** accepted; 4K HTTP **68/85** and **17/17**. Consensus paid **208/1192 ms** in verifier rounds and under **1/4 ms** in proposal work respectively. OpenCode consensus did not cut aggregate wall time. HTTP ran faster but generated 106 fewer IDs than loaded W1 and diverged on no-paid turns; do not report that as exact acceleration. [Receipts and limits](../2026-12-03-native-agent-continuation.md#no-drafter-verifier-allocation-is-a-policy-change).
- **Adaptive W2–W4 no-ship:** on the 8K OpenCode tape, paid W3/W4 rounds numbered two greedy/four sampled and kept 2/5 and 11/11 guesses. Greedy decode **17.920→17.951 s** at equal count and differing IDs; sampled **17.598→17.436 s** with 356→359 outputs and differing IDs. Both fail exact-trajectory control before first paid round, despite matching loaded slot maps. The cause to close before another attempt is placement/target-work identity, not proposer milliseconds or a wider K.

### H-phoenix-host-top8 — a one-pass CPU selector does not move the measured gap

- 780M/7840HS, restored 64K, fixed share with shared Q8/grouped slots: stable top-eight scan versus eight maxima, equal SAVE and greedy IDs. 29-fresh TTFT **1395.6/1385.8/1413.3/1393.6 ms** in ABBA, 64-ID decode **4.0165/4.0056/4.0182/4.0027 s**. No supported gain; this does not remove router waiting or file-map advice. [Dispatch experiments](../2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).

### H-phoenix-paired-w1 — share decode work between joined gate/up rows

- **Keep opt-in on gfx1103:** same release ELF adaptive ABBA, GSQ-RCO-IQ3_S, 780M/TheRock 7.13, 64 outputs. **4.027→3.938 s** at 64K / **5.893→5.816 s** at 198K with equal IDs; raw FP32 for 84 shapes/mode matches for all six joined formats. Only ordinary serial W1 dispatch; no prompt prediction or verifier. A separate pilot grade passed all 20 tasks but took longer on billing repair, with adaptive control trajectories varying too. Do not equate exact leaf/serial gains with a deployment advantage. [Receipts and live gate](../2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).
- **Release no-ship in service:** billing repair passed every time but ABBA **34.97/46.09/52.94/28.62 s**, with the first output matched and later trajectories varying. C++ had one miss at each flag setting, with both miss and solve streams exactly matching B4's first-turn placement replays. Retain the opt-in; production keeps adaptive D2 plus the cache threshold only.
- **W1 attention follow-up:** direct DPP replacement is exact but flat or slower (**1.920→1.910 ms** at 64K, **5.466→5.545 ms** at 198K); separating the far loop failed exactness with or without DPP. Leave stock global W1 attention unchanged.

### H-phoenix-clean-trim-headroom — do not advise clean mappings on every turn

- **Private:** 64K + six 17-fresh appends on gfx1103 D2-derived worker, same shared Q8 flag in both arms. At ~15 GiB available, defer file-backed copies of resident experts only: next-turn TTFT medians **1079/654/651/1071 ms**, trim **169–210→1.86–2.04 ms**, equal IDs. Sampled worker RSS peak **10600→10629 MiB**, available floor **15147→15140 MiB**, swap free flat. Pagemap scanning was slower and merging removed no calls. Verify pressure fallback and exact state/real grades; do not make high available memory a permission to alter cache quotas or expert placement. [Dispatch evidence](../2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).
- **Bounded proxy:** at 2 GiB, still above 12 GiB available, next-turn TTFT **1144/729/735/1161 ms**; at 4 GiB both B arms fall back to stock, **1141/1153/1148/1161 ms**. All eight canonical SAVEs and IDs match. Host faults do not yet explain the full engine-prefill difference; real-client grade gate remains open.
- **Reprofile/client:** in a separate traced third 64K+17 run, GPU/copy union **754→727 ms**, exposed off-device span **301→25 ms**, no change to dispatch count or registration there. On the real 16K OpenCode workload with 2 GiB proxy, both B arms drop below 12 GiB after warm-up, defer **zero** graded turns, and aggregate task time stays flat. Do not equate 2 GiB proxy alone with the same available memory in the shorter native fixture.
- **Real exposed headroom:** 16K OpenCode with a 1 GiB proxy, unchanged min982, BAAB all correct. Cumulative **101.62→100.03 s** mean; A-return alone slows **3.98→4.44 s**. Short return prefill **1.111–1.119→0.866–0.875 s**. Peak worker RSS rises **10,747→11,890 MiB** while host available floor and swap are about flat. Keep fallback and require exact-state, pressure and graded E2E gates on the actual release before enabling in service.
- **Scoped release deployed:** `322a08ec…`, 2 GiB proxy TTFT **1156→735 ms**, 4 GiB falls back in both enabled legs, equal IDs and complete SAVEs in all eight Phoenix legs; same-ELF billing and 128K C++ **8/8** correct, variable trajectories. With min982 in the candidate against the original D2 min1024, 16K OpenCode/1 GiB proxy total **109.24→99.85 s**; long return **4.06→4.49 s**. Both pairs correct and exposed. Only this flag and ELF changed at final rollout; [receipt and rollback](../2026-12-03-native-agent-continuation.md#production-and-closure).

### H-phoenix-bf16-exact-controllers — store BF16-exact F32 weights at half the bytes

- **Verdict:** accepted opt-in (`STRATA_PHOENIX_BF16_EXACT=1`, 780M).
- **Conditions:** GSQ-RCO-IQ3_S; Radeon 780M, TheRock 7.13, production env, matched placement (2670/3072 experts).
- **Result:** **MICRO** all 24 `ffn_gate_inp` and 96 `loop_*_ctrl_*` F32 tensors have zero low 16 bits; leaf router 2304→128 **16.88→9.84 µs**, ctrl_down **15.34→9.36**, gain+forget **25.17→9.59** per stream, bitwise. **E2E** ABBA 4K p50 **50.30/50.41→48.47/48.41 ms**, 64K **66.00/66.27→64.42/64.35 ms**; equal IDs, top-8 probabilities and 4K SAVE bytes. Arena −67.5 MiB.
- **Why:** these GEMVs are small and memory-bound; F32 rows of 64 values were also poorly coalesced in `control_out`.
- **Revisit:** check exactness per file at load (done in code); `=2` gives the bytes to experts and can change placement and, with CPU experts, output bits. Other tensors: no further exact repacking above ~1%.
- **Evidence:** [decode-speed goal](../2026-12-03-rdna3-decode-speed.md#checkpoint-history).

### H-phoenix-slot-request-locality — cold expert slots need streams, not more parallel loads

- **Verdict:** accepted as a diagnosis; no kernel shipped.
- **Conditions:** 780M, real expert bytes of one layer, eight random experts per launch, warmed clocks (sclk ramps ~1 s), device vs registered (UMA) memory.
- **Result:** **MICRO** IQ3_XXS gate/up stock **270/329 µs** (dev/map), load-only per row 197/236, streaming persistent reads **174/187**, L2-hot stock 194. Exact 4-rows-per-wave lane packing: hot 194→152 but cold 268–276 / map 357–449; full load hoist hot 180 but cold 357 / map 532; whole-row prefetch +23–38%; codebook in LDS ≤3%. IQ4_NL down stock 154/190 vs streaming **128/139**.
- **Why:** outstanding-request count and DRAM/TLB locality bound the cold kernels; 4K-page registered experts lose another 15–25%. ALU cuts only pay once loads stream.
- **Revisit:** persistent blocks over contiguous expert ranges with long b128 streams and the stock per-row lane order and XOR tree; validate on dev and mapped memory and at engine clocks (~2.37 GHz, power-limited).
- **Evidence:** [decode RECON](../rdna3-decode-speed/recon.md#routed-expert-slots-what-limits-them).

### H-lookahead-kv — UMA decode has no KV delivery left to hide

- **Verdict:** rejected for resident W1 on gfx1103 (dense Q8 and K256).
- **Conditions:** Radeon 780M, GSQ-RCO-IQ3_S, production env, `2e03e4fe`; donor MiniMax-M4 two-layer index lookahead + MFlashKV (SSD/host → HBM).
- **Result:** **TRACE** V−2 → V window **~2.0 ms** at 4K and 64K (context-independent); dense global consumer 1866 µs/visit at 64K, K256 1174 µs with 0.36 ms/token selector on V's own query. **MICRO** L2 prefetch saves ≤3.8 µs and nothing after one MoE pair; a KV stream concurrent with real MoE hides ≤150 µs per two visits but has nowhere to land; a K256-shaped page gather already reads at 85.3 GB/s; translation or data prefetch on hipMalloc/VMM changes nothing. **EST** oracle ≤0.35% (L2) to 1.8% (impossible slack case) of a 64K token vs a 5% gate.
- **Why:** active KV already lives in GPU-visible DDR5 (VMM DEVICE); the only on-chip store that survives to V is a 2 MiB L2 that the window's ~125 MB of MoE traffic flushes.
- **Revisit:** a real slower tier (host-only or disk-backed active KV), a GPU with a large last-level cache, or cold RESTORE index rebuild. Do not count K256's fewer reads as lookahead.
- **Evidence:** [goal and measurements](../2026-12-03-lookahead-kv.md).

### H-phoenix-dense-uniform-loads — dense MMVQ was VMEM-issue bound, not bandwidth bound

- **Verdict:** accepted opt-in (`STRATA_PHOENIX_KQ_UNIFORM=1`, 780M).
- **Conditions:** GSQ-RCO-IQ3_S, real tensors, Radeon 780M, TheRock 7.13; one-column decode products.
- **Result:** **MICRO** IQ4_XS 2304×3072 **85→51 µs**, Q4_K 61→56, Q5_K 68→65, Q5_K head ~4200→3940 µs; outputs bitwise equal. **E2E** 4K p50 **48.40/48.39→47.23/47.21 ms**; with the sign helpers 64K **63.98/64.08→62.85/62.73**, near-cap **92.76→91.48**; equal IDs, top-8 probabilities and 4K SAVE.
- **Why:** each lane re-loaded the row's shared scales and split 8-byte quant pairs into dword (IQ4_XS: byte/halfword) loads; a wave-uniform row lets the header come through the scalar cache once.
- **Revisit:** the head still reads at ~81 GB/s vs 91.6 for plain 16-byte row reads.
- **Evidence:** [decode-speed experiments](../rdna3-decode-speed/experiments.md#dense-mmvq-l4).

### H-phoenix-slot-streaming — persistent LDS streaming is too shallow on the 780M

- **Verdict:** rejected for routed slots (down and gate/up) in the tested double-buffer form.
- **Conditions:** real expert bytes and routes, exact math from LDS, persistent block counts 12–288.
- **Result:** **MICRO** down 301–523 µs vs stock 153; IQ3_XXS 430–537 vs 273 (load-only also slower). Gate/up attribution: 255 µs exact copy, 230 without weight DRAM, ~200 L2-hot: ALU-bound. Full-rate sign helpers −2…−5% on three formats; THP-backed registration recovers gate/up's mapped penalty only.
- **Why:** one 10–14 KB group in flight per block against a ~4 µs loaded DRAM latency; short high-occupancy waves keep more bytes in flight.
- **Revisit:** deeper per-wave pipelines (several groups in registers) or a memory policy for mapped experts; do not repeat block-synchronous LDS double buffering.
- **Evidence:** [decode-speed experiments](../rdna3-decode-speed/experiments.md#routed-expert-slots-l2l3).

### H-phoenix-spin-route — polling the router event is slower than sleeping on it

- **Verdict:** rejected. 4K ABBA p50 47.32/47.30 → 47.52/47.42 ms with `cudaEventQuery` spinning in `Engine::moe()`; equal IDs. A spinning core competes for the APU's ~30 W budget.
- **Evidence:** [decode-speed experiments](../rdna3-decode-speed/experiments.md#host-round-trip-l6).

### H-phoenix-host-spin-power — host busy-waiting costs GPU throughput on the 780M

- **Verdict:** accepted as a constraint; no shipped change.
- **Conditions:** Radeon 780M / 7840HS, low-power profile (~30 W shared), production env, 4K W1.
- **Result:** **TRACE** host perf: ROCr `AsyncEventsLoop` 49% and `BusyWaitSignal` 17% of samples. **MICRO** IQ3_XXS slots 250/264/268/281 µs with 0/1/2/4 busy cores (sclk 2.30→1.59 GHz). **E2E** decode +0.4 ms per extra busy core; blocking sync +4–5 ms; `HSA_ENABLE_INTERRUPT=0` +0.75; `ROC_ACTIVE_WAIT_TIMEOUT=0` neutral; spin-polling the router +0.15.
- **Why:** the 48 router round trips need low-latency waits, and every spinning core takes power from the GPU.
- **Revisit:** remove the host from the per-visit loop (device routing) rather than changing how it waits.
- **Evidence:** [decode-speed experiments](../rdna3-decode-speed/experiments.md#host-round-trip-and-host-power-l6).

### H-rocm102-phoenix — the ROCm 10.2 switch speeds 780M W1 decode through codegen
- **Verdict:** accepted and deployed on phoenix-nxm 2026-12-04 (10.2 + `BF16_EXACT` + `KQ_UNIFORM`, SHA `c95ed25b…`), rollback to 7.13 kept.
- **Conditions:** phoenix-nxm (7840HS / Radeon 780M, gfx1103), low-power profile, `8172af6e` built with TheRock 7.13.0a20260515 and ROCm 10.2.0 wheels (identical CMake flags), production env, Inkling GSQ-RCO-IQ3_S, Q8_0 KV, equal placement (10.2 needs `--vram-reserve-mib` 12 lower).
- **Result:** **E2E** same commit: W1 p50 4K 50.3→49.0, 8K 51.8→50.4, 64K 63.8→62.7 ms, IDs equal; 2×2 build side −1.22 ms, runtime stack −0.11. With the decode-speed flags the SDK adds only −0.09 ms (LLVM 24 overlaps the hand-shaped kernels; SLOTS2 no gain on 10.2). Candidate vs production worker: 4K −8.3%, 8K −8.0%, 64K −6.2%, near-cap −5.0%, decode J/token −7…−9%, canonical SAVE byte-identical, graded tasks 13/14 vs 11/14, real OpenCode −3.0%. Cold prefill of the candidate flat to 64K, **+1.77% at 128K** (10.2 build alone +1.38%), **+3.2% near cap** (one pair).
- **Why:** LLVM 24 shortens the quantized GEMVs (IQ4_XS/Q5_K SALU and `s_delay_alu`, IQ slot scheduling); the long-prefill cost points at far H2 attention (H-llvm24-h2-vopd), attribution incomplete.
- **Revisit:** diff per-kernel ISA and re-check each opt-in flag on every new SDK; keep `lib_dirs` and the ELF RUNPATH on one SDK.
- **Evidence:** [ROCm 10.2 goal](../2026-12-04-rocm102-migration.md#qualification-r6-production-worker-vs-102-candidate).

### H-rocm102-runtime-spin — ROCr 1.21 stops spinning on wait-free chains; device routing stays small
- **Verdict:** premise changed, lever still shelved.
- **Conditions:** same host; leaves on both runtimes; private route-tape oracle build (flags on, 4K).
- **Result:** **MICRO** W1-shaped chain without host waits: ROCr thread 0.88→0.08 cores, PPT 20.0→16.6 W; event wake 16.6→11.9 µs; launch 2.4 µs both; wait modes inert; HIP Graphs still ≥ stream per kernel; host-NUMA VMM new but equal to device VMM. **E2E** replaying routes without the 48 waits: −0.39 ms (7.13, ROCr then spins 0.93 cores) vs **−0.60 ms** (10.2), IDs equal.
- **Why:** the 10.2 runtime no longer burns a core on a long chain, but the round trips themselves are only ~1.3% of a 4K token.
- **Revisit:** device routing only with top-8 fused into an existing launch and no extra indirection.
- **Evidence:** [ROCm 10.2 goal, P1/P5 and oracle](../2026-12-04-rocm102-migration.md#checkpoint-history).

### H-llvm24-h2-vopd — LLVM 24 loses dual-issue in prefill flash attention
- **Verdict:** regression accepted; source and scheduler fixes rejected.
- **Conditions:** `flash_h2_kernel` (Q8 K/V, packed halves) on gfx1103, clang 23 (7.13) vs clang 24 (10.2).
- **Result:** **MICRO** flash H2 +1.6…+2.4% (window 8K, full 4K/32K × 512), decode attention flat. ISA 8631→8840 instructions, VOPD 547→467. Exact packed-f16 K/V staging: VOPD 467→473, no fix. Per-TU `max-ilp`: 2× slower (both compilers); `max-memory-clause`: no gain.
- **Why:** the scheduler pairs fewer `v_dot2acc`/`fmac` ops into VOPD; under the low-power cap the extra issue time shows as long-prefill time.
- **Revisit:** with a newer LLVM, or a hand-paired dot loop if long cold prefill becomes the priority.
- **Evidence:** [long-prefill regression](../2026-12-04-rocm102-migration.md#long-prefill-regression-far-h2-attention-under-llvm-24).

### H-phoenix-unmap-wait — the 780M VRAM wait after an expert-cache shrink always timed out
- **Verdict:** accepted; opt-in `STRATA_PHOENIX_UNMAP_BASE=1` (not deployed: rare in serving).
- **Conditions:** phoenix-nxm, ROCm 7.13 and 10.2, Inkling UMA lifecycle, `shrink_cache()` → `vmm_unmap()` on KV growth.
- **Result:** **MICRO** `hipMemGetInfo` shows unmapped/released VMM pages as free at once; the post-unmap target was not reached within 300 ms, a pre-unmap one at the first check. **TRACE** decode-entry growth at 4K: shrink 120 ms (107 ms polling); real OpenCode task 128.8 → 19–20 ms with the flag. **E2E** 4K IDs and placement equal on the same ELF; client ABBA all passed. Production log: three shrink refreshes after load (lower bound).
- **Why:** the wait was written for discrete cards whose accounting lags 2–5 ms; on the UMA APU the baseline already contained the returned bytes.
- **Revisit:** deploy with the next qualified release; external VRAM activity can end the wait at a different time.
- **Evidence:** [memory-lifecycle goal](../2026-12-04-phoenix-memory-lifecycle.md#h1-results).

### H-phoenix-thp-tier — huge pages remove the mapped-expert penalty, but a THP copy tier does not pay here
- **Verdict:** rejected for now (RECON only, no tier built).
- **Conditions:** phoenix-nxm, ROCm 10.2 production configuration, THP `madvise`/`madvise`, GGUF on Btrfs `compress=zstd`, tests ≤64K.
- **Result:** **MICRO** real expert bytes: file 4K = anonymous 4K (+2…14% vs device), host memory verified fully huge = device. **TRACE** 13–18% of picks mapped, reuse distance p50 1 token, 128/256-expert tier covers 65–83% / 78–98%. **E2E** all-mapped THP oracle −0.33 ms (4K) / −0.53 ms (64K) with only 0–65% of the arenas huge; decode-entry copy 1.6–2.2 s at 64K; IDs equal. File mapping: `MADV_COLLAPSE` EINVAL, `FilePmdMapped` 0.
- **Why:** a ~1.5% decode ceiling against 0.4–0.8 GiB pinned RAM, copy cost (0.24 ms/MiB huge, 1–2 ms/MiB not) and a huge-page supply the kernel did not reliably grant.
- **Revisit:** boot-time hugetlbfs reserve, read-only file THP / large page-cache folios for the GGUF, or a much larger mapped share; a small early-allocated tier was not built and is not ruled out.
- **Evidence:** [memory-lifecycle goal](../2026-12-04-phoenix-memory-lifecycle.md#h2-results).
