# Hypothesis Ledger

Reusable findings from the [goal archive](README.md), consolidated on 2026-11-29. This is an
index of decisions and their evidence, not a new goal, experiment queue or replacement for the
reports. No new inference runs were made for this consolidation. Stable `H-` IDs name mechanisms;
update an entry when comparable evidence changes it, retaining the old conditions and links.

## Reading the ledger

- **Verdict:** `accepted` within the stated conditions; `rejected` for the tested mechanism and
  conditions, not forever; `partial` for a bounded win or incomplete qualification; `inconclusive`
  where the evidence cannot decide. Completed research can have a rejected or inconclusive result.
- **Evidence:** **E2E** = full engine/protocol/service path; **MICRO** = isolated operator;
  **TRACE** = instrumentation/captured state; **SIM** = replay/oracle/model using recorded inputs;
  **EST** = extrapolation; **UNVERIFIED** = untested assumption or explanation. A source reading
  establishes dependencies, not timing. A fixed-input replay does not establish live performance.
- Unless stated otherwise, local GPU measurements used **RX 6700 XT 12 GiB (`gfx1031`) + Ryzen
  7 5700X**, HIP, eight CPU workers. This is evidence on one RDNA2 card, not a family-wide test.
  Model names below matter: UD-Q4_K_XL, UD-IQ4_XS/NVFP4, Bartowski Q4_0 H0, Tideglass v2.1/v3 and
  Ablit49 are different baselines. The 13 Nov Qwen work is historical Flash-Next; it is not a Qwen4 baseline.
- TG/tok/s/ID/s concern generated IDs; PP concerns prefill. Separate cold start, RESTORE, TTFT,
  inter-token latency, total time to a **correct** result and success rate. A capped or wrong answer
  has no time-to-success. Grades such as 118/118 count grader checks, not independent tasks.
- Greedy ID agreement is weaker than full-logit/state parity. Fixed-placement parity is weaker
  than live equivalence. Changing CPU/GPU assignments can change arithmetic, even on forced IDs.
  Do not sum gains or trace spans from different series; trace gaps are not proven CPU stalls.

## Qwen4-35B-A3B on gfx1031

### H-qwen4-decode-roofline — residency, graph size and the CPU leg

- **Active scope (operator, 2026-12-08):** native W2 only. Stop W3/W4 optimization and preserve earlier measurements as history. At the tuned 136.9K original-weight W2 median, **19.05 ms/round** versus **15.20 ms** for 120 TG at the measured yield. Those figures describe the then-installed original draft. After the operator removed the old files, compare IQ4_NL and Q8_0 Engram on the same renamed graft split before returning to verifier work. [Scope and budget](H-qwen4-decode-roofline/README.md#active-scope-native-w2-only-2026-12-08).

- **Q4_0 KV and larger resident cache (deployed, gfx1031):** operator chose all-DEVICE physical 200K Q4_0. Same ELF at c2560 used **827.32 MiB less VRAM** at startup after accounting for the idle readings. At c3200 it fills **3,606 vs 2,881** slots; the guarded 65,516-ID code continuation gives **1,159.64 PP / 92.89 TG** on 128 IDs and **90.4%** cache hits, minimum free **1,664.75 MiB**. Guarded live startup and `/health` passed; W2, original weights, T4096 and Q8_0 rollback stay. This is not a matched Q8_0 performance/ID comparison or sustained AgentOps TG. A separate frozen-placement near-cap worker reads 198,000 IDs at **1,124.50 PP**, then matches all 64 IDs and canonical W2 state through STOP/SAVE/RESTORE; the guard minimum is **1,673.52 MiB**. [Deployment and near-cap witness](H-qwen4-decode-roofline/README.md#deployed-baseline-200k-q4_0-and-c3200).
- **256K OpenCode compaction on 350K physical Q4_0 (deployed, gfx1031):** OpenCode V2 `min(284,000, 350,000) − 28,000` makes the history threshold 256,000 and leaves the configured output limit at 64,000. In one guarded B/A/C AgentOps series with the installed mapped-combine ELF, 350K/c2560 and 200K/c2560 match **372 raw IDs**, parsed SSE, reuse, 170/199 keeps and hits. B runs at **1,201.45 PP / 89.13 TG**, 1,850.29 MiB minimum free VRAM. Compared with 200K/c3200, the 725 fewer resident slots reduce hits **88.16% → 83.76%** and the trajectories differ from IDs **65 / 26 / 9** (zero-based). Do not attribute timing between different outputs to the larger KV alone. The isolated v2.4.5 mock compacted at 256,000 and not at 255,999. Live OpenCode crossed from 247,254 measured to about 257,000 estimated, completed one automatic summary and continued with the correct readiness code. [Limits, paired evidence and rollback](H-qwen4-decode-roofline/context-350k.md).
- **Integrated Q4_0 checkpoint parity (direct worker):** private `28177895`, physical 200K all-DEVICE c3200, original draft weights, absolute 8-cell/64-swap clock. W1/W4 matched 128 raw IDs, committed routes, swap counts and canonical state; STOP before decode and symmetric cross-cap RESTORE pass. The neutral retry ran 8 W4 and 2 W3 windows. The guard minimum was 1,666.63 MiB. This clears same-weight direct state, not HTTP, paid widths or rollout. [Build and witness](H-qwen4-decode-roofline/README.md#integrated-q4_0-width-and-checkpoint-witness).
- **Q4_0 live HTTP lifecycle (private pair):** integrated `28177895` graft W4 + frontend `e00f9533`, physical 200K c3200 8-cell/64-swap. Bounded AgentOps, cancelled decode and same-prefix retry (32,758 IDs reused), named tool and result without drafts, resumed W4, long reasoning and green/red/green then text all pass. Guard minimum **1,674.95 MiB**. The private parser fixes a separate compact `</think>` boundary; stock parser and raw-ID/HTTP restore equivalence are not demonstrated by this witness. [Evidence](H-qwen4-decode-roofline/README.md#integrated-q4_0-http-lifecycle).
- **Paid Q4_0 width screen (E2E, no rollout):** on physical 200K c3200 AgentOps (54.6K/81.1K/136.9K), released original/graft legacy W2 gives **88.70/92.78 TG**; draft survival improves but two tool patterns and completion counts change. Private graft with 8-cell/64-swap placement gives **83.78/74.09/73.75 TG** at W2/W3/W4, matching streamed payloads and counts, not raw IDs. W1 stopped at **1,508.14 MiB** against the 1,536 MiB floor. No 120 TG, unconditional widening, or deployable graft gain shown. [Paid curves and receipt scope](H-qwen4-decode-roofline/README.md#paid-q4_0-agentops-baseline-and-width-screen).
- **Q4_0 full AgentOps phases (E2E diagnostic):** physical 200K c3200, graft and 8-cell/64-swap. **731 raw IDs** and SSE match across W2/W3/W4. W2's last turn includes three verifier windows of **0.35–0.97 s**; excluding them and their five IDs gives **81.01** vs measured **61.34** TG, and **83.40** in the separate paid arm. At 81.1K, even subtracting booked CPU+adapt leaves **1.53–2.14 ms/round** to reach 120 TG at the observed yields. Out-of-prefix draft-head IDs explain at most **5/80, 4/158, 7/212** first rejections as a representability condition, not a causal quantization test. Do not rank widths by this diagnostic; measure the GPU verifier and untraced holdouts. [Phase evidence](H-qwen4-decode-roofline/README.md#q4_0-agentops-raw-ids-and-round-costs).
- **Q4_0 scope of width-only changes (SIM):** the hindsight block selector reaches **88.66 TG** on nonslow 136.9K blocks vs **81.12/81.79/76.59** observed W2/W3/W4; no same-placement proof or live policy. Causal lookup on the held-out Q4_0 turn has **13/26** late W4 keeps and pays **98.89 ms** to save **99.41 ms** in rejoined rounds. No sustained lookup integration; revisit only with independently qualified short-turn reuse. On the paid 136.9K schedule, crediting every already offered slot without extra reseal yields at most **94.31/110.80/111.63 TG** in that accounting for W2/W3/W4; do not infer a better draft’s rerouted schedule or claim 120 from depth alone. Q4_0 c3200 route replay does not support a smaller global swap cap; ordered commit overlap is a small, unqualified seam. [Conditions and receipts](H-qwen4-decode-roofline/README.md#q4_0-follow-up-screens).
- **Exact Q4_0 decode kernel leaves (MICRO, gfx1031):** DPP scorer+ballot top-k match device bytes on long synthetic W1–W4 and edge fixtures; at 136.9K W2 captured pair drops **196.44–198.06 → 96.70–114.47 µs**, advance to same-ELF real AgentOps. Packed V nibble pairing is exact but suggests only **~0.04 ms/W2 round** across ten visits; decode HC up→mix is exact yet slower, **1.87→2.44/2.45 ms** median at W4 over 80 reads. No HC or attention integration; do not conflate prefill. [Leaf receipts](H-qwen4-decode-roofline/README.md#q4_0-follow-up-screens).
- **Q4_0 QSA selector (paid E2E, private):** graft live W2 at 136.9K **84.10/83.65 → 88.13/85.64 TG** (paired +4.79%/+2.38%); a separate graft diagnostic matches all **731 raw IDs**. Original-weight legacy W2 then repeats the 136.9K gain **90.24/91.71 → 94.94/96.52 TG** (+5.21%/+5.25%), with **−0.08%/−0.28% PP** and identical 343 completion counts, parsed SSE and hits. Shorter turns and whole-chain pairs remain mixed. Guard minimum **1,786.74 MiB** on the original paid series; service restored without either kernel. Separate original W2 witness matches all **343 raw IDs** and the frozen 198K overlay pair matches **64 IDs**, **31/32** drafts and canonical state against the deployed control. Build, measure and qualify the explicit native-W2-only dispatch separately; broad overlay remains private. [Matched arm data](H-qwen4-decode-roofline/README.md#original-weight-qsa-comparison-and-exact-graft-ids).
- **Scoped native W2 QSA selector (removed):** private `bc7a00c8` passes **343 raw HTTP IDs**, SSE/hits and the 64-ID near-cap canonical continuation on gfx1031. Its paid pairs improve 136.9K decode **+3.41%/+4.96%**, but whole-chain TG falls **−3.28%/−2.26%**. The selector was not active at 54.6K; don't attribute that turn's slowdown to it. Staged implementation removed; never committed to `main` or deployed. [Scoped result](H-qwen4-decode-roofline/README.md#scoped-w2-selector-removed).
- **Original W2 verifier attribution (TRACE):** 12 actual 136.9K W2 calls with BOOTTIME join **±40 ns**, all 343 wire IDs/SSE/hit/trajectory parity. Trace adds median **3.92 ms** versus the matched historical per-cell phases. **15.47 ms** covered, **5.13 ms** uncovered in `Verifier::run`; the latter is predominantly short internal edges, not measured CPU stall. Of **1.385 ms** plan-wait/copy dispatch time, **1.214 ms** overlaps the traced layer-0 graph launch. Layers 1–39 together cover only **0.159 ms** for this kernel. No evidence to rewrite hit planning or to extrapolate saved wall from traced unions. [Selective trace](H-qwen4-decode-roofline/README.md#selective-w2-verifier-trace).
- **IQ4_NL vs Q8_0 Engram (paired E2E, no rollout):** on the same renamed graft, native W2/Q4_0 physical 200K/c3200/T4096 with SSD direct, sampled `high` and real tool returns. Strict grade **7/14→6/14**; six joint passes have Q8_0 median time ratio **1.126×** (two faster). Post hoc credit for correct fenced values with prose ties **13/14**; over 12 joint passes Q8_0 median time ratio **1.125×** (five faster). 54K fenced-correct time has opposite signs across seeds; billing has one exclusive solve each. Both arms fail a separate **136,691-ID** repository holdout with two real tool calls and 384 grader cases, so the Q8_0 136.50 s failed attempt is not time-to-correct. Keep embedded IQ4_NL; raw decode averages of different sampled trajectories do not isolate the Engram's compute cost. [Paired method and receipts](H-qwen4-decode-roofline/README.md#paid-time-to-a-correct-solution).
- **Original W2 verifier wall and certified head (diagnostic + MICRO):** tuned original-weight Q4_0/c3200/200K legacy W2 matches **343 wire-reference IDs**. At 136.9K: **19.57 ms/round**, **17.66** verifier, **1.28** proposal, **0.48** seal, **0.14** adaptation. The verifier alone exceeds the **15.20 ms** total budget; deleting the recorded **2.85 ms** CPU drain alone would still miss it. Three real near-cap W2 head windows yield **78/12/29** survivors of 248,320; GPU replay checks **1,489,920 logits and bounds**, argmax and forced overflow, and saves **0.439–0.461 ms/head** with an equal-size Q8_0 bitplane re-layout. Eight actual greedy 136.9K AgentOps W2 windows confirm **71–845** survivors, **3,973,120** logits and bounds checked and **0.435–0.472 ms/head** saved. Keep private: the nibble layout cannot alias stock W1/prompt/NextN readers, and raw plus the high plane costs **242.5 MiB**. The greedy screen cannot supply sampled HTTP. A CPU check of exact top-20 for the same eight greedy operand pairs gives **4,565–23,510** candidate rows to rescore and exceeds the **4,096** cap in all eight. The stock sampler tail can consume exact ordered tuples, but a larger cap or tighter bound would still be needed. The same-size dense fallback leaf is bit-exact on W1/W2 but slower: W2 projection **1.4916→1.5167 ms** (+1.68%, 4/4 pairs), W1 **+0.58%** (3/4); gate fails, certified head closed (rejected for this layout). This is not a paid AgentOps TG claim. [Phase and head receipts](H-qwen4-decode-roofline/README.md#original-w2-verifier-wall-and-certified-target-head).
- **Original W2 CPU singleton gate/up (MICRO + EST, rejected):** exact Zen 3 AVX2 variants match **400,896 FP32 values**, but timed leaves project only **0.010–0.016 ms/round** against **0.35 ms** with full exposure and ideal eight-way work sharing. Historical route lookback covers only **3.7–7.8%** of singleton bytes per next visit at one guess per layer and reads **31.7–39.2 MB/round** unused. Revisit only with a different dataflow or a substantially sharper signal; no regular-path changes. [W2 cost screens](H-qwen4-decode-roofline/README.md#original-w2-verifier-wall-and-certified-target-head).
- **W2 mapped row copy + combine (MICRO):** gfx1031 Wave32, K8/N2048. **983,040** exact FP32 values including delayed producer and signed zero. One/two synthetic CPU misses per layer: **0.492/0.488 → 0.247/0.261 ms** over 40 graph pairs. Clears the **0.18 ms/round** leaf gate; cannot price lost overlap with the actual shared branch. Private paid ABBA on renamed weights matches **349 raw IDs**, SSE, reuse and hits, **89.03/92.71→93.76/93.76 TG** (−1.063/−0.227 ms per W2 round), but chain wall moves **−6.83%/+0.81%** and the 54.6K reverse pair loses decode. The same 198K STOP/retry and RESTORE cut agrees with independent installed-worker state and **64 IDs**, plus one-row and seeded W2 controls. A repeat BAAB saves **0.235** (outlier turn removed) / **0.309 ms** per W2 round. **Accepted (E2E) for RDNA2 native W2:** the main rebuild against the installed ELF matches **349 IDs**, SSE, reuse and hits, **93.50/93.88→95.15/94.75 TG** (0.349/0.184 ms per W2 round), PP not slower, chain wall −1.89%/−1.12%, and the 198K STOP/RESTORE cut. Dispatch in `Verifier` (`native_moe_combine_multi_hits_mapped`), gated by `w2_owner8_` and RDNA2. Installed in production on 2026-12-08 (ELF `f3c6ad26`). [Leaf, paid and promotion](H-qwen4-decode-roofline/README.md#w2-mapped-cpu-row-copy-and-combine).
- **W2 resident GU+down payload census (TRACE + EST):** 480 actual resident layer plans from W2 windows 13–24 at 136.9K, with 349 IDs/SSE/hits equal to the control. Logical GU+down payload **620–787 MB** per window (mean **719.6 MB**) against the **833 MB** screen; 2.13 ms at 337.8 GB/s versus the historical 3.07 ms kernel time. A resident layout trial is not excluded but must be measured before the join on real plans. [Census](H-qwen4-decode-roofline/README.md#w2-resident-gudown-payload-census).
- **W2 HC-up TSUM (MICRO, below gate):** exact gate/product/mixed and canaries with 80 real Q6_K matrices and proxy inputs on gfx1031. **0.177/0.176 ms** saved including mix (ABBA/BAAB), below **0.20 ms**. VGPRs **35→53**, unchanged 576 B LDS, no scratch or occupancy loss in this build. No live integration; revisit only with materially lower reduction/codegen cost. [HC-up leaf](H-qwen4-decode-roofline/README.md#w2-hc-up-tsum-did-not-reach-its-leaf-gate).
- **Raw Q5_K shared-Y and certified head screens:** shared Q8_1 fragments and compensation give exact wide GDN products but project only **0.078 / 0.577 ms** over 30 layers (W3/W4, guarded leaf, **1.00 ms** gate). Leave it private. Fixed INT4 top-R cannot certify the original Q8_0 argmax; a safe bound leaves **74.80% or 8.72%** of real-weight sample rows on two FFN Q8_1 proxies. Do not pick a GPU shortlist from these proxies; price actual target Q8_1 and packed fallback before building progressive screening. [Evidence and limitations](H-qwen4-decode-roofline/README.md#two-wider-verifier-discriminators).
- **Residency (E2E, deployed candidate):** the shipped profile was ID order with `--adapt-every 0` (24% hits at 32K). Decode routing is concentrated per request and per task type (prompt routing does not predict it). Mix-6 decode-trained profile + `--adapt-every 1 --adapt-swaps 32` + `--expert-cache 2560`: 88% hits. Moving experts between CPU (Q8_K) and GPU (Q8_1) changes greedy tapes; teacher-forced KL 3.6e-3 equals a same-share placement reshuffle (perturbation floor). [Report](H-qwen4-decode-roofline/README.md).
- **Exact verify work (E2E, committed):** per-window native HC read, Q6_K n_in=256 kernel, 256×8 window router, fused HC element-wise stages + Q8_0 pair launch, half-warp n_ff-512 IQ downs, RDNA2 defaults for FUSE_HITS/FUSE_WAIT/LFUSE and the forked shared expert. 32K W2 42.1 → ~80 tok/s, 64K 41.0 → 73–82 tok/s on RX 6700 XT with the candidate config.
- **Critical path:** per layer GPU pre-work (~200 µs) + max(CPU misses ~45 µs each + 10 µs, GPU resident experts) + combine. Empty graph node ~2.8 µs in a serial chain, but node cuts stopped paying once the shared expert forked (QFUSE −80 nodes: 0). The GPU waiting for the host plan is not critical (device hit plan neutral). Dense GEMVs are within 10–15% of a 338 GB/s streaming ceiling.
- **Wave 2 continuation (E2E, committed 2026-12-06):** no empty PCIe-lane nodes, IQ decode through `v_perm`, fused top-k + doorbell, the routed-expert chain kept on the main HIP queue (capture order decides the queue), RDNA2 defaults TSUM + W2 owner8, HC SiLU inside the Q6_K up projection, multi-block greedy picks: 32K window p50 19.4 → 18.47 ms (~86 → 90 tok/s), hashes and IDs identical. Node cuts pay ~1 µs per node. Neutral or slower: `--spec-split`, `HSA_ENABLE_INTERRUPT=0`, packed Q6 heads, saved-delta GDN commit, multi-row Q6 head. A round is now ~16.9 ms window + ~1.9 ms GPU-bound NextN + 0.4 ms pre-launch host. [Report](H-qwen4-decode-roofline/README.md#wave-2-continuation-2026-12-06-node-cuts-queue-placement-rdna2-defaults).
- **Native W3/W4 with the target-anchored chain (prototype):** draft-3 conditional acceptance 0.21 → 0.55 (draft 2 unchanged ~0.5); still loses (12.0 / 12.7 / 14.4 ms per token for W2/W3/W4) because a third verify column costs +2.3 ms of ALU-bound multi-column GEMV plus CPU and proposal. Revisit when per-column GEMV cost drops.

- **Native NextN checkpoint identity (production fix on main):** the two local GGUF variants have the same legacy file samples but different full NextN loader-view digests. With `3576a8e6`, actual c1792 gfx1031/ROCm 10.2 workers using the same pack and full physical 200K restore their own state exactly; the graft rejects the old SAVE before payload and preserves the live state. Pre-fix native NextN sessions are deliberately refused. [Regression and MTP3 handoff](H-qwen4-decode-roofline/README.md#native-mtp3-and-refreshed-weights-2026-12-07). This does not qualify the graft for deployment or establish a TG change.

- **Graft-only W2 (E2E worker, frozen c1792 all-DEVICE):** 32K ABBA, all 256 IDs match, original **103/152** vs graft **104/151**; yield **1.6732→1.6842**. TG **74.91 / 77.72 / 73.59 / 73.98**; no repeatable speedup. At measured graft yield, 120 TG needs **14.04 ms/round** rather than **21.67–22.88**. Higher-depth results must be measured independently. [Receipt summary](H-qwen4-decode-roofline/README.md#graft-only-w2-contrast-32k).

- **Native graft W4 target parity (partial, bounded 36K physical lab):** c1536 and frozen all-DEVICE, real 32K code, W4 versus W2 matches all 64 committed target logit rows and emitted IDs (60 actual W4 rows). Yield **1.8286→2.6667**; **40/68** drafts accepted across three depths, all accepted-prefix lengths observed. This is not a 200K, live-placement, state, or untraced timing qualification. [Receipt](H-qwen4-decode-roofline/README.md#first-actual-w4-target-logit-witness-32k-bounded-lab).
- **Frozen graft W1–W4 (bounded 36K physical, c1536):** all five guards and all 256 greedy IDs match. W4 yield **2.1695** vs W2 **1.7067**, W4 per-offer depths **78/117, 43/116, 17/116**. The resulting 120 TG budget is **18.08 ms** W4 vs **14.22 ms** W2. W4's one 58.99 TG arm vs W2's 16.86/18.24 is not a speed claim; widely different PP and GPU-reach wait, all retained. [Widths](H-qwen4-decode-roofline/README.md#untraced-frozen-width-screen-32k-bounded-lab).
- **Frozen physical 200K widths (E2E worker):** same warm c1792 worker and restored 32K frontier, all nine 256-ID sequences and canonical end states match. W2 **78.61–81.33 TG**, W3 **72.87–73.31**, W4 **64.80–65.12**. W4 adds 27% yield vs W2 but round cost rises 53–59%. Do not make W4 a fixed default; revisit with measured verify savings or higher survival on the same trajectory. [Width and state receipts](H-qwen4-decode-roofline/README.md#physical-200k-same-frontier-width-screen-and-paid-agentops-rounds).
- **Paid W4 AgentOps phases (E2E diagnostic, frozen 200K c1792):** full 54.6K/81.1K/136.9K HTTP turns, same streamed content and tool calls, **65.36→55.73 TG** at **1.810→2.518 IDs/round**. W4 verifier **41 ms**, of which the host drains **23–24 ms** of cold expert work. 120 TG needs **20.98 ms total**, about **17 ms verify** at the observed proposal/seal cost. Test live placement before treating this miss rate or CPU cost as the hot floor. GPU activation reuse is a separate lever, not a substitute for placement. [Phase receipts](H-qwen4-decode-roofline/README.md#physical-200k-same-frontier-width-screen-and-paid-agentops-rounds).
- **Live AgentOps width costs (E2E diagnostic, physical 200K c1792):** one guarded graft arm per cap at 8 cells/64 swaps; the three full HTTP turns match all 815 target IDs and SSE payloads across W1–W4. W2 **74.50**, W3 **72.65**, W4 **63.75 TG**; even without the first turn, **75.10 / 73.28 / 68.37**. The longest turn pays CPU **5.69 / 7.94 / 9.33 ms** per round and GPU reach **12.44 / 13.85 / 15.31 ms**. Width costs outrun yield; keep W2 as control. W3 needs a smaller win to break even, and at current yield even removing booked CPU+adapt time alone is insufficient for 120 TG if other costs stay fixed. No exact Prefill or route/slot-parity claim. [Live phases](H-qwen4-decode-roofline/README.md#live-agentops-width-costs-physical-200k).
- **Cold-expert follow-ups (Q8_0 c1792):** exact CPU down reuse projects only **0.20 ms/round** on the captured IQ4_XS W4 groups. Halving committed exchange cap saves transfers but models **+0.114 ms/kept row** on the observed wide retry with signs sensitive to prices. No width or placement change from these results; use actual Q4_0/c3200 routes to reprice. [Evidence](H-qwen4-decode-roofline/README.md#live-cold-expert-follow-ups-q8_0-control).
- **Committed W4 serving (partial, 36K physical):** live adaptation and SSE prefix reuse worked on two bounded 32K AgentOps turns (**57.6/77.1 TG**, 32,233 reused on turn two). The next, forced named tool request was rejected by the committed sampler gate; the Qwen4 non-thinking preset requests penalty history, distinct from explicit `logit_bias`. A private W1 fallback passes host tests; do not qualify the existing live policy or infer W4/W2 speedup. [HTTP receipt](H-qwen4-decode-roofline/README.md#first-live-committed-w4-http-turns-and-request-fallback-blocker).
- **Committed-cell fallback (partial HTTP, direct parity, physical 200K):** private `b09894fe` c1792 served named tool/result with zero drafts, resumed wide drafting, and matched streamed STOP/retry with 32,758 cached IDs. No single combined HTTP scope passed: the final rerun passed retry/tools/reasoning but the third vision answer had no final text. Independent W1/W4 workers matched **128 raw IDs**, ordered committed routes, boundary swaps and canonical end state for bias, seeded sampling, penalties and neutral retry (14 W4 windows). STOP before decode and own-anchor RESTORE pass; no cross-cap restore or integrated exact-Prefill gate. [Receipts](H-qwen4-decode-roofline/README.md#live-cell-clock-http-witness-physical-200k).
- **Wide dense Q5_K correction panel (partial, gfx1031):** guarded leaf exact with charged packing. W4 median projects a **0.55 ms/round loss** with 2/8 wins; W3 noisy **+0.68 ms** becomes **+0.11 ms** without the biggest pair. Do not integrate or assume the static ISA savings translate to a wide verifier win. [Leaf](H-qwen4-decode-roofline/README.md#decode-leaf-evidence-nextn-plan-and-iq3-resident-reuse).
- **NextN on-stream plan (partial, guarded gfx1031 leaf):** byte-exact K8 plans, expert parts, ordered FP32 combine and fail-closed invalid IDs. The removed seam is only **~50 µs/proposal** in old traces, so its full W4 opportunity is **~0.15 ms**, not a primary TG lever. Qualify separately on a matched model before any promotion.
- **Carnelian activation IL (rejected at leaf gate, gfx1031):** actual device Q8_1 and resident plans from 12 true W3 and 12 true W4 rounds, 16 layers, frozen c1792 and physical 200K. Full GU, SwiGLU, down and inactive bytes match; after paying for packing, R1 loses and R2 saves only **0.010–0.014 ms W3 / 0.045 ms W4** across the 16 layers, below **0.60/0.80 ms** gates. No full-worker integration; revisit with reuse that amortizes or removes the pack. [Leaf receipts](H-qwen4-decode-roofline/README.md#decode-leaf-evidence-nextn-plan-and-iq3-resident-reuse).
- **IQ3 resident predecode cache (rejected at leaf gate):** real weights/route replay, generated activations, paid W2/W4 gfx1031 check. W2 loses even when hot; one W4 L0 refill erases the hot win against the equivalent raw kernel, while L8 raw wins hot. Backing expansion would penalize physical residency. Revisit only with a no-expansion reuse design or measured, materially different fill amortization. [Leaf receipts and scope](H-qwen4-decode-roofline/README.md#decode-leaf-evidence-nextn-plan-and-iq3-resident-reuse).

### H-qwen4-prefill-roofline-1k — compute and transport are different limits

- **Batched NextN prompt append (E2E, accepted 2026-12-05):** `Prefill::nextn_prompt` writes the native NextN block's prompt K/V and indexer keys per chunk with batched MMQ products instead of per-row MMVQ. MMQ + T4096, same build: 64K **914.62→1,056.67**, 16K **916.82→1,028.87** tok/s; target IDs equal, W2 acceptance unchanged (16/18; 109/146 vs 110/145). Draft K/V are not bit-identical to the old path. Removed `STRATA_NEXTN_PROMPT_CHUNK`. [Report](H-qwen4-prefill-roofline-1k/nextn-prompt.md).
- **Large chunks (E2E, accepted 2026-12-05):** Same `96e246b9` binary, `STRATA_MMQ_KQ=1 STRATA_DENSE_MMQ=1` and `--prefill 4096` (1,367 lent slots): 16K **288.70→926.77**, 64K **278.40→895.41** tok/s; expert DMAs 64K **850,390→148,864**, `wait copy` 21 ms at 16K. Fast T512/2048/4096 give the same IDs; T8192 does not borrow and hit the guard's VRAM floor. Arithmetic differs from production (first-window KL 2.9e-3 / 2.6e-2 nats on two texts; teacher-forced top-1 misses 396 vs 400 of 1,024); deployed by operator decision. Next limit: native NextN prompt append, ~0.14 ms/token (1,055 tok/s at 16K without MTP). [Report](H-qwen4-prefill-roofline-1k/large-chunk.md).
- **Trace:** Production `96e246b9`, RX 6700 XT, original UD-IQ3_S, T512/200K capacity. On the 4K diagnostic tape, 51,694 expert DMAs total **78.358 GB**; **3.079 s** DMA service at **25.45 GB/s**, of which **2.390 s** coincide with trunk kernels. Neither the 0.689 s nonoverlap nor the 0.768 s `wait copy` event bucket is an exact removable stall. The trace slows PP from 273–279 to 204 tok/s.
- **Negative control:** Fixed T512 and 261 lent slots, stream-all on the same 32-slot allocation: 51,694→64,266 uploads, 273–279→224 tok/s, all 36 IDs equal. This does not test retained weights across batches.
- **64K diagnostic:** Production/expert-KQ/dense-only/both yield **278.40 / 398.94 / 293.82 / 548.93 PP** on the same binary and prompt. The combined arm changes greedy IDs **30** and **34**; expert KQ alone matches this tape, not the earlier 32K witness. Dense saves 12.35 s without KQ vs 44.88 s with it. Copies barely change and lent slots change by three when KQ is on. Do not promote this arithmetic; the gain is not a PCIe-only result. [Evidence and next checkpoint](H-qwen4-prefill-roofline-1k/recon.md).
- **DOT4 micro:** Real 16-expert groups and original weights on gfx1031, PolyStrata signed DOT4 matches pinned MMQ for all five tested IQ products. Layer-8 GU quant + product **299→181 µs**, weight gather excluded. The Q4_K down leaf **179→100 µs** uses different activation scaling/sums and is *not* exact (1.925% rel. RMS vs pinned MMQ), but in this replay it reduces error vs FP32-out (2.128%→0.946%). [Conditions and limits](H-qwen4-prefill-roofline-1k/dot4-replay.md).
- **Retention:** 64K production routes and placement account for **1,288.054 GB**, of which **1,275.773 GB** repeat a previously sent `(layer, expert)`. First-touch simulation with 256 MiB yields **713/409/254 GB** at spans **1,024/2,048/4,096**. Guarded fixed-T512 real-layer replay at those spans is bitwise exact: IQ MMQ **−22…−32%** wall; FP16/FP32 fallback **+3…+4%** wall. The 64K combined-MMQ reprofile's `wait copy` bucket increases **12.515→19.549 s** while the compute shrinks; don't sum copy savings and compute gains. [Conditions and next controls](H-qwen4-prefill-roofline-1k/recon.md).
- **Retention E2E:** With placement fixed per lane, all five engaged 64K slice arms match greedy IDs, live hashes and SAVE bytes within their arithmetic lane. The bank removes **4.08 s** exact and **12.03 s** fast at span 1,024 vs matching bank-off. Best exact **269.48→289.63** PP (span 4,096); best fast **516.33→560.18** PP (span 2,048). Exact span 2,048 regresses **5.82%**. One pass per arm, no change to default: a single-loop scheduler must remove the prototype's overhead before qualification. [Results](H-qwen4-prefill-roofline-1k/recon.md#engaged-64k-slice-prototype-separate-arithmetic-lanes).
- **Affine DOT4:** Matching activation sums, half scales and then the two-block reduction gives **559,104/559,104 Q4_K down** and **4,194,304/4,194,304 Q5_K GDN** output bits vs *pinned MMQ*, not vs production FP16/FP32. The exact down takes **116 µs** with quantization (stock MMQ ~181 µs including separate quantization); exact dense loses **1.382→1.470 ms**. Prioritize down in the fast lane, don't replace dense with this leaf. [Replay](H-qwen4-prefill-roofline-1k/dot4-replay.md#q4_kq5_k-affine-correction-isolated-from-dispatch).
- **Down-only integration:** On the combined-MMQ lane at T512/64K, replacing Q4_K down in 16 layers while holding gate/up and the scheduler fixed preserves IDs, live state and v2 SAVE bytes; copies are unchanged. The single pair reads at **451.73→506.07 tok/s**; its control is below earlier measurements, so repeat before claiming the wall gain. This is not parity against production. [Engine receipt](H-qwen4-prefill-roofline-1k/dot4-replay.md#live-down-only-fast-lane-test).
- **Ragged dispatch:** Exact original tile body on gfx1031, **208/208** real products pass FP32 bytes and canaries. **83,448→43,152** launches, **−2.47%** summed hot product time but **+3.27%** fresh table wall. Removing empty tiles does not remove live tile padding; don't add the standalone synchronous metadata upload. Test with merged rows and piggybacked metadata before considering engine integration. [Evidence](H-qwen4-prefill-roofline-1k/aggregation.md#ragged-worklist-independently-measured).
- **Merged expert rows:** Guarded real eight-batch gfx1031 replay at constant J32 cuts product+prep **48.61→22.15 ms** and **45.67→20.44 ms** for layers 8 and 16 at span 4,096; Q8 and down rows match pinned MMQ. Layer 16 is not legacy FP16 arithmetic, and the timing excludes host work, PCIe and combine. Actual combined 64K router ranks need up to **51.1/97.7/176.6 MiB** FP32 contribution storage at spans 1,024/2,048/4,096 with ordered retirement. Start with a simple 64 MiB Dm buffer at span 1,024. [Results and conditions](H-qwen4-prefill-roofline-1k/aggregation.md#guarded-merged-row-replay-on-gfx1031).
- **Merged spans in the engine:** private layer-major build, span 1,024, bank off in both arms, only layer 8 (IQ3_S/IQ4_XS) merged two T512 microbatches. On gfx1031 at 64K, all 36 IDs, W2 16/18, live hashes and v2 SAVE match; copies **850,390→841,543** (12.90 GB less H2D), PP **284.79→286.15** on one pair (noise). STOP/SAVE refusal/RESTORE pass in the 1,029-ID smoke, whose first span drops **292→168** copies as the tape predicted. Widen to all IQ MMQ layers before judging speed. [Engine proof](H-qwen4-prefill-roofline-1k/aggregation.md#layer-8-engine-proof-on-gfx1031).
- **Reclaim policy, deployed ELF:** cold 64K ABBA stock **283.31/284.06** vs `GPU_PINNED_MIN_XFER_SIZE=1048576 HSA_USERPTR_FOR_PAGED_MEM=0` **283.37/280.40** tok/s; same copies, IDs, state and SAVE. Exact, no speed gain; don't promote it for throughput. [ABBA](H-qwen4-prefill-roofline-1k/dot4-replay.md#reclaim-policy-on-the-deployed-elf-cold-64k-abba).
- **Qwen4 long waits:** In the guarded 64K diagnostic, stock MMQ and IQ DOT4 both complete with identical IDs and state. The longest HIP waits overlap KFD queue suspension **1.869/1.926 s** and **2.503/2.860 s**, respectively. The earlier opt-in host-memory policy, applied to the DOT4 arm, removes USERPTR (145 allocations to zero), reduces prompt evictions **236→80**, and leaves SVM retries. The old 60 s watchdog was not reproduced; don't attribute it to DOT4 or claim an untraced speed gain. [Clock-aligned trace](H-qwen4-prefill-roofline-1k/dot4-replay.md#kfdhip-attribution-replay).

### H-qwen4-prefill-strata-native-i8-gfx1031 — the launch layout and the arithmetic are separate

- **Arithmetic (partial):** Strata `f60fcb314` slot/ring launch and packed decode are useful, but IQ moves the subscale into the integer dot; Q4_K down at `a389331b` uses FP32 activation scale/code sum and a per-32 affine epilogue. Pinned GGML needs a rounded FP32 IQ scale before the FMA, or a DS4 half scale/original sum and ordered two-block Q4_K correction. After fixing packed sign expansion the private leaf matches 67,108,864 down words per layer at layers 8/16 over seven shapes, but best takes 24.35/26.19 ms vs 18.51/18.68 ms stock on the merged T512 tape. Real T4096 (layers 0/8/16/24) confirms exact FP32 down for all three format pairs but the new Wave32 map is slower again. Direct blobs/unique activation addressing with the pinned 128-row body ties on 0/8 and loses ~3% on Q4_K down; no native tile advances. Revisit only with a shorter epilogue or a better measured issue/load schedule.
- **Memory (partial, E2E):** At 200,000 cells and cache budget 1,792, explicit T8192/R384 prices at 3,184.59 MiB vs 2,728.48 MiB lendable. The caller discards the smaller-chunk loan. R96 takes the existing 1,874-slot loan; T8192 reaches 2,712.98 MiB minimum sampled free with the same 1,536 MiB guard. All 64 IDs, W2 28/35, sampled residual and verifier logits match T4096 on the 32,745-ID tape. Different tracing prevents a speed claim; KV/state/SAVE and serving unqualified. Do not change KV residency to solve a loan-size problem. Untraced recurrence+dense 32K confirms T4096/R384 at 1,194/1,188 PP vs T6144/R384 at 1,183/1,125 and T8192/R96 at 1,182/1,094; no larger-chunk promotion.
- **Compute roof (MICRO/TRACE):** gfx1031 LLVM 24 register-only peaks of 38.98 INT8 and 19.47 FP16 TOP/s (median launches, no operand traffic). 32K current ELF sums 16.09 s of MMQ, but only 5.89 s over the four expert formats, so even 1.35× over that entire category alone does not reach 1,200 PP. Dense, attention and transport still matter.
- **Existing exact-path candidates (partial):** 32K recurrence-only trace: GDN recurrence + norm 2.630 → 1.078 s. At c1792/T4096, recurrence-only + dense direct (no CONVL2) gains **7.3% at 32K and 9.8% at 64K** (ABBA midpoints), all 64 IDs and W2 acceptance preserved, no measured decode regression in those series. At 32K, the new ROCm 10.2 ELF matches live SAVE digests with and without the flags, including committed K/V and recurrent state before and after the continuation; cold cross-restore and teacher-forced dumps match in both arms. Isolated c1792 HTTP vision/rewritten-turn/fresh-prompt checks pass. c2560 old live profile stops on the unmodified guard at **1,405.57 MiB** (1,536 MiB floor); no code default changed; see the later arena rollout below. Packed Q4 attention does not apply to Q8_0.
- **Follow-up leaves (partial):** fused SwiGLU→Q8_1 changed DS4 until contraction across the stock FP32 store boundary was disabled. Corrected D4/DS4 images and down are exact on four real layers and save ~0.3–0.4 ms per chain; 32K E2E overlaps A/A spread, so not promoted. A typical-width hint saves 0.68/1.20 ms on two layers of a real warm T512 append but not fresh T4096; keep the two regimes separate. Q8 pre75 row reuse and reduction variants match partials and merged output on synthetic fixtures, but timing overlaps the 32-query baseline spread and masked reduction regresses. Do not equate lower static ISA/VGPR totals with a serving win.
- **New measured leaves:** Aligning existing DS4 LDS reads on actual T4096 Q4_K down cuts isolated direct leaf time by ~11% on layers 16/24, byte-exact for all 67,108,864 output words per layer; full direct chains beat grouped stock by only ~0.3–0.4 ms. Separate gathered alignment from direct addressing before integrating. Allocating the actual 552 dense matrix sizes in one aligned arena saves 286.63/291.83 MiB in guarded sysfs ABBA; the isolated in-engine c2560 HTTP canary passed at 1,670.59 MiB minimum with 2,881 resident slots. Arena on/off matches 32K numerical and live state witnesses; this is a memory change, not a PP win.
- **Deployment:** `e5561ed2` ROCm 10.2 profile combines exact GDN recurrence and direct dense quantization with the new opt-in NativeDense arena. The live c2560 unit passed at 1,608.27 MiB minimum with 200K Q8_0 and 2,881 experts. Near-cap fresh 197,167 IDs ran at 1,145.4 PP; rewritten turn reused 197,166. Vision, auth and turn reuse passed; HTTP reasoning-off did not offer drafts. Arena↔legacy cold 32K SAVE restores reproduced W2 29/33 and 64 IDs. Old profile preserved; original inactive unit state restored. The production ELF untraced c2560 32K ABBA (arena on in both arms) gives 1,062–1,068 → 1,169–1,188 PP, +10.6% midpoint, exact 64 IDs and W2 29/33; TG ranges overlap.
- **Next leaves:** gathered Q4_K alignment gains ~0.4 ms on two real T4096 layers but only ~0.05 s estimated across a 32K prompt; gathered IQ4_XS alignment loses. Q8 pre75 smaller stripes are exact but slower on the 32-query unmasked workload. Q5_K 128×64 dense specialization is exact and only ~2–3% faster at T512 and on a real T4096 capture; dual-Y loses to the simpler candidate and compact tiles regress. No experimental kernel was promoted.
- **Next engine candidates:** Real T4096 Q6_K D4 dual-stage matches 33,554,432 FP32 words and 9,437,184 D4 bytes at both strides; isolated product 12.1 → 10.77 ms. XOR query LDS layout for Q8 pre75 keeps synthetic partials/merge exact and 32-query leaf ~4.7–6.4% faster; real same-stripe overlap only ~12–15% despite substantial whole-selection reuse. Q6_K coverage shrinks to 0.846 s with the actual K=2048 predicate (~0.09 s savings estimate). Neither candidate is an E2E win yet.
- **Parity boundary:** c1792 and c2560 restore the same 32K live SAVE, with adaptation frozen. First verify logits still differ at `--pcie-frac 0` and all 248,320 match at `--pcie-frac 1`; this is CPU-miss vs GPU-resident/staged arithmetic, not prefill-state drift. Compare with placement fixed and keep the shipped PCIe policy.
- **Held-out evidence:** c2560 preserves all 64 teacher-forced rows, sampled residuals and routes at 65,515 IDs. A group-local predecoded IQ GU slab is exact but slower on true T4096 (L0/8/16 19.69/19.50/20.13 vs 18.64/18.67/18.70 ms stock); reject the global slab round trip. Q8 pre75 real selected-ID/synthetic-value leaves match every partial and output and improve ~381–394 → 325–327 µs for XOR query LDS + paired V. HC norm + original software FP16 conversion passes complete leaf parity and short E2E, not yet a long timing win.
- **Dense Q5 update:** With the wide DS4 activation-window load, genuine T4096 Q5_K N8192/K2048 goes 10.38 → 8.86 ms and matches 33,554,432 FP32 words at both strides. 210 qualifying production trace launches cover 2.173 s; estimated ~0.32 s saving, pending integrated A/B. The extra dual-stage panel loses to the single-stage wide tile.
- **Integration gates:** Dense Q6_K actually replaces 70 launches (~0.84 → 0.755 s), with 32K output/state probes exact; untraced A/A spread hides that change. Q8 swizzle A/B without the kernel-target define did not engage; discard its speed numbers. Q6_K HC up→mix avoids the FP32 gate image, matches every gate/mixed image using original weights and synthetic operands at T4096/4073, and drops ~2.67 → 1.89 ms per pair. The 32K c2560 scratch integration engaged all 640 trunk launches and matched forced outputs, routes, sampled residuals, and W2; the affected buckets fell 2.658 → 2.208 s. Untraced and persistent-state qualification pending.
- **New held-out screens:** Arena-backed c2560 fits T8192/R384 (2,211 borrowed slots, ≥1,663.55 MiB free in two 200K diagnostic passes); matched 32K residual/logits/IDs/W2, no qualified speed claim. Register-only IQ3_S sign permute gives ~10% per product on true T4096 and exact GU/down; LUT is slower and grid-only fails one parity screen. HC norm/cast mode 1 reaches 1,205–1,208 vs 1,174–1,187 PP on the 32K scratch ELF with exact IDs/W2. Its production gates are still open.
- **HC holdout and QSA bounds:** HC norm/cast 64K preserves IDs, W2 30/32, teacher-forced logits, residual samples and routes, but A/A (1,068/1,187 PP) straddles B/B (1,144/1,181 PP). On late layer-9 QSA selections, within-stripe duplicate cell reads are only 9.25%/7.85% for adjacent query pairs at 32K/64K; whole-list overlap is not an achievable bandwidth saving without extra data movement.
- **Narrow HC release screen:** The exact c2560 32K forced pair replaces 640 norm-and-cast pairs, reducing total traced spans 27.647 → 27.139 s. All A/B IDs and W2 match; untraced 1,193/1,208/1,087/1,177 PP is not a deterministic gain. Repeat timing instead of treating one B below baseline as an outlier by assumption.
- **Reuse and sign checks:** Pointer-only MoE GU/H aliasing on the actual arena expert source matches three sampled groups' complete planes and adjacent-row canaries; it frees no VRAM. The narrower HC norm release candidate passes live state hashes, STOP/rewind and both cold restore directions at c2560. Register-only IQ3_XXS sign permute keeps 33,554,432 GU and 67,108,864 down words exact, L0 GU ~10.9 → ~9.7 ms. For Q8 selected attention, direct Q + V4 is exact but slower than V2 (~342 vs ~290 µs dense synthetic, ~380 µs stock).
- **HC repeat, accepted for the 32K opt-in:** On the same c2560 release ELF, all four adjacent pairs favor HC norm/cast in reverse-order and forward-order checks, with medians 1,165.33 → 1,197.24 PP (+2.74%) and exact IDs/W2. Preserve the earlier slow candidate run and noisy 64K timing as limits. TG ranges overlap (medians 82.88/80.66), decode dispatch unchanged. No general RDNA2 default change.
- **HC live rollout:** `f9b8aa6c` first stopped after health at **1,465.74 MiB**. The identical ELF passed at **1,707.41 MiB** with more idle VRAM (11,350.84 vs 11,134.11 MiB), unchanged c2560/200K and a passing HIP probe with no fresh diagnostics. Auth, vision, rewritten turn, 197,167 fresh IDs and 197,166 reused passed. Not an A/B of VRAM usage. The 96 drop-in selects HC on the next start; `e5561ed2` rollback remains and the unit is inactive.
- **Eight-path Prefill deployment:** original all-DEVICE c2560 and Q8_0 physical 200K policy retained; source `05331a86` and exact ROCm 10.2 ELF `3334a743…ae21` installed and selected via drop-in 97 by operator direction, with HC drop-in 96 and ELF retained for rollback. Original W2 and GGUF unchanged. Later live startup passed on the actual unit (2,881 slots, 1,606.11 MiB free after load). No prompt was run. 1,350+ PP figures still refer to the measured split profile, not the rollout. [Current profile](H-qwen4-prefill-strata-native-i8-gfx1031/README.md#current-qualification).
- **New engagement and fusion results:** Actual 32K Q8 direct-query + V2 replaces 10,230 calls (3.872 → 3.022 s of chunk span), with exact forced logits, routes and residual. Untraced prototype ABBA at c2560 before HC gives 1,148.45 → 1,170.41 PP (+1.91%, 64 IDs and W2 exact); cleaned HC-stacked ELF builds and passes 53 CPU admission cases, but needs its own A/B and state gates. Fully fused grouped GU→Hq is bit-exact on real T4096 L8/L16 including GU/H/Hq/down and canaries, but full chains save only ~0.16–0.20 ms/~0–0.08 ms, below the earlier detached epilogue screen. Keep it as a bounded-dataflow candidate, not an engine speed patch.
- **Real attention / compact arena:** Direct-Q/V2 matches 131,072 real attention words and stock chunk scratch on each independent 32K/64K operand replay (~372→294/291 µs). The reduced MoE carve keeps c2560 T4096/T8192 diagnostics exact and 1,377/2,211 slots lent; no free-VRAM or speed win from the carve alone. INT8 indexer score estimates alone change provisional selection in 1,019/1,024 CPU-real rows versus an FP64 oracle. Retest only as an interval screen with exact rescoring, full weighted ties and real overhead.
- **IQ3 actual dispatch:** 3,982 alternate grouped IQ3 kernels in the forced 32K pair, outputs/routes/residual bytes and W2 exact. S GU/down save ~117 ms together, XXS GU adds ~61 ms despite winning on a single captured layer. No production speed claim; screen S alone if justified.
- **Dense Q5_K coverage:** Wide DS4 passes both strides and real T4096/T4073 operands for gate/QKV/SSM out. Full gate 5.18 → 4.44 ms, full SSM out 5.28 → 4.48–4.52 ms; tail gain ≤~2%, so leave tail on the pin. Full shapes cover 630 launches with ~0.64 s estimated savings. HC-stacked gfx1031 trace confirms 630 replacements, 90 pinned tails, exact residual/routes/logits/64 IDs/W2. Typical QKV/gate/SSM spans are lower, but the raw full-product sum rises 4.933→5.629 s with very long spans in both arms (up to 521/821 ms for gate). This is not a wall-time win; retain all timings and judge the full candidate on guarded untraced pairs. First untraced wide arm stopped at 1,160.65 MiB, from 11,308.82 MiB idle, after the control completed. Early headroom dropped ~558 MiB during startup with no fresh diagnostics and did not return after exit. This is not a paired timing or a causal VRAM measurement. Rerun with sustained headroom; state was not run.
- **Headroom variability:** The unchanged 1,536 MiB floor stopped the c2560 legacy-loan control at 1,494.08 MiB and the HC-stacked pair-off control at 1,531.14 MiB, before either test ran its candidate. Preserve the floor and placement; rerun only with higher idle VRAM. No performance or parity inference from either attempt. A second Q8 pair-off run stopped at 1,535.82 MiB after starting at 11,372.94 MiB; even a higher idle reading did not last through the trace. Require sustained headroom, not just a prelaunch sample. Removing ROCprof for the forced Q8 comparison let both arms finish at 32K and 64K with an unchanged floor (worst sample 1,564.88 MiB, no fresh diagnostics). Both arms matched the prior HC logits, routes, residual samples and IDs/W2; pair-on reported the V2 symbol. This is parity and selection, not repeated E2E timing or a causal VRAM measurement.
- **HC-stacked Q8 speed inconclusive:** Successful host launches replace 10,230/20,470 width-32 kernel launches at 32K/64K, forced data is exact, both STOP/rewind SAVE digests match HC, and both cold cross-RESTOREs reuse 32,745 + 1 fresh with exact 64 IDs/W2 29/33. Untraced 32K ABBA/BAAB at c2560 gives median 1,176.81 → 1,187.42 PP (+0.90%), two adjacent wins/two losses, all 64 IDs/W2 exact; min free VRAM 1,605.13 MiB without fresh diagnostics. No stable E2E gain, no rollout; revisit with lower timing variance and a current-ELF leaf measurement. Keep HC for the Q5_K screen.
- **CTA K128 unpack (rejected for this schedule):** Actual L24/T4096 grouped Q4_K down, same K512/J64 launches and DS4 snapshots on gfx1031. All 67,108,864 original-slot FP32 words and bookends match, but isolated ABBA medians **6.226 → 6.503 ms** (+4.45%). Removing inner-loop nibble extraction and reducing VGPRs does not pay for this expanded-X dataflow; modeled LDS stores increase ~327 MiB and static reads/waits rise, but the replay does not isolate the cause. No chain or engine run. Revisit only if the schedule avoids the same widened LDS traffic. Receipt: `phoenix-q4-cta-k128-01/guard-l24-01`.
- **Dense Q5_K X/Y-wide prepack (partial; row-first rejected):** Original layer-0 T4096 QKV/gate/SSM-out operands and GGUF, gfx1031/LLVM 24. Direct DS4 + product, including prepack, sums **21.367 → 19.956 → 19.154 ms** for pin/wide-Y/X/Y-wide within this build. All 58,720,256 FP32 words, DS4 and applicable canaries match. ~0.168 s additional 32K estimate only, not a comparison to earlier faster wide-Y leaf runs. Row-first is exact but loses on all three shapes. No persistent expanded backing or opt-in. Direct in-CTA X transpose with original Q5_K blocks passes full QKV/T4096/ld8200 FP32, DS4 and canaries against the original fast wide-Y device binary. Four paired wins but median direct DS4 + product only 9.044 → 8.863 ms (2.00%), below the 3% continuation gate, ~0.038 s of projected QKV span at 32K. Close this layout without extending to other shapes or E2E. Receipt: `phoenix-dense-direct-x-01/guard-qkv-8200-01`. Evidence: `recon-rdna2-dense-prepack.j2mS44/`.
- **QSA paired stripe shifts (CPU bound, skip cyclic):** Late 32K/64K L9 actual selected IDs. Same stripe gives 9.25%/7.85% logically duplicate K/V rows for adjacent pairs; estimated cyclic 9.94%/8.23%, even optimal cyclic 11.76%/9.77%. Optimal full stripe bijection 19.74%/16.63% while leaving every stripe/slot intact. A sparse monotone matching agrees with dense assignment for all 8,169 pairs; common runs ≥4 retain 19.43%/16.33% of logical V rows with ~8.1/7.9 KB oracle metadata per 32 queries. A full K+V oracle reader preserves every scratch and output word on both real tapes and masked/tail fixtures. Same-ELF chunk timings 289.55→278.60 / 290.53→283.60 µs on full 32K/64K tapes; one-repeat masked/tail oracle batches are slower. ~11/7 µs per launch before metadata/device planning, not enough to justify a standalone planner; revisit with reuse metadata from selection or a substantially faster reader. No cache-hit, DRAM, or E2E claim. Evidence: `phoenix-qsa-stripe-pair-01/`, `phoenix-qsa-kv-reader-01/guard-{32k,64k}{,-corners}-01`.
- **HC write + ordered norm (leaf):** Against release HC norm on the same gfx1031 replay, synthetic T4096/T4073 ABBA/BAAB medians 2.162→1.790 / 2.145→1.773 ms. All R/xn/FP16 words and canaries exact; T512 edge fixture exact. Preserve original ordered FP32 residual and software conversion. ~0.23 s for 624 calls if it transfers; only test together with HC up→mix, no standalone opt-in. Combined private ELF builds but has no engine timing, parity or state evidence. Evidence: `phoenix-hc-write-leaf-01/`.
- **Trace tails (cause open):** Same 32K pinned A/wide B adds 1.017 s inside the union of recorded kernel intervals and 0.088 s outside. Both arms have ≥100 ms dispatches in different families, including unchanged paths; only one recorded queue in the envelope. ROCprof/KFD use BOOTTIME, but original receipts have no raw loss-audited KFD stream, paired clock samples or per-client activity/clocks. B has higher sampled minimum VRAM; transient pressure is unmeasured. A separate clock-joined, profiled QKV/T4096 leaf tail lasted 126.575 ms; SDK paired KFD on the same PID/BDF overlaps 107.920 ms (12.620 SVM + 95.300 USERPTR), with 61 raw restore retries. Low busy and SCLK, flat VRAM/GTT/pressure samples, and no selected desktop counter delta in that leaf window do not establish the upstream cause. No raw endpoints or lossless guarantee. Keep all arms; use the tested recorder on a full pinned A at sustained headroom, not the leaf to attribute historical engine tails. Evidence: `phoenix-tail-attribution-01/leaf-readiness-01/`.
- **Evidence:** [goal, contracts and receipts](H-qwen4-prefill-strata-native-i8-gfx1031/README.md).

### H-qwen4-kfd-backing — registered CPU PTE invalidation can stall unrelated GPU work

- **Verdict:** partial. **MICRO**, Phoenix Fedora 7.2.15 / ROCm 10.2: 224/224 unused registered anonymous/GGUF range discards produced SVM pairs, none observed for unregistered controls. HIP-event p95 ~2.4→5.1 ms. **TRACE**, original 32K at c1792/200K T4096: all five ≥50 ms spans overlap raw own-PID KFD events by 91.7–99.6%; GDN 1,100.37 ms / 1,096.27 ms overlap. No captured KFD memory/queue ioctl within those five spans.
- **USERPTR MICRO:** At gfx1031, CPU discard of an unused 4 MiB USERPTR BO caused **128/128** pauses in two mapped and two never-GPU-mapped arms; no observed pause in matching plain-anon or idle controls. Repeated discard/refaults produced **17/18** retry markers and **21–23 ms** dispatch p95, versus **~2.4 ms** plain-anon. No GPU dereference, allocation churn or pressure needed. This is a sufficient trigger in the controlled probe, not the identity of the natural invalidator.
- **Negative results:** `HSA_USERPTR_FOR_PAGED_MEM=0` fails load even on the bounded leaf; raising the pageable transfer threshold alone retains USERPTR BOs and a long burst. Stable DRM GTT + HSA DMA passes byte checks but still sees process-wide USERPTR; the HIP import variant failed. Clock fell after one observed eviction marker; system compaction counters rose in some, not all, windows and cannot establish the owner.
- **Backing intervention:** c1792 ABBA `--mmap-experts` cuts whole-process queue union in both repeats and avoids observed SVM markers, but leaves USERPTR (one 470 ms interval), loses direct DMA, and halves TG (~74→36 tok/s). Same 64 IDs. Not a fix or a placement substitute. A HIP `Host` VMM mapping has GTT backing and passes CPU/GPU/H2D parity in an 8 MiB probe.
- **Stable ring (not a fix):** CPU arena plus HOST VMM GTT stager removes observed SVM in both c1792 repeats and reduces max marker duration, but USERPTR count increases and PP/TG fall **8.7–9.6% / 11.0–11.5%**. The clock-verified trace pair confirms lower PP bracket union **759.82→129.72 ms**, but still sees a **76.88 ms** IQ3_S span with **75.74 ms** overlap. Equal-symbol tails and E2E do not support promotion.
- **Separate footprint lead:** private VRAM VMM Q8_0 demand backing at real c2560/200K T4096 commits **484/880 MiB** at 32K/64K vs 2,332 MiB rounded full backing, preserving **2,881** physical experts and **1,377** loaned slots. Forced logits, routes and residuals match the established baseline; native STOP/rewind, W2 and 32K SAVE/RESTORE match after fixing request ownership (`3908e14a`). Reserved VA is not reserved physical capacity; keep private until near-cap and service lifecycle checks.
- **Separate queue-placement probe:** Carnelian `nn` priming on gfx1031 ABBA/BAAB changes neither available AQL/SDMA ioctl counts nor compute+compute or compute+DMA overlap timing. USERPTR pauses remain on both arms. Per-pipe placement was not observed. Not a port candidate for eviction.
- **Owner replacement:** c2560 HOST VMM GTT cuts peak USERPTR **523.74→98.68 MiB** and keeps arena and direct DMA; unprofiled ABBA does not consistently reduce queue union, and the profiled PP max pause grows **317.63→570.53 ms**. Quantiles and PP do not qualify it. A whole-GTT 14.45 GiB expert arena preserves direct DMA and exact IDs at 32K, equal PP at **1,105.06** in one pair; shorter total marker union but more retries, **83.73→77.63 TG**. Neither is a qualified fix.
- **Bounded BPF smoke:** exact running kernel, no observed BPF delivery loss. 256 known probe `MMU_NOTIFY_CLEAR` USERPTR callbacks reach the `madvise` stack. All 23 retry groups have update/validate `rc=0` and a new invalidation between the two returns. Do not equate `R` with a failed hardware resume or observed validation error.
- **Natural issuer identified (TRACE):** on the real c2560 32K prefill, `kcompactd0` migrates SVM expert-arena and USERPTR embedding/PLE/staging pages. MMU CLEAR precedes a **343.165 ms** union by **18.330 µs**; SVM validates return `-EAGAIN` four times, observed resumes return zero. SCLK is high before the eviction and falls during it. BPF loss is accounted (**266** records), not zero. This does not identify which task made the original compaction request or back-attribute other traces.
- **Scheduling and compute:** a private exact T4096 L0-pair CLI prototype skips 681 H2D uploads at 32K, preserves all eight NextN seams and matches canonical routes/residual/forced logits. Forced/tapped speed not improved. The five-candidate c2560 stack on demand VRAM matches 32K/64K greedy ID and forced tensor checks and 64K STOP/rewind+SAVE. 32K ABBA/BAAB three pairs win/one loses; 64K ABBA median **1,175.38→1,249.95 PP**. No production qualification; 1,500 PP not reached. Earlier traces expose <0.95 s outside kernels and only ~0.20 s exposed expert DMA in the c1792 bracket, not the several seconds needed.
- **Compounded backing:** c2560 32K ABBA replacing both arena and large engine owners cuts whole-process max **4,663.83/809.79→18.76/16.99 ms** and retries **435/92→8/7**, not eviction counts. Independent PP trace cuts union **848.35→3.12 ms**, but adds **71,530** shader blits in place of SDMA. Natural PP loses **7.37%** by median, exact IDs and W2, and GTT peaks at **15,646.90 of 16,002.50 MiB**. Live short residual USERPTR pauses still come from `kcompactd0`. Same-GPU NoCU leaf changes all 128 uploads from shaders to SDMA in two repeats with exact copy/stream parity; not yet E2E proof.
- **Compaction-resistant anonymous pin (MICRO):** paired/interleaved 4 MiB HIP SVM registrations, reverse `io_uring` long-term fixed-buffer pin A/B, exact H2D bytes. Natural `kcompactd0` emitted **104/106** migration CLEAR callbacks in unpinned controls, **0/0** in pinned ranges, with zero observed BPF loss. Outside-range USERPTR still evicts the process. This supports a non-GTT arena prototype, not large-scale/production qualification; per-worker hard memlock is 8 MiB.
- **Bounded ring SDMA:** same-ELF c2560 ABBA NoCU recovers **8.82%** vs the same HOST VMM ring with blit (**1091.11→1187.38 PP**); exact greedy IDs/W2. A NoCU arm still sees a **252.71 ms** pause. The whole-GTT ABBA could not complete its headroom admission; one pair is not qualification.
- **Ring vs original backing:** selective SDMA actually moves **67,304** PP uploads from CU to DMA, and the same-backing PP bracket improves despite more pause time in that trace. Versus the original registered arena the bounded ring reduces both whole-process worst pauses, but PP has one paired loss and TG median is **−11.95%**. Do not promote it.
- **Full anonymous pin (diagnostic E2E):** in-place **14.45 GiB** at c2560/32K in a transient worker; two paired PP wins, median **1078.35→1157.40**; exact greedy IDs/W2 and TG preserved against the faster control within run spread. Max whole-process pauses **1662/5877→703/810 ms**, but SVM and retries rise. This changes load/registration order as well as pinning, and uses demand KV and per-worker memlock. Pin-arm available RAM minimum **4873 MiB**; not for default use.
- **Pin-only deferred control:** ABBA PP **1139.82/1208.18/1205.85/1206.99**, exact 64 IDs and W2 **29/33**. A trace pair sees PP SVM starts **7→0**, union **1338.20→761.63 ms**, max **621.97→195.95 ms**, but USERPTR starts **8→39**, retries **55→99** and p99 dispatch **5.186→5.215 ms**. Natural pairs disagree on tail and PP savings. Do not promote the full arena pin.
- **HC norm → D4:** exact FP32/FP16-rounding/D4 and both HC products at T4096/T4073 and edge. Norm+quant **1.924→1.144 ms** at T4096. 32K c2560 forced residual/routes/logits match; on the five-candidate stack, two ABBA wins and **1349.96–1352.21 PP** vs **1316.82/1116.91**. Do not infer the raw +11.03% median as a leaf saving. 64K ABBA is one win/one loss (+0.51% median), with exact STOP, KV/GDN/NextN and restore state.
- **Small exact compute leads:** dense HC N4/K8192 Q8 inject leaf **0.564→0.143 ms** (about 0.270 s/32K before E2E); QSA score transport/local V partials is exact but slower than the existing merge-V2 on both real tapes (**313/314 vs 309/310 µs**). Do not merge the new QSA dataflow.
- **Follow-up screens:** narrow HC inject + existing QSA merge-V2 preserve full 32K forced tensors and natural W2. ABBA PP **1304.20/1322.40/1282.27/1270.73**; narrow-only **1229.31**, merge-only **1267.40**. No production claim. Terminal-only expert tiling models **0.511–0.518 s** before overhead from real groups, insufficient as a primary roofline lever. Separate bounded adaptive SDMA refill makes host refill **2.33–2.36→3.52–3.57 ms/round** and loses TG in both pairs, so it does not repair the CPU-arena tradeoff.
- **Physical capacity control:** guarded c1792 with full 200K Q8_0 and 2,010 decode slots processes 197,999 fresh IDs and 64 greedy IDs, native W2 **31/32**, **2,189.14 MiB** minimum free. Moving only exact NextN expert weights (432 MiB) to GTT matches 32K and persistent 64K state at c1792, but costs ~0.48–0.53 ms per proposal and cannot fund c2560 from the observed desktop VRAM. Keep physical capacity, placement and timing gates distinct.
- **Draft backing:** keep the head in VRAM (GTT adds **3.48 ms/proposal**). Only NextN K/V in HOST VMM saves **207.52 MiB** nominal and preserves physical 200K. One c1792 near-cap pair matches 197,999 fresh and 64 greedy IDs, W2 **31/32**, and proposal **+0.122 ms**, but TG **63.13→56.83**. No placement promotion.
- **Isolated SDMA contention:** real pinned T4096 Q5_K QKV/SSM-out, exact products, controlled H2D overlap **18.32/18.52%**, all sparse epochs fully hidden. Profiled paired service **+0.22/+0.11%**, unprofiled HIP **+0.27/−0.05%**. The two leaves do not support hidden-copy contention as a primary roofline lever.
- **Two-process HIP IPC (MICRO):** identical SDMA into shared VRAM; discard an unused USERPTR in receiver vs uploader. Own vs remote unprofiled train **31.623 vs 15.064 ms**, no-discard **14.322 ms**. Remote pauses stay in uploader in 48/48 unprofiled rounds, with a copy-launch wait in a separate trace. Compute’s own runtime can still suspend; a dependent consumer cannot mask a stopped uploader. Not a production dataflow.
- **Mixed physical K/V backing (MICRO):** an adjacent 8 MiB VRAM + 8 MiB HOST VMM pair passes full-span memset, H2D/D2H/D2D and byte-exact kernel mutation, same VA and no split-copy helpers. Engine, near-cap performance and placement not yet qualified.
- **Physical-200K compute bundle (c1792):** clean same ELF, untraced 32K A/N/C/C/N/A, exact 64 IDs and W2 29/33. Stock HC, five + norm→D4, and all eight PP medians **1,127.24 / 1,181.51 / 1,323.14**. The all-eight slow arm is **1,271.01 PP / 53.65 TG**; TG medians **65.57 / 54.34 / 61.63** do not qualify. Not a c2560 placement result.
- **Failure-atomic allocator (private, CPU):** one staged trunk+NextN backing transaction, preserves the old prefix on clean failure, poisons on uncertain rollback, private `0c8ce5f1` passes 177 failure ordinals plus undrained stream and gfx1031 link. Admission remains distinct from fixed physical 200K; verify engine/RESTORE on hardware before use.
- **Held-out clean bundle at c1792:** repeat untraced 64K ABBA median **1,175.21 → 1,339.26 PP**, **72.27 → 71.03 TG** (two arms each; TG not qualified). All 64 greedy IDs and W2 30/33 match. Separate forced A/C are byte-exact on route files, sampled residuals and all 64 verifier logit rows at both 32K and 64K. This is physical 200K, but c1792 is not production c2560 placement; state and serving are separate gates.
- **Mixed physical trunk backing:** 105K VRAM prefix + 95K HOST VMM suffix, all 200K physically backed, c2560/2,881 decode slots and resident NextN. Stock compute completes 32K at **1,068.04 PP / 82.31 TG** and 197,999 fresh IDs at **830.85 PP / 66.83 TG** with EOS at 51 IDs, W2 23/27; guard minima **2,249.39 / 2,392.97 MiB**. Not a matched near-cap timing or parity result. Verify the price of HOST attention reads before considering deployment.
- **Fixed-split c2560 compute contrast:** physical 105K VRAM + 95K HOST, all paid 32K/64K reads below split, adaptation frozen. A/C/C/A exact 64 IDs and W2 at both lengths; medians **1,088.15→1,312.46 PP / 81.02→83.58 TG** at 32K and **1,182.48→1,285.85 PP / 85.86→83.22 TG** at 64K. Preserve slow C arms; does not qualify 64K TG or production placement. Lossless Q8_0 SAVE sampling estimates only **108.33 MiB** zstd1 savings at 200K before indexing and read cost; not a hard-footprint route. Separate frozen A/C 64K routes/residuals/target rows match fully; older adaptive full-VRAM target matches only the first two rows, so do not equate cache size with the same decode placement over a trace.
- **Adaptive c2560 64K contrast (still fixed split):** 256 identical greedy IDs, exact W2 (115/139) and cache counts; C/A/A/C achieves **1,366/794/1,072/1,373 PP** but both C TG arms lose (**92.52→90.13 TG**, −2.58% median). Retain the slow stock arm. CPU pool grows **3.73–4.01→4.38–4.42 ms/round** while ring time overlaps. The teacher-forced adaptive A/C files also match the earlier same-placement-for-this-tape full-VRAM adaptive stock rows, not the frozen decode. Isolate post-prefill handoff from warm/restored TG; do not promote on PP alone.
- **Worker atomic admission (private):** `5c063f61` wires cold trunk+NextN backing, GEN admission with verify slack, and RESTORE admission before writes. CPU CTest and 16/21 real-worker CLI checks pass; HIP normal/fault binaries linked. No hard 200K guarantee, trim or expert cache exchange; c1792 guarded create #2 refusals in GEN and RESTORE match the short stock SAVE before/after refusal and the full stock SAVE and IDs after retry. Demand backing grows 88→176 MiB; this is synthetic refusal on a real device, not physical OOM. On gfx1031 map #42 (`GEN`) and access #41 (`RESTORE`) also preserve the short SAVE and exact retry. Each rollback cleans up 41 actual mappings across 11 ranges and all 44 created handles.
- **Split c2560 production-shaped HTTP and restore control:** adaptive A/C exactly match the HTTP text, reasoning, tools and usage of the three real cold/warm AgentOps requests (up to 136,901 IDs), graded long reasoning, vision cycle and post-vision text. The cold C arm is slower. A/C/C/A restoring the same 64K prefix before each 1-ID append + 256-ID generation does not reproduce the fresh-prefill TG loss (worker medians 80.39/90.18/90.90/84.09 TG; matching attempts exact). The fresh C penalty concentrates in native CPU gate/up and down dispatch, not a proven clock effect. Neither witness certifies production placement.
- **APERF/MPERF control:** fresh sampled c2560 64K ABBA still has median **1,173.06→1,359.11 PP** and **92.85→91.94 TG**, exact 256 IDs, acceptance, and swaps. APERF/MPERF on execution CPUs in the interior decode span is **1.36584→1.36526**; no evidence of a sustained CPU clock drop there. One C pool interval overlaps stock, the other is slower. This is not a TG pass or a causal diagnosis.
- **Native vision-safe RoPE table omission (private):** c1792/physical 200K state BO saves **48 MiB**, exact non-square image, warm/replaced-prefix behavior and SAVE/RESTORE IDs/state. Legacy RoPE table path is off in both arms. Not enough to admit c2560 alone; no throughput claim.
- **Post-RESTORE trim (private):** committed 9,024→1,047→9,024 releases then regrows 88 MiB in the same VAs; canonical SAVE and warm continuation match fully backed stock. No expert exchange or guaranteed future backing.
- **ROCr scratch cap (footprint-only):** per-worker 16 MiB removes 124 MiB of the 140 MiB device BO, leaf and c1792 real engine. Two cap PP arms lose (1324/1251 versus 1354/1354); TG mixed, counts equal. Not a production setting.
- **Dense Q5 shared-X W16 (rejected):** one I128/J128 CTA shares X across two 64-token halves, true padded QKV outputs exact, 8.846→11.940 ms product (all four pairs lose). Do not resweep this shape. Separate HC write→norm/D4 leaf exact and 2.064→1.787 ms at T4096; actual c1792 forced routes/residual/target match across **624 pairs**; a single forced PP pair is not performance evidence. Natural c1792 ABBA exact 256 IDs, PP/TG medians **+0.70% / −0.70%**, opposite signs between paired runs; keep private.
- **Dense Q5 shared-Y W16 (rejected):** a separate exact QKV + gate sibling reuse path, real padded T4096 with 50.3M FP32 words and 9.4 MB DS4 checked. Paid chain **13.701→16.592 ms** median; all paired arms lose, one **23.996 ms**. Do not revisit on load counts alone.
- **Paid HOST K/V (leaf):** captured QSA cells, fixed backing per arm, byte-exact partials/output and pad canaries. At zero selected HOST rows no penalty; about 9–12% HOST gives **+29–43%** on width 32/two-row QSA, ~61–68% HOST costs **3.8–7.3×**. Not an engine-wide ratio. Static suffix placement is not free at near-cap.
- **VMM remap visibility warning (gfx1031 ROCm 10.2):** first mapping passes, but replacing the adjacent **13/1 MiB** DEVICE+DEVICE or DEVICE+HOST BOs at the same VA causes kernel/copy readback disagreement at **12 MiB** despite successful HIP calls and fences. Do not equate static first-map or earlier rounded demand receipts with arbitrary rebind safety. True distinct 13/1 MiB addresses pass; same-VA 2 MiB suffix remap with three retained handles also passes. Anchor any allocation handoff in post-remap GPU-visible parity.
- **145K DEVICE physical split:** live-adaptive c2560 on the original GGUF, 32K A/C/C/A medians **1,178.08→1,352.20 PP**, **82.66→87.97 TG**; exact 256 IDs, W2 109/146, 1,073 swaps, guard ≥1,814.89 MiB. At 64K **1,174.58→1,359.86 PP / 91.78→92.32 TG** with exact 256 IDs, W2 115/139, 1,241 swaps; TG signs disagree across pairs. Same placement within 145K DEVICE / 55K HOST at physical 200K; not fully VRAM production. The aligned 12/2 MiB same-VA pure-DEVICE control passes all four visibility checks in four cycles; freeing and reserving 13/1 MiB returns the same VA and still fails.
- **145K DEVICE split, 198K reverse repeat:** same 197,999 fresh/51 greedy IDs, EOS, W2 23/27 and 490 live swaps. A/C/C/A PP **986.87 / 1,125.62 / 1,129.97 / 950.12** and TG **68.56 / 71.14 / 69.67 / 30.33**. Both PP pairs improve; keep slow stock TG, cause unassigned. Neither a robust TG estimate nor all-DEVICE placement.
- **Paid sparse HOST staging:** same partial/output/canaries and page/mask/tail parity. Width32 high selected HOST direct-to-staged **2.995→0.787 / 3.074→0.952 ms**, low **0.597→0.533 / 0.551→0.520 ms**. Width2 proxy at low share loses **0.062→0.090 / 0.064→0.086 ms**. Evaluate only staged fixed-split PP first; a leaf is not a production placement decision.
- **Dense independent controls:** scalar DS4 real QKV/T4096/ld8200 exact and paid **9.002→8.695 ms**, four wins, ~0.064 s projected QKV limit, below stand-alone continuation gate. Existing dense scratch physically lent in a separate c1792 forced CLI run drops the **38 MiB BO** with exact routes/residual/draft and target results. The fixed loan does not admit serving; no serving footprint or speed claim.
- **Dense scalar Y and half-panel control (MICRO):** real QKV/gate/SSM-out T4096 paid **8.994→8.696 / 4.565→4.403 / 4.658→4.290 ms**, exact and all four pairs win per shape. Call-count projection ~**0.174 s**, not an E2E estimate. With scalar Y kept, staging X in two ordered half-panels is exact but slower (**8.730→10.168 ms** paid QKV, four losses) even at 18,496 B LDS and zero scratch. Don't revisit solely on panel size or occupancy.
- **Profile of the 145K DEVICE-prefix bundle:** separate adaptive 32K ROCprof A/C, embedding-to-first-T1 **27.965→25.862 s** while SDK paired KFD PP union **339→1,527 ms**. QKV in C **347.915 ms** with **337.943 ms** overlapping paired spans (median ~8.86 ms); Q6 tail **114.847 ms** with only **22.418 ms** overlapping. SDK retry records **38→21** in PP, no raw starts/resumes; not a new causality or completeness proof. Same 69,888 copies, only **285→267 ms** outside kernels. 1,500 PP needs another **2.39 s** off the untraced 32K median, not a pure transport shortcut.
- **Fixed physical pool ledger (CPU model):** `d505a4b9` all-or-none admission, fenced handoff, fault and cleanup cases. Budget **6,492 MiB** for all expert + KV DEVICE BOs at c2560/200K; modeled **5,244 MiB** keeps all 2,881 through 64K but only 2,020 at 200K with elastic DEVICE ownership. Preserving all slots at that budget instead needs HOST trunk after ~84.5K; no GPU/placement claim. Whole 2 MiB DEVICE physical handoff now passes guarded hardware checks for four fenced distinct-VA moves and four fixed-alias ownership cycles. No arbitrary remap, concurrent writer or engine slot eviction guarantee. A real descriptor/slot adapter (`4f19ca4f`) proves the 2,881-slot plateau through **90,112 admitted cells** and prices both boundary-straddling slots. All 200,000 CPU frontier tests pass; no integrated GPU worker yet.
- **Near-cap PP staging (private E2E diagnostic):** actual 198K split, **15,004** groups staged, **15,270** considered, **46,600** position bypasses; 51 exact IDs/W2 23/27. **1,139.04→1,260.90 PP / 69.28→66.80 TG**, count-enabled B, not untraced qualification and not a production placement decision. **E2E (untraced ABBA, same split):** median **1,127.85→1,243.99 PP** (+10.3%), retained all four arms and all 51 IDs/W2 23/27. TG pairs disagree at EOS51. The isolated aligned inventory now boots and tears down on gfx1031 (**1,168 handles, 670 maps, 5,244 MiB** held); combined inference and hard all-DEVICE admission are not yet qualified.
- **Prefill handoff:** clean ROCm 10.2 single-flag gfx1031 ELF `3334a743…ae21` keeps full backing and binds NextN checkpoints to loaded weights. c1792 forced 64K exact routes/residual/logits and W2 30/32, guard and 53 host admission cases pass. Same-placement c2560 all-DEVICE live gate remains blocked by idle VRAM; keep the installed slot and rollback. Hybrid packed/expanded X with one LDS panel is exact but paid **8.893→12.100 ms** vs scalar Y. IQ4_XS load variant is compile-only. Pause new prefill leaves; use established baseline evidence for decode.
- **Revisit:** target residual USERPTR exposure without whole-GTT or full-arena pin policy. Keep exact compute and held-out throughput qualification separate from backing. Do not port Carnelian queue priming or change global compaction for this purpose. [Source, experiment arms and receipts](H-qwen4-prefill-strata-native-i8-gfx1031/kfd-backing.md).

### H-qwen4-artifact — matching the trunk geometry does not qualify the model

- **Verdict:** accepted as an intake constraint, no inference claim.
- **Conditions:** Original split Unsloth Qwen4-35B-A3B UD-IQ3_S and `mmproj-F16.gguf`, RedStrata `25666319`, gfx1031 HIP build and read-only headers.
- **Result:** `q4_lite` matches the 40-layer trunk. Stock `gguf_geometry_test --real` refused the real file at `compress_ratios[40]=4`: that entry is a full-attention MTP tail, not periodic trunk GDN. Trunk router is F32, indexer BF16, PLE has 128-wide IQ4_NL rows solely in shard 2. A real tokenizer piece (`anjutnya`) changes from three IDs to ID 155791 with the native `qwen4` whole-piece rule.
- **Why:** the native tail needs its own sparse QSA state, consuming-token alignment, per-stream norm and original head; the Flash-Next MTP pack does not have those contracts. A synthetic geometry pass or a converted sidecar run cannot prove native W2.
- **Revisit:** use the unchanged shards, RedStrata W1 and forced replay for the first W2; instrument real PP/TG before reopening MI50's rejected staging, CPU refinement or placement work. No external runtime or comparison is in scope.
- **Evidence:** [real intake and checkpoint](2026-12-04-qwen4-gfx1031.md#current-state), [donor qualifications and native state contract](qwen4-gfx1031/recon.md).

### H-qwen4-ple-io — real 128-wide shard, isolated 4K gather

- **Verdict:** both paths return the same rows; no inference default selected.
- **Conditions:** Phoenix Ryzen 5700X, original 10.73 GiB IQ4_NL shard, fixed 4,096 source-code IDs, 32,768 Direct row slots, unlocked mmap, D-M-M-D, no cache flush.
- **Result:** Direct 219–303 ms on new handles, 38–41 ms on immediate repeats. mmap 101–374 ms on new handles, 54–56 ms on repeats. No major faults; 31–33K minor faults on mmap's opening passes. All output rows bit-identical.
- **Revisit:** do not call the opening passes cold; measure E2E and page pressure with live expert residency and real prompts before picking an I/O mode. No full-table pinning.
- **Evidence:** [conditions and artifact names](qwen4-gfx1031/intake.md#isolated-ple-gather).

### H-qwen4-target-w2 — resident table alone does not give a serial oracle

- **Verdict:** default mixed placement failed the short forced-reject ID check; stronger placement control passed it. Native MTP not active.
- **Conditions:** gfx1031, original UD-IQ3_S trunk, 4,096 context capacity, short arithmetic prompt, 3,455 filled slots, greedy, adaptive swaps off.
- **Result:** default PCIe share 0.55: forced accept matched W1, corrupt replay first differed at output index 14. With `--pcie-frac 0` and `STRATA_IQ_MT_MIN=1`, W1, W2 accept (9/9) and W2 reject (0/17) gave identical 18 IDs through EOS. The joint change does not isolate a single cause.
- **Revisit:** use the controlled path for native W2 bring-up; require live target/draft state at a rejected QSA pool completion, not just the short IDs. Reopen mixed misses once the fixed-placement state check passes.
- **Evidence:** [forced accept/reject check](qwen4-gfx1031/intake.md#target-only-w2-acceptreject-check).

### H-qwen4-native-w2 — native Q4_K draft pays at decode, not yet at cold TTFT

- **Verdict:** first fixed-placement 4K runtime witness, single short answer. Neither default promotion nor serving parity.
- **Conditions:** gfx1031, same original shards, 4,096 input IDs and 25 greedy outputs, 8,192 capacity, 3,455 filled slots, no adaptive swaps, no PCIe offload, `STRATA_IQ_MT_MIN=1`.
- **Result:** W2 held 11/12 drafts, all 25 IDs matched both W1 arms. W1 with native draft state→W2: 36.65→45.47 TG tok/s; target-only 37.05. Target-only→W2 TTFT 14.32→15.03 s. W2 draft prefill callback cost 884 ms; weights + state occupied 486.30 MiB, proposal ~2.14 ms/call.
- **32K follow-up:** both arms keep draft state and emit 36 identical IDs; W1→W2 38.03→44.40 TG tok/s, 270.05→269.90 PP tok/s, 16/18 accepted at W2. W2's 6.94 s draft prefill cost and ~50.6% expert GEMM/dequant timeline outweigh short-context QSA selection (1.1%) as prefill targets.
- **Revisit:** establish live-state and serving parity; then measure batched draft append and the expert GEMM/dequant path at 4K/32K. Do not extrapolate 11/12 acceptance or cold TTFT to agent workloads.
- **Evidence:** [first native W2 runtime](qwen4-gfx1031/intake.md#native-nextn-w2-first-runtime).

### H-qwen4-q8-ssd — current qualification requires Q8_0 KV and bounded SSD engram reads

- **Boundary:** the operator requires Q8_0 for both trunk/draft K/V and disk reads from the original engram shard, without loading the complete table into RAM. Prior FP16/mmap timings remain historical only.
- **Starting point:** inherited `--kv int8` uses 64 codes per FP16 scale. It is not the 32-code Q8_0 layout. Use the existing direct reader and measure its bounded cache/SSD traffic rather than adding another in-memory table.
- **4K result:** Q8_0 writers match scalar and each other; real W1/W2 all 36 IDs match. With 32,768-row engram cache W2 saw 44,377 direct reads (184.9 MB), 21.3% hits, 279 ms blocked, while draft prompt callback was 879 ms. Price both paths in the same configuration; do not attribute former FP16/mmap deltas to one change. [Evidence](qwen4-gfx1031/intake.md#q8_0-and-direct-ssd-baseline).
- **32K result:** 36/36 W1/W2 IDs match; W2 37.50→45.33 tok/s, 16/18 drafts accepted. Direct engram read 1,025.5 MB and blocked 1.51 s; the draft prompt callback alone took 6.83 s. Prioritize batched draft ingest over engram tuning at this prompt/placement. Do not extrapolate to cold agent prompts or longer contexts without measuring them.
- **QSA rollback:** a rejected completion could replace the live spare key and advance the block position even after raw-tail replay. Repair both only when the rejected suffix crosses a pool boundary. Scalar-shape replay parity and a real native Q8_0 W2 rejection at 2,052 cells passed; whole live draft-state qualification is separate. [Evidence](qwen4-gfx1031/intake.md#rejected-pool-completion-with-q8_0-and-native-w2).
- **64K and production budget:** 36/36 W1/W2 IDs match; W2 37.03→44.70 tok/s, 16/18 accepted. Minimum sampled free VRAM 2,070 MiB with a 1,536 MiB guard floor, so 200,000 cells cannot keep the same production-candidate expert placement: K/V and complete index pools alone would add about 1,663 MiB from this 69,632-cell capacity. Measure a re-budgeted run; 64K is not a deployment gate. [Evidence](qwen4-gfx1031/intake.md#q8_0-and-direct-ssd-baseline).
- **128K on the production capacity:** `--max-context 200000 --expert-cache 2048`, 2,303 slots, minimum sampled free VRAM 1,950 MiB on the same RX 6700 XT. At 131,072 input IDs W1/W2 matched all 64 capped IDs, W2 34.53→39.29 tok/s and 30/33 accepted, no process swap. The smaller cache hit on 23.0% of decode expert lookups; this placement needs a real near-limit served run, not another sizing extrapolation. [Evidence](qwen4-gfx1031/intake.md#q8_0-and-direct-ssd-baseline).
- **Near limit in the HTTP candidate:** 198,028 input IDs at 200,000 capacity, Q8_0/direct PLE and default `high` Thinking Mode. W2 answered 323, accepted 11/12 with 252.6 PP and 40.7 TG tok/s, then accepted 39/50 on a correct image answer. Minimum sampled free VRAM 2,134 MiB; no process swap. QSA selection reached 5.0% of long prefill; gate/up, down and dequantization together were 48.2%, with 42.47 s in the separate draft/progress callback. [Evidence](qwen4-gfx1031/intake.md#near-limit-authenticated-serving-at-200000-cells).
- **Production baseline:** Phoenix `strata.service` runs the Qwen4 `6a5bbf49` build at 200,000 cells with `high`, Q8_0, direct SSD PLE and native MTP. Authenticated text and original-projector image requests answered correctly and accepted 8/8 and 39/50 drafts. Rollback to the saved Inkling configuration remains available. [Evidence](qwen4-gfx1031/intake.md#phoenix-production-cutover).
- **Native vision:** pass projected rows, not image-pad embeddings, into the draft. Cold W1/W2 matched 17/17 and 40/40 output IDs on two 60-row images spanning chunks; W2 accepted 6/9 and 16/22. No native persistence, warm hit or sampled W2 claimed. [Evidence](qwen4-gfx1031/vision.md#native-w2-with-projected-rows-q8_0-and-direct-ssd).
- **Sampled native W2:** retain target Philox draws by cell and accept only exact matches to the greedy draft. At Thinking settings, two seeds gave 171/171 matching W1/W2 IDs across text and vision; images accepted 40/75, with no meaningful request-time difference from one pair per variant. Active penalties stay W1. [Evidence](qwen4-gfx1031/vision.md#native-w2-with-thinking-mode-sampling).
- **Paired live prefix:** require all committed IDs, image row/grid identity and the sealed draft frontier. Reused 28 text and 86 image-prompt IDs in real requests; both continuations matched their 18 cold output IDs, but internal state differed across decode and batched prefill partitions. Changed pixels with the same IDs and caller key missed, as did edited and STOP requests. [Evidence](qwen4-gfx1031/vision.md#native-live-prefix-reuse).
- **Paired disk restore:** native v2 saves indexed draft K/V and its 34,820-byte running state at the target frontier. A fresh worker restored and re-saved 2,051 cells and a 149-cell image-bearing tool prefix byte-for-byte; uninterrupted vs restored matched 22/22 and 15/15 generated IDs and both live digests. v1 golden unchanged. Matched-image reuse and changed-image miss both passed. [Evidence](qwen4-gfx1031/vision.md#native-saverestore-across-a-worker-restart).
- **Whole live-state rollback witness:** at cell 2,050, forced `T=2, keep=1` versus `T=1, keep=1` matched both output IDs and all checked live trunk and native draft state hashes at 2,051. The tentative row crossed the first sparse discard; stale rows were excluded. [Evidence](qwen4-gfx1031/vision.md#live-state-after-a-real-rejected-qsa-pool-completion).
- **Width ceiling, not a native win:** a 4K integer-list request matched 121/121 target IDs for W2/W3/W4/W6 with perfect free proposals (48.02/52.18/55.89/63.35 TG tok/s). Real W2 was 45.53. Measure native proposal, rollback and canonical replay on both easy and ordinary prompts before selecting a width. [Evidence](qwen4-gfx1031/decode-width.md).
- **Retain native W2:** actual W3/W4/W6 matched W1 IDs but lost on ordinary code/math (43.48 W2 vs 40.28/36.16/28.87 tok/s). W3 gained only in the single easy list run (43.09→45.75); W6 kept no more than W4 there and offered 169 vs 102. Do not widen on first-draft acceptance alone; revisit only with a signal for deeper acceptance or cheaper row sharing. [Evidence](qwen4-gfx1031/decode-width.md#real-native-width-screen).

### H-qwen4-p1-kq-gate — Q4_K down can disable a whole expert layer

- **Result:** 4K real UD-IQ3_S, RX 6700 XT, fixed 2,303-slot concurrent placement, native W2 Q8_0/direct at 200,000 cells. `STRATA_MMQ_KQ=0/1` ABBA **258.65→392.53 PP tok/s** median; 36/36 output IDs on every arm. Wait-copy bucket grew ~0.4 s while gate/up, down and dequant/gather fell. No default or deployment change yet.
- **Why:** the planner requires both products to fit MMQ, so rejecting Q4_K down also deprives IQ4_XS gate/up of MMQ. The donor resident pointer-table paths are not a drop-in gfx103x kernel. The time bucket called dequant includes weight gather; price it separately before replacing it.
- **32K:** **262.88→385.74 PP tok/s**, but first greedy difference at index 12 (`2942→23985`), both answered 323. Actual capture confirms 24→40 layers on MMQ; earliest changed residual, mixed input and routed IDs at layer 17 immediately follow first mixed-path layer 16. Hashes reproduce within each mode and with scratch carve held fixed. Do not enable by default; neither changed product has been isolated from the other.
- **Micro:** real IQ4_XS/Q4_K group, 273 routed rows (max 99 per expert): GU 264.85 vs 2,864.32 µs, down 172.84 vs 705.60 µs (MMQ vs dequant+GEMM); Q4_K down rel RMS 2.13% against FP16, 68 µs packed gather. Selected Wave32 kernels have 200–256 VGPRs; measure skew, copy exposure and occupancy before claiming resident MMQ gain. [Evidence](qwen4-prefill-gfx1031/p1-mmq.md).
- **FP32-out fallback pairs:** first-chunk hashes and 4K IDs exact, 4K wall spread overlaps. The one 64K pair at fixed T512 raises cold PP **269.21→281.58**, exact 36/18/2 cold/warm/tool IDs, and cuts GU **70.641→59.949 s** while dequant rises **31.316→33.752 s**. Vision end-to-end including CPU encoding is slightly slower. Limit is one 64K pair; trial remains private when the round closes.
- **Two leaf decisions:** rocBLAS gate/up `-552` halves FP32-out leaf time (**133–135→67–68 µs**) at six captured widths with exact bytes, without an E2E claim. A same-scratch IQ4_XS/Q4_K dequant launch merger is exact but slower (**218.5→221.9 µs** including T1 GEMMs); leave off.

### H-qwen4-p2-dense — globally changing prompt GEMM arithmetic does not qualify

- **Result:** 4K RX 6700 XT UD-IQ3_S, baseline 245.55–268.58 PP tok/s; SGEMM 249.46, dense MMQ 270.21, FP16-out 317.72. All three differ from the matching control IDs (first index 30/23/23, respectively). Keep defaults.
- **Micro:** actual HC/GDN shapes with synthetic inputs, FP16-in/out tuner on rocBLAS `5.4.0.ad84daa81c`: HC down/inject/up **0.754→0.223 / 0.746→0.063 / 1.049→0.134 ms** at T512. Production FP32-out parity is unproven, so tuning the rounded route is not an exact replacement. [Evidence](qwen4-prefill-gfx1031/p2-dense.md).
- **Native HC norm/cast fusion:** two tiled target residuals give exact leaf outputs and **129–139→70 µs**, but the full 4K request differs first at output index 30 in both candidates. Small timing budget and insufficient exactness; leave off.

### H-qwen4-p3-prefill-credits — deeper routed staging did not improve prefill

- **Result:** 4K gfx1031, fixed 512 rows/2,303 slots, grouped MMQ 8→16 pending copies, identical bytes and 36 IDs: PP **267.65/272.19→263.91/253.93**, grouped wait essentially unchanged, 570–576 ms. Do not ship. A different 1,024-chunk arm measured **373.57** with matching 4K IDs and fewer transfers; it changed residency loan and scheduling, so it needs long and warm evidence separately.
- **32K:** 512→1,024 raises cold PP **270.23→367.40**, but the cold greedy tape differs first at index 12 (`2942→23985`). Warm append and vision tool outputs match and speed is flat there. Leave the 512-row schedule for exact rollout.
- **Residency:** 4K `--resident-experts` keeps all 261 lendable copies and drops pinned expert backing **14.45→11.57 GiB**, but peak RSS grows **15.36→22.58 GiB** and startup builds a 16 s complement. Same 36 IDs/transfers; no throughput claim from one pair. [Evidence](qwen4-prefill-gfx1031/p3-staging.md).

### H-qwen4-p4-nextn-staging — amortize exact draft prompt submission

- **Result:** gfx1031, same raw model/Q8_0/SSD prompts; packed steps plus pair kernel preserve bytes of SAVE/RESTORE and live state at L2051 and image L149. 4K ABBA callback **872/871→695/634 ms**, all 36 IDs, PP timing overlaps. First staging-only 32K pair **258.72→269.27 PP**, callback **7.166→5.630 s**, 36 IDs match. Price final longer and warm arms before changing the service. [Evidence](qwen4-prefill-gfx1031/p4-nextn.md).
- **Final packed 32K arm:** callback **6.755→5.802 s**; cold/warm/tool IDs, reuse and draft counters match, all three correct. Cold PP **270.23→270.74**, essentially flat; measure again on the longer workload.

### H-qwen4-p5-thread-scorer — existing Wave32 scorer is exact on the RDNA2 micro

- **Micro:** 256 rows, 4,097–49,501 live blocks, synthetic settled FP32 indexer activations, RX 6700 XT. All valid score bits and selected IDs match warp scoring. Score **0.735→0.264 ms** at 4,097 and **9.001→2.400 ms** at 49,501, with common TopK unchanged. No model or deployment claim until captured selections and cold/warm output are compared. [Evidence](qwen4-prefill-gfx1031/p5-qsa.md).
- **Real:** 4.33M score entries and 1,024 selections match at 4,161–4,353 live blocks; the same score phase runs ~2.8–2.9× faster there. 32K selection bucket **1.312→0.844 s**, exact cold/warm/tool IDs and captures; wall flat. Require a larger prompt without capture for deployment evidence.
- **Combined P4 + P5, reverse-order 128K:** selection **17.720→6.825 s**, NextN callback **27.695→19.693 s**, cold PP **256.67→268.15** and first ID **510.727→488.860 s** on gfx1031. All cold/warm/tool tapes, prefix hits and acceptance counts match. Decode slower in this pair; no broad warm win. [Matched contexts](qwen4-prefill-gfx1031/qualification.md).
- **Follow-up leaves only:** batched NextN Q8_0 writer/ordered index **495–496→86–97 µs** at 64 cells, exact write-only cache bytes (no projections). TopK: the existing wide dispatch wins at 32,769/49,501 blocks; forcing the smaller register threshold is only **0.034 ms** better at 4,097. Do not change TopK defaults.
- **Near-cap / production:** at 198,000 input IDs, cold PP **255.42→269.11**, native first ID **775.250→735.826 s**, 35/18/2 exact cold/warm/tool IDs. Promoted both flags on `96e246b9` with unchanged 200,000-cell service, Q8_0/direct Engram and original vision/native W2. Follow-up test prompts are limited to 64K by the operator. [Cutover and measurements](qwen4-prefill-gfx1031/qualification.md#production-and-further-test-budget).

## Qwen4-35B-A3B on gfx1103

- **Mapped CPU expert rows, W2:** at 16K on 7840HS/780M, eliminating assembly of 774 MB of native GGUF slices per round raised decode **9.87/10.12 → 19.62/19.59 tok/s**; 96 identical greedy IDs. The dot kernels alone became slower. Not a measurement of cold disk throughput. [Paired runs and conditions](780m-qwen4-decode/README.md).
- **Q6_K W2 launch geometry:** four waves and unroll 2 instead of eight waves and unroll 4, bit-identical FP32 on all six Qwen4 Q6 matrix shapes. Stock GGUF head **8.74 → 4.86 ms** for two columns; real-model decode **19.68 → 21.52 tok/s** at 16K, matched IDs. Do not substitute the packed layout: slower W1 and different FP32. [Micro and E2E](780m-qwen4-decode/README.md).

- **Q4_0 + direct PLE (E2E, deployed 2026-12-05):** On the Radeon 780M with ROCm 10.2, original UD-IQ3_S,
  W1, T2048 and 289 resident expert slots, 198,051 fresh input IDs ran at **185.4 prefill tok/s** with
  2,457.9 MiB minimum free VRAM and no disk swap-out after startup. Q4_0 matched its own restored
  continuation IDs, not the Q8_0 greedy tape. Use this placement as the 780M baseline, not the gfx1031
  W2/Q8_0 profile. [Conditions and cutover](2026-12-05-qwen4-nxm.md).

- **UMA-native prefill roofline (E2E, opt-in, 2026-12-06):** On Radeon 780M (`gfx1103`, ROCm 10.2, `low-power`),
  FP16 WMMA measures **11.12 TFLOPS** vs **5.78 TOPS** INT8 WMMA. Combining direct GGUF role-pointer MoE FP16 WMMA
  (`STRATA_UMA_MOE_WMMA=1`, 0.0 MB prompt copies, 0.0 ms host stager), single-pass padded 2-block Q4_0 WMMA attention
  (`STRATA_ATTN_Q4_WMMA=1`, 23.03 → 6.76 s), direct FP16→Q8_1 dense MMQ with `kRows=4096` + shared `xq`
  (`STRATA_DENSE_MMQ_F16_DIRECT=1`), fused FP16 HC write+norm (`STRATA_HC_FUSE_F16=1`), and gfx1103 enablement for
  chunked GDN (`STRATA_GDN_CHUNKED=1`) and WMMA QSA scoring (`STRATA_SELECT_WMMA=1`) raised fresh 32K prefill from
  **285.79 → 571.98 tok/s** (114.65 → 57.29 s, **2.001×**) with 96/96 exact greedy IDs on the counting tape and
  **284.5 → 566.6 tok/s** (1.991×) on the 32,680-token English/code prefix with SAVE/RESTORE parity and 82.2% vs 79.6%
  MTP acceptance across 3×128 holdout completions (35.73 vs 34.89 tok/s decode). Rejected: `dense_q_wmma_128x64_4w` on
  Q8_0 HC, `STRATA_DENSE_MMQ_NO_Q8`, single-buffered `raw_lds` MoE staging, `--prefill 8192`, and `STRATA_PF_BK64=0`.
  [Report](H-qwen4-uma-prefill-roofline-gfx1103/README.md).
- **Phoenix numerical replay (gfx1103, same ELF, 32,680 English/code IDs):** two fast runs matched all 511 sampled
  final residual rows and all 384 output IDs. Baseline vs fast relative residual L2 was 0.458 before SAVE. Removing
  early FP16 rounding of MoE role scales alone improved it to 0.431, but free-running divergences moved earlier on
  all three holdouts. Do not use counting or one forced decision to qualify this change. [Replay and conditions](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md).
- **Phoenix QSA scoring (partial, TRACE/E2E, LLVM 24):** the 6-term WMMA scorer displaced 190 cells over
  306,280 real sparse selections. Both weighted-cutoff rescore and an explicit per-head FP32 contraction matched
  full warp scoring on the 32K and independent 64K target rows and 688 continuation IDs. At 64K, PP took 120.16 s
  with rescore, 125.85 s with exact-order FP32 and 146.03 s with warp. Do not infer bit parity from matching
  selected IDs on a microbenchmark or from source-level reduction order across compilers. [Evidence](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md).

- **Phoenix exact Q4 attention (accepted, E2E):** packed K byte loads and register exchanges preserve the qualified
  LLVM 24 SIMT FP32 order, including the first rounded product. Five leaf cases have zero differing scratch and output
  words. Same merge-v1 on both arms: 32,680-ID median PP **94.716 → 88.015 s** on gfx1103 (7.08% less time).
  On two tapes through 65,280 IDs, all 768 free IDs, layer-end samples, target rows and full session files match;
  cold cross-restore works both ways. Normal exact prefill only; no approximate WMMA, TG or merge policy change.
  [Evidence](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#exact-order-q4-prefill-attention).

- **Phoenix WY versus exact recurrence (E2E, gfx1103):** WY alone reproduced old→fast target flips at Python 6
  and review 53 on identical token histories; FP16 role MoE alone changed all three free runs but none of those
  original forced winners. The exact two-column recurrence halves its 4096-row leaf time and cuts 32K PP
  **93.658 → 90.092 s** in same-ELF ABBA, with equal logits, state, and 384 IDs. Not a qualification of WY or of
  the full fast profile. [Isolated evidence](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#separate-moe-operand-changes-from-wy-recurrence).

- **Phoenix exact IQ3_S role sign packing (not promoted):** real mapped-GGUF gate/up/down leaves match all words
  and save 6.7–8.1% isolated on full/ragged tiles. Actual worker retains all 384 IDs, full target rows and native
  state. The minimum paired 32K PP saving (0.321 s) is below within-stock spread (1.214 s); median 93.829 → 92.792 s
  is not a resolved engine gain. Do not deploy on the leaf result. [Evidence](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#exact-iq3_s-role-loader-screen).

- **Phoenix FP16 WMMA over integer expert codes (offline, not pursued):** fitting the K32 integer sum in FP32
  does not establish hardware rounding. IQ3_S J48–J128 needs 26.5–30.4 extra vector instructions per WMMA;
  J96 uses 253 vs 198 VGPRs. None of the 48 full-row real groups selected J16/J32. Revisit only if a real
  independent trace shows material time in small tiles. [Arithmetic and build evidence](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#exact-iq3_s-role-loader-screen).

- **Phoenix exact unchunked GDN (accepted):** normal two-column FP32 scheduling cut worker 32K prefill time
  **88.366 → 84.126 s** with Q4 dispatch held fixed. On the mixed/code tapes (32,680/65,280 IDs), all 768 free IDs,
  logits, live state and independently saved payloads match split columns. Keep explicit WY and other overrides
  separate; do not alias ambiguous older session keys. [Qualification](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#qualified-normal-unchunked-gdn-dispatch).



### H-qwen4-gsq-bf16-kv — a native dense projection is not always GGUF quantized

- Verdict: rejected for the quant-only QSA admission rule on GSQ-RCO.
- Conditions: actual Qwen4-35B-A3B-GSQ-RCO-IQ3_S trunk, Phoenix gfx1103, physical 200K, Q4_0 KV.
- Result: the first real B prefill stopped at `blk.3.attn_k.weight`: all ten trunk QSA layers store `[2048,512]`
  BF16 K/V matrices, so the load correctly put them in the pack's BF16 arena, not the native quant table. The
  same quant-only assumption existed in W1/W2 verify. NextN is Q4_K and does not have this mismatch.
- Revisit: dispatch resident BF16 K/V to native BF16 products, preserving quantized Q/O and the cache write path;
  verify actual target prefill, decode and continuation. Do not requantize the source K/V to get past admission.
- Evidence: [GSQ 780M qualification](2026-12-08-qwen4-gsq-rco-780m.md), `screen-B-before-bf16-guard`.

### H-qwen4-gsq-iq1m-native-prefill — keep IQ1_M in the original GGUF

- Verdict: accepted for native prefill on the audited Linux gfx1103 built-in `q4_lite` build.
- Conditions: actual GSQ layer 1 (IQ1_M gate/up and IQ3_S down); pinned GGML `3cf03257`, Q8_1 D4 inputs.
- Result: the integer WMMA loader expands the signed grid inside the tile without requantizing expert weights.
  Joined and split projections match bit for bit; relative L2 is `2.06e-7` vs the independent GGML/D4 FP64 oracle.
  The staged FP16 fallback changes the first greedy ID at position 26 on 4,352 fresh IDs. This is a different
  arithmetic policy, so keep its state identity separate. Direct and staged W2 placements are also distinct.
- Speed: the first FP16/native staged pilot had unequal disk reads. Controlled staged ABBA on 4,352
  prompt IDs, with equal disk reads to within 1.21 MiB, gave 329.49/329.67 → 336.89/336.11 PP tok/s.
  Direct-role enablement is measured separately. Do not select a PLE table by the kernel oracle.
- Evidence: [GSQ 780M qualification](2026-12-08-qwen4-gsq-rco-780m.md), commit `f8fc3cfa`.

### H-qwen4-gsq-iq2s-mapped-prefill — output row tiling can block all-layer admission

- Verdict: accepted (micro and real-weight pilot) for the mapped scheduler only.
- Conditions: GGML `3cf03257`, 780M, GSQ's IQ2_S down at layer 2 and gate/up at layers 4 and 22.
- Result: `B-admission-04-guard` registered all 40 decoder layers, then the prompt role check declined
  layer 2 on tile scheduling. J=64 uses I=128; other viable widths use I=64. The mapped and staged groups
  keep `max_rows` and select the same J, and the I variants have the same K/load layout with no stream-K.
- Result with the fix: IQ2_S GU/down joined/split products were bitwise exact; real GSQ used direct roles
  for all 40 prefill and W2 layers, 128/128 IDs vs the same mapped decoder, and zero expert staging.
  4,352-ID B with Q8_0: 342.52 → 394.30 prefill tok/s; this pilot still paid the W2 validation oracle.
- Revisit for a changed donor, row shape, grouping or stream-K policy; do not extend to generic group sort.
- Evidence: [GSQ 780M qualification](2026-12-08-qwen4-gsq-rco-780m.md).

### H-qwen4-gsq-decode-780m — profile the dense-format change before chasing attention

- Verdict: accepted for the three exact decode opt-ins on the qualified GSQ gfx1103 profile; trace
  attribution by itself does not establish a speedup.
- Conditions: original A and GSQ C with the same original IQ4_NL Engram, mapped roles, Q4_0, physical 200K,
  4,352 fresh input IDs, 128 greedy outputs, ten late W2 rounds. Each traced arm matches its own untraced IDs.
- Result: steady wall **55.338 → 64.560 ms**, kernel interval union **48.924 → 58.421 ms**, yield **1.73 → 1.78 IDs/round**.
  Dense projection totals outside the head/BF16 add **6.77 ms**; routed GU adds **2.58 ms** despite cheaper down.
  GSQ's 80 Q8_0 HC-ups [256,8192] alone cost **7.261 ms**, with one calculating wave out of four on stock MMVQ.
- Combined, untraced: on the same GSQ tapes, B goes 26.66 → 30.43 and 28.12 → 31.96 TG tok/s (4K / 32K);
  C goes 28.73 → 32.67 and 27.98 → 31.92. All 512 greedy IDs and draft counts match their own control. The
  original A still reaches 33.13 TG at 32K. Do not infer a better model from this kernel result or reprioritize
  routed down or the Q6 head without new attribution.
- Evidence: [GSQ 780M qualification](2026-12-08-qwen4-gsq-rco-780m.md#decode-optimization-route-operator-follow-up).

### H-qwen4-gsq-iq3s-owner8 — 25 mapped W2 layers can reuse the LDS gate/up

- Verdict: accepted for GSQ on Phoenix 780M (`gfx1103`, built-in `q4_lite`, direct GGUF W2).
- Conditions: C with original IQ4_NL, `STRATA_RDNA3_IQ_W2_OWNER8=1` and `STRATA_PHOENIX_ROLE_LDS_Q8=1`.
  Scope the extra admission to `(IQ3_S,IQ3_S)` and `(IQ3_S,IQ3_XXS)` with `STRATA_PHOENIX_GSQ_W2=1`.
- Result: exact leaf parity, exact 768 greedy IDs and draft counts at 4K fresh / 32K restored. Same-ELF ABBA
  gives +3.25/+3.65% fresh TG and +3.80/+3.66% restored TG, with a ~2 ms W2 round reduction. No arithmetic
  or admission change to the original UD-IQ3_S. The unfused owner8 variant was checked for parity only.
- Evidence: [GSQ 780M qualification](2026-12-08-qwen4-gsq-rco-780m.md#exact-gsq-routed-iq3_s-gateup).

### H-qwen4-gsq-low-bit-gdn-pair — share activation work over adjacent output rows

- Verdict: accepted for aligned gfx1103 Q4_K and IQ4_XS GDN at W2, opt-in `STRATA_PHOENIX_GSQ_GDN_PAIR=1`.
- Conditions: real GSQ-RCO weights, 780M/ROCm 10.2, GSQ C with IQ4_NL and no routed trial.
- Result: resident leaf, 532,480 exact FP32 words, Q4_K 1.235 → 0.981 ms and IQ4_XS 2.142 → 1.076 ms.
  Untraced same-ELF ABBA won at 4K (+2.23/+2.51%) and restored 32K (+2.25/+2.51%), all 768 IDs,
  native W2 counts and reuse matched. Separate QKV/gate launches, preserved lane summation; no evidence
  for the old rejected joined launch or for other geometries/backends.
- Evidence: [leaf and engine receipts](2026-12-08-qwen4-gsq-rco-780m.md#paired-q4_k--iq4_xs-gdn-w2-projections), `e17e58fc`.

### H-qwen4-gsq-q8-hc-w2 — fill the unused waves on short HC reads

- Verdict: accepted for opt-in exact W2 on gfx1103; not an Engram quantization change.
- Conditions: GSQ C [256,8192] Q8_0 HC-up, exact MMVQ, Radeon 780M/ROCm 10.2. The stock path has
  one active weight wave, with three more adding zero via LDS.
- Result: four waves each own two output rows. 80 real weights gave 1,310,720 exact FP32 words and
  ~6.70 → 2.73–2.77 ms/sweep. Engine ABBA gave +7.14/+7.25% TG fresh 4K and +7.16/+5.42% TG on
  32K restored continuations, with all 768 IDs and MTP unchanged. Do not select by the leaf alone.
- Evidence: [Q8 HC receipts](2026-12-08-qwen4-gsq-rco-780m.md#compact-q8_0-hc-up-at-w2).

### H-qwen4-gsq-engram-780m — do not infer rollout quality from the aggregate alone

- Verdict: neither table qualified for this GSQ rollout. Q8_0 did not improve overall pass count or
  paired paid time over IQ4_NL; each candidate missed a different holdout gate.
- Conditions: same GSQ-RCO/NextN, native mapped IQ1_M prefill and W2 on Radeon 780M, direct SSD lookup.
  B/Q8_0 versus C/original IQ4_NL; order reversed on the second seed in a six-block A/B/C study.
- Result: B 6/14, C 7/14, A/original 7/14 strict passes. On five B/C joint passes paid wall was
  19.36 vs 19.10 s (median paired `C-B` +0.014 s). B has two invalid tool completions and C none in
  this study. C uses 10.73 GiB vs B 20.27 GiB on disk.
- Holdout: task asks for a bare integer, A 9/10, B 8/10, C 6/10; all give the correct numerical
  value 10/10. C misses the predeclared strict gate due to Markdown wrappers; B passes. This is
  evidence about response format on these prompts, not a general quantization-quality claim.
- The independent Python holdout was A 5/8, B 5/8 against the predeclared B ≥7/8 floor. B's two extra
  AST-valid inline expressions are a format diagnostic (7/8 with equivalent Markdown wrappers), not
  qualifying passes. The exact final B build reproduced all eight visible contents and the same 5/8;
  at 1,024 output tokens the diagnostic was A 6/8 and B 5/8. Do not equate wins on shared tasks or a
  passing 198K runtime check with a passing quality gate.
- Evidence: [paired task receipts and times](2026-12-08-qwen4-gsq-rco-780m.md#paired-task-outcomes-on-the-native-prefill-profile).

### H-qwen4-gsq-uma-budget — the table file size is not the RAM cost

- Verdict: accepted for the measured single-worker direct-GGUF 780M profile; peak and memory pressure
  limits remain unmeasured.
- Conditions: matched 200K Q4_0, T4096, W2, 4,352 fresh IDs and 64 greedy outputs, `O_DIRECT`, 32,768 PLE rows.
- Result: GSQ registers 12.22 vs 14.45 GiB of expert pages. Its BF16 embedding offsets 637 MiB of the
  saving. Endpoint worker RSS is 15.81/14.29/14.17 GiB (A/B/C), GTT is 6.28/6.43/6.43 GiB; separate
  views, not an exact sum. The two PLE cache payloads plus metadata differ by 2 MiB, not the table files'
  9.54 GiB difference. `MemAvailable` is not a safe budget for additional workloads with HIP-registered
  file-backed pages. Do not count file pins twice by adding them to RSS.
- Evidence: [budget formulas and guard receipt](2026-12-08-qwen4-gsq-rco-780m.md#unified-memory-budget-on-the-laptop).

### H-qwen4-uma-decode-accel — the 780M W2 round is verify + commit + drafter in series

Radeon 780M (gfx1103), ROCm 10.2, original UD-IQ3_S, native W2, 200K Q4_0, direct PLE, low-power profile.
[Goal](H-qwen4-uma-decode-accel-gfx1103/README.md).

- **Round anatomy (E2E timers + TRACE):** 52.2 ms/window at 4K–32K = verify graph 47.8 + commit/emit 2.1 + NextN
  proposal 2.2–2.3 (the proposal is outside the decode-timing `verify`). ~1,600 graph dispatches a round with
  2.1–3.0 µs between each; the NextN work is ~100 eager launches with three host syncs.
- **Overlapping the commit with the drafter (rejected, E2E):** highest HIP priority for the NextN stream plus a
  deferred `wait_commit` moved 0.4 ms from commit/emit into the proposal; the round did not shrink. Treat the GDN
  commit as critical-path work: make it cheaper (chained state), not concurrent.
- **GGUF page locality (rejected as a lever, MICRO):** registered file pages stream at 87–89 GB/s (hipMalloc 92) and
  83–85 GB/s in shuffled 768 KiB slices; sequential vs random page-cache refill moves this 1–3%. The 12–27% loss
  noted for 4K-page experts earlier does not reproduce for these reads; look at the routed kernels instead.
- **Per-row branch in multi-row MMVQ (accepted, MICRO + E2E):** a `row0 + i < n_out` check inside the loop put each
  row's loads in its own basic block (load, wait, load, wait). Dropping it when all rows are in range took the Q8_0
  HC down+inject pair from 69 to 76 GB/s, bit-identical. Check other multi-row kernels' ISA for the same shape.
- **Package 1 (accepted, E2E, opt-in flags):** two-row Q6_K HC up, branch-free Q8_0 pair, and the existing exact
  switches LFUSE (+MMVF_ROWS), TSUM, QDEDUP: 32,680 fresh **33.5 → 34.3 TG**, verify −1.1 ms/window, all IDs, drafts,
  STOP/retry and SAVE/RESTORE equal. QDEDUP is silently off when `STRATA_SH_STREAM` forks the shared expert.
- **Folded GDN commit (accepted, E2E):** the next W2 window applies committed rows in registers; a four-window ring
  writes the 63 MB state back once per three windows. commit/emit −1.64 ms, verify +0.85 ms; state byte-identical.
  The 32-block GDN step kernel is the limit for further gains (4-block split is slower on gfx1103).
- **Short-row routed downs (accepted, E2E):** K = 512 downs with one row per wave/half-warp ran at 48–62 GB/s; four
  Q4_K rows a wave and two IQ rows a half-warp: verify −0.96 ms, exact. Package 2 (fold + downs): 32K 34.3 → 35.5 TG,
  holdouts 35.1 → 36.6; live counting request 38.6 → 40.0 TG.
- **Occupancy of the folded GDN step (accepted):** gfx1103 has 1024 VGPRs a SIMD; the fold raised the step kernel to
  138 VGPRs (one 512-thread block per WGP). A launch bound of 8 waves per SIMD (107 VGPRs) took 0.6 ms off verify.
  Check `.vgpr_count` in the code object whenever a kernel gains a phase.
- **Package 3 (accepted, E2E):** lane-cell attention scores, branch-free attention values, forked shared expert, Q6_K
  gate+up pair and the fold bound: 32K 35.6 → 36.9 TG and 376 → 397 PP; live counting request 40.1 → 41.6 TG.
- **Routed downs are ALU/issue-bound on gfx1103 (MICRO):** with every group on one L2-resident expert the stock downs
  still take 84–88 µs a call vs a 70–91 µs read-only floor and 116–120 µs stock from DRAM; LDS staging of weights,
  activations or codebook does not help. What paid: prefetching the next group across four block rows (−5..−13 %).
- **Graph nodes cost ~2.7 µs each on the 780M and no HIP/ROCr knob changes that (MICRO).** Fusions that remove a node
  pay only if the fused kernel adds less than that: the Q8_1 image written by `pre_gated` and the alpha/beta pair
  paid; an atomic-ticket last-block SiLU, a fused top-k + plan launch, Q8_1 from the folded GDN step and DPP top-k
  exchanges did not. Forking the shared expert after the top-k (to free the router) made verify 0.3 ms slower.
- **Package 4 (accepted, E2E):** pipelined downs, multi-block argmax, `pre_gated` Q8_1, alpha/beta pair: 32K
  36.9 → 37.4 TG (window −0.65 ms), PP unchanged, state byte-identical; live counting request 41.3 → 41.8 TG.

### H-qwen4-uma-exact-prefill — exact prefill on the 780M: tile waste, LDS-bound attention, VALU around WMMA

Radeon 780M (gfx1103), ROCm 10.2, original UD-IQ3_S, native W2, 200K Q4_0, T4096, mapped GGUF roles, low-power.
[Goal](H-qwen4-uma-exact-prefill-gfx1103/README.md).

- **Roofline (MICRO, warm clocks):** INT8 WMMA 14.5–15.7 TOPS, FP16 WMMA 14.4 TFLOPS, FP32 FMA 5.7–5.8 TFLOPS. A cold
  first pass gives 5.6 TOPS INT8, which is where the earlier "5.78 TOPS" roof came from. Exact production prefill:
  dense MMQ ~45% of the INT8 roof, routed MMQ ~30%, attention ~10% of the FP32 roof.
- **Routed MMQ tile waste (accepted, E2E):** 16-expert group launches sized by the largest expert computed ~38% padding
  columns at T4096. A compact grid of each expert's J=128 tiles plus the remainder in the narrowest of 16/48/64/96/128
  (one launch per width) cut the routed phases 26%. J=32 tiles cost more than J=48 on every routed format here; a
  compact grid alone (J=128 only) gained nothing, all-J=64 only 14.5%.
- **Exact attention is LDS-bound, not gather-bound (accepted, E2E):** thread per cell for all 8 heads alone gave 1.08×
  (one 16-byte LDS broadcast per 4 FMAs); queries through scalar loads, eight chunks a block and an 8-dimension value
  loop gave 2.0× in the leaf and 20.9 → 11.9 s at 32K, bit-exact. The 8-dimension partial's contraction must be
  written out (`fma(k0, q0, k1 * q1)` + 7 fused): a restructure left to the compiler changed which product it fused.
  The 32 partials summed in bit-reversed order reproduce the butterfly with a 5-deep stack.
- **Package 1 (accepted, E2E):** tiles + x8 attention + existing merge v2 vs production ELF: 4,352 IDs 404/419 →
  494/491 PP, 32,680 401/395 → 477/473, 65,280 378/379 → 455/454; held TG 38.5/38.0 → 38.6/38.3; all raw IDs, drafts,
  STOP/retry, replay and SAVE SHA-256 equal.
- **Q6_K MMQ is VALU-bound around each WMMA (TRACE, ISA):** per 16-K step each lane does 8 quarter-rate
  `v_mul_lo_u32` (int code-dot × int8 scale), 8 converts, 8 multiplies and 8 FMAs for one 32-cycle WMMA; WMMA and VALU
  do not overlap on gfx1103 (`leaf/overlap`). Since the 16-product code dot fits signed 24 bits (`[-65024, 65536]`) and
  the int8 scale fits signed 8 bits, `__mul24` (`v_mul_i32_i24`) gives the exact int product. Fixed `J=128` regressed
  small appends (`append13` 185 → 216 ms); matching llama.cpp's narrowest `J ∈ {16,32,48,64,96,128}` removed the
  regression.
- **Package 2 (accepted, E2E, 2026-12-09):** `9913df06` (`Q6K_MUL24` multi-J + `Q8_NARROW` N≤16 via `sudot4`) +
  `ef9d08fb` (`SWIGLU_Q8` with `#pragma clang fp contract(off)`) + `facb5d91` (`ATTN_X8=1m` last-block fused merge with
  caller-owned `Prefill` tickets and agent-scope release/acquire fences) vs Package 1 (`e7637fd1`): 4,352 IDs
  487.6/480.0 → **501.9/509.7 PP**, 32,680 466.6/471.1 → **495.5/492.0**, 24,491 retry 467.0/462.5 → **485.7/483.6**,
  65,280 452.2/452.4 → **469.7/471.4**; live 32K counting 477.2/471.4 → **493.1/493.4 PP** (395 → 493 total from
  `e73cf99a`); TG, drafts, holdout appends, smoke (vision/tool) and every raw ID + SAVE SHA-256 equal.
- **Package 3 (accepted, E2E, 2026-12-09):** `50566505` (`Q8_REUSE` layout-keyed activation reuse + `GR_MIX_TRIM` dead
  `m.mixed`/`m.mixed_bf` skip + `HC_WRITE_Q8` fused `gr_write_norm_rs` → LDS FP16 → `D4` Q8_1 with explicit `__fmaf_rn`
  and `asm("" : "+v"(x))` blocking `v_fma_mixlo_f16` single-rounding contraction + `HC_SILU_Q8` fused `gr_silu_f16` →
  `D4` Q8_1) vs Package 2 (`facb5d91`): 4,352 IDs 519.5/514.6 → **531.8/527.1 PP**, 32,680 493.8/490.5 → **503.9/503.6**,
  24,491 retry 485.6/479.1 → **489.7/494.7**, 65,280 470.9/470.3 → **479.6/481.8**; holdout appends 2–3 ms faster;
  live 32K counting 493.8/492.2 → **502.1/504.2 PP** (395 → **504** total from `e73cf99a`, +27.3%, crossing 500+ PP);
  TG, drafts, smoke (vision/tool), `STRATA_PF_PAD=1 STRATA_PF_GEMM=1` negative control and every raw ID + SAVE SHA-256 equal.
- **Rejected exact directions (MICRO/E2E):** fused HC up + `gr_mix_r` (14 vs 8 ms even with LDS transpose), x8 V dequant
  via f16-perm (1,056 vs 795 µs), Q8 narrow at `N=64` (beta/alpha), Q5_K at `J=96/64`, 260-row down+inject fallback
  (3.95 vs 3.31 ms). rocBLAS BF16 GEMM (router/PLE/indexer, ~3.1 s at 32K) is not a sequential FMA chain (70% outputs
  differ vs sequential FP32 FMA).

## LoopCD — native adaptive reference coda (goal stopped 2026-12-05, opt-in flag shipped)

### H-loopcd-adaptive — exact opt-in mode, no measured quality or speed gain at T 0.8

- **Verdict:** partial.
- **Conditions:** `STRATA_INKLING_LOOPCD=adaptive,omega=0.5` on `39e499af`, reference coda visits 48–53 on pass-1 state, paired Q6_K head; RX 6700 XT gfx1031, Ablit49 IQ4_XS, Q8 KV, production placement.
- **Result:** **EXACT** off = previous binary (366/366 IDs); strong logits = off and reference = one-pass oracle, 0 of 210.3M values differ up to 16K, warm tool reuse, SAVE/RESTORE, conversation switch. **COST** decode 48.1→43.1 / 43.1→38.1 tok/s (tool / 16K), prefill −11%. **E2E** 42 tasks, effort 0.7, T 0.8: stock 37/42 and 39/42 (seeds 1, 2), adaptive 37/42 (seed 1, 3 lost / 3 gained), tokens −4.6%, wall +8%.
- **Why:** stock seed-to-seed churn (4/42) equals the arm difference; the T 1 token cut (−22%, Q2) mostly disappears at T 0.8, below the ~11% per-token cost.
- **Revisit:** only with a target that can change the decision — a token cut above ~11% on the 9 long tasks (59% of time) or ~200 runs per arm for a ~5-point quality effect. Kept in production on the user's choice (2026-12-05).
- **Evidence:** [goal report](2026-11-29-native-adaptive-loopcd.md), [engine flag](../INKLING2.md).
- **Tags:** reference coda, contrastive decoding, sampling temperature, quality noise.


### H-loopcd-hidden — a local task signal, not a qualified warm policy

- **Verdict:** partial.
- **Conditions:** Tideglass v2.1, native pilot, Hidden α=.35 immediately before visit 42; two held-out billing seeds, frozen placement, no drafter, cold rebuilds with zero prefix reuse.
- **Result:** **E2E** all four billing runs naturally reached 118/118; READY-to-grade stock→Hidden **25.617→24.587 / 26.149→23.431 s**, final turns **382→354 / 378→309 IDs**. This is shorter successful output on two samples, not a higher pass rate or faster token step. Short JSON screen improved 4/5→5/5, but had initial stock/off drift.
- **Why:** **TRACE** on an identical 68-ID prompt, Hidden changed new KV/conv only at coda visits 42–47, including routes, despite the same next ID. A guided terminal row cannot silently become an ordinary interior prompt row.
- **Revisit:** explicit canonical replay/checkpoint contract for warm extend, SAVE/RESTORE and speculative rollback; then independent tasks and repeated time-to-correct comparisons. No such qualification is recorded here.
- **Evidence:** [native pilot, state and linked tools](native-donor-recon/contrast.md#native-quality-state-and-proposal-test), [qualification](native-donor-recon/qualification.md).
- **Tags:** pre-coda blend, terminal state, prefix reuse, policy change.

### H-loopcd-logits — a different target policy, not an exact decode speedup

- **Verdict:** partial.
- **Conditions:** native Skip-Coda Logits pilot reads weak hidden before visit 30, same Q6_K head/softcap, strong coda still runs; fixed α=.25, β=.1, adaptive α_eff=α(1−p_max).
- **Result:** **E2E** fixed/adaptive stayed at 4/5 in the short screen; fixed truncated on the frozen JSON repeat, adaptive answered at the cap. Tool-fixture off **34.43/34.69 ms/ID**, fixed **36.22/37.22**, adaptive **35.83/36.46**; single legs, not speed qualification. **TRACE** off/adaptive SAVE matched on one common history; later changed tokens need not preserve state.
- **Why:** logit contrast, Hidden and a canonical independent reference branch are different mechanisms. The native pre-restart readout does not prove equivalence to a donor reference-coda implementation. Adaptive here scales contrast, not draft K.
- **Revisit:** define the exact donor/operator contract and full-vocabulary normalization, then assess task outcome and total cost separately from serial-target verifier equivalence.
- **Evidence:** [pilot and APC boundaries](native-donor-recon/contrast.md), [donor/local qualification](native-donor-recon/qualification.md).
- **Tags:** APC, weak readout, policy identity, reference coda.

### H-paired-q6k-head — share the read before adding indexed APC

- **Verdict:** partial.
- **Conditions:** real GGUF Q6_K weights, surrogate weak activations, W1 HIP-event leaf; both normalized inputs ready. Includes quantization, stock softcaps and APC apply, not obtaining weak hidden, sampling or verification.
- **Result:** **MICRO** separate→paired heads **2.089→1.123 ms warm**, **2.557→1.692 ms** after 96 MiB eviction; all **400,116** raw scores matched separate W1 projections.
- **Why:** paired rows share head-weight reads. This is a better baseline than two independent projections, not a 2× decoder improvement.
- **Revisit:** start an integrated Logits comparison with paired dense as the simpler reference; measure task impact before adding indexed machinery.
- **Evidence:** [paired and indexed GPU proof](native-donor-recon/contrast.md#a-cheaper-weak-readout-specific-to-skip-coda-logits).

### H-indexed-apc — skip only weak rows excluded by the strong mask

- **Verdict:** partial.
- **Conditions:** native dense APC reference, finite strong logits, β>0; shortlist from strong `z ≥ max(z)+log β`, global IDs and full strong denominator preserved; dense fallback and α=0/β=0 semantics required.
- **Result:** **MICRO** indexed vs paired saved **46/138 µs warm/evicted** (4.1/8.2% of the head); full **200,058-logit** vectors matched in 13 checks. **TRACE** β=.1 left 1–11 survivors on 229 archived strong rows, yet excluded up to **21.3% probability mass**.
- **Why:** weak scores cannot affect strong APC eligibility. Renormalizing adaptive p_max over survivors is wrong; a top-1 mask does not justify omitting weak values for logprobs or arbitrary sampler modes. Initial fused cap/apply was rejected for a 1-ULP difference.
- **Revisit:** only after integrated paired-dense guidance is useful; qualify changed histories, nonfinite inputs, reduction order and all downstream semantics. Leaf parity is not sampled-trajectory or donor parity.
- **Evidence:** [APC screen and exact GPU leaf](native-donor-recon/contrast.md#a-cheaper-weak-readout-specific-to-skip-coda-logits).

## Numerical and measurement contracts

### H-visit-state — shared weights do not imply shared recurrent history

- **Verdict:** accepted.
- **Conditions:** native Inkling's 24 physical layers / 48 visits, three core passes, visit-indexed KV and convolution state.
- **Result:** source/lifetime analysis establishes bank publication at visits 18 and 30; the banks survive the consuming pass, while live depth is overwritten. Coda uses live pass-3 residual/depth, not message banks. **UNVERIFIED** for any speed gain from changing pass count or introducing a reference branch.
- **Why:** `depth_[2]` cannot alias the immutable bank; moving work across `head`/MoE/`tail` must preserve each visit's consumers and state. Six physical coda layers are not logical visits 18–23.
- **Revisit:** any change to pass scheduling, reference-state reuse or prompt/terminal-row interpretation needs a fresh dependency/state proof.
- **Evidence:** [loop lifetime graph](arch-decode-recon/loop/loop-dependency-graph.md), [architecture reference](../INKLING2.md).

### H-backend-arithmetic — moving an expert changes more than the final sum

- **Verdict:** accepted.
- **Conditions:** Tideglass v2.1 Q4 paths, captured real row at visit 6; CPU AVX2 vs native GPU, not just reordered top-eight IDs.
- **Result:** **MICRO/TRACE** matching activation codes still gave **1,152/1,152** differing gate rows on the real fixture. CPU-reference HIP pack+gate/up **22.878 µs** vs native **14.190 µs**; SiTU still differed in 58/1,152 FP32 words. No complete exact backend transplant was qualified.
- **Why:** rounding, Q8_1 half-rounded sums/affine correction, FMA/reduction trees and libm/OCML differ. Preserving the final expert-add order alone cannot reconcile them.
- **Revisit:** only with explicit arithmetic and aggregation contracts covering mixed CPU/GPU routes and all formats; do not claim reinvested-VRAM placement is exact from unchanged greedy IDs.
- **Evidence:** [first divergence](arch-decode-recon/arithmetic/README.md), [CPU-reference HIP costs](arch-decode-recon/arithmetic/cpu-ref-rx6700xt.md).

### H-live-verifier — fixed multirow parity does not establish serial-policy parity

- **Verdict:** accepted.
- **Conditions:** DSpark and DFlash2, live follower with changing residency; compare against the same attached W1 target/policy, not only a frozen-map verifier.
- **Result:** **E2E/TRACE** DSpark fixed geometry fixes gave exact kept-row logits/state, yet live speculation still diverged; a conservative unchanged-map screen found **zero** width≥2 windows in three traces. DFlash2 later required both exact router/attention arithmetic and per-route backend checks with prefix commit/W1 replay.
- **Why:** W1 may change placement before every next token; a window shares choices and can count rejected rows in history. Epoch changes the W1 policy; it does not permit ignoring a real backend transition. SAVE does not preserve arbitrary past placement or draft rings.
- **Revisit:** qualify live W1-equivalent verifier, repair, commit, `keep()` and rollback before acceptance/cadence tuning; a LoopCD target needs its own serial reference and guided-state gates.
- **Evidence:** [DSpark disk verifier](2026-11-24-inkling2-dspark-disk.md#verifier-measurements), [exact DSpark closeout](2026-11-24-inkling2-dspark-exact-throughput.md#closeout), [DFlash2 checkpoint](2026-11-26-native-dflash2.md#checkpoint).

### H-baseline-noise — warmup and tracing can exceed a small candidate gain

- **Verdict:** accepted.
- **Conditions:** Tideglass v2.1 architecture RECON, 2K live serial baseline and separate traces; no candidate between A/A arms.
- **Result:** **E2E** first 2K **32.86 tok/s**, warmed median **42.61**; four A/A deltas **+0.64…+1.62%** without an engine change. **TRACE** three first-run intervals accounted for 22.8% of that window; their cause was not established. The timing hook/capture itself perturbed execution.
- **Why:** first-run tail, placement, host scheduling and instrumentation affect the denominator. An event bracket can include queued/host work; GPU union and CPU spans overlap.
- **Revisit:** fresh same-day A/A and untraced mirrored pairs on the actual workload. The observed 1.62% is not a universal noise ceiling or a controlled cold/warm causal result.
- **Evidence:** [baseline review](arch-decode-recon/review-baseline.md), [trace review](arch-decode-recon/review-architecture.md).

### H-zen4-dflash-attention — CPU GQA tiling helps, but GPU BF16 WMMA is faster

- **Verdict:** partial; measured 8K option, not a serving rollout.
- **Conditions:** Ryzen 7 7840HS/Radeon 780M `gfx1103`, real GSQ-RCO-IQ3_S target with Q4_K-mixed draft, fixed 2,468 resident experts, greedy 128 IDs, packed head held constant.
- **Result:** **E2E** FP32 GPU **18.04–18.15 tok/s**, six CPU GQA groups and two GPU groups **18.46**, split-key GPU BF16 WMMA **18.77**. Proposal medians **21.80–22.07 → 18.69 / 16.63 ms**. All IDs and **78/144** acceptance match. CPU-only attention reaches **18.37**, not the best cooperative result. Real single-layer attention oracle relative L2 at most **0.00236** for the measured BF16 variants.
- **Why:** Widening the CPU query tile shares the transposed K/V loads and shrinks CPU work+join **1.04→0.71 ms/layer**; it still has a host/GPU join. WMMA keeps all groups on device and only merges split-key softmax state. Proof is conditional on the tested proposal/window/placement.
- **Revisit:** use compact committed BF16 rings, compare same placement and same physical reserve separately, and reprofile the now smaller proposer. Do not infer a production win from an 8K throughput result with >2× W1's p90 gap.
- **Evidence:** [Phoenix P1](zen4-rdna3-cooperative/experiments.md#p1-cpugpu-attention-versus-gpu-bf16-wmma).

### H-dflash-wmma-compact-ring — round committed draft KV once, not per proposal

- **Verdict:** accepted opt-in draft mechanism; not a W1 or production policy claim.
- **Conditions:** same Phoenix exact W4 mechanism, 4K/8K, 128 IDs, packed Q5_K draft head, 2,468 resident experts at fixed placement.
- **Result:** **E2E** 8K FP32 → WMMA/FP32 ring → WMMA/BF16 ring proposal **21.74 → 16.58 → 16.04 ms**, decode **18.14 → 18.80 → 18.83 tok/s**. Compact ring saves **40 MiB**, restores **14** experts at fixed reserve and gives **18.87 tok/s**. All 128 IDs and 78/144 accepts match at 8K. At 4K WMMA changes proposals/acceptance while emitted IDs match. **TRACE** compact WMMA attention **1.62 ms** vs FP32 **7.64–7.98 ms** per actual K3 round.
- **Why:** reuse matrix-core GQA tiles and avoid reading FP32/rounding each committed K/V value again. It does not reduce dominant target verifier work or guarantee lower wire p90 than W1.
- **Evidence:** [Phoenix compact ring](zen4-rdna3-cooperative/experiments.md#p1-compact-gpu-bf16-ring).

### H-dflash-packed-q5-head — a small exact full-head win at K3

- **Verdict:** accepted opt-in; scope is the draft projection, not the full decoder cadence.
- **Conditions:** same Phoenix real Q5_K, mixed Q4_K drafter, fixed K3, Q8_1 bytes unchanged.
- **Result:** **TRACE** 4K head **5.913 → 4.986 ms** median plus **0.002 ms** pack. Actual hidden inputs match all **600,174** FP32 output bits. **E2E** 8K with compact WMMA and equal placement: proposal **16.97 → 16.04 ms**, throughput **18.72 → 18.87**, same 128 IDs and 78/144 acceptance. The initial standalone ABBA had weaker E2E signal.
- **Evidence:** [Phoenix P2](zen4-rdna3-cooperative/experiments.md#p2-packed-q5_k-head).

### H-zen4-q5-split — exact small vocabulary partition can overlap the GPU head

- **Verdict:** partial; native leaf positive, tested live split not promoted.
- **Conditions:** Phoenix AVX-512 VNNI + gfx1103, actual draft Q8_1 activation bytes (K3), raw real Q5_K head, physical-core workers, pinned handoff and partition-local top-16 merge included.
- **Result:** **MICRO** eight-core all GPU **5.984 → 4.847 ms** at 8% CPU; four-core **6.667 → 5.317 ms** at 16% CPU. Full CPU matches all 600,174 GPU FP32 output bits; every split matches all 48 ordered candidate ID/score pairs. Effective joined throughput at eight cores **53.0 → 65.4 GB/s**; 12% CPU reduces the same-size GPU suffix rate **13.7%** and is slower than 8% CPU.
- **Follow-up:** **E2E** all offered and emitted IDs exact, but 8K packed controls **18.76/18.83** and 8% split **18.84/18.82 tok/s**; 16%/four-core split **18.83**. The ready-input leaf does not establish a shorter live critical path. Revisit only with a different publication/top-k strategy or materially larger head cost.
- **Evidence:** [Phoenix P2](zen4-rdna3-cooperative/experiments.md#p2-packed-q5_k-head).

### H-dflash-committed-top-shortlist — committed target candidates restore paid rounds at 8K

- **Verdict:** accepted opt-in in the tested 4K/8K workloads; broader acceptance and serving policy are unqualified.
- **Conditions:** same Phoenix exact W1 history, 126 real proposal anchors at each of 4K/8K, Q5_K head and original sequential top-16 correction. Target top-k comes from rows committed before the proposed tokens.
- **Result:** **SIM** static prompt 1,316 at 8K is **74/156** accepted/offered vs dense **78/144**. Cap 1,316 with the last eight committed top-128 lists plus context restores **78/144** at 8K and dense **87/120** at 4K. Full proposal sequences still change on some anchors. 938 with the same dynamic policy pays two extra rounds at 8K.
- **Follow-up:** **E2E** with compact WMMA and the packed head, 8K dense **18.66–18.88 → 19.55–19.59 tok/s**, independent 8K code review **22.86 → 23.72**. Exact target IDs and acceptance at each 8K input; 4K **24.25 → 24.51** with one extra paid round. Original 8K proposal **16.01–16.04 → 11.28 ms** (four CPU jobs). This saves head compute, not weight residency.
- **Release:** **E2E** compact dense **18.84–18.88 → 19.54–19.55 tok/s** with 78/144 and exact 8K IDs. At 64K dense → shortlist **12.12 → 12.35** despite 68/177 → 67/180, with equal IDs; bare W1 is still **14.37 / 71.26 ms p90** vs sparse W4 **175.51 ms p90**. Do not turn it on by default for interactive service.
- **Revisit:** new distributions and a cheaper target verifier or fewer paid/rejected rows. Admission must draw only from committed target rows.
- **Evidence:** [Phoenix P4](zen4-rdna3-cooperative/experiments.md#p4-dynamic-vocabulary-admission-on-real-proposal-tapes).

### H-zen4-draft-vnni-small-m — decode-once wins CPU leaves before the GPU handoff

- **Verdict:** CPU leaves qualify against CPU ggml; the tested live projection splits lose.
- **Conditions:** Ryzen 7 7840HS, Q4_K-mixed draft, captured real M8 activations, CPU Q8_K, physical cores.
- **Result:** **MICRO** 8-core Q4_K gate **0.461 → 0.311 ms** with ZMM; Q6_K down **0.457 → 0.331 ms** with YMM. All 73,728 FP32 outputs bitwise equal to native CPU ggml for the tested matrices. Input conversion and handoff are additional costs.
- **Follow-up:** **E2E** all-GPU **18.79–18.88 tok/s**, eight-core CPU K/V **18.55**, CPU gate **18.32**, both **18.06**. All IDs/accepts match. CPU branch alone exceeds the entire corresponding GPU group, before joins. Keep Q/K/V and gate/up on GPU; a different CPU packing/cache locality mechanism must change the standalone critical path first.
- **Evidence:** [Phoenix P3](zen4-rdna3-cooperative/experiments.md#p3-native-cpu-small-m-projections-on-captured-input).

### H-zen4-cpu-draft-control — full FP32-attention CPU proposal does not compete

- **Verdict:** rejected as a latency replacement for the tested draft; not a finding on BF16 CPU attention or sparse heads.
- **Conditions:** Ryzen 7 7840HS, pinned physical cores, 2,048 real DFT1 rows at 8K, raw GGUF with native ggml CPU dot, FP32 attention and Q8_K head activations.
- **Result:** **MICRO** full proposal **85.54/45.52 ms** at 4/8 cores vs **16.04 ms** for the separate GPU E2E proposal. The 8-core CPU attention/head cost **21.59/8.10 ms**. It uses no GPU allocations; actual target expert slots recovered by a live CPU draft were not measured.
- **Follow-up:** **E2E pressure control**, 8K W1 + simultaneous CPU DFT1 replay on disjoint four-core sets: target **17.99 → 16.73 tok/s**, gap p90 **56.35 → 61.41 ms**, package energy **1.697 → 1.823 J/token** with identical W1 IDs. CPU work is not free at this APU power/placement.
- **Revisit:** a separately qualified BF16/sparse CPU proposer with measured target residency improvement, or asynchronous preparation with a dependency and shared-budget proof. An append speedup by itself has less than one millisecond to win on the current GPU path.
- **Evidence:** [Phoenix P5](zen4-rdna3-cooperative/experiments.md#p5-full-cpu-only-draft-control).

## Prefill and serial compute

### H-phoenix-small-f32 — restrict the RDNA2 microtile to measured Phoenix batches

- **Accepted, 780M:** `2304→24/32`, `4608→64`, rows 2047/2048, same FP32 FMA order. At 4K, 320 dispatches fell from 622 to 354 ms summed GPU time; 31,973,760 output words matched. Real-model [fresh and live HTTP qualification](2026-12-02-rdna2-ports-phoenix.md#completion): +1.40%/+2.84% prefill at 4K/8K, −1.05% HTTP TTFT at 7750 input IDs. No evidence for shorter batches, other gfx11 devices or serial decode.

### H-gfx1103-q2-mmq — one missing down type disabled the whole batched expert layer

- **Verdict:** accepted opt-in, not exact to slot prefill.
- **Conditions:** Radeon 780M `gfx1103`, TheRock 7.13, Inkling-2-Mini GSQ-RCO IQ3_S, Q8_0 KV, 4,096 prompt IDs in two 2,048-row batches, 2,670 resident plus 402 UMA experts, no swaps, 128 greedy W1 IDs.
- **Result:** **E2E** final binary flag off/on **189.1 → 250.6 tok/s** prefill, **17.43 → 17.42** serial, CPU expert time rounded to **0.0 ms/token**. Off matched the installed 128 IDs. On was repeatable but first diverged at ID 40 (`68199 → 68120`). **TRACE** slot matvecs **6.03 s → 42 ms**, Q2_0 MMQ **122 ms**, combined other MMQ **8.46 → 8.78 s**, end-to-end GPU span **22.44 → 16.83 s**.
- **Why:** down `Q2_0` failed admission; all gate/up slot calls of three physical layers fell back with it. The pinned grouped kernel restores batch reuse for both products. `K=1152` needs two extra Q2_0 blocks (36 bytes) readable with finite scales; cached/staged weights provide the zero tail. MMQ uses a different activation layout and arithmetic; keep it opt-in.
- **Revisit:** use the measured P0 build as the new prefill control, separately checking narrow batches, staged placement, and long-context quality. Do not expect a W1 kernel gain from this change.
- **Evidence:** [RDNA3 Phase 2](2026-12-01-rdna3-native-phase2.md#rd-handoff).

### H-gfx1103-mmq-skew — J64 pays for padding, not for uniform occupancy alone

- **Verdict:** accepted opt-in adaptive MMQ; rejected a blanket staged split and the tested raw-register down transplant.
- **Conditions:** Radeon 780M/12 CU, TheRock 7.13, GSQ-RCO IQ3_S, Q8_0 and P0 on, 4K with two 2048-row batches, 2670 resident experts.
- **Result:** **E2E** pilot auto/adaptive/fixed J64 **252.9/257.0/256.8 tok/s**, all 128 IDs match. Clean off/on **243.2/255.4** in a separate pair. Staged classes 32,64,96,128 and early prefetch/KCOPY were neutral to slower. Same-D4 TG4 register reuse **249.9** vs **252.9** despite leaf wins; exact 128 IDs.
- **Why:** resident loads span p10/p90 **11/281** and staged **10/299**. J64 lowers wasted token columns for skew but can reload weights and raise dispatch count. Q2_0 also changes I and workgroup between J64 and J112/128; a register count in isolation does not settle the policy.
- **Revisit:** use full-expert real distributions, adjacency and current tile costs before selecting I/J/K or splitting launches. With the tested register kernel, large mapped expert groups are 4–5× slower than GTT; do not generalize W1 mapped performance to MMQ.
- **Evidence:** [Phase 2 tile, placement and RCO experiments](rdna3-phase2/experiments.md).

### H-gfx1103-prefill-h2 — packed halves beat both tested FP32 and WMMA attention paths

- **Verdict:** accepted precision opt-in; the tested gfx11 WMMA attention port did not qualify.
- **Conditions:** Radeon 780M, GSQ-RCO IQ3_S, Q8_0; final clean P0+adaptive off/on for H2, 2048 batch. Timings are fresh, not prefix cached.
- **Result:** **E2E** prefill **255.4 → 267.2** at 4K and **239.8 → 256.7 tok/s** at 8K, W1 rates unchanged within noise. Greedy changes at IDs 42 and 5 vs P0+adaptive. **TRACE** at 8K SWA **3.38 → 2.29 s**, global **2.81 → 1.81 s**. Existing H2 check passes (**worst 8.67e-4**, gate **1e-3**). First Q8_0 WMMA port **248.9** vs **251.5** stock at 4K and **1.92e-3** worst error on the 190K dominant key fixture. Lane/lean FP32 were not faster at 4K.
- **Revisit:** for a new WMMA design, demonstrate better Q8 dequant/layout, FP16 error at a dominant key and long-context gain on both attention kinds. Do not copy the gfx12 FP16 cache layout unchanged.
- **Evidence:** [Phase 2 attention experiments](rdna3-phase2/experiments.md).

### H-gfx1103-iq4-lds-routing — fast narrow leaves do not dominate prompt time

- **Verdict:** no production win from the tested shared K64 IQ4_NL tile.
- **Conditions:** Phoenix Radeon 780M/12 CU, TheRock 7.13, GSQ-RCO-IQ3_S, production Q8_0 and batch 2048. Leaf replays used the installed GGUF bytes, seeded inputs and eight recorded routing distributions; E2E used the actual model and 2,670 resident plus 402 UMA experts.
- **Result:** **MICRO** staged captures 39/65 **4.090→1.556 / 4.831→2.126 ms**, bitwise float outputs. Medium resident shapes flat, K128 often slower. **E2E** ABBA 4K **271.0→271.5**, 8K **257.45→258.05 tok/s**; 32 IDs matched at each length. **TRACE** total IQ4_NL **1.834→1.742 s**; the untouched larger cached paths still took ~1.42 s. This is not a repeatable prompt improvement.
- **Why:** pinned MMQ already uses signed INT8 WMMA with K32 D4 scaling. Local staging changes weight/activation reuse, not matrix throughput per instruction; the largest leaf wins overstate savings on the actual staged launches. Tile-map time was only 1.4 ms, so optimizing it cannot recover the missing gain.
- **Revisit:** select a different mechanism for the large resident groups, or establish a real end-to-end benefit under equally fixed placement before porting the narrow specialization. Do not widen with a 48-byte decoded weight bank (2.67× IQ4_NL storage; recoding did not pay in the measured leaf).
- **Evidence:** [native prefill checkpoint](2026-12-02-rdna3-native-prefill.md#checkpoint-history).

### H-gfx1103-prefill-far-wmma — the long global tail alone does not rescue the port

- **Verdict:** no production win from the tested layouts; retain H2.
- **Conditions:** same Phoenix/GSQ-RCO-IQ3_S/Q8_0, restored 63,488 + 2,048 fresh, batch 2048, W1, original packed-half H2. Eight global visits spent 6.908 s, 40 SWA visits 0.613 s in the control trace.
- **Result:** **E2E** pure far K16 WMMA with stock H2 tail **142.61→133.41 tok/s**, six-wave 32-key layout **147.57→124.66**; same 32 greedy IDs, not quality qualification. Exact chunk-major H2, 32-query workgroups and packed Q8 unpack showed no supported trace gain.
- **Why:** first port reached 256 VGPRs; second reduced that to 184 but used 34 KiB LDS plus extra barriers. Their far kernels alone took 7.234 and 8.731 s, before the unchanged-H2 relative tail. Chunking and dequant changes alone did not move the traced bottleneck.
- **Revisit:** substantially different K/V feeding or a low-resource score/PV split, with an isolated long-run leaf plus the restored model fixture. Do not rerun the same donor variants simply at a wider prefix.
- **Evidence:** [Phoenix restore screens](rdna3-native-prefill/experiments.md#exact-and-native-wmma-global-attention).

### H-gfx1103-mmq-panel-feeding — lower pack cost and fewer barriers did not improve MMQ

- **Verdict:** reject paired K128 panels and indirect gate/up activation gather in the tested schedules.
- **Conditions:** Phoenix Radeon 780M/12 CU, TheRock 7.13, GSQ-RCO-IQ3_S, batch 2048, Q8_0 and W1, 2670 resident + 402 UMA experts; 32 IDs matched at 4K and 8K.
- **Result:** **E2E** paired panels **269.3→210.9** at 4K, indirect gather **268.7→240.5 tok/s**. **TRACE** respective MMQ totals **8.422→12.766 / 10.469 s**. Gather reduced quantization **566→347 ms**. Pure WMMA **14.48 TOP/s I8** / **13.01 TFLOP/s F16**, ~65 GiB/s contiguous device copy on the same host's low-power profile.
- **Why:** doubling panels adds LDS and changes scheduling; removing routed copies replaces contiguous panel reads with indirection. Neither result isolates instruction stalls from residency. The packed instruction peak is not total model throughput.
- **Revisit:** maintain contiguous activation feeds and test a different useful-compute mechanism; calibrate on warmed real-weight and routing captures, not first-call timing or pure matrix-issue throughput.
- **Evidence:** [MMQ feeding measurements](rdna3-native-prefill/experiments.md#mmq-activation-feeding).

### H-gfx1103-batched-iq-signs — remove sign expansion without changing the matrix math

- **Verdict:** accept opt-in for the measured gfx1103 grouped gate/up geometry.
- **Conditions:** Phoenix 780M, TheRock 7.13, GSQ-RCO-IQ3_S, Q8_0 KV, reserve 3072 MiB, batch 2048, same 2670 resident + 402 UMA experts, no draft or swaps.
- **Result:** **E2E** clean A/B/B/A 4K **267.25→279.60**, 8K **256.40→265.85 tok/s**. Fresh 32K **221.5→227.0** (single pair), restored 63,488 + 2,048 **142.06→144.47** (ABBA). Exact IDs on all four workloads (32 at 32K, 128 elsewhere); decode and memory stayed within run spread. **TRACE** at 4K five types **4.162→3.611 s** with 360 calls; all MMQ **8.422→7.913 s**. Eight global H2 visits still cost **6.962 s** on restore.
- **Why:** pinned IQ2/IQ3 grid bytes never equal zero, so adding a packed one after a selected complement cannot carry. Both integer WMMA and the per-K16/K32 FP32 scales retain the original recurrence. The alternate kernels do not touch W1 slots.
- **Revisit:** largest remaining single MMQ family is IQ4_NL down (~1.87 s at 4K); see the separate packed-staging rejection. Only test another way to keep the WMMA fed if it removes work rather than deferring it.
- **Evidence:** [clean packed-sign qualification](rdna3-native-prefill/experiments.md#packed-signs-for-batched-iq2iq3), [production rollout](rdna3-native-prefill/experiments.md#production-qualification-and-rollout).

### H-gfx1103-iq4-packed-lds — delayed decode does not repay smaller LDS

- **Verdict:** reject this staging change on the tested routed shapes.
- **Conditions:** gfx1103, actual `blk.2.ffn_down_exps.weight` bytes, seeded D4 data, 20 captured shapes, nonidentity scatter; stock vs raw nibble staging vs same kernel with unused padding.
- **Result:** **MICRO** all float outputs bitwise equal. Three high-volume cached J64 samples slowed to **0.64–0.74×** stock; select larger-J shapes reached **1.06–1.09×**. Padding back to stock did not recover the J64 loss. Staged controls had warm-up drift; no engine rollout.
- **Why:** smaller LDS alone is insufficient; the replay does not isolate delayed nibble decode from compiler scheduling or residency.
- **Revisit:** require a cost deletion, not just moving unpack to the consuming wave; don't propagate this change to IQ3 based on the footprint alone.
- **Evidence:** [packed-IQ4_NL replay](rdna3-native-prefill/experiments.md#packed-iq4_nl-lds-staging).

### H-gfx1103-h2-half-workspace — do not repeat dense far-KV conversion for every query block

- **Verdict:** accept batch-scoped two-plane staging as opt-in on the qualified dense 64K append; V-only is a smaller gain. Both fused scores-only WMMA layouts lose.
- **Conditions:** Phoenix 780M, GSQ-RCO-IQ3_S, dense Q8_0 H2, 63,488 restored + 2,048 new rows, packed routed signs in both arms. Same expert placement in a given pair.
- **Result:** **E2E** K+V staging **145.46→151.80 tok/s** (+4.36%, 264 MiB), V-only **147.61→150.16** (+1.73%, 132 MiB); 128 IDs match on each. **TRACE** whole global stage + consumer **7.095→6.246 s** and **6.833→6.593 s**, respectively. Scores-only WMMA **141.29→135.48 tok/s**, global **6.994→8.304 s** (256 VGPRs, 140 B scratch/thread). Moving Q into LDS removed private scratch but not the 256 VGPRs; global **6.881→9.899 s**, **141.46→118.01 tok/s**.
- **Why:** the transient half workspace removes redundant code/scale conversion and transposes V once. It leaves the score, online softmax, and ordered `fdot2` numerator alone. The comparison does not isolate cache layout from instruction reduction, nor prove what dominates the remaining H2 time.
- **Release:** H2 off/on on the same clean ELF **143.86→149.85 tok/s**, global **6.911→6.238 s** including prep, 128 identical IDs. Two shapes have bitwise output parity; workspace is released at the batch boundary.
- **Revisit:** global H2 still dominates restored append. Do not extrapolate this gain to short prompts, low free memory or other devices. Avoid persistent allocation past the eligible batch or approximate scores under this switch.
- **Evidence:** [far H2 workspace measurements](rdna3-native-prefill/experiments.md#far-h2-workspace), [scoped release](rdna3-native-prefill/experiments.md#scoped-h2-release-qualification).

### H-gfx1103-iq3s-serial — start with expert slots, not attention, at 4K

- **Verdict:** partial; traced priority, no new kernel gain measured.
- **Conditions:** Radeon 780M / TheRock 7.13, IQ3_S, bare W1 with 4K history; 32 logits-copy-anchored gaps.
- **Result:** **TRACE** 68.54 of 84.83 ms/token covered by kernels: routed-expert matvecs **27.60** (IQ4_NL slots **12.30**), other projections **23.96**, Q5_K head **5.87**, attention **4.08**. The uncovered gap is not a CPU-work measurement. **E2E** route-dual matched all 128 IDs but its **13.33 tok/s** did not beat W1 **13.36–13.46** in one comparison.
- **Revisit:** use actual IQ4_NL blocks and routed shapes for exact leaf parity, then check held-out W1 with fixed placement; profile longer history separately before ranking attention there.
- **Evidence:** [Radeon 780M decode trace and drafter pilot](../RADEON_780M.md#inkling-serial-decode-trace-and-drafter-pilot).

### H-growing-kv — charge actual history before sacrificing expert residency

- **Verdict:** accepted.
- **Conditions:** initial UD-Q4_K_XL, 200K capacity, Q8 KV; final bundle also changed batch 32→512, MMQ and trained profile.
- **Result:** **E2E** cold 2K PP **30.9→248.4 tok/s**, forced short TG **14.37→21.98**; resident experts roughly **292→1,004**. These are bundle results, not the isolated effect of growing KV.
- **Why:** allocating whole 200K KV on a short sequence needlessly displaced expert weights; larger batched MMQ separately amortized work.
- **Revisit:** account for real KV growth, mapping grains and resulting slots at each length; short-context residency does not predict near-cap performance.
- **Evidence:** [final paired results](2026-11-21-inkling2-rdna2-throughput.md#final-paired-results).

### H-flash-direct-stage — optimize attention and host weight delivery separately

- **Verdict:** accepted.
- **Conditions:** early UD-IQ4_XS, final flash + batch 2048 + registered direct staging vs batch 512 baseline; Q8 KV.
- **Result:** **E2E** cold PP **2.54× at 2K / 3.55× at 8K**, short TG **−2.9%**. **TRACE** baseline 8K attention was 24.8 of 34.4 summed GPU seconds; after flash, 1.31 of 1.74 GPU-idle seconds occurred between staging copies. Direct registration pinned about **8.2 GiB** of file cache and hurt the first tiny request.
- **Why:** `mmap→pinned` host copies, not DMA bandwidth alone, became exposed after attention accelerated. Compensation in the attention denominator mattered for dominant-key error.
- **Revisit:** separate first registration, cold/hot file cache and actual scheduling. No full-200K E2E qualification came from the early 8K series.
- **Evidence:** [prefill evidence and completion](2026-11-21-inkling2-prefill-attention.md#checkpoint-history).

### H-prefill-pipeline — earlier upload paid more than a faster isolated activation

- **Verdict:** accepted.
- **Conditions:** UD-IQ4_XS, 22 Nov uncached prefill ABBA, independent profiles, warmup; final bundle vs `ab8507f1`, not one isolated patch.
- **Result:** **E2E** PP 2K/8K/16K/32K/64K **763.6→991.9 / 736.2→937.4 / 695.0→883.1 / 628.4→779.8 / 517.7→627.7 tok/s**; HTTP 8K TTFT **12.654→9.789 s**. **TRACE** early uploads changed 8K kernel/DMA overlap **8.4→2,106.6 ms** with similar work. Separate state trim/packing/first-touch gains apply to other request phases, not extra steady-state percentages.
- **Why:** upload before router submission hid delivery behind existing compute. Down-tail zero skipping, selective FP32 GEMM and exact OWNED16 flash provided smaller independent wins. A SiTU→D4 leaf **0.988→0.587 ms** instead caused **2.4–3.2% E2E loss** and was rejected.
- **Revisit:** actual overlap and host scheduling on new workloads. Checkpoint cadence made last-chunk rebalancing a no-op in 1,479,981 CPU cases; fewer kernels or smaller resource counts alone did not predict speed.
- **Evidence:** [final measured account](2026-11-22-inkling2-prefill-e2e.md#final-measured-account), [mechanism and rejected experiments](2026-11-22-inkling2-prefill-e2e.md#checkpoint-history).

### H-phoenix-nvfp4-mmq — grouped gate/up removes the Ablit49 fallback on the 780M

- **Verdict:** accept explicit `STRATA_RDNA3_NVFP4_MMQ=1` for the tested `gfx1103` joined shape; keep the default off. Do not read the IQ4_XS filename as the routed gate/up type.
- **Conditions:** Radeon 780M, Ryzen 7 7840HS, ROCm 10.2, low-power, exact Ablit49, dense Q8_0 KV, batch 2048, same initial expert counts. 44/48 visits use NVFP4 gate/up with IQ4_NL or Q5_1 down.
- **Evidence:** trace at 512: **12.640 s** expert slots (including **8.683 s** NVFP4) before grouped admission; none of batch 1024, reserve 3072 MiB or 12 threads recovered the loss. Clean Release 2K ABBA **36.2 / 277.2 / 278.9 / 37.0** tok/s. Off matches the previous binary; on repeats agree, first off/on difference at output 31. Real-weight D4/DS4 product oracle passed; same candidate completed cold **197,399 input IDs at 112.8 tok/s**, vision and tool return. No demonstrated W1 speedup.
- **Revisit:** use the post-change grouped-product/overlap trace, not the fallback trace. Do not assume equal short and near-limit throughput or identical outputs after changing dispatch. [Controls and qualification](2026-12-04-ablit49-gfx1103.md).

### H-nvfp4-mmq-eligibility — restore the existing batched path before tuning kernels

- **Verdict:** accepted.
- **Conditions:** unmodified `Tideglass-OrcaRouter-Inkling-2-Mini-UD-IQ4_XS-Ablit49.gguf`, 28 Nov, same ELF off vs MMQ+lean+scale-bits; explicit→auto separately qualified.
- **Result:** **TRACE** `Mmq::fits()` rejected NVFP4 gate/up on **44/48 visits** without opt-in, despite compiled kernels. **E2E** 2K **141–142→1,094–1,098 tok/s**, 10,865 fresh **139–143→953–956**; 34K tool workflow **418.91→46.17 s** to correct. Explicit-on→auto matched **72 IDs and full STRSESS** at frozen placement.
- **Why:** automatic RDNA2 eligibility restored existing W4A8 MMQ, not a newly faster W1 kernel. Ablit49 down is IQ4_NL/Q5_1, not NVFP4. <32-row calls still fall back; registration and hot append scheduling remain separate costs.
- **Revisit:** inspect actual dispatch before new kernel work; adaptive small-batch launchers, disabling CPU share and lower thresholds did not qualify. Auto means env unset; explicit `STRATA_HIP_NVFP4_MMQ=0` still forces off.
- **Evidence:** [cause and restored baseline](2026-11-28-native-nvfp4-mixed-prefill.md#production-cause-and-restored-baseline), [agent and rejected kernels](2026-11-28-native-nvfp4-mixed-prefill.md#agent-result-via-the-loopback-api).

### H-initial-decode-bundle — launch, attention and misses were simultaneous limits

- **Verdict:** accepted.
- **Conditions:** early UD-IQ4_XS, flash/direct stage fixed; new decode path plus swaps 0→64 and reserve 3072→2048 MiB.
- **Result:** **E2E** forced short **21.76/21.97→38.47/38.36 tok/s**, 16K **18.02/17.45→31.81/30.65**. **MICRO/TRACE** mix **21.9→4.8 µs**, launches **2,703→1,830/token** in stage 1. On-path checks then used bounded top-1/probability tolerances, not today's full-bit contract.
- **Why:** register-resident reductions, split-key attention and a warmer expert set removed different bottlenecks. The final 1.76× cannot be credited to one kernel.
- **Revisit:** use a current model/baseline; early 190K attention leaf timings did not establish early 200K decode performance.
- **Evidence:** [final pair](2026-11-21-inkling2-decode.md#final-pair), [checkpoint history](2026-11-21-inkling2-decode.md#checkpoint-history).

### H-dense-grouping — fuse independent projections, not dependent outputs

- **Verdict:** accepted.
- **Conditions:** early IQ4_XS and later Bartowski Q4_0; shared-input projection segments preserve their dot/reduction semantics.
- **Result:** **E2E** early grouped projections/head median gains **4.8% short / 4.7% 16K**. Later Q4_0 four-row slots plus grouped dense direct final A/B **47.930→51.325** short, **37.206→38.140** restored 64K. These are different series, not additive gains.
- **Why:** fewer launches amortize small independent projections. Attention output `o` depends on attention; Tideglass front Q8 projections were already grouped, leaving only **EST +0.56%** even if singleton work and adjacent pauses disappeared for free in one trace.
- **Revisit:** only on an actually ungrouped compatible shape; do not infer new work from historical launch counts. Packed duplicate Q8 weights saved a leaf but cost ~540 MB and were rejected.
- **Evidence:** [early dense completion](2026-11-21-inkling2-dense-decode.md#completion), [Q4_0 direct A/B](2026-11-24-inkling2-q4-0-decode.md#direct-end-to-end-comparison), [Tideglass dense no-go](arch-decode-recon/dense/README.md).

### H-edge-residency — account for once-visited edges, not only core frequency

- **Verdict:** accepted.
- **Conditions:** early IQ4_XS follower; 12 once-visited physical edge layers vs repeatedly visited core, ordinary live swaps.
- **Result:** **TRACE** edges caused ~80% of 3.1 ms/token CPU wait while core held ~1,200 of ~1,330 slots. **E2E** edge weight ×2 alone screened **39.07→40.15** short and **30.87→32.65** at 16K; PP **679.7→662.2** in that single-pass screen.
- **Why:** repeated core use biases ordinary recency toward already-resident layers; one more hit there can be cheaper than avoiding an edge co-miss.
- **Revisit:** remeasure with current model and memory budget. Later ×1/×4/×8 alternatives were not consistently better than ×2; this is not proof of an optimal static weighting.
- **Evidence:** [decode-stalls checkpoints](2026-11-21-inkling2-decode-stalls.md#checkpoint-history), [historical policy reconstruction](arch-decode-recon/historical-experiment-map.md).

### H-coalesced-attention — repair access layout before adding read-ahead

- **Verdict:** accepted.
- **Conditions:** early Q8_0 decode attention on gfx1031; FP16 remained on its old path.
- **Result:** **MICRO** cold full 16K **1.061→0.438 ms/visit**, 190K **6.733→2.197**. **E2E** one 16K series gained ~13% over its stage-1 baseline; final mixed patch set gained 14.2% short / 23% 16K but lost 3.1% PP. The 190K result was a leaf, not full-engine timing.
- **Why:** eight lanes per key replaced strided KV reads. V read-ahead alone improved some long shapes but worsened 200-key timing **0.043→0.061 ms**.
- **Revisit:** validate actual layout and key count. Later DPP/rolling leaves and raw-ring wins did not automatically improve the live staged engine.
- **Evidence:** [decode-stalls history and final account](2026-11-21-inkling2-decode-stalls.md#checkpoint-history), [later H2 tests](native-donor-recon/kernels.md).

### H-core-pinning — routing waits are not all removable host idle

- **Verdict:** rejected.
- **Conditions:** IQ4_XS short serial decode; pin two/four core layers, with CPU or device router; ordinary and matched 5,600 MiB arena series kept separate.
- **Result:** **E2E** no stable gain; matched-cap four-layer device path **33.55–33.76** vs ordinary **34.63–35.62 tok/s**. Core already held ~97–105 of 128 experts per chosen layer. **TRACE** a 4.46 ms router-event wait included preceding GPU work.
- **Why:** pinning consumed general cache slots to remove few misses; device routing did not remove the queued work before the event.
- **Revisit:** substantially different residency or a measured removable dependency, not merely a long host wait marker.
- **Evidence:** [three-way MoE test](2026-11-21-dspark-decode-speed.md#the-three-way-moe-test).

### H-host-memory — warm operator speed is not the cold expert critical path

- **Verdict:** accepted.
- **Conditions:** early IQ4_XS file-cache experiments and later Q4_0 CPU expert tests on 5700X.
- **Result:** **E2E/TRACE** with ~0.7 GB of GGUF missing from cache, **37.7 tok/s / 8.3 ms CPU span** vs **46.7–47.3 / 4.1–4.2 ms** after reading it. **MICRO** later Q4_0 CPU payload **44.7 GB/s** vs checksum read **46.0 GB/s**. Paired/fused/warm AVX2 leaf changes did not establish repeatable engine gains.
- **Why:** RAM bandwidth, concurrent packing/DMA and co-miss count matter more than a hot single-expert instruction win. CPU-worker increases did not reliably improve these memory-bound paths.
- **Revisit:** compare cold/warm weights and full registration, major faults, CPU-share policy and concurrent GPU production; do not attribute cache-state improvements to a kernel patch.
- **Evidence:** [page-cache effect](2026-11-21-inkling2-decode-stalls.md#checkpoint-history), [Q4_0 CPU tests](2026-11-24-inkling2-q4-0-decode.md#checkpoint-evidence), [64K rejected leaves](2026-11-25-tideglass-exact-64k-decode.md#evidence-and-next-checkpoint).

### H-launch-fusion — preserve producer parallelism, not just arithmetic

- **Verdict:** partial.
- **Conditions:** 23 Nov IQ4_XS launch-bound cycle; norm+pack, cached sum in conv and router pinned-copy fusions vs their parents; no graph integration.
- **Result:** **E2E** direct all-off→all-on 16K **41.84→42.81 tok/s** (+2.3%); short patch gains of 1.48/0.57/0.67% form a composite, not a separate direct +2.7% A/B. **TRACE** launches **1,105→960.7/token**. Exact P2d (both mix+norm and controller+norm fusions) instead added **0.53 ms GPU busy/token**, **44.32→43.80 tok/s**.
- **Why:** successful fusions removed small boundaries; larger fusions serialized producers or reduced parallelism. Pinned spin cut isolated round trip **41.5→22.2 µs** but worsened token p10. Different empty-graph probes disagreed and did not establish an engine win.
- **Revisit:** only an exposed dependency with equivalent reduction/FMA semantics and retained parallelism; verify untraced timing, not launch count alone. Desktop stalls were observed, but MES/preemption as their cause remains UNVERIFIED.
- **Evidence:** [experiments and direct comparison](2026-11-23-inkling2-decode-launch-bound.md#experiment-log), [throughput-cycle rejected conv fusion](2026-11-23-inkling2-decode-throughput.md#experiment-log).

### H-lean-flash-h2 — distinguish exact scheduling from lower-precision arithmetic

- **Verdict:** partial.
- **Conditions:** 23 Nov IQ4_XS prefill donor-vector cycle, 32K engine timing, longer attention leaves; selected paths opt-in.
- **Result:** **MICRO** exact lean flash 32K **160.1→131.7 ms**, then H2 **131.7→87.9 ms**; corresponding separate 32K E2E time reductions **4.9% / 9.2%**. H2 mean KL **0.00345**, top-1 **98.4%** on that comparison; it is not bit-exact. Full selected flag set reduced 32K prefill **43.28→~36.0 s**.
- **Why:** schedulable DPP/far-loop instruction reduction preserved bits; packed-half QK/PV changed arithmetic. Forced occupancy, tile-local scaling and several unroll/branch variants regressed. A 196K attention speedup was not a full-200K engine result.
- **Revisit:** precision-change quality gates separate from exact scheduling. H2's error was comparable to the measured FP32 reorder, not smaller than all residency noise; do not promote it as exact.
- **Evidence:** [session-3 implementation](2026-11-23-inkling2-fork-vectors.md#session-3-log-implementation-newest-last-each-kept-step-is-the-next-baseline), [final account](2026-11-23-inkling2-fork-vectors.md#final-account-session-3).

### H-nvfp4-mmq-scale-bits — optimize the measured dot phase without adding resource costs

- **Verdict:** accepted.
- **Conditions:** 23 Nov J64 NVFP4 batched gate/up and down-tail, same real inputs; separate from later serial scale-select and 28 Nov eligibility repair.
- **Result:** **MICRO** gate/up **10.920→9.583 ms**, down-tail **~5.75→~4.88 ms**, bit checks passed. **E2E** final Release vs its immediate baseline 32K **34.912→34.470 s** (−1.27%, ABBA+BAAB), eight 32-ID sequences matched. Same-day 199K builds **385.164→374.381→369.126 s** were sparse per-build observations, not repeated statistical estimates.
- **Why:** scale-bit handling reduced conversion work; aligned LDS reads alone improved a leaf but regressed combined with the accepted variant. Dot-phase timing ablation is diagnostic, not a directly removable fraction of wall time.
- **Revisit:** new MMQ shape/format with exact output and engine checks; do not join the 580.5 s historical baseline to every later change as one matched series. Historical vs same-day token hashes differed even on the unchanged old binary.
- **Evidence:** [checkpoints and 199K qualifications](2026-11-23-inkling2-next-levers.md#checkpoint-history).

### H-nvfp4-scale-select — preserve arithmetic while simplifying scale selection

- **Verdict:** partial.
- **Conditions:** UD-IQ4_XS/NVFP4, Q8 KV, reserve 2 GiB, 64 swaps, no speculation; opt-in `e72e40d7`.
- **Result:** **E2E** 2K+512 forced **45.91→46.29 tok/s** (+0.81%, 3/4 pairs); mirrored 1,006-position gain **0.65%**, interval **−0.09…+1.51%**. Four fixtures matched 96 greedy IDs each. **TRACE** NVFP4 slots **5.009→4.819 ms/token**. 64K effects were mixed.
- **Why:** scale selection reduced static instructions 401→341 and EXEC branches 15→4 while preserving dot/FMA/tree. A separate VOP3/fixed-width leaf win did not improve E2E.
- **Revisit:** a new NVFP4 shape or demonstrably exposed slot path; do not transfer this small bounded win to raw Q4_0 or Ablit49.
- **Evidence:** [implementation checkpoints and completion](2026-11-24-inkling2-decode-implementation.md#checkpoint-evidence).

### H-sampler-avx2 — exact full-vocabulary sampling is a separate optimization

- **Verdict:** accepted.
- **Conditions:** Tideglass v2.1 sampled HTTP, T=1 seed42, 65,536 input IDs, fixed actual placement/inputs; scalar remains the code-path default, AVX2 enabled in that service.
- **Result:** **MICRO** masses, IDs and RNG matched in 2,808 cases per setting. **E2E** review **32.58→33.39 ID/s**, wall **89.087→88.633 s**; coding **35.41→36.30**, wall **141.854→140.189 s**. All **409/2,288** sampled IDs matched, p90 improved in both orientations.
- **Why:** full-vocab draw accelerated, not greedy or cold prefill. The earlier 21 Nov sampler change preserved distribution but not necessarily same-seed IDs; do not conflate the contracts.
- **Revisit:** active full-vocab settings on the actual workload; a greedy timing cannot measure this path, and truncated coding output did not establish patch correctness.
- **Evidence:** [sampled decode and whole requests](2026-11-25-tideglass-agent-mode.md#checkpoint-sampled-decode), [earlier sampler](2026-11-21-inkling2-dspark.md#checkpoint-history).

### H-exact-64k — several plausible leaf wins did not beat the live baseline

- **Verdict:** rejected.
- **Conditions:** Tideglass v2.1 exact greedy W1, 64K mixed/code, fixed 5,050 MiB cap, live swaps, 256 intervals; ≥1% gain beyond A/A required.
- **Result:** **E2E** A/A spreads **1.19/1.32%**; no tested candidate qualified. Non-temporal staging leaf saved ~0.8 ms at 12 swaps, but engine **32.61→32.22 / 35.17→34.81 ID/s**, p90 worse. Early-down/SIMD had opposite signs by workload.
- **Why:** **TRACE** exposed CPU-not-ready **8.96/6.01 ms/token**, mostly ≥3 CPU experts; sampled swap DMA finished before settlement. A presumed 0.41 ms sync gap mostly came from trace flush. The remaining opportunity is not proven removable by these leaves.
- **Revisit:** a same-trajectory critical-path mechanism that survives untraced mirrored A/B; huge-page backing never reached the required representative condition, so its effect is unverified, not rejected.
- **Evidence:** [evidence and closure](2026-11-25-tideglass-exact-64k-decode.md#evidence-and-next-checkpoint).

### H-mixed-w1 — speed GPU products only where the CPU join can expose them

- **Verdict:** accepted.
- **Conditions:** Ablit49, raw NVFP4 GU + two-row/wave IQ4_NL down, `STRATA_INKLING_MIXED_W1=1`; **2–8 resident, ≤1 CPU expert** per serial visit. Q5_1 down, single expert and grouped/verify paths retain stock dispatch.
- **Result:** **MICRO** 9,437,184 FP32 words matched. **E2E** matched-moving wire gains **2.88/1.99/3.22/1.24%** at 2K/4K/8K/64K restore, all **740 IDs** equal; frozen full logits/routes/SAVE also matched. Full 34K HTTP workflow was **~0.9% slower**, not a universal agent win.
- **Why:** IQ4_NL reuses activation loads and removes inter-wave LDS while preserving arithmetic. ≥2 CPU-expert visits hide almost all faster GPU production; unrestricted kernels, selective spills and CPU-down rescheduling did not qualify. Q5_1 needs code sum, not a substituted `ds.y` term.
- **Revisit:** different exposed join groups, with real formats and live backend checks; faster all-resident or CPU-affine leaves do not justify broadening the selected rule.
- **Evidence:** [qualification and selected rule](2026-11-28-native-mixed-w1.md#qualification-of-the-two-projection-path), [final W1 and service limit](2026-11-28-native-mixed-w1.md#selected-rule-and-final-w1-comparison).

### H-cold-expert-skip — removing one small cold contribution is a policy change

- **Verdict:** accepted.
- **Conditions:** Ablit49, policy d (`dacc440e`), serial decode only, no draft/exact verifier: with ≥2 cold experts skip at most one whose normalized route share is **strictly <12%**, no renormalization. Opt-in, not exact arithmetic.
- **Result:** **E2E** served decode gains **8.0/15.8/12.3/10.4/6.9/16.7%** on 64K return/4K/2K/append/history/short restore; full 34K workflow **45.8→45.3 s**. Same eight-seed graded set **263/280→267/280**, not established quality improvement. **TRACE** 2K/8K exposed wait **3.960→2.677 / 4.089→2.709 ms/token**.
- **Why:** skip before CPU admission removes work entirely; 2→1 cold also enables restricted mixed W1. Follower still sees original routing. KL tail exceeded placement jitter despite similar top-1; this is not exact or free quality.
- **Revisit:** new tasks/long contexts need independent quality and latency controls; keep no-renorm and strict threshold semantics. Deployment guard tested activate/rollback/reactivate, then left the unit inactive/disabled as found—not a continuously running service claim.
- **Evidence:** [mechanism and measurements](2026-11-28-cold-expert-skip.md#measurements-so-far-rx-6700-xt-gfx1031-ryzen-7-5700x-8-threads-rocm-713-ablit49-q8-kv), [rollout](2026-11-28-cold-expert-skip.md#rollout-r4), [request/model pin](cold-skip/request.md).

### H-cold-skip-followup — more conservative or more aggressive is not automatically better

- **Verdict:** rejected.
- **Conditions:** follow-up against shipped d on Ablit49; f1 adds a second skip on ≥4-CPU late visits, f3 lowers early-visit threshold to 8%; late-only, renorm and broader skipping screened separately.
- **Result:** **E2E** f1 forced 2K/4K/8K **+1.3/+0.1/+0.5% vs d**, below 2% gate; f3 **−1.3/−1.9/−1.7%**. f1 holdout KL p99 **0.043 vs 0.035**, 64K/tasks unverified; f3 calibration incomplete. No replacement deployed.
- **Why:** extra work removal worsened error tails or offered too little speed; conservative early thresholds surrendered d's gain. Exact output-norm selection requires the contribution already computed, defeating the admission saving.
- **Revisit:** a new selection mechanism with both material net speed and bounded quality, not another threshold chosen from a favorable short run. Later final table supersedes the earlier note that f1 speed was unmeasured.
- **Evidence:** [closed next iteration and final report](2026-11-28-cold-expert-skip.md#next-iteration-closed-2026-11-29-no-candidate-beat-d).

## Placement, prefetch and transfers

### H-causal-placement — more hits need not repay map churn

- **Verdict:** rejected.
- **Conditions:** Tideglass v2.1 architecture RECON, 64K mixed and independent code holdout; fixed captured routes, same-byte budgets and explicit transfer debit.
- **Result:** **SIM** frozen causal-32 net **+0.36 ms/token mixed / −1.02 code**; free transfers still missed the ≥2 ms gate on each request. Future oracle could save **2.64 ms/token** after pack debit, but requires future routes. No candidate engine speedup was measured.
- **Why:** higher aggregate hit rate can leave costly simultaneous misses unchanged, or steal useful edge slots; copying replacements costs time. Debit was conservative/asymmetric and did not model live overlap.
- **Revisit:** a stronger causal predictor on independent requests, then arithmetic/state gates and real E2E. Do not deploy an oracle or describe missing candidate timing as a measured zero effect.
- **Evidence:** [placement replay](arch-decode-recon/placement/README.md), [causal holdout](arch-decode-recon/placement/causal-32-report.md), [independent review](arch-decode-recon/review-placement.md).

### H-router-warming — useful cache hints can still slow the engine

- **Verdict:** rejected.
- **Conditions:** native donor RECON, Tideglass v2.1 W1, 65,600-row RESTORE, fully registered 8.1 GiB mapping and zero major faults during GEN. Live prediction/reading ran on the main host thread during router wait, without a separate helper.
- **Result:** **MICRO** packed predictor reduced ~37–40→6–7 µs; **EST** join-limited savings 0.65–0.76 ms/token from the CPU-only harness. **E2E** always-on ABBA **32.85/32.38/32.92/32.69 ID/s**, cross-orientation **−1.4%/+0.7%**, all 257 IDs equal; ~15.1 GB extra attempted cache-line reads per 256 steps, not measured memory-controller traffic.
- **Why:** the separate **MICRO** CPU-only experiment showed an early helper slowing the current CPU branch. The live schedule was different: its extra reads and mixed engine result do not establish why no consistent E2E gain appeared.
- **Revisit:** measured late-window bandwidth without producer interference; current result does not reject all CPU-late strategies or establish a cold-start benefit.
- **Evidence:** [predictor, registration and engine controls](native-donor-recon/router.md).

### H-speculative-h2d — prediction, delivery and exposed wait are separate gates

- **Verdict:** partial.
- **Conditions:** native donor RECON, Tideglass v2.1 2K mixed W1 capture and HIP DMA leaves; no engine speculative-H2D integration.
- **Result:** **SIM on TRACE** replay of hypothetical previous-visit top-four cold hints gave **38.2% recall / 83.8% precision**, projected full payload **146.8 MB/token**, including 23.8 MB wrong—not actual speculative H2D traffic. **MICRO** batch DMA added **0.38–0.39 ms** vs native loop; packing 14 experts cost **3.04/4.19 ms** without/with CPU contention before DMA. **SIM** deadlines omitted bus contention.
- **Why:** donor Python-copy savings did not transfer to native C++; a follower with >21 ms slack does not expose the same critical wait. Better recall by filtering before top-K spent much more bandwidth.
- **Revisit:** show real late consumer wait and net overlap after false bytes, packing and RAM/PCIe contention, not only predictor accuracy or byte parity.
- **Evidence:** [capture, DMA and deadline replay](native-donor-recon/transfers.md), [local/donor differences](native-donor-recon/differential.md).

### H-reclaim-safe — KFD eviction mitigation is not a blanket throughput win

- **Verdict:** partial.
- **Conditions:** original Q4_0 upload-stall investigation; opt-in before HIP init sets `GPU_PINNED_MIN_XFER_SIZE=1048576` and `HSA_USERPTR_FOR_PAGED_MEM=0` without replacing explicit values. Separate Ablit49 replay is not the same incident.
- **Result:** **TRACE** USERPTR/SVM eviction retries overlapped long HIP waits; replay evictions **299→11**, retries **461→13**, longest wait **676→177 ms**. **E2E** cold 60,566 **71.05→70.98 s**, decode **17.84→18.12 s**. Frozen 72 IDs and full state matched; mitigation deployed opt-in.
- **Why:** both allocation policies mattered; removing USERPTR alone left SVM behavior. The exact **571.709 s** production outlier lacked a driver trace and was not reproduced; mitigation does not establish its complete cause or eliminate every stall.
- **Revisit:** driver-correlated waits under comparable pressure, not a generic faster-prefill claim. Ablit49 MMQ replay removed USERPTR allocations but total evictions could increase.
- **Evidence:** [eviction evidence and production verification](2026-11-28-rdna2-expert-upload-stall.md#evidence), [separate MMQ incident](2026-11-28-native-nvfp4-mixed-prefill.md#cold-and-hot-timeline).

### H-qwen4-arena-swap — the swapped expert arena is the Qwen4 verify timeout on RDNA2

- **Verdict:** accepted; deployment setting `MemorySwapMax=0` plus a startup warning (engine default unchanged).
- **Conditions:** RX 6700 XT, ROCm 10.2, Linux 7.2.15, 31 GiB RAM with 32 GiB swap and swappiness 150, Qwen4 v2 prod env,
  14.5 GiB `hipHostRegister`ed 4 KB arena, memlock limit 8 MiB.
- **Result:** **E2E** under a 14 GiB hog during decode, stock timed out 2/2 (longest KFD queue suspension 18.4 s, no
  recovery after it); with `MemorySwapMax=0`, 0 suspensions during decode and 84.06 tok/s (1 run). Without pressure,
  suspensions are short and mostly at load. `HSA_USERPTR_FOR_PAGED_MEM=0` breaks the Qwen load on 10.2.
- **Why:** restoring the queues requires the registered pages back in RAM; the swap-in under pressure outlasts the
  verify timeout.
- **Follow-up (same day):** with swap off, compaction and reclaim still move arena pages (~200K pages migrated per
  minute at ~1 GiB free) and a verify window timed out again. The engine now listens to its own KFD queue events and
  verify waits count only unsuspended time toward the 20 s hang limit (cap 300 s). Per-layer registration and a THP
  arena were measured and not kept (no consistent gain; THP worse).
- **Thinking budget re-read:** a STOP at the budget made the native-MTP engine drop its live session (finish `cancel`);
  the service now ends thinking passes by `max_new` for `StrataEngine`, and the wrap-up pass reuses the session
  (300-token probe: 349 of 368 reused vs 0). Interleaved side requests still evict the only native-MTP session.
- **Revisit:** a host where the arena can be pinned without moving (hugetlb, `vm.compact_unevictable_allowed=0` with
  mlock) would not see these suspensions at all; driver-allocated host memory was not tried (GTT limit 15.6 GiB).
- **Evidence:** [incident section](H-qwen4-decode-roofline/README.md#production-incident-verify-timeout-while-the-expert-arena-was-swapped-2026-12-06).

### H-qwen4-phoenix-role-reclaim — mapped roles also need pressure telemetry

- **Verdict:** partial; no Phoenix deployment change. The RDNA2 anonymous-arena swap result does not transfer directly.
- **Conditions:** Radeon 780M gfx1103, Linux 7.3.6-300.fc45, ROCm 10.2, 14,800 MiB registered file-backed GGUF roles,
  native W2 Q4_0, 32,768 prompt IDs and 4,000 decode IDs, 64K test capacity; no load and one paired 128 MiB load.
- **Result:** **TRACE/E2E** all IDs and W2 counts identical, 0 decode KFD evictions/retries and 0 worker VmSwap in
  all three runs. Decode 37.90 / 37.86 / 37.73 tok/s (idle / stock / no-swap, one sample each). The higher ramp stopped
  at the memory watchdog, not the verifier; it does not qualify deep reclaim.
- **New symptom (Dec 12):** 200K HRA-fast dev saw two 60 s W2 stalls,
  one coincident with host reclaim and a 236 MiB rise in worker swap; the
  other reported zero swap. Both survived the report interval without
  progress. No KFD trace then, no grade. [Evidence](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#two-verifier-stalls-in-hra-dev-2026-12-12).
- **193K direct capture:** C7 had 32 queue evictions, 167 retries and
  37.189 s suspended over 455.8 s; the longest 12.698 s had no worker
  swap increase. A new C7 HTTP process hit registration `page_budget`
  fallback and refused RESTORE despite loaded health. Not a quality result
  or proof of the earlier 60 s exits. [Capture](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#mapped-role-queue-suspensions-on-a-193k-cold-prefix-2026-12-12).
- **Listener and placement:** the arena-only listener missed direct GGUF
  serve. With it active, smaller static cache and park limits keep the
  32K text SAVE payload, greedy IDs and W2 on fused HRA but change the
  image placement key. They do not eliminate queue suspensions.
  [Checks](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#listening-during-direct-role-serve-2026-12-12).
- **Revisit:** check actual 40-layer admission on each PID; measure pressure
  and queue intervals before changing service placement. `MemorySwapMax=0`
  cannot prevent reclaim of file-backed GGUF pages.
- **Evidence:** [Phoenix KFD comparison](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#phoenix-kfd-queue-eviction-under-host-memory-load).

### H-donor-h2-dpp — exact leaf speed is insufficient without engine gain

- **Verdict:** rejected.
- **Conditions:** native scalar H2 fetch and Q4 DPP prototypes, actual staged dispatch, gfx1031; no production integration.
- **Result:** **MICRO** H2 direct ring **0.325→0.311 ms/visit**, compact V4 **11.266→11.419**; full H2 word/code checks matched. **E2E** scalar H2 **+1.0%/−1.3%** AB/BA, Q4 DPP timing deltas **+0.187/−0.087 ms/ID**, 161/161 IDs equal. Slab experiment won 0/70 pairs.
- **Why:** occupancy, VGPR/barrier costs and the actual staged shape erased selected leaf gains. Identical integer dots still require the original FP32 final FMA/tree.
- **Revisit:** a materially different deployed shape with enough exposed budget; synthetic four-row NVFP4 reuse is not automatically present in W1.
- **Evidence:** [kernel and ISA checks](native-donor-recon/kernels.md).

## KV, state and memory capacity

### H-lossless-kv — cross-pass similarity did not yield useful exact capacity

- **Verdict:** rejected.
- **Conditions:** layout-1 full Q8 KV, five Tideglass mixed snapshots from 2K to 199,999 rows; exact codes and FP16 scale bits, including metadata/fallback.
- **Result:** **MICRO** exact sampled round-trips passed. **EST** best practical aggregate savings **2.63%→0.80%** with length, far below 20%; matched allocation model only **0.78% near-cap**. A claimed 96→40 MiB difference disappeared to **40→40 MiB** under equal arena grouping.
- **Why:** cross-pass entropy remained high; scales rarely matched; raw anchors and reference-chain/fallback costs consume the apparent similarity.
- **Revisit:** genuinely different redundancy or layout with full accounting. This screen did not build a GPU codec or disprove all future lossless representations.
- **Evidence:** [codec results](arch-decode-recon/kv/README.md), [independent extraction/denominator review](arch-decode-recon/review-kv.md).

### H-controller-hoist — immutable bank work has a small measured budget

- **Verdict:** partial.
- **Conditions:** serial fused controller path, immutable banks across each core pass; separate live depth, norms and gain/forget dependencies.
- **Result:** source analysis identifies hoistable bank RMS/query/message work. **TRACE** full controller-input dispatch **0.312/0.323 ms/token** at 2K/64K; even free removal gave **EST +0.86/+0.80%** on that traced wall. GPU hoist prototype/parity and E2E gain were not measured.
- **Why:** bank-only hoisting leaves current RMS and dependent rank/controller work; splitting adds launches. Separately reducing message rank and then adding it changes FP32 order.
- **Revisit:** enough measured bank-only cost or an exact producer fusion; do not use this bound to price deleting a whole core pass or changing loop semantics.
- **Evidence:** [dependency graph](arch-decode-recon/loop/loop-dependency-graph.md), [cost/handoff](arch-decode-recon/loop/README.md).

### H-compact-swa — reclaim duplicate storage without changing the operator

- **Verdict:** accepted.
- **Conditions:** exact Q8 compact SWA with per-visit ring `1023+t`, phase-preserving contiguous stage; borrowed scratch only after its last consumer; same backend placement for parity.
- **Result:** **E2E** fresh 64K resident saving ~**170 MiB**; near-cap IDs and full SAVE matched under fixed decisions; DSpark Q8 gate **111/111**, later FP16 **35/35**, sampled deployment pairs **1,955/1,955 IDs**. General speedup was not established.
- **Why:** one 1024 ring corrupts partial acceptance at width≥2; tree phase must survive gathering. Freed VRAM can fund experts, but CPU→GPU reassignment changes logits even when greedy IDs agree.
- **Revisit:** qualify every new batch/verify/rollback geometry separately; distinguish byte-exact storage reclamation from changed-placement quality/performance.
- **Evidence:** [ring invariants and gates](2026-11-25-exact-swa-memory-compaction.md), [production decision](2026-11-25-adaptive-global-kv/production.md).

### H-phoenix-compact-swa — the same exact ring releases resident GTT

See also [Phoenix context-shrink qualification](2026-12-02-rdna2-ports-phoenix.md#evidence): releasing 32 global KV planes on the 780M incurred 32 capped waits. Waiting once preserved refill count and warm-return SAVE bytes; the actual shrink turn's mean native TTFT fell **7.209 → 3.532 s**. This does not accelerate W1 token production. The same wait can land mid-response when a reasoning budget starts a second native GEN.

- **Verdict:** accept on the measured Phoenix W1 settings as a capacity win, not a throughput win.
- **Conditions:** Radeon 780M `gfx1103`, TheRock 7.13, GSQ-RCO-IQ3_S, dense Q8_0, batch 2048, no swaps, same `cf7071304157` ELF with packed signs and scoped H2.
- **Result:** **E2E** resident GTT **−170.00 MiB** after 4K and 64K GEN and at the sampled 64K H2 peak, no increase in experts. Fresh 4K/8K and restored 64K greedy IDs matched; fixed CPU-share canonical state, rollback and cross-layout SAVE also matched. W8 partial-keep/cancel tapes matched. **TRACE** 40 gather + 40 commit cost 5.27 ms per long append; both arms ran all eight prestaged H2 visits. No clear prefill/decode change.
- **Revisit:** use saved GTT headroom for UMA capacity policy, not as evidence to reserve additional VRAM or change expert placement blindly. Keep cold, restored and adaptive timing comparisons distinct.
- **Evidence:** [Phoenix P1](rdna3-swa-hot-replay/experiments.md#p1-existing-worker-compaction-only).

### H-phoenix-packed-state — borrow existing stage; do not add pinned bounce

- **Verdict:** accept the existing packed pair on Phoenix (`STATE_PACK` + `DIRECT_STAGE`); reject the tested mapped bounce.
- **Conditions:** same gfx1103 release with compact SWA, Q8_0 and same placement; RESTORE then immediate canonical SAVE, separate untraced/trace runs. Both 4,127- and 63,488-row files round-tripped exactly.
- **Result:** **E2E** long RESTORE+SAVE **4.308→3.933 s**, SAVE **1.917→1.659 s**; one short restore stalled in storage/parse before any GPU transfer. Matching 64 greedy IDs and full continued SAVE. **TRACE** host copies cut to 69 from 2,273 restore / 2,320 save; D2D work and phase fences remain. **MICRO** a warm 68 MiB coherent mapped owner needs **2.09/2.07 ms** save/restore but adding the pageable owner's copy costs **28.32/13.18 ms**; allocation/mapping alone costs 65 ms.
- **Revisit:** ownership change only if it removes an existing allocation/copy and preserves L2/L3 reclaimability. Do not equate pageable `hipMemcpyAsync` with independent DMA overlap.
- **Evidence:** [Phoenix P2](rdna3-swa-hot-replay/experiments.md#p2-save-and-restore-including-file-io).

### H-phoenix-hot-swa — keep agent sessions alive across side requests

- **Verdict:** accept for the measured short Phoenix workload; interval and deep-memory sizing still open.
- **Conditions:** gfx1103 same W1 200K-cap worker with P1/P2 flags; authenticated loopback 4K protocol pilot plus isolated actual OpenCode v2.2.5 (about 1K) and native exact replay. 4096 MiB parking, 2048 MiB L2, floor 3584 MiB, four slots, D256, eight checkpoints.
- **Result:** **E2E** 4K pilot eliminated **8,490 fresh prefill rows**, A-return TTFT **18.688→1.154 s** vs parking off; hot matched legacy reuse but wrote 0.43 MB vs 1,135 MB. That pilot failed the answer grade. A second bounded-effort hot fixture solved the task; actual OpenCode two-session return solved with **1,079 reused + 22 fresh**. Native full-tip, pinned branch and same-slot delta rollback compared exact conv/SWA and global bytes.
- **Revisit:** do not use visible reply lengths as exact native prefix lengths after tool JSON/hidden-reasoning canonicalization. The guarded 128K and near-198K HTTP cases solved, but A returned from 112,640 at 128K (19,689 fresh) vs 198,578 near cap (576 fresh). Check per-slot exact LCP and retained mark semantics; neither long case is an actual OpenCode client or a parking-off speed comparison.
- **Evidence:** [Phoenix P3](rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

### H-phoenix-long-mark-reach — keep useful long-turn rollback boundaries

- **Verdict:** causal pin and fixed-share bounded prototype win; left off in production when R&D stopped on request.
- **Conditions:** hot D256, 4096 MiB total, 2048 MiB L2, four slots, eight coarse marks; tracked worker input/output IDs, real serving renderer and tool flow. No pressure proxy in this test.
- **Result:** **E2E** A return restored 53,248 despite LCP 66,101 in the actual parked slot. Full-tip capture at 66,794 pruned the eligible public prompt mark at 66,099 (7.49 MB incremental), leaving the newest continuation mark 66,165 too late. No full eviction at first return. 128K had a similar time gap, near-198K did not.
- **Single-pin result:** the same mark 66,099 restored; return went **13,497→721 fresh** and **87.7→9.39 s**; late edit saved another 12,851 reused IDs. Both 11/11, but adaptive greedy diverged at A.open output index 4 before the pin. Root rollback still missed.
- **Bounded prototype:** same 18 native input tapes and 1,281 emitted IDs; fresh −37,981, A.return 88.38→7.62 s and root rollback fresh 12,280→1. Peak anon −738 MiB and sampled writes 120.5→37.5 MB at 64K with the 2 GiB proxy. Both 11/11.
- **Release boundary:** the clean HIP build and host test passed; native SAVE/RESTORE and actual server setting A/B were stopped on request. No source/ELF replacement or config enablement. Keep quota and pressure trim unchanged; no larger logical budget needed for this miss.
- **Evidence:** [Phoenix P3](rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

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
- **Evidence:** [Phoenix P3](rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

### H-phoenix-inkling-prefix — pin multi-message system/tool prefixes

- **Verdict:** graded reuse win in both 32K pairs; exact gate not passed, opt-in and off in production.
- **Conditions:** release serving codec, Phoenix production Inkling tokenizer/template, same tools/system in A and B.
- **Result:** **E2E** `sys_at=2292` gained 4,584 B reusable rows across two requests at 32K; B.open TTFT 16.32→7.34 s and both arms passed 11/11. A-return reused the same 32,747 with TTFT 9.28→9.76 s. First greedy difference index 6 (189951→162519) on the same cold A.open IDs.
- **Fixed-share confirmation:** identical 17 native input tapes, same extra 4,584 reused rows, all grades pass. Cold A.open and the first ten native segments have exact emissions; first divergence at segment 10, output index 28 (150166→170289) on the same 33,990 input IDs.
- **Revisit:** isolate the first differing equal-input segment with saved-state and a baseline A/A before selecting a production change. Do not use the first-user fix to hide the independent recent A-tail gap or change the RAM policy on this evidence.
- **Evidence:** [Phoenix P3](rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

### H-phoenix-scratch-alias — distinguish reclaimed bytes from additional slots

- **Verdict:** accept protected headroom; exact on the rebuilt ELF, deployed and measured in production.
- **Conditions:** same gfx1103 compact/packed worker, native 4K W1, diagnostic 7800 MiB expert+KV cap in both arms, 2614 resident + 458 UMA and `--cpu-share 0`.
- **Result:** **E2E** scratch payload −397.43 MiB and physical worker GTT **−402.00 MiB**, both at READY and after GEN. Compact+alias together saved **572.00 MiB** at fixed placement. All 64 greedy IDs and canonical SAVE matched. The 64K trace kept exact 32 IDs, full SAVE and all eight H2 prep/consumer pairs with alias. No supported timing gain.
- **Live:** reserve 3072→3474 protected all **402 MiB** at READY on the rebuilt worker, still 2670 resident +402 UMA. 4K native exact repeat and both live 11/11 grades, verified rollback. This is spare UMA capacity, not an extra expert budget.
- **Revisit:** `FUND_EXPERTS=0` with unchanged reserve let 135 experts consume almost all recovered GTT; adding funding loaded 58 more with no supported 4K speed gain. At 67K the geometry-correct +378 MiB kept both long states, greedy IDs and measured placement; at 200K geometry the +402 MiB protects headroom with no expert cost in the 4K trial. Do not copy the reserve increment to other geometries unmeasured.
- **Evidence:** [Phoenix P4](rdna3-swa-hot-replay/experiments.md#p4-holding-and-spending-uma-headroom).

### H-phoenix-vmm-switch — same-address session banks

- **Verdict:** graph correctness at fixed VA proven on the leaf; reject using the recovered ~0.56 GiB to replace general hot parking.
- **Conditions:** gfx1103, two initialized HIP VMM handle banks, fenced readers, one captured graph over the stable VA, eight alternating swaps.
- **Result:** **leaf** 68 MiB/32 handles switched in a median 3.64 ms and 1,088 MiB/512 handles in 59.13 ms, every word verified. Unmapped retained handles still charged raw HIP free; release recovered both banks at once. No production lifecycle result.
- **Revisit:** use only for a small, bounded GPU-owned prefix/slot if a later trace shows the best existing host path still spends more on transfers than remap plus loss of available GTT. Larger parked state remains reclaimable L2/L3.
- **Evidence:** [Phoenix P4](rdna3-swa-hot-replay/experiments.md#p4-holding-and-spending-uma-headroom).

### H-recent-only-kv — fast fixed windows failed real tool trajectories

- **Verdict:** rejected.
- **Conditions:** dense vs W8K/W32K global attention, actual tool tasks at 129K/197K, not only repeated mixed text.
- **Result:** **E2E** dense **6/6**, W8K **0/6** despite faster TG; W8K exhausted first-turn caps without a call. W32K variance task **8.30→12.93 s** even as TG improved. **TRACE** repeated text pages did not imply identical KV rows.
- **Why:** old attention mass mattered during tool arguments, and even current-only failures prevent attributing all damage solely to inaccessible archive facts. Less per-token work can cause longer reasoning or no useful action.
- **Revisit:** workload-specific approximation with real retrieval/agent gates; neither a top-1 match nor a physically smaller ring qualifies a general policy.
- **Evidence:** [long-context tasks](2026-11-25-adaptive-global-kv/long-context-tasks.md), [physical backing vs scans](2026-11-25-adaptive-global-kv/physical-table.md), [wall decomposition](2026-11-25-adaptive-global-kv/wall-time.md).

### H-k256-selector — fewer reads can help near-cap but do not free KV

- **Verdict:** partial.
- **Conditions:** resident full-history Q8, P128/K256 query selection on eligible W1 visits; prompt predictors/prefill remain dense; individual near-cap pairs, not release qualification.
- **Result:** **E2E** 199K mixed **20.481→24.384 ID/s**, 129 equal IDs; current tool task **9.721→8.579 s**, 143 equal IDs. Index costs ~**48.8 MiB**, not a KV capacity saving. Later held-out reasoning could fail to finish despite higher TG; service left selector off.
- **Why:** selection reduces reads, not full backing. Stronger task/mass signals differ across query/head groups; fixed IDs do not establish logits/retrieval equivalence. Cold 64K pair had almost no cadence saving.
- **Revisit:** more independent near-cap tasks, cold/index-rebuild cost and whole-request qualification; do not extrapolate repeated mixed throughput to success rate.
- **Evidence:** [direct Q8 pairs](2026-11-25-adaptive-global-kv/selector-near-cap.md), [cold pair](2026-11-25-adaptive-global-kv/selector-cold.md), [deployment rejection](2026-11-25-adaptive-global-kv/production.md).

### H-v4-global — capacity savings and reader speed have different signs

- **Verdict:** partial.
- **Conditions:** full-history V4-refit, Q8 K, Tideglass v2.1; fixed-placement reader vs reinvested expert budgets distinguished; K256 combo separate from dense V4.
- **Result:** **E2E/TRACE** near-199K backing saved **769.5 MiB**, but dense V4 global cost **10.667→13.259 ms/token** in one held-placement trace. Combo screens helped selected tasks; broader natural combo+H2 stayed 3/4 and lost a different case. Separately, cold **64K TTFT** was **76.95→152.43 s**, installed native control→K256 + V4 + funded SWA with the bounded mixed reader—not isolated V4 prefill time.
- **Why:** unpack/instruction cost can outweigh bandwidth savings; funded whole experts reduce CPU-late work, while a different trajectory can dominate total time. Affine lower operator error did not recover lost grades and cost capacity/RESTORE time.
- **Revisit:** a faster reader plus matched budget, cold prefill, warm tools and independent quality gates. Service retained dense global Q8, not the headline experimental combo rate.
- **Evidence:** [physical measurements](2026-11-25-adaptive-global-kv/physical-table.md), [codec comparison](2026-11-25-adaptive-global-kv/hybrid-kv.md), [production outcome](2026-11-25-adaptive-global-kv/production.md).

### H-kv-quant-v3 — codec error and projected speed do not qualify quality

- **Verdict:** partial.
- **Conditions:** real 197K Tideglass KV captures, WHT/known-norm V and K codec screens, isolated RDNA2 readers; native seal/prefill/verifier not integrated.
- **Result:** **MICRO** 199K Q8 reader **1.338 ms**, LM6 **1.224**, LM4 **1.097**. **EST** V6 ~+4%, U4 ~+6–7% near-197K before integration; near-zero at 64K. **E2E** pooled controls **37/48**, V4 **14/24**, Fisher ~0.1: not established quality harm or safety. V6R remains a design, not a deployed codec.
- **Why:** K needed roughly one more bit than V; WHT reduced V tail error and known norm removed scales. Teacher-forced KL did not rank downstream task outcomes. Small cohorts cannot bound a ten-percentage-point pass-rate loss.
- **Revisit:** integrated native path and adequately powered free-running quality test (report estimated ~200 runs/arm), with same-day controls and storage-integrity checks.
- **Evidence:** [codec, quality, reader and integration sections](2026-11-26-kv-quant-v3.md).

### H-hot-cache — full-tip parking removes recomputation, not decoder work

- **Verdict:** accepted.
- **Conditions:** Tideglass v3 dense Q8 + exact compact SWA; full committed tips, semantic anchors, delta checkpoints, RAM tier and spill headroom; same-placement exactness gates separated from natural service tests.
- **Result:** **E2E** 12-step suite TTFT sum **74.57→27.69 s**, hard suite **100.96→37.74 s**. Deep 197K return **3,780→1,023–1,106 ms** vs old spill, not 350×; **320–350×** compares with **357.5 s cold prefill**. Nine bounded GPU gates and full-state checks passed as specified in the source.
- **Why:** retain committed assistant tip and nearby rollback state, deduplicate shared prefixes/SWA, pack chunks that fit narrow stage and avoid eager spill. Emitted-but-unfed or rejected rows are not committed state.
- **Revisit:** measure actual L2 pressure and first post-decode SWA-save stall; lossy parking synergy remains EST and must not leak into the exact cache contract.
- **Evidence:** [state geometry, gates, suites and deployment](2026-11-27-hot-session-cache-swa-replay.md), [current parking rules](../INKLING2.md#conversation-parking).

### H-scratch-arena — spend disjoint lifetimes before lowering the stage blindly

- **Verdict:** accepted.
- **Conditions:** Ablit49, head/MMQ/MMVQ scratch alias and one-time fitted stage; equal physical-budget diagnostics separate from uncapped adaptive production. Four actual expert size classes, not one average slot.
- **Result:** **E2E** scratch **−394.05 MiB**, reinvested **1,087→1,213 slots**, READY DRM **7,977→7,971 MiB** in matched-budget tests. **TRACE** forced 2K CPU rows **13,705→11,278**, exposed finish **5.333→4.195 ms/token**. Frozen logits/routes/SAVE and 66 IDs matched; reinvestment changes arithmetic.
- **Why:** allocation uses the maximum of disjoint live views, not their sum; stage is sized once with safe fallback rounds. Simply shrinking stock stage **627.75→160 MiB** raised 2K TTFT **1,959→2,284 ms** despite more slots.
- **Revisit:** new lifetime/consumer changes need HIP dependency and state gates, not only CPU byte simulation. No phase remapping or repeated host refill was part of this selected design.
- **Evidence:** [design and equal-budget results](2026-11-28-unified-vram-arena.md#equal-budget-result), [actual-agent limits](2026-11-28-unified-vram-arena.md#what-the-agent-actually-finishes).

### H-decode-stage-lease — retain hot owners at the boundary, not the whole lease

- **Verdict:** accepted.
- **Conditions:** Ablit49 serial W1 lease after 40 decode rows, drained follower/compute before prompt/checkpoint/resize; rank/promote equal-size hot bodies via D2D using existing recency rule. No new physical weight space.
- **Result:** **TRACE** fitted→handoff CPU rows **11,278→10,022**, exposed finish **4.242→3.700 ms/token**, **3.557 ms** still on ≥2-CPU visits. **E2E** uncapped original→final gains **2.27/6.78/5.82%** on 4K/2K/97-fresh; vs already fitted, 2K **lost 1.67%**. No general time-to-correct improvement on full agent transactions.
- **Why:** dropping all temporary owners loses recently useful experts; hot D2D handoff avoids host refill. Follower must be joined before lease expiry. Fixed-route simulation cannot predict changed live routes/quality.
- **Revisit:** optimize co-miss groups without added churn; four worst physical layers explain only 22.4% of residual wait. Single-request gains do not qualify multi-turn lifecycle behavior.
- **Evidence:** [handoff design, service A/B and audits](2026-11-28-unified-vram-arena.md#keeping-the-hot-owners-at-handoff), [residual limits](2026-11-28-unified-vram-arena.md#evidence-and-remaining-limit).

### H-canonical-stage-retention — real avoided DMA did not repay native staging overhead

- **Verdict:** rejected.
- **Conditions:** Ablit49 MMQ canonical packet/retention prototypes, old stage budget and fixed-backend parity first, then moving/adaptive sharing. Not the accepted serial lease.
- **Result:** **SIM** predicted −15.7% H2D; **TRACE/E2E** real retained packets **39.605→36.699 GiB**, but no steady TTFT win. Removing guards and using fenced host buffers improved only append128 in both nearest adaptive pairs; wide TTFT did not improve.
- **Why:** guard/empty-channel and staging costs consumed saved copies; directly DMA'ing unregistered moving spans failed. A canonical expert body is not the native staged GU/down layout by pointer substitution.
- **Revisit:** enough exposed transfer savings under actual adaptive CPU share and registration, including conversion/guard costs. Do not extrapolate the old-budget simulation to the smaller fitted pool.
- **Evidence:** [design alternatives](2026-11-28-unified-vram-arena.md#design-and-alternatives), [real canonical MMQ and follow-up](2026-11-28-unified-vram-arena.md#first-rollout-and-post-rollout-screens).

### H-more-workspace-reuse — verified extra capacity still regressed short restores

- **Verdict:** rejected.
- **Conditions:** follow-ups to deployed Ablit49 stage lease: ten prompt-buffer tails; separately in-place SiTU with original row stride. Neither was deployed.
- **Result:** **E2E** tails admitted **139–144 vs 103–104** temporary experts but lost **1.94% 2K / 0.82% append**. In-place activation freed a measured **72 MiB**, exact frozen state/logits/IDs, yet short restored continuation **42.15→40.10 tok/s**; forced 4K/8K gains <1%, none clear at 2K.
- **Why:** additional capacity changes placement/trajectories; memory reduction does not establish net latency or quality. In-place SiTU must preserve `2×ff` row stride or clobber other workgroups' inputs.
- **Revisit:** materially different live-view or admission economics with same-trajectory controls and restore/agent gates; at most another **EST 36.48 MiB** remained before head scratch dominated that layout.
- **Evidence:** [prompt tails](2026-11-28-unified-vram-arena.md#spending-the-unused-tails-of-prompt-buffers), [in-place activation and rejected rollout](2026-11-28-unified-vram-arena.md#removing-a-materialized-prompt-intermediate).

## Speculation and model changes

### H-gfx1103-iq3s-draft — neither tested drafter beats bare W1 on the 780M pilot

- **Verdict:** rejected.
- **Conditions:** Radeon 780M / TheRock 7.13, IQ3_S target with Q5_K head, 4K documentation prompt, 128 greedy IDs, fixed 3 GiB reserve and no swaps. Separate loaded-W1 controls; DFlash2 used a scratch RDNA3/Q5_K admission patch.
- **Result:** **E2E** bare W1 **13.36–13.46 tok/s**; DSpark **12.14–12.15**, DFlash2 **12.71–12.76**. DFlash2 p90 **147.9–244.2 ms** vs **77.2 ms** loaded W1 even with **59/66** or **86/119** accepted. Both drafters' speculative arms first differed from their respective loaded W1 at ID 49.
- **Why:** **TRACE** DFlash2 proposal **29.4/36.1 ms** vs target verify **113.3/203.7 ms** per draft round (K=1/K=3). ID divergence cause not isolated. This is a one-workload rejection, not an architecture-wide result.
- **Revisit:** establish loaded-W1 equivalence, then qualify real tool and chat workloads including token gaps. This is separate from the RDNA2 fixed-placement results.
- **Evidence:** [Radeon 780M decode trace and drafter pilot](../RADEON_780M.md#inkling-serial-decode-trace-and-drafter-pilot).

### H-gfx1103-ragged-iq-verifier — reusing weights helps K3 but does not restore W1

- **Verdict:** faster verifier on one trajectory; not qualified for release or production speculation.
- **Conditions:** Phase 2, gfx1103 with P0+adaptive, H2 off; same Q4_K-mixed DFlash2, 4K IDs, 2506 resident experts, swaps off, 128 greedy outputs, scratch RDNA3/Q5_K admission.
- **Result:** **E2E** loaded W1 **17.06**, stock K3 **20.15**, grouped K3 **21.56 tok/s**; both K3 take **91/103** and match 128/128 each other, not W1 (first ID 40, `68120 → 68199`). Gap p90 **58.66 / 175.80 / 164.99 ms**. K7 grouped paid more for worse acceptance and fell to **19.67 tok/s / 267.88 ms p90**. Bare W1 was **17.36–17.43**.
- **Why:** reuse sign/codebook decode when a real IQ2/IQ3 weight pointer repeats; **36%** of K3 slot entries are duplicates within the launch. The ungrouped verifier already differs from W1. A better grouped kernel changes neither that contract nor the round's burstiness.
- **Follow-up:** [exact grouped verifier](2026-12-01-gfx1103-dflash2-verifier.md) traced both projection mismatches. Using W1-ordered Q6_K and Q8_0 restored 128/128 greedy IDs on two prompts, but the exact 4K grouped K3 rate was **18.67 tok/s / 170.21 ms p90**, and at 8K **14.94 tok/s / 176.44 ms** versus bare W1 **17.52 tok/s / 58.16 ms**. Do not use the first, nonexact 21.56 result as its speed floor.
- **Revisit:** 8K exact K3 averages **149.89 ms target / 23.49 ms propose / 0.90 ms commit** with **2.625 kept rows**. Break-even against bare W1 needs roughly **25 ms/round** or better acceptance at equal cost. K2 lowers p90 by 31–32 ms but loses throughput at 8K; budget 155 with lookup ends at **17.16 tok/s** vs bare **17.52**, still paying for the draft's resident-slot and prefill loss. Target verification, not the commit sync, is the next lever. W16 was only a leaf workload, not engine verification.
- **Discriminator:** forced 39-token continuation keeps the ID 40 split at `STRATA_RDNA3_MMVQ=0`, reversing the direction. Wave32 dense projection arithmetic affects logits but disabling it does not restore parity.
- **Evidence:** [Phase 2 grouped verifier and donor review](rdna3-phase2/experiments.md#dflash2-scratch-rdna3q5_k-admission-not-deployed).

### H-gfx1103-packed-iq-signs — preserve dot4 and the XOR tree but use fewer instructions

- **Verdict:** accepted opt-in for the tested IQ2/IQ3 slot shapes.
- **Conditions:** gfx1103/TheRock 7.13, GSQ-RCO-IQ3_S, Q8_0, 4K/128 greedy W1 tokens, all qualified prefill flags on.
- **Result:** **E2E** control **17.37–17.42** vs packed **17.71–17.73 tok/s**, all 128 IDs exact, prefill in the same **267–269 tok/s** spread. **LEAF** eight real experts per IQ type, reduction **4–21%** and bitwise-equal float outputs. **TRACE** slots **24.25 → 22.79 ms/token** at unchanged dispatch count. `iq_multi_parity` passed.
- **Why:** pinned IQ2/IQ3 grids have no zero byte, so adding per-byte one after complement does not carry. Permlane/DPP retains the stock descending XOR tree. No LDS lookup, weight copies or approximation.
- **Revisit:** slots remain about **22.8 ms/token** in this trace; distinguish mapped weight traffic from decode overhead, and do not assume further arithmetic savings at the same dispatch count scale the same way.
- **Evidence:** [Phase 2 slot experiment](rdna3-phase2/experiments.md#third-screen-rco-gateup-dense-wmma-and-ragged-verification).

### H-gfx1103-rank64-wmma — split halves accelerate prefill but miss the precision screen

- **Verdict:** no production rank-64 or BF16-rel WMMA from this design.
- **Conditions:** gfx1103/TheRock 7.13, GSQ-RCO-IQ3_S, Q8_0 and qualified prefill switches on; rank-only F32 loop controllers.
- **Result:** **E2E** 4K **266.8–269.7 → 276.4–277.8 tok/s**, all 128 IDs fixed. Held-out 8K **256.0 → 264.6**, first split ID 49 (`151632 → 220`). **LEAF** actual 4608→64, relative L2 **2.997e-5**; scaled residuals **1.462e-5**, still misses the **1e-5** pilot gate. BF16 relative-only lost E2E.
- **Revisit:** prefer a distinct exact strategy (e.g. adjacent-gate epilogue fusion) or show that a more accurate split survives the complete held-out replay before proposing it for production.
- **Evidence:** [Phase 2 controller measurements](rdna3-phase2/experiments.md#third-screen-rco-gateup-dense-wmma-and-ragged-verification).

### H-dspark-draft — acceptance must repay first guess, verification and displaced experts

- **Verdict:** rejected.
- **Conditions:** early IQ4_XS sampled DSpark k3 against plain production, three seeds; later model/verifier series are separate below.
- **Result:** **E2E** tool/code/JSON mean **+16%**, below +25% gate; Russian **−7%**, failing −3% tolerance. Drafter displaced ~130 experts. **MICRO** first guess **4.3 ms short / 6.9 ms at 4.3K**, later guesses ~0.43 ms each; oracle windows were not achieved DSpark speed.
- **Why:** low overlap on sampled Russian trajectories could not amortize setup/verification. Faster full-vocab sampling was an independent non-speculative gain. Deployment remained without `--draft-model`.
- **Revisit:** a qualified live verifier and task-specific net time-to-correct, not pooled acceptance; the original bounded top-1 checks were not full exactness.
- **Evidence:** [DSpark checkpoints and completion](2026-11-21-inkling2-dspark.md#checkpoint-history).

### H-dspark-fixed — attention wins survive only within their verifier contract

- **Verdict:** partial.
- **Conditions:** later Bartowski Q4_0, frozen placement/schedule, 64K restored DSpark; draft V reuse/cache specialization and target layout measured independently.
- **Result:** **E2E** direct combined draft changes **25.928→27.800 tok/s** at 64K; separate target chunk-adjacent A/B **29.540→31.178** with checked IDs/logits/proposals/state. Do not add these percentages. Live exact W2 later still lost **41.137→39.097** at 2K and **34.047→33.449** at 64K.
- **Why:** verifier replay cost and live placement divergence remained after attention sped up. Wider expert tiles reduced traced GPU sums but lost ~3–4% untraced throughput.
- **Revisit:** solve the live serial-policy cost first; persistence restores committed prefixes cheaply but does not qualify faster decode.
- **Evidence:** [exact-throughput closeout](2026-11-24-inkling2-dspark-exact-throughput.md#closeout), [disk and restore](2026-11-24-inkling2-dspark-disk.md#evidence).

### H-dspark-shortlist — a cheap head does not repair verifier or proposal quality

- **Verdict:** partial.
- **Conditions:** donor RECON, DSpark Q8_0/F16 head, target unsloth Q4_0 (not Tideglass). Three distinct experiments: indexed 32K projection leaf, masked-full-head proposal replay and a separate Dynamic K engine control.
- **Result:** **MICRO** three-row indexed head **1.111→0.205 ms warm**, **1.704→0.554 ms evicted**. **SIM** masked full-head replay on common serial JSON history: first-match **65/78→59/78**, no shortlist speed measurement. Separately, **E2E** Dynamic K control: attached W1 **16.38 ID/s**, K≤2 **12.71**, K≤7 **14.33**, both speculative modes first differed at output **60 (1-based)**. That control did not measure an integrated shortlist or its E2E effect.
- **Why:** shortlist normalization changes confidence/proposals; preserving global IDs and leaf values cannot make the target verifier W1-equivalent. Zero-copy avoids an extra shortlist-weight allocation, not the entire drafter footprint.
- **Revisit:** exact live verifier, then common-history proposal quality and complete-round cost before changing K or vocabulary.
- **Evidence:** [shortlist micro/replay/engine checks](native-donor-recon/dspark.md).

### H-polaris-kit — the denominator is the cost of the target round

- **E2E:** RX 6700 XT / 5700X, Ablit49 IQ4_XS, same four greedy prompt ID lists. Across 337 post-first-ID steps: production HIP W1 **43.37 ID/s**, Polaris Vulkan W1 **20.90**, full Kit **29.25**. The Polaris arms used a 4600 MiB hot spare, 4K context, F16 KV and six CPU threads. Production used its installed 200K Q8 KV, live placement and cold-skip policy. Only plain vs kit isolates speculation.
- **TRACE:** across the four greedy requests plus one sampled, the kit returned 2.67 tokens per verifier round, but spent **86.05 of 93.60 ms** in target processing. Shortening a 4.24 ms draft can't recover this gap. On sampled drafts, an exit that conditions on the current drawn ID also needs a different proposal distribution for exact rejection sampling.
- **Retained:** a Vulkan CPU-result join and device-resident scale tables took a five-row graph from 94 destination waits to two. Patched mixed greedy **43.68 / 45.29**, production **49.00 / 48.70**. On a completed 323-ID conversion, the 6500 MiB history-only kit at K≤6 accepted 274/278: **85.69 vs 54.08–54.31 ID/s, 4.62 vs 6.61–6.62 s** on identical output. The 83-ID first request took longer than production; placement history matters.
- **Revisit:** require live-placement verifier evidence against HIP W1 and cost on the *observed* proposal widths. A perfect-proposal W5 ceiling is not a native kit result. [Three-way comparison, memory and task receipts](2026-12-03-polaris-draft-kit.md).
- **First request:** 5900 MiB, non-resizing banks, `-ub 32`, seeded from the native expert counts. The 323-ID conversion improved from **7.33 s** production and **9.46 s** unseeded/resizing to **5.87 s** from a freshly loaded worker (repeat 5.97 s). Ordinary chat with 20 records and a held-out 16 passed in both orders; not an improvement claim for other tasks.

### H-native-paid-window — production-like target windows are cheaper, not a native proposer

- **SIM/TRACE:** RX 6700 XT / 5700X, Ablit49, 5300 MiB experts+KV cap, Q8 growing 200K. Paying every real Polaris proposal row with a commit-only slot lease, row skip and wide mixed GPU math gave **59.00/60.51** ID/s on code and **103.57/105.51** on the 20-record tape; **54.10/55.37** and **97.44/99.16** after donor draft time. Forced IDs and donor keeps, not achieved native acceptance. Free suffix lookup was slower than W1.
- **MICRO/E2E:** same-bit 32-slot kernels qualified opt-in for existing native exact windows. On E4 lookup, powered by **37 W4** rounds on the same correct 323 IDs, completion **9.09/8.42→8.77/8.18 s**. W1 kept its dispatch and remained faster on the tested AgentOps tool workflow. [Paid rows, rollback at SWA wrap, and free comparisons](2026-12-03-native-verifier-shadow.md#p1-lease-the-slots-keep-the-prefix).
- **Revisit:** use accepted-prefix cost rather than rejected-suffix-free ceilings. Prior kept-row misses help predict window cost, but that did not improve admission at fixed replay anchors. A native proposer needs a credible yield signal, especially on code and mixed traffic.

### H-dspark-round-lease — use the existing native proposer against a cheaper target

- **E2E:** RX 6700 XT / 5700X, 5300 MiB experts+KV, native F16-head DSpark unchanged. Leasing placement across each round, keeping production per-row cold-skip and the fitted stage, and widening resident kernels moved four greedy prompts **49.86–50.58→55.46–57.55 ID/s** vs same attached proposer. 323 equal correct IDs in **5.49–5.52→4.92–4.95 s**. Bare W1 was **43.92–44.32 ID/s** on the short mixed screen, but TTFT on the parked task was lower. Billing repair solved in **22.91 s** vs W1 **32.37 s**, and an authenticated parked tool return passed in **9.77 vs 10.46 s**. Live IDs do change, including greedy code at ID 6.
- **Boundary:** accept opt-in on one RDNA2 Inkling DSpark worker; not a new default or universal 60+ mode. Fixed-placement restart after partial accepts across SWA wrap preserved the canonical SAVE. Instrumented target still uses ~88% of round time. [Comparisons and binary receipt](2026-12-03-native-verifier-shadow.md#p4-real-native-speculation-with-a-production-aware-target).
- **Deep control:** at 64K, correct time-to-result **9.22 s bare W1 / 9.72 loaded W1 / 9.94 lease**. At 197K, loaded W1 **17.06 s**, lease **18.07**, stock DSpark **20.29**, same 323 IDs; no bare W1 measured there. Common request on restored SAVEs, prior restore excluded. At the 200K allocation only 344 exact expert slots remain under the fixed cap. Compare both loaded and bare W1 before taking a long-context hypothesis to production.

### H-shadow-budget — low-bit cold tiers can displace useful hot experts

- **TRACE/MICRO:** same Ablit49 cap, named donor GU/original down 768 MiB held 247 shadows but lost 173 original slots, with no W1 gain. Full sign GPU pack removed most CPU expert work at 2800 MiB, but changed code/reasoning argmaxes early and reached only **50.14/50.99** forced ID/s. The guarded sign leaf itself passed. Shared rank-128 down basis + rank-32 residual saved 20.2% of full expert bytes at 88.0% median held-out local error. [Shadow controls and memory](2026-12-03-native-verifier-shadow.md#p2-gpu-shadows-displaced-useful-originals).
- **Revisit:** require enough error reduction at the same cap, enough new offloads to repay the lost exact residency, and a reclaim/reload policy for deep KV. Do not select by codec density or GPU leaf latency alone.

### H-dflash2 — high fixed-placement acceptance did not qualify interactive serving

- **Verdict:** partial.
- **Conditions:** five native DFlash2 profiles; fixed 709-slot zero-swap billing vs natural 2 GiB reserve/live swaps and SSE are distinct regimes.
- **Result:** **E2E** fixed billing loaded W1→K3 **40.33→33.73 s**, 643 equal IDs and 118/118, but p90 **45.6→104.2 ms**. With natural reserve all five draft profiles lost short reasoning throughput to W1; live 64K coding **18.90→24.32 s**, same 350 IDs/grade. Interactive P4 failed; production W1 retained.
- **Why:** replay on backend transitions, draft footprint, cadence and commit cost dominate outside stable maps. **MICRO** standalone full-SWA replay reduced all-proposal wall time **14–17%**; separately, **TRACE** attention compute **3.87→2.25 ms**. Neither that replay nor offline proposal rankings predict live SSE. Normal cold-prefill W1/W1 parity itself failed one control at ID 92.
- **Revisit:** independently reproducible prefill baseline, qualified live verifier and natural-reserve time-to-correct with p90 limits; no LoopCD warm-state qualification follows from these tests.
- **Evidence:** [DFlash2 checkpoint and finish-line decision](2026-11-26-native-dflash2.md), [standalone proposal and attention timings](../../rdna2-rnd/dflash2/native/opt/README.md#rx-6700-xt-gfx1031-results).

### H-weight-transplant — valid tensor replacement did not establish a better model

- **Verdict:** inconclusive.
- **Conditions:** Bartowski Q4_0 H0→H1/H2/H3 selective precision restoration, A1 OrcaRouter attention outputs; eight documents ×256 NLL targets, bounded task checks, no finalist timing.
- **Result:** **E2E** H0 NLL **1.093820**, H3 **1.089813**, A1 **1.102403 nat/token**; all reported paired-document intervals crossed zero. A1 worsened 6/8 documents; false-refusal symptom not reproduced on H0/H3. Final decision **keep H0**, A1 experimental only, not Ablit49 evidence.
- **Why:** a large gain on one document failed to generalize; offline geometry/hash and finite-logit smoke prove integrity/loadability, not quality or speed. CoW retained tensor bytes despite different offsets/full hashes.
- **Revisit:** a reproducible target symptom and independent quality benefit before expensive timing or promotion; D0/A2 were not opened.
- **Evidence:** [final precision decision](inkling2-weights/f0-precision-report.md), [refusal baseline](inkling2-weights/orca-low-baseline-report.md), [execution closure](2026-11-24-inkling2-weights-execution.md#final-decision).

### H-tideglass-v3 — fewer reasoning tokens, not a demonstrated engine-speed gain

- **Verdict:** accepted.
- **Conditions:** Tideglass Unbound v2.1→v3 compact Q4_0, post-reboot matched engine/settings; verified Q8 donor fallback, not a verified BF16 master and not Ablit49.
- **Result:** **E2E** natural **55/58→55/58**, median time on 53 common successes **3.318→2.928 s**, reasoning IDs **9,712→7,896**. Forced throughput was small/mixed; 197K decode **22.02→21.90 tok/s**, one long measurement per arm. v3 solved billing high/42 but lost an exact-format Python case and 197K seed79 case.
- **Why:** a model change shortened some trajectories without raising aggregate success in this set. Payload provenance and separate model-specific slots matter; an engine optimization is not the explanation.
- **Revisit:** independent long-context/formatting and image quality; no universal reasoning or throughput improvement follows. Pre-/post-reboot timings were kept separate; storage incident root cause was not assigned to a hardware component.
- **Evidence:** [post-reboot results](2026-11-27-tideglass-unbound-v3.md#post-reboot-results), [model-only deployment](2026-11-27-tideglass-unbound-v3.md#deployment-and-rollback).

### H-rdna3-native-decode — Wave32 kernels, GPU IQ1_S and UMA zero-copy beat planar repacking and standalone GPU routing on gfx1103

- **Verdict:** accepted.
- **Conditions:** Radeon 780M (`gfx1103`, 12 CU, Wave32, UMA DDR5), Ryzen 7 7840HS, HIP/TheRock 7.13; `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (Q5_K head, `IQ1_S` `blk.0-2` experts), 4K prompt, 128 greedy IDs, Q8_0 KV, `--vram-reserve-mib 3072 --expert-swaps 0`.
- **Result:** **E2E** decode **13.49→17.37 tok/s** (+28.8%, p50 **73.065→56.336 ms**, p90 **74.533→57.388 ms**) with RDNA3 CU-matched decode attention chunks (`a7096225`), GPU `IQ1_S` (`a1a4676e`), UMA zero-copy experts (`6c6790d8`) and Inkling fusion flags (`NORM_Q8`/`TAIL_MOE`/`ROUTE_DUAL`); prefill **154.1→188.5–190.4 tok/s** (TTFT **26.58→21.51–21.74 s**); GPU experts **50.5%→100.0%**, CPU experts **2.6→0.0 ms/token**. Rejected leaves on `gfx1103`: planar Q5_K head (−26%), planar IQ4_NL (−3%), LDS-staged `IQ2`/`IQ3` slots (0% to −2.4%), standalone device top-8 routing (−1.7% to −3.0%), and 48-visit HIP Graph capture with `MmvqIds` (56.550 vs 56.549 ms p50, 0% net).
- **Why:** Wave32 `uint4` BF16 GEMV, 2-row/wave `IQ4_NL` slots (`__builtin_amdgcn_perm` + `sudot4`), Strata Wave32 `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` + `segments`, GPU `vec_dot_iq1_s_q8_1`, CU-matched decode attention chunks (12 blocks = 1 block/CU on 780M vs 128 default), and opt-in `STRATA_RDNA3_UMA_EXPERTS=1` (`cudaHostRegisterReadOnly|Mapped`) removed launch geometry waste, CPU expert stalls, excess partial reduction traffic, and host copies. Planar repacking split DRAM/TLB streams; HIP Graph capture's ~1 ms untraced host-launch saving was fully offset by `MmvqIds` indirection + 45 GPU router launches.
- **Revisit:** qualify WMMA DFlash2 verification (`P6`) after isolating ID-49 divergence.
- **Evidence:** [RDNA3 native decode RECON and iterative E2E results](2026-12-01-rdna3-native-decode-recon.md#4-iterative-e2e-implementation-results-gfx1103-4k--128-greedy).

### H-gfx1103-exact-weight-stationary — choose geometry by actual slot use

- **Verdict:** accepted for measured IQ kernels; reject grouping Q2_0 on the tested shape.
- **Conditions:** Radeon 780M `gfx1103`, real GSQ-RCO-IQ3_S matrices and 48 exact W4 rounds at 8K, fixed cache placement, no swaps. The replay uses seeded activations; end-to-end compares real greedy IDs and actual DFlash2 acceptance.
- **Result:** **MICRO/E2E** IQ4_NL had **39.6%** repeat pointer occurrences. Four rows per Wave32 cut full C4-max launch **715→471 μs**, whereas one row per wave lost. At C4 max, grouped packed-sign IQ3_S **1,212→837 μs**. Q2_0 independent Wave32 **913→445 μs** across separate runs; grouping that geometry still cost **501 μs**. Integrated exact fixed K3 **18.59→19.76 tok/s** at 4K, **15.05→15.88** at 8K versus old exact grouped; **128/128** IDs on each prompt. Bare 8K W1 still **17.47 tok/s**.
- **Why:** reuse requires the old per-output lane and FP32 tree, not the old workgroup. Q2_0's four spillover K terms can fold into the first wave without LDS while retaining that tree. More reuse does not make the higher-pressure grouped kernel faster.
- **Revisit:** use full routed launch shapes, including singletons and mapped weights. Do not rank widths by max multiplicity alone or count the faster independent Q2_0 kernel as a grouping gain.
- **Evidence:** [exact engine, routed replay and round timing](rdna3-exact-engine/experiments.md#p1-stationary-routed-weights).

### H-gfx1103-serial-tree-multiquery — share global Q8 KV, not SWA halo

- **Verdict:** accept global sharing as an opt-in verifier kernel; reject shared SWA halo.
- **Conditions:** Radeon 780M `gfx1103`, dense Q8_0 KV, same W1 chunk geometry. Real 8K model E2E; donor port's read-flushed 8K/64K/199K attention tests.
- **Result:** **MICRO/E2E** global shared W4 **1.185→0.771 ms** per visit at 8K, **9.308→6.235 ms** at 64K. Global-only improved **13.93→14.60 tok/s**; SWA-only **13.67**. All 64 IDs and 35/79 acceptances match. The exact small-M release also passed all 21 real-weight W2–W8 cases with the W1 Q5_K/Q6_K/Q8_0 trees.
- **Why:** cooperate on dense K/V loads within equal chunk geometry. At short SWA spans the extra shared staging and workgroup sync do not pay.
- **Revisit:** use multi-query attention as a verifier building block, not a reason to default to wider speculation.
- **Evidence:** [attention and projections](rdna3-exact-engine/experiments.md#p2-shared-kv-on-phoenix).

### H-gfx1103-draft-cost-per-kept-row — verify below 125 ms is not a rollout gate

- **Verdict:** no production speculative rollout for this model/workload; keep the two independent W1 gains.
- **Conditions:** Radeon 780M `gfx1103`, GSQ-RCO-IQ3_S, DFlash2 Q4_K mixed, 128 greedy IDs on 4K/8K, reserve 3072 MiB, swaps off. Compare loaded W1 independently from bare.
- **Result:** **TRACE/E2E** 8K W4 verify **149.75→124.26 ms**, proposal **23.06 ms**, commit **0.89 ms**, **78/144** accepted. Matched release 8K K3 **17.87 tok/s / 148.63 ms p90**, bare W1 **17.98 / 56.43 ms**. The restored 64K W4 **11.65 / 188.62 ms**, bare W1 **14.45 / 70.62 ms**, same 128 IDs. Prompt shortlist saves **6.40 ms** proposal but lowers useful acceptance and throughput at 8K. D-cut replay **17.54→17.72** with more paid proposals, not a live win.
- **Why:** low-yield rounds still pay both GPU passes; cadence is worse even when accepted rows/s roughly tie. A cheap pre-proposal gate needs a held-out signal, not confidence computed by the very draft it might skip.
- **Revisit:** a predictor that actually skips expensive low-yield calls, or a drafter/target change with matched-placement E2E gains on longer contexts. Not another fixed K sweep.
- **Evidence:** [compact draft and acceptance](rdna3-exact-engine/experiments.md#p4p5-cost-to-the-speculative-consumer).

### H-phoenix-early-coda — stock-history agreement is not a shallow model grade

- **Conditions:** gfx1103 780M, GSQ-RCO-IQ3_S, dense Q8 KV, W1, greedy, low effort, bounded 2K fixture. Existing six coda layers and full output head; no contrastive guidance.
- **TRACE:** on 140 aligned rows (logic, Python, first tool call), pass 1/2 predicted the full-depth top ID on **117/140 and 109/140** with canonical KV/conv history. On their own histories, forced to the very same inputs, **104/140 and 98/140**. All canonical logits and final state bytes matched uninterrupted stock at the three checkpoints.
- **E2E:** truncating both prompt and generation to 1/2 passes solved **0/3** at 192 IDs/turn (all capped), vs **3/3** at depth 3. Not a statement about unlimited-budget quality or about deferred depth. A higher depth did not monotonically improve this quant's canonical-history agreement. Test full-prefill and age-specific K/V publication before inferring the value of deferred work.
- **Evidence:** [native pilot and scope](2026-12-02-rdna3-loop-behind.md#p1--what-the-next-token-actually-used).

### H-phoenix-diagonal-history — the useful return path is not a shared weight alone

- **Conditions:** same short cold gfx1103 GSQ-RCO-IQ3_S suite, full-depth prefill, no wrap. Oldest-first LB3 with visit-specific conv and P1 readout.
- **Result:** **E2E** with private K/V, all 576 emitted IDs matched dropping the two deferred passes. Sharing just V solved 1/3 vs stock 3/3; sharing just K or both solved 0/3 under the prompt contract and cap. **MICRO** real W2/W3 route/weight replay saved **19/20%** matrix time (grouped-policy vs independent, flat fallback included). That did not qualify the LB policy.
- **Revisit:** exploit the strong historical **SWA V** signal without requiring a continuously accurate P1 coda; price grouped MoE separately from target quality. [Crossover and measured wavefront](2026-12-02-rdna3-loop-behind.md#p2p3--a-working-native-wavefront-and-the-history-it-needs).

### H-phoenix-middle-block — a cold grade doesn't price historical publication

- **Conditions:** one cold short-context series, Radeon 780M GSQ-RCO-IQ3_S, full native prefill, 42 executed visits on folded decode. Substitute P1's first block for P2's first half but compute P2's second half and all of P3. Greedy, fixed placement.
- **E2E:** 7/7 natural tasks, **69.88→60.92 s**. A separate cache-correct eager replay on warm turns reversed to **64.01→66.33 s**; held-out billing went from solved to capped without testing. Reject production rollout on the 7/7 result. An exact W2 that reuses the anchor's 18 early visits kept all pilot IDs, but the benefit depended on acceptance (tool **2230→2025 ms**, Python **3259→3440**).
- **Revisit:** charge the full replay or exact verifier, use an independent tool-repair trajectory, report time to correct graded output. [P4/P5 and native receipts](2026-12-02-rdna3-loop-behind.md#p5--which-part-of-the-middle-pass-earns-its-cost).

### H-phoenix-diagonal-projections — weights batch, historical attention does not have to

- **Conditions:** Radeon 780M, GSQ-RCO-IQ3_S, LB3 with V sharing, dense Q8 and independent conv. Pack the three rows around the distinct logical attention histories; run the physical projections together.
- **E2E:** grouped output alone vs grouped Q/K/V plus output: **22.09 → 24.39 tok/s**, all 477 generated IDs equal. **1/3 tasks correct** both ways; not a replacement for full-depth W1. On actual mixed-pass routes W3 grouped dot4 took **507 vs 664 µs** for separate calls on the sampled matrices. A 16×16 int8 WMMA did not beat grouped dot4 on the canonical diagonal down weights.
- **Revisit:** share physical projections in a policy with demonstrated quality, not just favorable widths. [Checkpoint and raw route receipts](2026-12-02-rdna3-loop-behind.md#qualification-checkpoints).

### H-phoenix-readout-fit — lower pre-coda error did not restore free decoding

- **Conditions:** frozen GSQ-RCO-IQ3_S, gfx1103; full native prompt and first prediction. Fit a two-vector P1→P3 transform on a separate W1 source tape; pass 1 and coda then accumulate their own history.
- **Result:** held-out hidden MSE **28.52 → 8.93**, yet the rank-128 ridge arm capped on **7/7** graded tasks (38.05 tok/s). Stock solved **7/7**. The first token and the placement were controlled; reducing hidden MSE alone was not a task-quality gate.
- **Revisit:** use evidence on free trajectories or target-verifier cost, rather than optimizing teacher-forced hidden MSE on this tape. [Fit and grades](2026-12-02-rdna3-loop-behind.md#qualification-checkpoints).

### H-phoenix-paid-prefix — recycle actual P1 work; shortlist only its proposal

- **Conditions:** Radeon 780M, dense Q8, all experts GPU-accessible on a bounded 8K allocation. P1 proposes, the complete target verifies; old suffixes can widen W2 to W4. Only the weak head uses the 4096-row shortlist.
- **E2E:** on an unseen multi-turn frame-reader repair with parking after SWA wrap, **22.875 → 21.086 s** vs the installed executable under the same workload settings. All **225 IDs** and the three warm reuse frontiers matched. P90 gaps **54.46 → 136.37 ms**. This measures a warm task win, not the behavior of 200K growing KV or disk sessions. On short controls, omitting head rows changed margin decisions on 4/114 sampled proposal positions; it didn't change verified IDs.
- **Live qualification:** deployed separately for bounded greedy. Explicit growing-KV 200K profile, short warm repair **23.048 → 22.033 s**, all IDs equal, but p90 **54.49 → 146.05 ms**. At the 64K continuation all 32 IDs and the re-saved state matched, but the live expert/backing checks admitted **zero** guesses. Do not count fallback time as verifier throughput. Revisit a long-context default only with a W1-compatible mixed-placement verifier and actual admitted work. [Service decision](2026-12-02-rdna3-loop-behind.md#growing-kv-service-qualification).
- **Actual W1 routes at 64K:** [same restore, two allocation-matched traces](phoenix-ports/routes.md): **566 CPU-only / 11,904 picks**; every one of the 31 decode inputs used CPU. This is not a static guard refusing an otherwise GPU-only workload. Checking fewer table entries alone would not have admitted the refused positions.
### H-phoenix-uma-return — GPU-readable weights need not refill resident slots

- **E2E (prototype):** Phoenix 780M, GSQ-RCO-IQ3_S, 63,488-row disk restore → two short requests → parked return. Deferred registration plus skipping mapped refill vs original policy on one ELF, ABBA: total **17.350 / 16.103 / 15.793 / 17.041 s**. Four ID streams equal. First TTFT worsened, return TTFT fell in both pairs, post-short resident GTT fell 1029 MiB. This is not a measurement of freed physical RAM or long bulk prefill speed. [Series and integration checkpoint](2026-12-02-phoenix-native-uma.md#checkpoints).
- **Integrated:** original production vs `STRATA_RDNA3_UMA_LIFECYCLE=1`, corrected release, mean cycle **17.022→15.792 s**, initial decode **13.85→14.74 tok/s**, all 66 switch IDs equal. Initial TTFT **1.043→1.245 s**. Two 32K graded tasks on the first integration solved in every ABBA leg, task wall **56.27→51.06 s**, with different lengths. On a 2K append to 63,488 rows, attention kernels took 6.85 s and all H2D copies 0.13 s under rocprof: investigate MMQ/backing and historical reads, not H2D in isolation.
- **Verifier retest at changed placement:** D2 with growing KV at 64K admitted 57 actual W4 rounds, unlike the CPU-denied case above. 128/128 IDs equal, 69/171 accepted. Bare W1 **14.24 tok/s / 70.36 ms p90**, loaded W1 **14.27 / 71.76**, W4 **11.98 / 187.26**. Do not optimize the old refusal or turn on W4 merely because the files are now addressable. [Release and retest](2026-12-02-phoenix-native-uma.md#checkpoints).
- **MICRO backing:** for 182.25 MiB real IQ4_NL on Phoenix, rotating 16 experts/launch, identical Wave32 read kernel and checksums, registered file **75.13** vs device allocation **78.41 logical GB/s**, indirect M=4 **76.11 vs 77.86**. Close, not identical; cannot infer batched model performance from pointer accessibility. [Setup costs and conditions](2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **Placement changes free trajectories:** on the 131,072-row controlled chat fixture D2 solved 2/2 vs original 1/2. At 198,000 rows this reversed: **0/2 vs 1/2**, despite 8.06→9.82 tok/s on the first DevOps turn. Output first differed at ID 77 and D2 made no tool call. Neither a blanket improvement nor a measured safe cutoff. Real 32K OpenCode with 2 GiB proxy passed both ordered tasks/return in each arm; original/D2 first task 312.97/298.71 s including separate cold titles. Keep client/snapshot grades distinct. [Deep and real-client receipts](2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **Auxiliary work vs kernel speed:** on actual OpenCode v2.2.5 / original Phoenix ELF, keeping the full 32,480-token agent request but excerpting its independent title attachment cut the title from 32,064 to 1,884 tokens. Correct first task **300.76→163.81 s** with a 2 GiB proxy; no win on the short task or return. Preserve full-input titles as the default. [Scoped plugin and pair](2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **Bounded file-backed W1 tier:** on 780M, keeping a 2 GiB hot copy reduced 64K resident GTT by 4.69 GiB vs D but cost ~2.5% decode. At 32K both solved both tasks with identical IDs in **51.765 vs 53.587 s** (D vs tier); at 198K adaptive explicit W1, **1/2 vs 0/2**. Do not select by memory alone. [Hot tier and grades](2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **198K elastic parking:** on adaptive 780M with a 2 GiB proxy, borrowing within the existing 4096 MiB quota cut post-first-GEN worker-attributed writes from 1.94–1.95 GB to 36,864 bytes and return TTFT from 5.68–6.71 to 2.00–2.01 s; 66 IDs equal. Initial disk restore was much slower before either elastic park, so the complete cycles lost in this ABBA. Under a raised floor the policy still spilled. Do not equate return latency with full task time. [Admission and bounds](2026-12-02-phoenix-native-uma.md#rebuild-and-replay).
- **Deployment boundary after B4 recheck:** combined lifecycle+pack+elastic missed the same 128K C++ tool call on both orderings (2/4 tasks complete); original and the actual prior adaptive D2 were each 4/4. The 39.8% cumulative client win applies to the combined attachment workload, not primary qualification. Restored D2; its own paired 32K OpenCode sum with the optional scoped title hook was **313.01→201.09 s** (35.8%). [Reversed grades and live rollback](2026-12-02-phoenix-native-uma.md#checkpoints).
- **B4 causal replay (198K):** on the same restored first C++ turn, fixed-quarter vs adaptive placements first differed at logical visit 1, router weights at 2, ordered routes at 3 and generated ID at 5. Replaying only the quarter prefill assignments into adaptive with either pack mode reproduced all 80 IDs and the missed tool call. Replaying adaptive into a quarter worker reproduced 74 first-turn IDs and it completed both ordered reads. This is a local placement/trajectory contract, not CPU/GPU bit parity. [Counterfactual](2026-12-02-phoenix-native-uma.md#current-checkpoint).
- **B4 cost admission:** 447 mixed observations on 12 ungraded 64K requests qualified only 3/8 format classes. The frozen shape-cost table repeated every ID and solved 2/2 at 128K in 59.80–59.82 s, but at 198K it twice failed DevOps without a tool. Same experimental ELF with table off passed both depths (198K 65.68 s for both tasks). Reject the table, not the existence of placement effects. [Fit, thresholds and receipts](2026-12-02-phoenix-native-uma.md#deployment-decision-and-b4-results).
- **64K grade vs fixed wire latency:** on a valid 65,536-row chat SAVE, original vs selected D2 each solved 2/4 across both adaptive orders. Original solved DevOps twice only; D2 solved neither in the first pair and both in the reverse (55.624 s). Do not advertise matching IDs on the separate synthetic switch as a correctness guarantee on tool work. [Final production record](2026-12-02-phoenix-native-uma.md#production-result).

### H-phoenix-short-continuation — distinguish a parked tip from recomputing its tokens

- **E2E (worker wire):** On installed adaptive D2, replaying the same four short OpenCode native requests in ABBA, changing only `--conversation-cache-min-tokens` 1024→982 changed the return from 0 to 982 reused (1012→30 fresh). TTFT **5.391/5.422 → 1.334/1.333 s**; parking charged ~150 ms and 114,069,504 logical bytes. No-switch at 1024 already reused 982. No disk-backed approximation, no prompt edits.
- **Qualification boundary:** the first three generated tapes matched; the return differed at ID 4 in both B legs. Both rendered `violet-41`, but the replay's fixed output limit truncated B's terminators. Starting from the **same 982-row disk state**, direct vs title-switch/restore gave byte-identical complete SAVE after 30 fresh rows. Equal input IDs and equal prefill state are different claims. [Fixture and receipts](2026-12-03-native-agent-continuation.md#short-cache-miss).

### H-phoenix-micro-q8 — share historical loads, not the verifier's splits

- **E2E, gfx1103:** same release off/on/on/off on adaptive D2 settings. For 29 fresh at 64K/198K, wire TTFT **1.64→1.48 / 2.39→1.92 s**. The first 28 queries keep the ordinary batch's chunk layout; one W1 still produces logits. Equal greedy outputs in the six-request tapes and equal canonical 64K SAVE under a 160-chunk stress setting. M32+ Flash H2 and SWA unchanged.
- **Negative W1 control:** keeping splits fixed and distributing KV heads across 1/2/4 waves rather than eight did not materially cut 64K/198K single-query attention. A shared multi-query win is not a serial decode win. [Trace and leaf](2026-12-03-native-agent-continuation.md#first-integrated-results).

### H-phoenix-micro-slot-reuse — group repeated picks after placement

- **E2E (worker):** 780M, GSQ-RCO-IQ3_S, 64K restored and fixed CPU share; 32 fresh IDs, M31+1. Down/GU/both grouping gave **1.52/1.49/1.44 s** prefill, stock **1.58 s**. All six full canonical SAVEs and emitted tapes matched. Adaptive 64K M16 trace with shared attention already on: routed GPU time **326.89→264.01 ms**. Keep unsupported shapes, W1, CPU rows and wider MMQ unchanged.
- **Qualification boundary:** native arithmetic and a targeted latency win qualified opt-in. The first combined engine/cache trial lost a 128K tool grade and took more reasoning steps on a short repair. Do not equate exact all-GPU slot reuse with timing-independent adaptive CPU/GPU placement. [Receipts and live gate](2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).
- **128K B4 counterfactual:** both tapes run M41+1, ineligible for both micro flags. Visit 30 changed from six to seven CPU experts, then visit 31 changed routes and weight bits. Four replays on the same ELF forced the initial miss/solve trajectory regardless of flags and matched the entire first-turn IDs of their respective tape. This narrows the cause in that fixture; it does not prove a task-wide improvement or pin later placement decisions.

### H-phoenix-public-end-recheck — pressure and arithmetic are separate gates

- `public-reach-01` on clean combined gfx1103 build tagged only a single public end. Branch restored **65,696→65,730**, read **51→17** with equal 16 output IDs, no eviction and TTFT **1.712→1.052 s**. This follows the earlier public mark pruning result; it is a native synthetic quota/tape witness, not a fresh 12K reuse or an HTTP grade. [New checkpoint](2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).

### H-phoenix-cache-only-982 — qualify the short-tool return separately

- 780M/ROCm 7.13, installed adaptive D2 ELF (unchanged), actual OpenCode with 16K A and 2 GiB background proxy. On threshold-only 1024/982/982/1024 ABBA all reads/long returns passed. Short return reuse **0/987/1007/0** and prefill **5.254/1.121/1.113/5.219 s**; short task **20.68→16.33 s** mean, total **107.42→102.34 s** mean. Keep host floor, quota and engine path. This authentic workload does not use a frozen prompt/answer tape; do not claim cross-policy canonical ID parity or generalize the effect to 0K, where the fixture found a different shared prefix and no benefit. [Exact cache cause and client results](2026-12-03-native-agent-continuation.md#short-cache-miss).
- **First rollout on Phoenix only:** verified live argv min982, unchanged ELF `0984ac4b…`, loopback health at 200,000 and correct greedy HTTP. Config diff adds only the threshold flag/value; the later trim rollout keeps it. [Receipts and rollback](2026-12-03-native-agent-continuation.md#production-and-closure).

### H-phoenix-model-free-alloc — a verifier-loaded W1 can already be different

- `suffix-price-01`: no model drafter, growing Q8, adaptive D2 at 65,536+24, 96 output IDs. Loading W4 changed 2337/735 resident/mapped to 2335/737 before first decode. With zero paid rounds, greedy still matched but same-seed sampled first changed at ID 78. A matched-allocation verifier cost may still be useful, but cannot claim to preserve installed D2 merely because no guess ran. [Control and interpretation](2026-12-03-native-agent-continuation.md#no-drafter-verifier-allocation-is-a-policy-change).
- Same-allocation paid diagnostic: on the oracle tape W2/W3/W4 cost **1.41/1.91/2.27×** W1 with **0.41/0.91/1.27** extra kept guesses per paid round needed to break even. All 96 IDs matched loaded W1 for greedy and same-seed sampled; p90 went **64→92/123/146 ms**. On a real 8K capture, installing even unloaded-arm W1 versus verifier-loaded W1 already diverges at greedy ID 28. [Hardware price and admission boundary](2026-12-03-native-agent-continuation.md#no-drafter-verifier-allocation-is-a-policy-change).
- **Natural W2, same loaded slots:** 8K OpenCode local **29/32** and consensus **1/3** accepted; 4K HTTP **68/85** and **17/17**. Consensus paid **208/1192 ms** in verifier rounds and under **1/4 ms** in proposal work respectively. OpenCode consensus did not cut aggregate wall time. HTTP ran faster but generated 106 fewer IDs than loaded W1 and diverged on no-paid turns; do not report that as exact acceleration. [Receipts and limits](2026-12-03-native-agent-continuation.md#no-drafter-verifier-allocation-is-a-policy-change).
- **Adaptive W2–W4 no-ship:** on the 8K OpenCode tape, paid W3/W4 rounds numbered two greedy/four sampled and kept 2/5 and 11/11 guesses. Greedy decode **17.920→17.951 s** at equal count and differing IDs; sampled **17.598→17.436 s** with 356→359 outputs and differing IDs. Both fail exact-trajectory control before first paid round, despite matching loaded slot maps. The cause to close before another attempt is placement/target-work identity, not proposer milliseconds or a wider K.

### H-phoenix-host-top8 — a one-pass CPU selector does not move the measured gap

- 780M/7840HS, restored 64K, fixed share with shared Q8/grouped slots: stable top-eight scan versus eight maxima, equal SAVE and greedy IDs. 29-fresh TTFT **1395.6/1385.8/1413.3/1393.6 ms** in ABBA, 64-ID decode **4.0165/4.0056/4.0182/4.0027 s**. No supported gain; this does not remove router waiting or file-map advice. [Dispatch experiments](2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).

### H-phoenix-paired-w1 — share decode work between joined gate/up rows

- **Keep opt-in on gfx1103:** same release ELF adaptive ABBA, GSQ-RCO-IQ3_S, 780M/TheRock 7.13, 64 outputs. **4.027→3.938 s** at 64K / **5.893→5.816 s** at 198K with equal IDs; raw FP32 for 84 shapes/mode matches for all six joined formats. Only ordinary serial W1 dispatch; no prompt prediction or verifier. A separate pilot grade passed all 20 tasks but took longer on billing repair, with adaptive control trajectories varying too. Do not equate exact leaf/serial gains with a deployment advantage. [Receipts and live gate](2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).
- **Release no-ship in service:** billing repair passed every time but ABBA **34.97/46.09/52.94/28.62 s**, with the first output matched and later trajectories varying. C++ had one miss at each flag setting, with both miss and solve streams exactly matching B4's first-turn placement replays. Retain the opt-in; production keeps adaptive D2 plus the cache threshold only.
- **W1 attention follow-up:** direct DPP replacement is exact but flat or slower (**1.920→1.910 ms** at 64K, **5.466→5.545 ms** at 198K); separating the far loop failed exactness with or without DPP. Leave stock global W1 attention unchanged.

### H-phoenix-clean-trim-headroom — do not advise clean mappings on every turn

- **Private:** 64K + six 17-fresh appends on gfx1103 D2-derived worker, same shared Q8 flag in both arms. At ~15 GiB available, defer file-backed copies of resident experts only: next-turn TTFT medians **1079/654/651/1071 ms**, trim **169–210→1.86–2.04 ms**, equal IDs. Sampled worker RSS peak **10600→10629 MiB**, available floor **15147→15140 MiB**, swap free flat. Pagemap scanning was slower and merging removed no calls. Verify pressure fallback and exact state/real grades; do not make high available memory a permission to alter cache quotas or expert placement. [Dispatch evidence](2026-12-03-native-agent-continuation.md#price-the-routed-and-host-work).
- **Bounded proxy:** at 2 GiB, still above 12 GiB available, next-turn TTFT **1144/729/735/1161 ms**; at 4 GiB both B arms fall back to stock, **1141/1153/1148/1161 ms**. All eight canonical SAVEs and IDs match. Host faults do not yet explain the full engine-prefill difference; real-client grade gate remains open.
- **Reprofile/client:** in a separate traced third 64K+17 run, GPU/copy union **754→727 ms**, exposed off-device span **301→25 ms**, no change to dispatch count or registration there. On the real 16K OpenCode workload with 2 GiB proxy, both B arms drop below 12 GiB after warm-up, defer **zero** graded turns, and aggregate task time stays flat. Do not equate 2 GiB proxy alone with the same available memory in the shorter native fixture.
- **Real exposed headroom:** 16K OpenCode with a 1 GiB proxy, unchanged min982, BAAB all correct. Cumulative **101.62→100.03 s** mean; A-return alone slows **3.98→4.44 s**. Short return prefill **1.111–1.119→0.866–0.875 s**. Peak worker RSS rises **10,747→11,890 MiB** while host available floor and swap are about flat. Keep fallback and require exact-state, pressure and graded E2E gates on the actual release before enabling in service.
- **Scoped release deployed:** `322a08ec…`, 2 GiB proxy TTFT **1156→735 ms**, 4 GiB falls back in both enabled legs, equal IDs and complete SAVEs in all eight Phoenix legs; same-ELF billing and 128K C++ **8/8** correct, variable trajectories. With min982 in the candidate against the original D2 min1024, 16K OpenCode/1 GiB proxy total **109.24→99.85 s**; long return **4.06→4.49 s**. Both pairs correct and exposed. Only this flag and ELF changed at final rollout; [receipt and rollback](2026-12-03-native-agent-continuation.md#production-and-closure).

### H-phoenix-bf16-exact-controllers — store BF16-exact F32 weights at half the bytes

- **Verdict:** accepted opt-in (`STRATA_PHOENIX_BF16_EXACT=1`, 780M).
- **Conditions:** GSQ-RCO-IQ3_S; Radeon 780M, TheRock 7.13, production env, matched placement (2670/3072 experts).
- **Result:** **MICRO** all 24 `ffn_gate_inp` and 96 `loop_*_ctrl_*` F32 tensors have zero low 16 bits; leaf router 2304→128 **16.88→9.84 µs**, ctrl_down **15.34→9.36**, gain+forget **25.17→9.59** per stream, bitwise. **E2E** ABBA 4K p50 **50.30/50.41→48.47/48.41 ms**, 64K **66.00/66.27→64.42/64.35 ms**; equal IDs, top-8 probabilities and 4K SAVE bytes. Arena −67.5 MiB.
- **Why:** these GEMVs are small and memory-bound; F32 rows of 64 values were also poorly coalesced in `control_out`.
- **Revisit:** check exactness per file at load (done in code); `=2` gives the bytes to experts and can change placement and, with CPU experts, output bits. Other tensors: no further exact repacking above ~1%.
- **Evidence:** [decode-speed goal](2026-12-03-rdna3-decode-speed.md#checkpoint-history).

### H-phoenix-slot-request-locality — cold expert slots need streams, not more parallel loads

- **Verdict:** accepted as a diagnosis; no kernel shipped.
- **Conditions:** 780M, real expert bytes of one layer, eight random experts per launch, warmed clocks (sclk ramps ~1 s), device vs registered (UMA) memory.
- **Result:** **MICRO** IQ3_XXS gate/up stock **270/329 µs** (dev/map), load-only per row 197/236, streaming persistent reads **174/187**, L2-hot stock 194. Exact 4-rows-per-wave lane packing: hot 194→152 but cold 268–276 / map 357–449; full load hoist hot 180 but cold 357 / map 532; whole-row prefetch +23–38%; codebook in LDS ≤3%. IQ4_NL down stock 154/190 vs streaming **128/139**.
- **Why:** outstanding-request count and DRAM/TLB locality bound the cold kernels; 4K-page registered experts lose another 15–25%. ALU cuts only pay once loads stream.
- **Revisit:** persistent blocks over contiguous expert ranges with long b128 streams and the stock per-row lane order and XOR tree; validate on dev and mapped memory and at engine clocks (~2.37 GHz, power-limited).
- **Evidence:** [decode RECON](rdna3-decode-speed/recon.md#routed-expert-slots-what-limits-them).

### H-lookahead-kv — UMA decode has no KV delivery left to hide

- **Verdict:** rejected for resident W1 on gfx1103 (dense Q8 and K256).
- **Conditions:** Radeon 780M, GSQ-RCO-IQ3_S, production env, `2e03e4fe`; donor MiniMax-M4 two-layer index lookahead + MFlashKV (SSD/host → HBM).
- **Result:** **TRACE** V−2 → V window **~2.0 ms** at 4K and 64K (context-independent); dense global consumer 1866 µs/visit at 64K, K256 1174 µs with 0.36 ms/token selector on V's own query. **MICRO** L2 prefetch saves ≤3.8 µs and nothing after one MoE pair; a KV stream concurrent with real MoE hides ≤150 µs per two visits but has nowhere to land; a K256-shaped page gather already reads at 85.3 GB/s; translation or data prefetch on hipMalloc/VMM changes nothing. **EST** oracle ≤0.35% (L2) to 1.8% (impossible slack case) of a 64K token vs a 5% gate.
- **Why:** active KV already lives in GPU-visible DDR5 (VMM DEVICE); the only on-chip store that survives to V is a 2 MiB L2 that the window's ~125 MB of MoE traffic flushes.
- **Revisit:** a real slower tier (host-only or disk-backed active KV), a GPU with a large last-level cache, or cold RESTORE index rebuild. Do not count K256's fewer reads as lookahead.
- **Evidence:** [goal and measurements](2026-12-03-lookahead-kv.md).

### H-phoenix-dense-uniform-loads — dense MMVQ was VMEM-issue bound, not bandwidth bound

- **Verdict:** accepted opt-in (`STRATA_PHOENIX_KQ_UNIFORM=1`, 780M).
- **Conditions:** GSQ-RCO-IQ3_S, real tensors, Radeon 780M, TheRock 7.13; one-column decode products.
- **Result:** **MICRO** IQ4_XS 2304×3072 **85→51 µs**, Q4_K 61→56, Q5_K 68→65, Q5_K head ~4200→3940 µs; outputs bitwise equal. **E2E** 4K p50 **48.40/48.39→47.23/47.21 ms**; with the sign helpers 64K **63.98/64.08→62.85/62.73**, near-cap **92.76→91.48**; equal IDs, top-8 probabilities and 4K SAVE.
- **Why:** each lane re-loaded the row's shared scales and split 8-byte quant pairs into dword (IQ4_XS: byte/halfword) loads; a wave-uniform row lets the header come through the scalar cache once.
- **Revisit:** the head still reads at ~81 GB/s vs 91.6 for plain 16-byte row reads.
- **Evidence:** [decode-speed experiments](rdna3-decode-speed/experiments.md#dense-mmvq-l4).

### H-phoenix-slot-streaming — persistent LDS streaming is too shallow on the 780M

- **Verdict:** rejected for routed slots (down and gate/up) in the tested double-buffer form.
- **Conditions:** real expert bytes and routes, exact math from LDS, persistent block counts 12–288.
- **Result:** **MICRO** down 301–523 µs vs stock 153; IQ3_XXS 430–537 vs 273 (load-only also slower). Gate/up attribution: 255 µs exact copy, 230 without weight DRAM, ~200 L2-hot: ALU-bound. Full-rate sign helpers −2…−5% on three formats; THP-backed registration recovers gate/up's mapped penalty only.
- **Why:** one 10–14 KB group in flight per block against a ~4 µs loaded DRAM latency; short high-occupancy waves keep more bytes in flight.
- **Revisit:** deeper per-wave pipelines (several groups in registers) or a memory policy for mapped experts; do not repeat block-synchronous LDS double buffering.
- **Evidence:** [decode-speed experiments](rdna3-decode-speed/experiments.md#routed-expert-slots-l2l3).

### H-phoenix-spin-route — polling the router event is slower than sleeping on it

- **Verdict:** rejected. 4K ABBA p50 47.32/47.30 → 47.52/47.42 ms with `cudaEventQuery` spinning in `Engine::moe()`; equal IDs. A spinning core competes for the APU's ~30 W budget.
- **Evidence:** [decode-speed experiments](rdna3-decode-speed/experiments.md#host-round-trip-l6).

### H-phoenix-host-spin-power — host busy-waiting costs GPU throughput on the 780M

- **Verdict:** accepted as a constraint; no shipped change.
- **Conditions:** Radeon 780M / 7840HS, low-power profile (~30 W shared), production env, 4K W1.
- **Result:** **TRACE** host perf: ROCr `AsyncEventsLoop` 49% and `BusyWaitSignal` 17% of samples. **MICRO** IQ3_XXS slots 250/264/268/281 µs with 0/1/2/4 busy cores (sclk 2.30→1.59 GHz). **E2E** decode +0.4 ms per extra busy core; blocking sync +4–5 ms; `HSA_ENABLE_INTERRUPT=0` +0.75; `ROC_ACTIVE_WAIT_TIMEOUT=0` neutral; spin-polling the router +0.15.
- **Why:** the 48 router round trips need low-latency waits, and every spinning core takes power from the GPU.
- **Revisit:** remove the host from the per-visit loop (device routing) rather than changing how it waits.
- **Evidence:** [decode-speed experiments](rdna3-decode-speed/experiments.md#host-round-trip-and-host-power-l6).

### H-rocm102-phoenix — the ROCm 10.2 switch speeds 780M W1 decode through codegen
- **Verdict:** accepted and deployed on phoenix-nxm 2026-12-04 (10.2 + `BF16_EXACT` + `KQ_UNIFORM`, SHA `c95ed25b…`), rollback to 7.13 kept.
- **Conditions:** phoenix-nxm (7840HS / Radeon 780M, gfx1103), low-power profile, `8172af6e` built with TheRock 7.13.0a20260515 and ROCm 10.2.0 wheels (identical CMake flags), production env, Inkling GSQ-RCO-IQ3_S, Q8_0 KV, equal placement (10.2 needs `--vram-reserve-mib` 12 lower).
- **Result:** **E2E** same commit: W1 p50 4K 50.3→49.0, 8K 51.8→50.4, 64K 63.8→62.7 ms, IDs equal; 2×2 build side −1.22 ms, runtime stack −0.11. With the decode-speed flags the SDK adds only −0.09 ms (LLVM 24 overlaps the hand-shaped kernels; SLOTS2 no gain on 10.2). Candidate vs production worker: 4K −8.3%, 8K −8.0%, 64K −6.2%, near-cap −5.0%, decode J/token −7…−9%, canonical SAVE byte-identical, graded tasks 13/14 vs 11/14, real OpenCode −3.0%. Cold prefill of the candidate flat to 64K, **+1.77% at 128K** (10.2 build alone +1.38%), **+3.2% near cap** (one pair).
- **Why:** LLVM 24 shortens the quantized GEMVs (IQ4_XS/Q5_K SALU and `s_delay_alu`, IQ slot scheduling); the long-prefill cost points at far H2 attention (H-llvm24-h2-vopd), attribution incomplete.
- **Revisit:** diff per-kernel ISA and re-check each opt-in flag on every new SDK; keep `lib_dirs` and the ELF RUNPATH on one SDK.
- **Evidence:** [ROCm 10.2 goal](2026-12-04-rocm102-migration.md#qualification-r6-production-worker-vs-102-candidate).

### H-rocm102-runtime-spin — ROCr 1.21 stops spinning on wait-free chains; device routing stays small
- **Verdict:** premise changed, lever still shelved.
- **Conditions:** same host; leaves on both runtimes; private route-tape oracle build (flags on, 4K).
- **Result:** **MICRO** W1-shaped chain without host waits: ROCr thread 0.88→0.08 cores, PPT 20.0→16.6 W; event wake 16.6→11.9 µs; launch 2.4 µs both; wait modes inert; HIP Graphs still ≥ stream per kernel; host-NUMA VMM new but equal to device VMM. **E2E** replaying routes without the 48 waits: −0.39 ms (7.13, ROCr then spins 0.93 cores) vs **−0.60 ms** (10.2), IDs equal.
- **Why:** the 10.2 runtime no longer burns a core on a long chain, but the round trips themselves are only ~1.3% of a 4K token.
- **Revisit:** device routing only with top-8 fused into an existing launch and no extra indirection.
- **Evidence:** [ROCm 10.2 goal, P1/P5 and oracle](2026-12-04-rocm102-migration.md#checkpoint-history).

### H-llvm24-h2-vopd — LLVM 24 loses dual-issue in prefill flash attention
- **Verdict:** regression accepted; source and scheduler fixes rejected.
- **Conditions:** `flash_h2_kernel` (Q8 K/V, packed halves) on gfx1103, clang 23 (7.13) vs clang 24 (10.2).
- **Result:** **MICRO** flash H2 +1.6…+2.4% (window 8K, full 4K/32K × 512), decode attention flat. ISA 8631→8840 instructions, VOPD 547→467. Exact packed-f16 K/V staging: VOPD 467→473, no fix. Per-TU `max-ilp`: 2× slower (both compilers); `max-memory-clause`: no gain.
- **Why:** the scheduler pairs fewer `v_dot2acc`/`fmac` ops into VOPD; under the low-power cap the extra issue time shows as long-prefill time.
- **Revisit:** with a newer LLVM, or a hand-paired dot loop if long cold prefill becomes the priority.
- **Evidence:** [long-prefill regression](2026-12-04-rocm102-migration.md#long-prefill-regression-far-h2-attention-under-llvm-24).

### H-phoenix-unmap-wait — the 780M VRAM wait after an expert-cache shrink always timed out
- **Verdict:** accepted; opt-in `STRATA_PHOENIX_UNMAP_BASE=1` (not deployed: rare in serving).
- **Conditions:** phoenix-nxm, ROCm 7.13 and 10.2, Inkling UMA lifecycle, `shrink_cache()` → `vmm_unmap()` on KV growth.
- **Result:** **MICRO** `hipMemGetInfo` shows unmapped/released VMM pages as free at once; the post-unmap target was not reached within 300 ms, a pre-unmap one at the first check. **TRACE** decode-entry growth at 4K: shrink 120 ms (107 ms polling); real OpenCode task 128.8 → 19–20 ms with the flag. **E2E** 4K IDs and placement equal on the same ELF; client ABBA all passed. Production log: three shrink refreshes after load (lower bound).
- **Why:** the wait was written for discrete cards whose accounting lags 2–5 ms; on the UMA APU the baseline already contained the returned bytes.
- **Revisit:** deploy with the next qualified release; external VRAM activity can end the wait at a different time.
- **Evidence:** [memory-lifecycle goal](2026-12-04-phoenix-memory-lifecycle.md#h1-results).

### H-phoenix-thp-tier — huge pages remove the mapped-expert penalty, but a THP copy tier does not pay here
- **Verdict:** rejected for now (RECON only, no tier built).
- **Conditions:** phoenix-nxm, ROCm 10.2 production configuration, THP `madvise`/`madvise`, GGUF on Btrfs `compress=zstd`, tests ≤64K.
- **Result:** **MICRO** real expert bytes: file 4K = anonymous 4K (+2…14% vs device), host memory verified fully huge = device. **TRACE** 13–18% of picks mapped, reuse distance p50 1 token, 128/256-expert tier covers 65–83% / 78–98%. **E2E** all-mapped THP oracle −0.33 ms (4K) / −0.53 ms (64K) with only 0–65% of the arenas huge; decode-entry copy 1.6–2.2 s at 64K; IDs equal. File mapping: `MADV_COLLAPSE` EINVAL, `FilePmdMapped` 0.
- **Why:** a ~1.5% decode ceiling against 0.4–0.8 GiB pinned RAM, copy cost (0.24 ms/MiB huge, 1–2 ms/MiB not) and a huge-page supply the kernel did not reliably grant.
- **Revisit:** boot-time hugetlbfs reserve, read-only file THP / large page-cache folios for the GGUF, or a much larger mapped share; a small early-allocated tier was not built and is not ruled out.
- **Evidence:** [memory-lifecycle goal](2026-12-04-phoenix-memory-lifecycle.md#h2-results).

### H-PHOENIX-NATIVE-QWEN4-UMA — partial (gfx1103)

- **780M production profile:** opt in to both W2 Q5 GDN pair and LDS gate/up→Q8. Cold HTTP, 32,720 fresh inputs, 512 counting outputs, switches off/on/on/off: **34.8/37.9/37.8/34.8 TG**. Long restored English on/off/off/on: **34.50/31.99/31.57/34.68**, same 2,649 IDs each. Live cutover **35.2 TG / 285.0 PP**, not 37.9. [Binary, rollback and matched profile](H-qwen4-uma-decode-roofline-gfx1103/README.md#wave-2-separate-the-first-launch-from-the-steady-verifier).

- **Wave 2, fresh 32K counting traces:** on the 780M, a 1.46 s difference in total decode between the deployed and main ELFs coincided with a **61 vs 1,532 ms host kernel launch during W1 graph capture**, not a slower verifier: steady rounds were **58.267 vs 58.372 ms**, same generated IDs. Compare time *inside capture* independently of replay before using short cold samples to decide a kernel default. The 1.70 ms recurrent commit overlaps NextN; do not add their inclusive dispatch durations. [Trace and 512-token controls](H-qwen4-uma-decode-roofline-gfx1103/README.md#wave-2-separate-the-first-launch-from-the-steady-verifier).

- **MICRO:** On the 7840HS/780M, eight physical CPU readers and the GPU read separate 256 MiB coherent buffers at **48.03 / 86.29 GB/s isolated**, **71.46 GB/s total simultaneous**. Use measured shared throughput when pricing mixed placement, not the sum of the isolated rates. These are checksum-verified logical bytes, not DRAM counters.
- **E2E:** For original Qwen4 UD-IQ3_S, 200K Q4_0 and native W2, a 16K ranked draft head preserved target IDs on English and Russian at ~32K, but Russian acceptance fell **51/76 → 25/101** and 128-token decode slowed **6.49 → 8.20 s**. Do not select a global draft vocabulary using an English counting tape alone. [Runs and conditions](H-qwen4-uma-decode-roofline-gfx1103/README.md).
- **Production E2E, 780M:** Original Qwen4 UD-IQ3_S direct file-backed GPU roles removed the per-layer CPU join. Live 32K HTTP with English native W2 shortlist, 4096-row prefill and DPP8 reached **32.1 decode / 284.3 prefill tok/s** vs initial **21.4 / 243.6**. For the placement-only comparison on the same ELF, full draft head and static 256 budget, counting decode **21.84 → 30.59/30.63** with 96 identical IDs. CPU/GPU placement is not bit-equivalent on arbitrary prose; packed GPU vs original mapped GPU outputs are. [Cutover, scope and tradeoffs](H-qwen4-uma-decode-roofline-gfx1103/README.md#production-cutover-original-gguf-on-the-gpu).

- **Mapped Qwen4 role MMQ on Phoenix (accepted):** on the pinned original-GGUF INT8 path, use registered role spans without staging weights. At 32,680 mixed and 65,280 code tokens, 79,624 / 159,248 streamed expert blobs became zero and all 768 free IDs, full checked logits and save payloads matched. Matched 32K ABBA PP 93.610 → 86.907 s. Fresh batched appends, denied registration and image fallback passed. Not the approximate WMMA production profile. [Conditions](H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#mapped-q8_1-mmq-with-matched-verifier-placement).

### H-qwen4-native-turn-frontier — keep exact state below a rewritten tail

- **Conditions:** one GPU, Qwen4 native MTP W2, ROCm 10.2, current model on each host. No repeated copy of historical
  K/V. Fixed-placement witness crossed a sparse-pool completion: target/NextN live state and all eight emitted IDs
  matched a same-frontier RESTORE on RX 6700 XT and Radeon 780M. A cancelled 12,288-ID prefill reused 8,192 on retry.
- **Production-shaped tape:** 99/99 warm continuations after the first request on both GPUs (65.7K / 32.9K starting
  depth), at most 81 fresh IDs. On RX 6700 XT, the matched edited 65,779-ID turn reached first ID in 62.27 → 0.384 s,
  all 16 IDs equal across the two matched turns. This is not a multi-session or post-compaction result.
- **Decision:** deployed `82c46a25` with `--native-turn-cache` on both hosts. [Conditions, receipts and rollback](2026-12-06-qwen4-long-horizon.md#long-replay-and-rollout).

### H-qwen4-uma-long-decode-gfx1103 — exact long-context QSA selector & decode attention on 780M

- **Conditions:** Radeon 780M (`gfx1103`, Ryzen 7 7840HS, UMA DDR5, ROCm 10.2, `low-power`), original UD-IQ3_S,
  native W2, physical 200K Q4_0 KV, mapped GGUF roles, T4096 exact prefill, direct SSD external Q8_0 Engram
  (`--ple-gguf .../Qwen4-35B-A3B-ngram-Q8_0.gguf`). Same-day baseline (`50566505`): 32K PP 495.9, `explain` (63/63)
  41.62 / 40.57 / 38.66 / 36.99 TG at 32K/64K/128K/196K (W2 window `48.05 → 54.06 ms`, `+6.01 ms`).
- **P0 exact register-resident scorer (`STRATA_PHOENIX_QSA_QREG=1`, accepted `9f6ad273`):** `block_scores_phoenix_qreg_kernel<NQ>`
  eliminates query re-loads while matching `block_scores_multi_kernel`'s LLVM 24 FP32 contraction bit-for-bit.
  E2E 4K–196K sweep: 196K `explain` **36.99 → 38.92 TG** (`−2.64 ms/win`, −34.5% depth growth), 0/9,216 ABBA diffs
  and 0/1,280 sweep diffs.
- **P0/P2 rejected (`STRATA_PHOENIX_TOPK_REG66=1`):** regressed 128K/196K live E2E by **+0.31/+0.34 ms/win** despite
  isolated leaf wins. Mechanism: LLVM 24 compiles `block_topk_reg_kernel<66>` with **680 B/thread private-segment
  scratch spills** (~1.4 MB/layer), evicting live L2 inside the 40-layer model. Removed from `main`.
- **P1 bound-certified `Q8_4x32` compressed indexer (`STRATA_PHOENIX_QSA_Q8_BOUND=1`, accepted `fd5ff579`):**
  derived GPU-only `144 B/block` INT8 proxy (four 32-dim sub-vectors + FP32 scales) with strict RN/FTZ/DAZ error
  certificate (`v_sqrt_f32_e32` FP32 norm upper bound + exact FP32 fallback on non-finite/overflow/`CAP=4096`),
  fused sample-select → 2-stage scan-collect → exact FP32 rescore → parallel descending radix refine (`0` scratch spills).
  Subsumes P2 for all decode depths `> 2,051`. Canonical FP32 `idx_pooled` and SAVE remain byte-identical.
  E2E 4K–196K sweep: 196K `explain` **38.92 → 40.54 TG** (+3.55 TG vs baseline; 32K→196K window growth cut −69.1% to
  `+1.86 ms`), 196K `code` **42.41 TG**, 196K `agentops` **36.40 TG**; 0/4,608 ABBA diffs, 0/1,280 sweep diffs,
  0/18 production GPU regression failures (`p1_regress`). Rejected compressed formats on real-capture leaf: `Q4_4x32`,
  `INT8_1s`, and `SDOT4` (looser error bounds expanded candidate lists and slowed rescore).
- **P3-B exact z-fastest `X1` Q4_0 decode attention (`STRATA_PHOENIX_ATTN_DECODE=1`, accepted `6e91abd5`):**
  `attn_chunk_decode_x1_kernel` (64 threads, 1 chunk/CTA, 2,560 B LDS, `0` spills) reuses `x8::score_all<0>` (`9 × uint4`
  K loads, scalar-cache Q broadcast), dispatches `z`-fastest `(n_q, n_head_kv, n_chunks)` so W2 sibling queries share
  ~94% overlapping KV lines while hot in L2, and uses exact FP16-perm + `__fmaf_rn(..., -0.0f)` V dequant with 64-bit
  row indexing. Bit-identical to `attn_chunk_kernel<2, *, true>` (0/204,800 words in `p3b_parity` vs both `LANECELL=1`
  and `LANECELL=0`, incl. HIP graph, masked NaN row 0, ±0/subnormal scales). E2E 4K–196K sweep: **4K 38.50**,
  **32K 42.81** (PP **503.6**), **64K 42.23**, **128K 41.63** (exceeds original 32K baseline `41.62`), **196K 41.11 TG**
  (+4.11 TG vs baseline; 196K `code` **43.08**, `agentops` **36.84 TG**; 0/6,144 ABBA diffs, 0/1,280 sweep diffs,
  100% byte-identical SAVE/RESTORE/STOP). Rejected P3-B sub-variants: fused ticket merge `X1m` (`180.9` vs `113.5 µs`,
  atomic contention + single-CU merge) and `sched_barrier` inside `score_all<0>` (`248 B/thread` spills).
- **P3-A & P3-C rejected on `gfx1103`:**
  - `STRATA_NEXTN_GRAPH=1` (NextN HIP graph + device `ExpertPlan`): 0.00 ms steady-state speedup (`2.02/2.19 ms`
    both eager and captured) plus recapture spikes on `DraftVocabulary` growth; `rocprofv3`'s `0.88 ms` eager gaps on
    `stream=2` were profiler launch-interception overhead, not unprofiled CPU stalls. Reverted from `main`.
  - RDNA2 trunk fusion flags (`STRATA_ROUTE_DOORBELL` + `STRATA_FUSE_HITS` + `STRATA_FUSE_WAIT` ± `HEAD_MIX_MULTI` /
    `ONE_TOKEN_COMMIT`): −0.04 to −0.24 TG at 196K on `gfx1103`. Do not enable on Phoenix.
- **Remaining roofline (`rocprofv3`, Cutover 3 `6e91abd5`, 196K):** `48.35 ms` busy / `49.12 ms` wall (98.4% GPU busy);
  86.1% is DDR5 weight/state streaming (`Dense_GEMV` 40.0%, `MoE_all` 26.5%, `GDN_all` 19.6%), `QSA_select_P1` 4.6%
  (`2.25 ms`), `QSA_attn_X1` 1.8% (`0.86 ms`), `Engram_NVMe_wait` 1.5% (`0.72 ms`).
- **Evidence & live cutover:** [Goal report and Cutover 3 receipt](H-qwen4-uma-long-decode-gfx1103/README.md).

## Phoenix Qwen4 AgentOps Performance (`gfx1103`, Dec 2026)

Hardware/baseline: `phoenix-nxm` (Ryzen 7 7840HS / Radeon 780M `gfx1103`, 27 GiB RAM / 4 GiB carve-out, Btrfs, ROCm 10.2, `low-power`), original split `UD-IQ3_S`, external `Q8_0` Engram, native W2, 200K physical `Q4_0` KV, `STRATA_QWEN4_GGUF_GPU_MIB=14900`, baseline `6e91abd5` (`4650af2b`).

- **196K repeated `RESTORE` livelock root cause & 16 MiB streaming disk `RESTORE` (accepted):**
  Non-streaming `session_file_read` materialized `1.58 GiB` of K/V into pageable `RssAnon` on top of `14.95 GiB` of HIP-registered GGUF `RssFile`, triggering Linux direct reclaim (`allocstall_movable=206`, `pgscan_kswapd=493,331`) and KFD MMU-notifier queue livelock (`61.2 s` read + hang in `SWAIT transfer 437`). Two-pass 16 MiB `O_DIRECT` streaming `RESTORE` (`session_file_read_streaming`, in-buffer `seek_aligned`, Pass-2 per-span digest verification, `STRATA_SESSION_STREAM_RESTORE=0` escape hatch) eliminates the livelock (`196K` × 3 restores at **`2,551 / 2,539 / 2,534 ms`**) and is faster with **−246 MiB** lower peak RAM at 32K (`618.2` vs `656.4 ms`, `VmHWM +103.6` vs `+353.6 MiB`, 64/64 exact IDs).
- **P0 bounded in-memory native session park (`NativeParkCache`, opt-in `STRATA_NATIVE_PARK_MIB`, accepted):**
  Replaces full-arena `qsa_state_zero()` eviction on unrelated auxiliary requests / session switches with COW prefix backup (`7,744 B/cell` page-aligned K/V + `idx_pooled`, hard `ConversationBuffer::allocation_peak` budget, safe UMA headroom `MemAvailable - registered_file_bytes >= min_free_bytes`, full-RAM LRU slots, 1-slot pre-faulted `recycled_ckpt_` pool). Cuts 32K aux-return TTFT from **`65.6 s` cold / `5.18 s` disk park → `377.8 ms`** (`17.35 ms` tail unpark; 64/64 exact IDs, byte-identical 322 MB `SAVE` SHA-256), 196K aux-return unpark to **`18.4–20.5 ms`** (TTFT `343–540 ms`, 64/64 exact IDs), repeat park to **`11.0 ms`** via checkpoint recycling, and preserves exact IDs + byte-identical `SAVE` SHA-256 across turn-rewind after aux, `STOP` mid-aux, and multi-session `A↔B↔Title↔A↔B`.
- **196K short-append phase profile (`T=8/32/128`):** revealed `qsa select` consumes `23 ms` (13.7%) at `T=8`, `32 ms` (11.7%) at `T=32`, and **`125 ms` (22.7%)** at `T=128` because prefill reads FP32 `idx_pooled` instead of `Q8_4x32`.
- **P1 exact short-append acceleration (`q8_narrow_row_kernel`, `qsa_select_phoenix_q8_bound_batch`, `mmq_narrow_r_kernel<1/2/4>`, accepted on `gfx1103`):**
  Three zero-spill exact kernels promoted to default Phoenix `gfx1103` dispatch (each with `=0` escape hatch): (1) scalar-broadcast `q8_narrow_row_kernel` (`T <= 256`, `62 VGPRs`) replacing 1-CTA `q8_narrow_kernel<4>` (−7.2 to −11.1 ms across all `T=2..256`); (2) batched bound-certified `Q8_4x32` prefill selector (`active_blocks >= 16384` = 64K+, reusing unused upper rows of `m.sel_scores`, FP32 `G=4` bounds, `106 VGPRs`, zero extra VRAM); (3) direct-register narrow-`r` routed MMQ (`RMAX in {1,2,4}`, `IQ3_S/IQ3_XXS/IQ4_XS/Q4_K`, `44–62 VGPRs`) eliminating `J=16` WMMA padding waste for the `53–86%` of active experts with `r <= 4` rows. Combined default-env wins (`qual-p1` + `qual-p1-def3`, guard `[]`, 100% exact 16/16 IDs at every `T`, byte-identical 32K `T=32` `SAVE` SHA-256 `b4bee2e2232af0d5`): **32K** `T=2..256` **−12.7 to −26.1 ms** (`T=16` `179.8→159.5`, `T=32` `241.6→219.9`, `T=64` `332.7→306.6 ms`); **196K** `T=2..256` **−13.8 to −94.4 ms** (`T=8` `159.0→129.4`, `T=16` `222.8→172.1` / `1.29×`, `T=128` `594.4→551.2`, `T=256` `984.9→890.5 ms` / TTFT `−104.5 ms`); **cold 8K `T4096` PP** `15,766.3 → 15,312.0 ms` (`520.1 → 535.5 tok/s`, **+3.0%**).
- **Closed P1 short-append hypotheses (rejected / removed):** `mmq_narrow_r_kernel<..., 8>` (`85 VGPRs`, lost to `RMAX=4` at every `T=2..256` and cold 8K because WMMA `J=16` wins at `r=5..8`); `q8_small_t_kernel` (scalar `sudot4` lost `+6..+81 ms` vs WMMA `Q8_0` on `hc_down` `N=256`); `q8_narrow_small_t_kernel` (8-lanes/row shuffles lost `+8..9 ms` at `T=32..64`); `STRATA_PHOENIX_ATTN_PREFILL_X1` (flat/slower vs `X8=1m` at `T=2..16`); `p1_scan_collect_i8_kernel<4/8>` (`+33..+502 ms` at 196K `T=32..256` from 166 VGPR spills/occupancy + looser INT8-Q error bounds forcing `P1_CAP` fallback).
- **P2-A incremental `DraftVocabulary` & indexed overflow MMVQ (`native_nextn.cpp`, `native_mmvq_indexed`, `argmax_rows_global_id`, accepted):**
  Gathers the `40,525`-row immutable base vocabulary once at load, uses prefix-aware `O(|delta|)` incremental delta gather with exact `(score, -global_id)` tie-breaking (`argmax_rows_global_id`), and replaces the `48,717`-row full-head cliff with `native_mmvq_indexed` up to `160,000` rows (zero extra weight VRAM). Preserves 100% exact target IDs and exact draft `accept/offer` (`515/515` argmax + `584/584` bitwise MMVQ checks on RX 6700 XT, `@general` PASS); cuts 50,025-row overflow decode from `3,549.7 ms` (`36.06 TG`) → **`3,309.4 ms` (`38.68 TG`, +7.3%)** on `gfx1103` (`bench-p2a-run2`, guard `[]`). Opt-in `STRATA_NEXTN_HEAD_QUANT=q4_k` on immutable base rows saves `−18.3 MiB` VRAM and gains `+0.13 to +1.16 TG` on 196K `explain`/`code`/`ru` (`−0.48 ms/window` at equal `60/66` Russian acceptance).
- **Cutover 3 (P2-A deployed, `8d9e90d3`):** ELF `072799bf…` matches Cutover 2 in IDs, draft counts and `SAVE` SHA-256 in a prod/P2-A/P2-A/prod series; TG unchanged without overflow; live smoke passed. [Receipt](H-qwen4-uma-agentops-gfx1103/README.md#cycle-3-p2-a--incremental-draftvocabulary-indexed-overflow-mmvq--lower-bit-immutable-base-head).
- **P2-B/C wider native windows (rejected on real AgentOps, E2E + TRACE):** on 6 real OpenCode edit/write turns (34–61K), native W2 accepts 90–99% of drafts; suffix W4 is neutral (pooled 42.38 → 42.28 TG), NextN self-chain W3/W4 loses 5–16% / 25–27% because the second chained draft survives only 44–59%. Round cost W2/W3/W4 45.9/66.7/80.8 ms; even with oracle drafts 43.6/46.3/52.0 TG at 32K. W3/W4 fall back from the W2-only gate/up, Q5_K-pair and saved-delta GDN kernels (47.8 → 80.0 kernel ms per round), but W2-grade W3 kernels would gain at most a few percent at the measured yield. Revisit only with a stronger multi-token drafter. [Fixtures, traces, profile](H-qwen4-uma-agentops-gfx1103/README.md#cycle-4-p2-bc--wider-native-verify-windows-closed-not-promoted).
- **Cutover 4: QSA prefill select grid order (accepted, deployed `b5a44102`, E2E):** both prefill block scorers (`p1_scan_collect_batch_kernel` at 64K+, `block_scores_phoenix_grouped_kernel` below) now use query tiles as the fast grid index, so L2 shares each key chunk. Arithmetic and outputs are unchanged. QSA select 196K T=2048 1,573 → 1,429 ms, 32K T=2048 362 → 250; prefill wall at 196K −3.0%; identical IDs and `SAVE` SHA-256. At 196K, select is still about 26% of medium appends; the remaining scan cost is issue-bound, not DRAM. [Profile and receipts](H-qwen4-uma-agentops-gfx1103/README.md#cycle-5-p3--re-profile-of-the-deployed-elf-and-cutover-4).
- **Evidence:** [Goal report](H-qwen4-uma-agentops-gfx1103/README.md).

### H-phoenix-native-prefill-k123 — direct FP16 WMMA is useful; sparse union is not a causal recipe

- **Verdict:** K1 and K3 positive screening, not qualified; U4 rejected in its tested form.
- **Conditions:** `gfx1103`, ROCm 10.2, low-power, split UD-IQ3_S, W2, Q4_0 200K, Q8_0 Engram.
  Candidate `c14126d9`, fixed K1 + U4 in K3 ABBA; no claim against the deployed C7 ELF in that series.
- **Result:** **MICRO/E2E** K3 real-weight ragged leaf <0.07% relative RMS (FP64 oracle), retile
  bit-identical; 5,889 fresh **643.7 → 683.7 PP** with equal IDs; 4,096 fresh **621.0 → 657.0 PP**
  with first cross-policy mismatch at ID 48. U4 loses to U1 at 32K/T2048 (534.5 vs 544.6 PP).
  Its 64-cell union partitions can change a query's FP16 probabilities using later queries' selections;
  correct membership alone does not ensure causal independence. Do not promote that implementation.
- **Follow-up:** **E2E** deployed C7 vs R1 (K1+U1+K3) improves 32K/T2048
  **492.3 → 606.7 PP** and 196K/T4096 **473.9 → 577.3 PP**. A same-policy R1 state hash
  differs at 32K/T2048; a retained rerun reproduces both hashes and localizes the whole
  payload delta to one unconsumed K/V cell (both heads, all target layers and draft). All
  committed state matches; separate lifecycle checks still needed. The earlier immutable
  candidate's live dev quality was **7/24** vs **8/24** C7.
  **R2 follow-up:** the R1 saves resume through the dirty padding slot with equal IDs and
  resulting SAVE. The mixed-only canonical writer passes 8,551 snapshot assertions on gfx1103.
  High-effort dev gives **10/24 each**, one gain and one loss, all eight tool cases pass;
  both arms truncate eight coding and four reasoning cases at the original caps. Scope this
  to a budget-limited dev comparison. Neither the dev tasks nor paired PP establishes release readiness.
  R2 actual ABBA: 32K/T2048 **487.3 → 599.9 PP**, 196K/T4096 **470.2 → 570.7 PP**;
  all 977 repeated IDs per policy and four full SAVE pairs match, including the R1 failure
  fixture. 4K/T16 and 32K/T32 have R2 timing spikes, and C7 has a 32K sampled T512 spike;
  keep paired arms and resolve these separately. The separate clean lifecycle guard passed
  after correcting the harness env: implicit-on buffered vs explicit-on streamed restore,
  C7 exact-off byte parity, incompatible SAVE rejection, greedy/sampled STOP/retry and
  unpark at 196K, and two STOP-during-prefill shapes with full retry SAVE parity at 32K.
  This verifies the tested boundaries, not arbitrary replanning or task quality.
- **Revisit:** use U1 or share K/V traffic without altering each query's causal reduction boundaries.
  Qualify K1/K3 on live tasks, own-policy long prefixes, short tool appends and adverse input ranges.
- **Evidence:** [Campaign and receipts](H-qwen4-uma-agentops-gfx1103/README.md#k1k3-screening-and-independent-review).

### H-phoenix-native-wmma-roof — FP32 sums; no generic barrier or INT4 win

- **Verdict:** measured roof; reject the tested LDS-only and split-INT4 dataflows as priorities.
- **Conditions:** Radeon 780M `gfx1103`, low-power, ROCm 10.2; real Q5_K/Q6_K dense and Q4_K
  routed-down weights, K3 H for the INT4 probe; register roof timed separately.
- **Result:** **MICRO** register FP16→FP32 16.115 TFLOPS, BF16→FP32 15.565, FP16→FP16 14.919;
  IU8 15.616 TOPS, IU4 29.005 TOPS. K1 single→ping-pong LDS / 4→8 waves did not systematically
  improve T2048 across eight variants (462,622,720 comparisons, zero differences). T257 BN64
  does help deep-K GDN out **0.8798 → 0.8144 ms** and QSA out **0.9976 → 0.8613 ms**.
  Routed W4A8 split IU4 **0.3981 ms** vs IU8 **0.3864 ms**, bit-identical including quantization;
  direct W4A4 **0.3849 ms** with 14.05% relative RMS vs FP16. Compute roof is not operator throughput.
- **Revisit:** narrow/ragged tiles with numerical parity, BF16 where range matters, or new INT4
  packing/affine amortization. Do not repeat the LDS barrier sweep or switch to FP16 sums for speed.
- **Evidence:** laptop `rdna3-native-recon-ZGSFmqvI/REVIEW.md`, `peak.s`, `*-guard/command.log`.

### H-phoenix-certified-qsa-lm-cutovers — exact C5–C7 control

- **Verdict:** deployed. Certified QSA scan + layout shortcuts improved 196K/T2048 steady prefill
  from roughly 389 to 467 PP. Certified Q3_LM64 target screening improved 196K AgentOps Edit
  41.98 → 44.19 TG and left sampled decode unchanged; keeps the exact Q6_K argmax contract.
- **Conditions/evidence:** [C5–C7 guarded ABBA, lifecycle and live receipts](H-qwen4-uma-agentops-gfx1103/README.md#cutovers-57--deployed-exact-reference).

### H-phoenix-effective-prefill-admission — a requested flag is not an execution identity

- **Verdict:** R2 qualification remains scoped to the pinned configuration; source audit
  identifies broader admission gaps. R4 fences them off; pinned state checks passed.
- **Result:** a prefill CPU future vetoes K3 despite boot admission, and its automatic share
  depends on timing. Message cuts can change batched versus verifier routing for the same
  text and short-read limit. Presence-based GDN diagnostic switches may bypass quad2c;
  the `NOY` consumer pack has different signed-zero semantics. Keep the CPU verifier
  fallback, but do not admit CPU **prefill** share or non-mapped prompt workers under the
  mixed recipe. The legacy message and role cuts are inert on the admitted native MTP
  worker: it disables `o.prompt_cache` after capturing the native prefix option.
  Check actual dispatch before treating a requested setting as a different policy.
- **Evidence:** [Effective policy review after R2](H-qwen4-uma-agentops-gfx1103/README.md#effective-policy-review-after-r2).

### H-phoenix-quad2c-vopd — scheduling and lower-cost lane exchange improve resident GDN

- **Verdict:** positive guarded leaf for `vopd_perm`; native-stack and deployed-C7-schedule
  trials have different outcomes. Reject `clause_stagger`
  under the same compiler and geometry.
- **Conditions:** `gfx1103`, ROCm 10.2/clang 24, q4_lite Wave32, default register-resident quad2c
  (not the older scalar recurrence), nonzero FP32 state and synthetic inputs.
- **Result:** **MICRO** 0 → 11 K-dot dual FMAC pairs, 224 → 204 VGPRs, no scratch. Replace six
  LDS bpermutes and drop two identity ones; **4.254 → 3.825 ms** at T1025 and
  **11.532 → 10.478 ms** at T4097. Bitwise state, raw and norm FP32/FP16, signed zero, canaries
  incl. split windows. `max-ilp` alone ~4.5% paired gain. `max-memory-clause` + stagger loses
  at both lengths (despite 183 VGPRs); occupancy estimates alone are not useful dispatch rules.
- **E2E (separate deployed-C7 control):** 196K/+4096 recurrence 464/451 → 423/424 ms;
  total PP time 8603/8565 → 8543/8594 ms. No consistent long-append wall win. All eleven
  jobs match IDs/W2/finish but the prefix-building B worker differs in two 32K output SAVE
  payloads from the fresh B and both A workers. Retained replay found only the first
  **unconsumed** Q4 cell (35055 / 37103) and checksum changed. Fresh C7 and fresh B
  payloads agree. This is not a committed-state regression or a long wall win; keep C7. See
  [C7 schedule-only ABBA](H-qwen4-uma-agentops-gfx1103/README.md#c7-with-only-the-vopd-schedule-repeat-save-gate-failed).
- **Revisit:** keep the scheduler local to the recurrence TU; do not extend leaf timing to
  unrelated kernels, wall PP or a SAVE compatibility guarantee.
- **Evidence:** [Live dev and native leaves](H-qwen4-uma-agentops-gfx1103/README.md#live-dev-and-native-leaves-december-10-follow-up).

### H-phoenix-gdn-projection-consumer — fuse causal conv, leave Z on a plain epilogue

- **Verdict:** positive guarded leaf for a conv/L2 consumer; no reliable paid win for prepacking.
- **Conditions:** `gfx1103`, ROCm 10.2, low-power, original split layer-0 Q5_K QKV/Z, K1 WMMA,
  synthetic FP16 X with nonzero history, standalone conv/L2 baseline.
- **Result:** **MICRO** projection+conv+L2 **16.28 → 13.99 ms** (T2048) and
  **32.83 → 28.01 ms** (T4096); short/ragged and history bitwise after fixing FMA order,
  with only six boundary rows/tile stored as raw. Q5_K K32 prepack paid **16.36/16.42 ms**
  vs **18.78/13.52 ms** direct at T2048, no stable gain against the warmed control.
- **Revisit:** integrate the fused consumer, charge real input production, history and
  recurrence. Do not add a per-use 27 MiB pack pass unless a new layout pays even when
  direct K1 is fully warm.
- **Evidence:** [Guarded frontier and projection leaves](H-qwen4-uma-agentops-gfx1103/README.md#r1-saved-frontier-diagnosis-and-combined-projection-leaves).

### H-phoenix-fused-projection-admission — a chunk length is not a tensor stride

- **Verdict:** corrected in the isolated stack. The first R3 ABBA did not exercise its
  candidate and does not qualify fused arithmetic or timing.
- **Result:** both arms streamed the ordinary path even with correct effective bulk T and
  distinct keys. The local chunk `C` shadowed width 8192 in the shape and seam-capacity
  guard. Using the compiled channel count restored dispatch. Fusion-only cold 4096
  moved **637.5 → 652.8 PP**; the later paid long matrix required all four kernel
  witnesses and is recorded under H-phoenix-native-dense-stack.
- **Evidence:** [R3 no-op](H-qwen4-uma-agentops-gfx1103/README.md#integrated-projection-dispatch-check--first-run-was-a-no-op),
  [corrected cold screen](H-qwen4-uma-agentops-gfx1103/README.md#combined-projection-integration--cold-screen-not-long-qualification).

### H-phoenix-dense-register-superblock — pay once to load original bit planes

- **Verdict:** positive guarded leaves for large K1 Q5_K and two Q6_K shapes, not a cutover.
- **Conditions:** gfx1103/ROCm 10.2, low-power, original split UD-IQ3_S, seeded FP16 X,
  K1 FP16 operands/FP32 accumulation, same-ELF HIP-event ABBA and BAAB.
- **Result:** same-bit Q5_K QKV/Z **13.762→12.523 / 27.516→25.146 ms** at T2048/T4096;
  Q6_K Q **9.379→8.601 / 19.017→17.507**, QSA out **5.548→5.201 / 11.099→10.402 ms**.
  Q6_K Q loses at T128/257, QSA out not a stable short win. No global repack or extra
  launch. Follow-up original Q5_K GDN out K4096/N2048: S128 **4.468→4.206 /
  9.463→9.089 ms** at T2048/T4096, BN64 slower there. At T257 A128→S64
  **0.788→0.684 ms**. Same bits across all widths. Integrate and price whole
  appends before selecting dispatch.
- **Evidence:** [Paid dense leaves](H-qwen4-uma-agentops-gfx1103/README.md#paid-register-held-dense-leaves-and-a-real-tool-return-miss).

### H-phoenix-tool-replay-budget-wrap — a real high-effort call can lose all prefix reuse

- **Verdict:** accepted for opt-in tool replay; frontend cutover `e5109b54`, C7 engine unchanged.
- **Result:** real 196K tool reply began a fresh 197K reread and censored the 130 s
  attempt, although the common live prefix was 197,488. The 512-token answer-room wrap
  uses two native GENs, so the existing single-GEN replay has no receipt. The prior
  first divergent ID is before the saved mark; a count-only resume would be invalid.
  Separately, sibling requests can clobber the one live mark: parked counts are not
  evidence of an exact matching parent. Distinguish repaired exact appends, restored-parent
  diagnostic latency and natural cache-miss TTCC.
- **Fix:** accept only an actually wrapped, exact cumulative native GEN tape, with original
  continuity guards and no text stop, recovery or uncheckpointed state. Matched dev probe
  restored reuse of 197,521 cells: +34 fresh / 275 ms, correct at 18.08 s. Prior test timed
  out at 130 s; this is one case, not a production TTCC distribution.
- **Evidence:** [Frontend receipt](H-qwen4-uma-agentops-gfx1103/README.md#fixed-tool-replay-production-c7-engine-unchanged).

A replay receipt must also still be current **under the generation FIFO**.
The old frontend could select it before queuing and send a stale 238-ID tape
instead of the canonical 216-ID prompt after an intervening DONE. Commit
`2a1468a6` fixes that scheduling gap and covers disconnect and late context
refusal in deterministic HTTP tests. Deployed on December 11, with the original C7 ELF,
200K health, text/vision/tools smoke and a restart check. No wrong-state native reuse was observed.

### H-phoenix-native-routed-shape-split — real counts support distinct short and bulk dataflows

- **Verdict:** favorable BN16 leaf for short batched prefill; raster reorder near neutral.
  Initial wide resident weight decode is positive on the real layer-0 tape only.
- **Conditions:** pinned native R2, split UD-IQ3_S, 40 trunk layers, top-8 routes,
  original 64-row stock K3 tiles, 32K/196K matched-prefix appends.
- **Result:** at 196K/T128, 87.7% of tiles and 52.1% of rows are in tiles of no more
  than 16 live rows, including short expert tails. At T4096, 16.2% and 2.3%.
  78.7% of T4096 tiles belong to experts with multiple tiles; a cap-four grouping
  can eliminate up to 53.7% of repeated per-tile weight visits if the dataflow
  truly reuses weights (40.8% at T2048). This does not measure cache reuse or traffic.
  Paid T4095 L0 capture: wide GU + stock down **31.187→29.840 ms**, wide GU/down
  **31.240→29.630 ms** with identical H/Dm and guards. Streaming activation variants
  were closer to stock. Full-app and mixed-layer crossover remain open.
- **Revisit:** use actual route counts and captured activations to price narrow tile
  dispatch, wider accumulator capacity, and cache raster separately. Keep K3 FP16
  operands and FP32 accumulation fixed in those experiments.
- **Evidence:** [Captured routing](H-qwen4-uma-agentops-gfx1103/README.md#captured-routing-distinct-narrow-and-large-append-problems).

### H-phoenix-native-prefill-live-ttcc — paid prefill is not a service-quality proxy

- **Verdict:** faster verified tool-result prefill on five dev pairs, mixed TTCC;
  not quality qualification. Both C7 and R4 solved 5/5 at high effort, seed 0.
- **Conditions:** same deployed replay frontend, real source reads, 32K/196K matched
  warm parent with explicit RESTORE charged to TTCC, Radeon 780M low-power.
- **Result:** 32K/3,278-fresh prefill **6.856 → 5.660 s** while TTCC
  **13.15 → 14.00 s**. The earlier tool call emitted **84 → 179 IDs**. At 196K,
  both short cases finished faster, but tool generation also got shorter.
- **Evidence:** [Live paired tool result](H-qwen4-uma-agentops-gfx1103/README.md#real-tool-results-faster-prefill-does-not-always-improve-ttcc).

- **Measurement boundary:** the five-request C7 dev pilot joined each
  frontend-selected input with SSE counts, not worker commitment. Keep
  instrumented span validation separate from uninstrumented TTCC; report
  correct cold/miss paths rather than dropping them. [Scope and receipt](H-qwen4-uma-agentops-gfx1103/README.md#live-tool-result-accounting-keep-the-evidence-levels-separate).

### H-phoenix-typed-result-first-gen — observed native admission, not inferred from HTTP

- **Verdict:** live short synthetic and real long multi-result dev evidence on the 780M;
  not a release sample.
- **Conditions:** one typed lookup, exact C7 streaming reader, private text-only
  `e5109b54`; answer-room splitting disabled only for the diagnostic. Six mock
  cases passed before live inference, including negative joins.
- **Result:** raw next HTTP body, actual typed result bytes, native owned first
  GEN/DONE and SSE join; `365 +49`, all 99 result bytes entirely fresh. The clean
  guard and an `admitted_synthetic_first_gen` receipt are separate checks. No change
  in production.
- **Real 128K repair:** C7 with the deployed reader, high effort, answer-room
  enabled. The passing repair’s first tool return retained **131,891** and
  read **3,384** IDs. Both dispatched payloads and their ordered envelopes
  were fresh. Five raw HTTP requests joined first GEN/DONE and SSE on one
  owned worker; no orphans. This does not price TTCC or show a wrapped
  multi-result turn. `repair-first-gen-live-v1-result/report.json`
  (`1dabe3bf…`), guard `[]`.
- **Loaded-case bridge:** exact cold root 131,897 IDs, verified result
  **131,989 +181**, both designated read and red test envelopes fresh, six
  joined requests, objective grade passed. Normal answer-room stayed enabled;
  none wrapped. `loaded-dev-live-v3-result/report.json` (`8b352e9e…`), guard `[]`.
  The mock controls reject later-wrap substitution and cross-attempt/worker
  mismatches. Use the same evidence chain in a future independent evaluation;
  no release-bank draw, population inference or perf claim. [Scope and receipt](H-qwen4-uma-agentops-gfx1103/README.md#live-tool-result-accounting-keep-the-evidence-levels-separate).

- **Bounded wider batch, loaded paired repair:** both C7 reader and two-digit
  `018223df…` passed this 128K dev task with the common four-result limit. The
  first result-return tape matched exactly (**131,989 +181**). The later mixed
  three-result return (**132,344 +468**) was fully joined; no hidden dispatch
  on over-cap or malformed cases in seven laptop CPU checks. All 6/5 live
  requests joined and the owned worker logs proved the effective recipes.
  The earlier two-result run stopped at the harness limit and lacked a worker
  witness; do not score it as a model failure or treat its guard as clean.
  `loaded-dev-pair-v3-result/paired-dev.json` (`7943d54d…`), guard `[]`.
  One instrumented pair is not an independent sample or a TTCC comparison.

### H-phoenix-native-locked-v4 — faster dev tool prefill, no mean TTCC gain

- **Verdict:** descriptive only. On 28 paired high-effort dev attempts, C7
  passed 11 and native BF16 passed 13. Three candidate-only and one C7-only
  success, all structured. Both passed 8/8 tool loops but 0/8 raw diff and
  0/4 retrieval; the fixed sample does not qualify a release.
- **Conditions:** pinned C7 / native `c0d57332…`, production replay frontend
  `e5109b54`, locked V4 budget and four seeds per dev family, gfx1103 low-power.
  Neither arm exhausted the calibrated caps; no holdout was used.
- **Result:** mean tool-loop PP 364.4 → 444.8, mean correct completion time
  18.90 → 18.92 s. Record task correctness and generation length alongside
  prefill; more PP alone is not a service-quality win.
- **Evidence:** [Locked V4 dev pair](H-qwen4-uma-agentops-gfx1103/README.md#locked-v4-dev-pair-c7-and-native-bf16).

### H-phoenix-qsa-iu8-cheap-tier — conservative one-digit error bound costs more than it saves

- **Verdict:** rejected on captured 32K and 196K appends; keep certified split-INT8.
- **Conditions:** original C7 scoring contract, three R2 QSA layers at each depth,
  128 real queries per capture, split-INT8 confirmation and FP32 fallback charged.
- **Result:** selected IDs match; paid tier slower on all six captures. At 196K
  layer 5, 3.95 → 5.55 ms, cheap bound ~7,960 versus ~2,958 final candidates
  per query for split-INT8. Grouped reservation alone is near neutral.
- **Per-group scale / anchor follow-up, CPU only:** with 32 contiguous real rows
  on each of six tapes, separate 32-coordinate scales, first-query anchor and
  mean anchor all failed the prespecified all-tapes work screen. At 196K/L5,
  split retries were respectively 32/32, 22/32, 12/32. The mean-anchor work
  index there was 1.09× stock even before charging image movement. No GPU price
  or selection change. `agentops-k123-qual-20261210/qsa-anchor-price-v1/prices.jsonl`.
- **Revisit:** tighten the certificate enough to prevent overflow before paying
  for a second scan, or amortize the original certified scan using a different
  exact dataflow. Do not retry a simple one-digit substitution as a faster path.
- **Evidence:** [Paid selector replay](H-qwen4-uma-agentops-gfx1103/README.md#one-digit-selector-tier-rejected-on-captured-queries).

### H-phoenix-qsa-f16-certificate — initial paid win; not an exact engine path

- **Verdict:** promising one-tape replay; do not enable with a provisional
  WMMA error bound.
- **Conditions:** certified split-INT8 control, 128 actual 196K/layer-5 R2
  queries on low-power gfx1103, same exact cutoff rescore/fallback.
- **Result:** **3.911 → 3.613 ms** in steady BAAB including FP16 key-image
  refresh, about **3.92 → 3.29 ms** reusing the image. All ordered IDs match;
  cap fallbacks **1 → 4**. Refresh **0.370 ms**, image **12,936,792 B**.
- **Revisit:** establish a hardware-supported outward bound or a cheaper
  independently exact verification step; charge conversion, capacity and
  overflow on diverse real tapes before integration.
- **Evidence:** [FP16 selector screen](H-qwen4-uma-agentops-gfx1103/README.md#fp16-qsa-certificate-screen--paid-leaf-win-proof-still-missing).

### H-phoenix-native-compact-dm — narrow routed materialization, not residuals

- **Verdict:** positive paid leaf for large T; no gain established for tiny T.
- **Panel boundary (E2E):** versioned all-admitted-K3 BF16 removed the SAVE
  difference between one 2048-row and two 1024-row panels within one GEN on
  the tested tape; matched original BF16 at 2048. This does not cure cross-GEN
  seam differences or establish quality. [Panel and fixed-history probes](H-qwen4-uma-agentops-gfx1103/README.md#bf16-on-every-admitted-k3-panel-the-tested-internal-cut-now-agrees).
- **Conditions:** original L0 IQ3_XXS/Q4_K, captured 196K route counts with synthetic X,
  native K3, BF16 only for private down output, FP32 accumulation and ordered combine.
- **Result:** paid T2047/T4095 **8.357 → 7.476 / 14.935 → 13.334 ms**;
  per-layer combined relative RMS difference about 0.047%, no overflow or guards touched.
  Logical Dm traffic halves; keep FP32 scratch reserve until fallbacks are understood.
- **Revisit:** large-only independent numerical policy and integrated PP/quality; avoid
  changing residuals, recurrent state, or short CPU/verifier paths.
- **Evidence:** [Routed leaves](H-qwen4-uma-agentops-gfx1103/README.md#routed-leaves-driven-by-real-196k-appends).

### H-phoenix-native-dense-stack — pay for the fused and resident paths together

- **Verdict:** faster integrated experimental R4 on large 32K/196K appends; not deployed.
- **Conditions:** same gfx1103 ELF `90d6e11b…`, original UD-IQ3_S, low-power, guarded ABBA,
  all four runtime dispatch witnesses, copy-isolated policy SAVE files.
- **Result:** T2048/T4096 PP **609→646 / 615→648** at 32K, **553→578 / 569→595**
  at 196K; 14 jobs with identical greedy/sampled IDs, finish, W2 counts and six SAVE
  payloads. Nearly flat at T32/T512. Cold reaches 677 PP; control cold timing noisy.
  Cross-restore rejects without modifying the loaded same-policy state.
- **Revisit:** use this as a same-arithmetic large-shape R&D baseline, with the C7
  shipping engine still the independent quality control. Do not book all leaf wins again.
- **Evidence:** [Integrated dense stack](H-qwen4-uma-agentops-gfx1103/README.md#integrated-dense-stack--confirmed-on-long-appends).

### H-phoenix-gdn-norm-wave — preserve math, elide the unconsumed normalized image

- **Verdict:** positive norm-only leaf; full-head resident fusion loses.
- **Result:** wave32 exact-FP16-only norm **3.231→2.132 ms** T4097, including signed zeros
  and underflow; no FP32 recurrent state change. Full-head recurrence+norm vs VOPD plus
  official norm **13.564→14.412 ms**, exact but slower.
- **Revisit:** gate half-only storage by the proven prompt output consumer and price full
  recurrence+projection. Don't retry full-head fusion without materially different work
  ownership that preserves resident concurrency.
- **Evidence:** [GDN norm leaves](H-qwen4-uma-agentops-gfx1103/README.md#gdn-norm-output-ownership-matters-more-than-fusion).

### H-phoenix-gdn-split-dot-chains — fewer ISA stalls did not pay

- **Verdict:** rejected at long T on gfx1103 with the current schedule.
- **Conditions:** pinned clang24, VOPD resident quad2c + stock norm, fixed four
  contiguous FP32 FMA chains, no change to state layout or recurrence formula.
- **Result:** split-window/canaries/FP64 PASS within the new arithmetic, but
  T4097 full **13.624→13.608 ms**, recurrence-only **10.786→10.960 ms**;
  T1025 full ~0.7% faster. Do not trade state arithmetic for this result.
- **Evidence:** [Follow-up native leaves](H-qwen4-uma-agentops-gfx1103/README.md#follow-up-native-leaves-and-c7-budget-confirmation).

### H-phoenix-qsa-certificate-aggregate — cheaper envelope can flood the exact cutoff

- **Verdict:** pure aggregate upper not qualified for promotion; exact hybrid
  modestly promising only in warmed 196K tapes. Keep C7 certified selector.
- **Result:** ordered exact lists on all six original 32K/196K query tapes. At
  196K layer 5 pure aggregate raises cap fallbacks **1→12/128** and candidate
  mean **2958→3379**; strong run-order drift obscures its paid timing. Hybrid
  retains candidate set and saves **2.5–5.2%** in stabilized 196K quartets.
- **Revisit:** charge full selector with warmed opposing orders and targeted
  cap/tie/masked-poison tests, then price integrated long appends. Do not relax
  certified bound, weighted cutoff or tie order to recover a proxy win.
- **Evidence:** [Follow-up native leaves](H-qwen4-uma-agentops-gfx1103/README.md#follow-up-native-leaves-and-c7-budget-confirmation).

### H-phoenix-shared-gu-consumer — keep the two shared projections private

- **Verdict:** positive original-weight leaf; combined end-to-end admission did
  not demonstrate a useful long-append gain. Keep it off.
- **Result:** paired original Q6_K GU → half SwiGLU with identical down charged
  **0.438→0.392 ms** T127 and **4.556→4.110 ms** T4095 (medians of two
  ABBA quartets). H/down same bits, FP64 and guards pass. T511/T2047 noisy.
  Keep stock arithmetic and do not infer a 40-layer aggregate from this leaf.
- **Stack check:** as a pair with Q5 S128 GDN output, 32K/T4096 **657.9→658.7
  PP** despite **17.5 ms** less router+shared and **9 ms** less GDN output.
  Cold 6144 **701.9→686.4 PP**; the apparent 4096-cold advantage is inside
  control-worker spread. IDs, W2 and checked committed payloads match.
- **Revisit:** isolate only one epilogue on a workload with substantial phase
  share; do not promote the pair off point-leaf improvements.
- **Evidence:** [Follow-up native leaves](H-qwen4-uma-agentops-gfx1103/README.md#follow-up-native-leaves-and-c7-budget-confirmation).

### H-phoenix-native-gdn-bf16-stack — phase wins outpace total cold gains

- **Verdict:** native opt-in stage; crosses 700 PP on one repeated cold
  screening series, not sustained on every run and not a cutover.
- **Conditions:** same gfx1103 pinned ELF, dense stack on both sides; enable
  resident VOPD, exact-half norm and explicit large-routed BF16 Dm together.
- **Result:** 32K/T4096 **636→652 PP**, recurrence **491.5→407.5 ms** and combine
  **515.5→449.0 ms**; cold 6144 **667→671 PP** with more control spread than gain.
  Same-policy IDs, W2 and SAVE repeat; changed numerical recipe has distinct
  SAVE identity, some IDs and committed payloads. Cross-restore rejects as expected.
- **Ablation:** keeping Dm FP32 gives **629.5→639.0 PP** on 32K/T4096 with
  recurrence **505.5→410.5 ms**, identical IDs, W2 and committed payloads.
  Cold 6144 is **664.1→666.8 PP** despite **126.5 ms** less in the recurrence
  bucket. Separate SAVE keys reject safely in both directions.
- **Follow-up:** same planned native recipe (both epilogues off) measured
  **701.9 PP** at fresh 6144, individual **699.6/704.2**, and **657.9 PP**
  at 32K/T4096 in a later laptop guard. The distinction matters: different
  ELF and run series; the later actual-C7 control gave **680.9 PP** cold.
- **Actual C7 ABBA:** at 32K/+4096 **495.0→654.0 PP**, 196K/+4096
  **466.8→602.9 PP** (TTFT **8.864→6.868 s** after RESTORE); same-policy
  IDs/W2/finishes across 21 jobs, four repeat SAVE hashes per arm, and two
  wrong-key restore rejections left active state intact. 32K/+34 is flat;
  at 196K/+34 **124.1→134.4 PP**. Wide append wins do not remove the
  remaining **1069 ms** certified-selector or the **1230 ms** routed budget.
- **Lifecycle:** pinned `c0d57332…` passed mutually incompatible SAVE checks,
  C7 exact-off byte parity, implicit-on buffered vs explicit-on streamed restore,
  196K greedy/sampled STOP/retry and unpark, and 32K STOP during prefill/retry
  with full hash parity at two fixed cuts. This does not certify arbitrary cuts.
- **Revisit:** BF16's chunk-cut behavior, real HTTP appends and TTCC with
  warm-slot RESTORE charged, not higher PP on this exact tape alone. The
  locked V4 dev pair is not an independent release sample.
- **Evidence:** [Long ABBA](H-qwen4-uma-agentops-gfx1103/README.md#native-bf16-against-deployed-c7-32k196k-matched-append-abba),
  [native lifecycle](H-qwen4-uma-agentops-gfx1103/README.md#native-bf16-lifecycle-on-the-pinned-long-append-binary),
  [native landmarks](H-qwen4-uma-agentops-gfx1103/README.md#native-stack-landmarks--repeatable-still-below-700-pp).

### H-phoenix-u1-rank-reuse — matched rank tiles are rare on warm appends

- **Verdict:** no production multi-query reuse path warranted on these captures.
- **Result:** 32K/196K T512/T4096, all ten layers, two adjacent pair phases:
  exact rank-aligned K16 reuse **0.08–0.16%**; optimistic rank-64 QK-only union
  **9.2–12.4%** of K16 panels (not wall). Cold6144 has **11.1%/26.0%**;
  don't extrapolate it to warm appends. U4's numerical problem is independent.
- **Revisit:** substantially different real workload, or a cache/dataflow
  able to reuse shared data across unequal rank panels without the union/PV
  penalty. Do not select keys by similarity of the current probe outputs.
- **Paid V layout (MICRO):** one real 196K layer-9 selection, T4095, synthetic
  Q/KV. Direct quartet fragments admitted 50.38% of rank-16 groups. All output
  words matched; stock / regular V image / transposed-quartet V including prep
  **84.35 / 85.21 / 90.86 ms**. Keep the original V layout for this workload.
- **Band-256 QK:** preserve per-query rank and PV order, share QK only. At real
  196K L9/4095 ranks, fewer K16 panels (528,255 → 383,210 per KV head) but higher
  paid QK+store time (29.32 → 31.74 ms); all checked scores/canaries matched.
  [Reject this union/scatter schedule](H-qwen4-uma-agentops-gfx1103/README.md#paying-for-rank-band-sharing-in-sparse-qk).
- **Same-operand control:** the actual U1-off X8 fallback was closer to stored-Q4
  FP64 than U1 on all 768 heads (worst head-relative L2 0.0000429 vs 0.04428%).
  Device traces confirmed both routes; no claim about task causality or speed.
  `u1-real-fallback-v2/report.json`, clean guard.
- **V skip / QK:** on 48 real U1 output rows the rank-64 proxy gives all-eight-head
  zero probabilities at only 6/196,896 key/head positions. Do not rely on bulk V
  skipping. Register-held FP16 QK lost on sparse synthetic inputs; INT8 QK won a
  32K synthetic screen. The real 196K 24-row GPU replay reproduces stock bits;
  candidate max per-head relative L2 0.783% vs ideal. Repeating eight rows/layer
  to 256 takes 20–21% less time. At 32K the same objects match 24/24 stock rows,
  candidate max 0.864% vs ideal; repeated L0/5/9 rows take 21–22% less time. Price natural locality and quality before promotion. [Numerical and timing receipts](H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).
- **New integer arithmetic:** the integrated one-digit launcher matched all 48
  stock and paid integer rows, with no numeric retries. Using both halves of
  the WMMA rows for two signed digits of the *same* query lowered p95 relative
  head error to **0.01358%** in the CPU screen vs **0.02398%** for device FP16
  and **0.32984%** for device one-digit. Compiled two-digit p95 **0.01341%**,
  worst **0.02008%** on those 768 heads; no numeric retries. Price actual distinct
  ranks before integration; do not infer task success or reuse one-digit timing.
- **Paid one-byte QK, integrated:** same-ELF ABBA, qprep + BF16 Dm, separate
  parents. At 32K/196K +4096, **659.3→682.1 / 608.6→628.2 tok/s**; 196K
  attention **855/851→688/685 ms**. Short +34 at 32K regressed slightly.
  The below-gate cold control also varied. Same-policy IDs/W2/SAVEs repeated,
  both key refusals preserved state, four of nine cross-policy ID sequences
  differed. No task grade; don't transfer the gain to two-digit QK.
  [Append sizes and controls](H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).
- **One-byte QK on real tool tasks:** one reused archive family, two depths × two
  seeds: FP16 3/4, one-byte 4/4, historical C7 4/4. Both 64K one-byte queries
  restored the same valid parent but could not extend it: 65,841 fresh IDs,
  ~99 s prefill, **112.73/110.01 s** to correct completion. The subsequent +241
  tool results were warm. At 193K successful +3,487 appends took **6.26/6.03 s**.
  Keep failed grades and query misses in TTCC; a fast tool return does not repay
  a cold query. [Paired cases](H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).
- The 64K stock render dropped an assistant turn with empty visible content.
  Keeping it in a CPU replay still missed the saved prefix by three IDs. Don't
  enable empty-turn replay or relax token equality to recover that hit.
- An earlier **resident** checkpoint need not weaken prefix matching: a C7
  tiny test captured trunk+NextN at a real chunk end (2,051, odd pool tail).
  Rewind and independent v2 restore matched 12 IDs, W2 and committed state;
  changing token 2,050 rejected the mark. Capture cost 66,222,136 bytes / 94 ms.
  Full-tip disk restore still clears the mark. Verify the actual mixed 64K
  parent and charge capture before claiming a task win. `c7-mark-cut-tiny-v3/`.
- **Distinct-rank pricing:** at 196K L9, 4,095 captured rank rows, synthetic
  Q/K/V: median **81.30 / 65.11 / 74.35 ms** for FP16 / one-byte / two-digit
  (32K: **80.02 / 64.18 / 73.40 ms**). The accuracy gain on real operands is
  not free; neither this timing nor the oracle is a task result.
- **Two-digit integrated, gfx1103:** same qprep ELF, stock FP16 vs two-digit,
  separate restored parents: 32K/deep +4,096 **666.0 → 674.1 / 614.3 → 622.9
  PP**. Deep attention **851/850 → 780/780 ms**. 32K sampled +512 lost
  **481.1 → 458.0 PP**. Nine within-policy repeats, four SAVE checks and both
  cross-key refusals passed; generated IDs differed across policies on four
  workloads. Price actual tool trajectories; numerical accuracy and a faster
  attention kernel do not establish lower TTCC. `qk2-rowdepth-serve-abba-v1/`.
- **Two-digit real archive turns:** FP16 and two-digit each solved 3/4, with
  different failures (historical C7 4/4). Both two-digit 64K queries reread
  65,841 IDs after a successful RESTORE: **114.62/117.96 s** to correct
  completion despite sub-0.67 s tool returns. Both 193K returns were warm;
  seed 42 supplied incorrect evidence. Don't promote on operator accuracy,
  append PP, or pass count alone. `qk2-two-digit-archive-dev-v1/paired.json`.
- **Same miss without RESTORE:** two-digit seed 0 reproduced the historical
  65,768-token SAVE byte-for-byte. The canonical query matched 65,733 tokens;
  the resident mark was at 65,735, so the exact check still required a full
  65,841-token read (98.21 s PP). Warm +241 return 668 ms PP; correct
  completion 108.55 s. Keeping the current mark or tuning RESTORE alone cannot
  recover this hit. `qk2-role-resident-control-v1-result/`, guard `[]`.
- **Earlier ordinary v2 restores the exact prefix:** same gfx1103 dev request,
  saved at the existing 65,536-row cut without another prefill or verifier seam.
  Warm IDs, STOP and full tip SAVE unchanged; query wire and all 332 output IDs
  matched. **65,536 cached +305 fresh, 745 ms query PP, 11.91 s correct TTCC**
  including 945 ms explicit RESTORE (resident miss: 98.21 s query PP, 108.55 s
  TTCC; tip restore: 114.62 s TTCC). Independent file 574 MB / 856 ms at warm-up.
  Don't infer automatic or cross-policy reuse. Practical next test: a separately
  budgeted resident branch cut alongside the normal turn mark; validate lifecycle
  before exposing earlier-ancestor recovery. `qk2-role-disk-cut-v2-result/`,
  `report.json` SHA `eb4054c2…`, guard `[]`.
- **One bounded resident checkpoint prevents the miss:** exact same dev
  warm/query/tool wires, warm full SAVE and emitted IDs/STOP. At the existing
  65,536 cut, capture 66.48 MB in 77 ms; rewind in 18 ms, query reuses 65,536
  with 305 fresh. Correct TTCC 17.20 s without RESTORE vs 108.55 s resident miss.
  The reported 6.915 s query PP vs 0.761 s GPU timeline is not yet explained;
  the earlier explicit v2 measured 11.91 s total in its separate run. Do not book
  a resident-vs-v2 gain or generalize the one-shot private mark. Recover timing
  attribution, then test bounded retention/isolation and STOP/retry before
  promotion. `qk2-role-resident-cut-v1-result/report.json` (`0d812806…`), guard `[]`.
- **The mount interval, not the rewind copy, dominates the traced replay:**
  same authenticated branch, IDs/STOP and grade. Query PP 13.288 s: request
  through mount 10.180 s (16.344 ms in the rewind scope), prompt pass 3.096 s.
  TTCC 23.38 s; the previous replay was 17.20 s. Split the mount at the commit
  wait, matching/parking and rewind boundaries, with CPU/fault/I/O counters,
  before treating RAM or disk as the faster strategy. No deployment change.
  `qk2-role-resident-timing-v1-result/report.json` (`41d83bd4…`), guard `[]`.
- **The second traced mount is dominated by the folded-commit fence:** same
  qk2 branch, wires/IDs/STOP and grade. Mount 594 ms: `ver.wait_commit` 580 ms
  (558 ms thread CPU, no new thread faults or block I/O), rewind and release
  13.7 ms, matching/park <1 ms. Query PP 1.640 s and TTCC 11.77 s, vs the
  separate explicit earlier-v2 11.91 s. Not an attribution of the prior
  10.180 s mount or a RAM-vs-disk ranking. Check whether a repeated folded
  flush really has work and retain the commit/error fence where necessary.
  `qk2-role-resident-timing-v2-result/report.json` (`c7ce9eb3…`), guard `[]`.
- **Bounded resident near-tail match:** on the original authenticated 64K dev
  request, discover the existing 65,536 cut without fixing its position in the
  worker. Full warm SAVE and raw GEN/IDs/STOP matched the disk-cut control;
  branch reused 65,536 +305 and completed correctly in **14.34 s**, versus
  **108.55 s** with the resident miss. Capture **1.989 s**, rewind **18.6 ms**;
  no disk-policy change or task sample expansion. V3 repeats the grade, raw
  wires and warm SAVE: **14.04 s** TTCC, **77.1 ms** capture, **15.5 ms** rewind.
  A rejected `GEN 0` leaves the full SAVE unchanged and invalidates the mark:
  the succeeding probe has LCP 65,537 but reuses zero before being cancelled.
  No default or RAM-vs-disk ranking. `qk2-near-tail-v2-result` (`c78413b4…`),
  v3 (`4f1c4744…`) and `qk2-near-tail-lifecycle-v1-rejected-result`
  (`27b0b524…`) reports, guards `[]`.
- **Private v3 lifecycle:** LCP M−1 rejects the companion and reuses zero;
  unpark recovers the full 65,768-token SAVE byte-for-byte. STOP after a
  valid rewind commits no generated IDs; trunk/NextN at M matches ordinary
  v2. Retrying the real query reuses M +305 and matches IDs, finish and
  W2 (157/174) without a second rewind. `qk2-near-tail-lifecycle-v1-{before-M,stop-retry}-result`
  (`081dbc68…`, `ac447dcd…`), guards `[]`. No durable companion or production change.
- **Empty fold on C7:** 196K sampled same-ELF ABBA, preserve checked stream
  and event waits. All 16 full SAVE files and IDs/W2, STOP/retry and parking
  match deployed-reader control. 22 empty waits per arm, median **0.152 →
  0.010 ms**, follow TTFT 296.9–298.1 → 288.5–294.0 ms. This does not price the
  qk2 580 ms request fence or establish a task/production win. No cutover.
  `c7-fold-fence-price-v1-result/report.json` (`a686b38a…`), guard `[]`.
- **FP16 Q/P compensation:** on the same 768 real heads, the CPU rank-64 proxy
  improves median error by 27% but p95 by only 13.4%, missing the locked 15%
  gate. Exact Q/P with half K/V has essentially the same p95. No GPU price or
  inference about tool quality from this screen.
- **Evidence:** [Rank capture](H-qwen4-uma-agentops-gfx1103/README.md#sparse-attention-rank-capture-and-exact-q-prep).

### H-phoenix-two-sided-rescore — fewer exact scores need not remove whole waves

- **CPU screen:** full split-IU8 admissions unchanged. On three deep R2
  tapes, weighted ordered thresholds remove 44–52% of exact-score visits but
  leave at most about 50–57 ms gross in a group-16 unique-key cost model.
- **Paid selector:** all 768 real ordered lists equal. At 196K the full 128-query
  selector took 3.299→3.118, 3.967→3.675 and 3.199→3.007 ms (L0/5/9); 32K also
  improved. One real L5 row fell back in both arms. Integrate for an append
  comparison; do not convert the operator savings directly to PP. [Six tapes and controls](H-qwen4-uma-agentops-gfx1103/README.md#how-much-exact-qsa-rescoring-can-a-two-sided-interval-avoid).
- **Integrated:** 10,220 ordered lists/steps match four scorers; output IDs, W2
  and checked SAVE bodies match. 196K/+4096 selector **1053/1053 → 957/960 ms**,
  native qprep wall **614.9 → 625.7 PP**. 32K/+512 sampled lost **441.1 → 432.6 PP**.
  Qualify the deep large-append path separately, not a global enable or live TTCC claim.
- **C7 transfer:** 133,060 ordered lists and step tuples per arm matched deployed C7,
  rebuilt C7, full FP32 and the candidate off/on. Only 196K/+2048 and +4096 issued
  the new kernel. The +4096 SAVE bodies matched at both depths, and both cross-key
  refusals preserved live state. This is a separate correctness result; native
  qprep timings above do not establish C7 speed or tool TTCC.
- **C7 price, no cutover:** 196K/+2048 and +4096 saved 48/48 and 77/72 ms in
  the selector (same-ELF mirrored halves), but deployed/off/on PP was
  **452.7/452.7/448.2** and **475.0/464.2/476.7** respectively. The gate required
  a wall win at both widths. The inactive 32K/+512 control also had a 450 ms
  outlier. Do not retry this transfer unchanged or count the phase win as TTCC.

### H-phoenix-qprep-fused — preserve the two precise RoPE orders

- **Verdict:** paid leaf and integrated QSA phase win; still opt-in, not
  qualified for cutover.
- **Result:** corrected RMS square rounding and separate analytic/table
  RoPE contractions give zero output bit differences across checked modes.
  At pos196000 original Q6_K K1 projection plus Q prep **12.885→10.194 ms**
  T2048 and **25.997→20.580 ms** T4096. Keep gates, selector and KV contract.
- **Integrated:** with Q6 K128 and BF16 routed staging, same-ELF guarded
  32K/196K ABBA saves **29–58 ms** QSA projection at +2048/+4096;
  wall savings are smaller than the best cold or off/on means suggest.
  592 IDs per arm and six SAVE bodies match, W2/finish match and key
  rejection preserves active state. No short-append gain below admission.
- **Lifecycle:** qprep-on greedy/sampled STOP, retry and unpark passed at
  196K; two interrupted 32K appends matched the uninterrupted full SAVE
  hashes after retry. Exact-off and buffered/streamed controls passed.
- **C7 transfer:** authentic C7, carrier-off and carrier-on match IDs, W2,
  finish and committed SAVE at 32K/+2048 and 195880/+4096; stock certified
  selector and head visibly ran. Distinct ON key, both cross-key refusals.
  Unprofiled same-ELF ABBA on the 780M: **484.6 → 434.6 PP** and
  **446.9 → 471.3 PP** respectively. Near-cap ON was faster in both adjacent
  pairs, including the zero-major-fault pair (176 ms saved); storage reads
  differed substantially in the first near-cap pair and one 32K pair.
  No enable on those mixed replay results. [C7 parity and price](H-qwen4-uma-agentops-gfx1103/README.md#c7-transfer-q-preparation-only).
- **Revisit:** comparable storage conditions and actual large-tool-return
  TTCC and quality before live use. Not a path to 900 PP by itself.
- **Evidence:** [Exact Q prep leaf](H-qwen4-uma-agentops-gfx1103/README.md#sparse-attention-rank-capture-and-exact-q-prep)
  and [integrated ABBA](H-qwen4-uma-agentops-gfx1103/README.md#integrated-qsa-query-preparation--exact-on-the-measured-tapes).

### H-phoenix-hc-wave-owned-upmix — resident Q6 planes lose at compact HC rank

- **Verdict:** reject the tested 64×32 wave-owned mix tile on gfx1103.
- **Result:** true original attention/FFN Q6_K weights and norms, seeded
  activations, all four packed images and guards exact. FFN T2047/T4095
  **2.386→3.095 / 4.626→5.784 ms**; same sign without the FP32 store.
  Shared gate exchange and operand ownership replace part of the old cost.
- **Revisit:** keep worker residency and avoid both extra gate exchange and
  repeated A access, or show materially more exposed HC write/read traffic
  before changing residual precision. Static byte counts alone didn't win.
- **Evidence:** [HC leaf](H-qwen4-uma-agentops-gfx1103/README.md#hc-upmix-wave-local-weights-did-not-repay-the-gate-exchange).

### H-phoenix-batch-repair — price correctness after real tool returns

- **Dev only:** seed 0, cold 131,800 / 189,159 IDs, high effort, original model on
  gfx1103. Both workers solved both; C7 → native total TTCC **299.63 → 236.59 s**
  and **430.79 → 343.87 s**. Warm multi-result turns read 3,384 / 3,675 fresh IDs;
  offline whole-fresh ID hashes now bind both ordered results in each pair. The
  actual seed-0 warm GENs took **7.382 → 5.809 s** and **8.213 → 6.588 s** of PP;
  identical fresh IDs in each pair, not necessarily identical preceding state.
- **Counterevidence:** seed 42 native rejected a locale tool batch which C7 solved.
  C7 watchdog aborted retry prefill (no terminal usage), not a quality loss or a
  valid timing pair. No release inference. [Attempts and guard](H-qwen4-uma-agentops-gfx1103/README.md#large-public-test-results-on-128k-and-184k-repair-packets).
- **BF16 repair ablation:** turning off U1 alone on `c0d57332` recovered seed-42
  locale and passed all four attempts. It cost about 60/48 s on locale/retry at
  seed 0 against the historical U1-on successes. Keep both success and TTCC:
  the faster attention setting is not a reliable winner across these dev tasks.

### H-phoenix-span-restore — reuse the running span digest only on explicit RESTORE

- **Partial:** on the same retained C7 196K file, CPU two-pass reader **1,868–1,888 →
  1,708–1,717 ms** across opposing quartets; 32K ranges overlap.
- **Paid full RESTORE:** 196K greedy **2702/2979 → 2442/2486 ms**, sampled
  **2670/3111 → 2370/2491 ms**. 32K noisy. IDs/W2/tape and committed state
  match; 32K cross-order whole SAVE differs only in the unconsumed cell and
  payload checksum (matched between A/B in each order). All eight corrupt
  file refusals leave the live full SAVE unchanged. Not normal warm-hit PP
  or graded TTCC.
- **196K lifecycle:** sampled STOP after 5 IDs, retry from the exact turn
  mark, unrelated cold diagnostic, then exact unpark at 196,992. IDs and
  W2 matched, and full SAVEs matched A/B and uninterrupted/retry/parked.
  Deployed the qualified one-file reader (`d4ed5996`, ELF `b6f8a4b7…`).
  Guarded live text/vision/tools passed; original C7 rollback and inference
  arithmetic preserved. [Receipts and limits](H-qwen4-uma-agentops-gfx1103/README.md#paying-for-a-restored-parent-not-a-live-cache-hit).

### H-phoenix-qsa-row-scale — one key scale fails the 196K candidate-cap gate

- **Stop before HIP:** keep both IU8 query digits, reduce K8 to one scale per
  pooled K128 row. CPU pricing on six authenticated tapes finds 196K L5
  failures at the candidate-cap or confidence gate **1 → 16/128**; the other
  five tapes were zero in both arms. No device gain or exactness claim.
  [Receipt](H-qwen4-uma-agentops-gfx1103/README.md#paying-for-a-restored-parent-not-a-live-cache-hit).

### H-phoenix-native-gen-seam — boot policy keys do not make histories interchangeable

- **Verdict:** exact repeat on a fixed GEN schedule; different GEN cuts not
  equivalent on either current Dm policy.
- **Conditions:** same 512-ID committed prefix payload, fixed ID tape, pinned
  native `c0d57332…` on gfx1103, one traced `fresh−1` target panel per GEN.
- **Result:** FP32 Dm same-policy ABBA repeats match; one vs two GENs first
  changes real committed K/V at the extra verifier row (1535 for +2048,
  2559 for +4096). Final output differs from ID 0 on +4096. BF16 Dm changes
  K/V from cell 512 when admitted; FP32/BF16 agree below the gate on two
  +1024 GENs. Keys distinguish Dm, not the in-band GEN schedule. This is
  different from dormant serialized bytes and does not by itself diagnose
  any model-quality failure.
- **Internal-panel control:** for one +2049 GEN, one 2048-row panel vs two
  1024-row panels uses the same final verifier row. FP32 Dm matches ID and
  body; BF16 differs from the first appended cell/first generated ID. With
  two 1024-row panels both policies match, and no compact dispatch occurs.
  All four boot/precision recipes are separately keyed and reproducible
  on restored repeat. This only tests one tape above the U1 threshold.
- **Revisit:** treat a cross-GEN fix as a defined, versioned verifier/prefill
  policy change; remove or explicitly qualify the compact shape boundary
  separately. Do not infer general FP32 invariance from the two panel sizes. The
  first native target window commits the last *prompt* ID, not its sampled
  output. Simply batching that last ID would overrun the prompt lookahead
  in `sp.on_chunk` and would not supply the verifier head or pre-publish
  rewind state. Leave this mapping alone when testing internal panel cuts.
- **Single-GEN short tails:** after fixing BF16 Dm on all mapped panels,
  both this mode and FP32 still change the first committed tail cell for
  `2048+r` rows (r=1,15,16,31,32,63; caps 4096/2048). No differences at
  r=0,64,128. Test true short operator admission, not another storage cast.
  [Retained states](H-qwen4-uma-agentops-gfx1103/README.md#bf16-on-every-admitted-k3-panel-the-tested-internal-cut-now-agrees).
- **Actual short admissions:** combined K1/HC/U1 opt-ins on all-panel BF16 restore
  full-vs-split SAVE payload and generation at r=16,63. At r=1,15 the four operator
  witnesses fire but K/V still differs from cell 2049. Do not equate admission with
  equivalence. Direct sub-16 BF16 GEMM admission also **fails** at r=1,15
  (`de5692df`); first differing committed K/V remains 2049 despite actual launches.
  Moving the first cut to 1984 instead of 2048 (same original `2939a36c`, no
  new kernel) closed all **nine** cap-4096 payload and generation comparisons.
  Actual borrow-256 scheduler (`ae002b99`) then matched all six small-root tapes
  including four formerly failing tails; off reproduced the old ELF, with four
  clean cross-key refusals. At 32,976 and 195,880 committed IDs, the move also
  matched the unsplit reference at r=1,15,63; unchanged r=64 and real +241
  controls matched (two restores each). The production cap-4096 move to **3840**
  then matched cap 2048 across five comparisons, including a 199,985-ID final
  state and first-layer ordered QSA selection. At the 32,976 root, mid-prefill
  STOP/live retry matched uninterrupted IDs/W2 and full SAVE at both caps;
  the subsequent native sibling rewind also matched. **Do not share v1 state:**
  on the same cap-4096 key, inactive legacy cadence 3968 vetoed the move and
  changed the second ID and committed body. No checkpoint was actually stored.
  `native-gen-tail-stop-native-v2/`, clean guard. Revision 2 ignores the inactive
  cadence: at a one-ID root and +4159 batched rows both intervals used 3840+319,
  identical IDs/W2 and full SAVE twice; v1/v2 refused each other without mutation.
  `native-tail-cadence-check-v2/`, clean guard. No separate-GEN or speed claim.
- **Evidence:** [Common-root GEN boundaries](H-qwen4-uma-agentops-gfx1103/README.md#different-gen-boundaries-are-not-equivalent-even-with-fp32-routed-intermediates),
  [actual internal panels](H-qwen4-uma-agentops-gfx1103/README.md#one-gen-with-different-boot-panels--compact-dm-changes-the-arithmetic).

### H-phoenix-archive-pp-ttcc — faster live prefill does not imply faster completion

- **Verdict:** native BF16 wins warm tool-result PP for +241/+3487 on this
  paired dev archive; not sufficient for TTCC or quality qualification.
- **Conditions:** one reused archive family, C7 vs native `c0d57332…`, same
  frontend, high effort, two seeds, low-power Radeon 780M, RESTORE charged.
  The result bytes match whenever both calls execute; generation can differ.
- **Result:** 10/10 warm returns each; at 32K/+3487 PP **478.8/495.9 →
  609.4/632.9**, +34 generally near neutral. Correct **9/10 vs 8/10**; all
  failures cite a wrong line. Seven joint successes have median paired TTCC
  **+1.83 s**; the native first turn emits about twice as many IDs at 32K.
- **Wider follow-up:** 65,536, 131,072 and a fit-limited 193,000 precursor.
  Native +3487 paired PP rises **24.5–29.4%** on the five warm pairs, but
  C7/native solve **14/14 vs 10/14** (three repeats of a 65,536 seed tool
  failure, one bad 131,072 final answer after warm return). Native conditional
  median TTCC **−3.41 s** on ten joint successes. This does not qualify
  native or contradict the 32K/196K median: trajectories and success sets differ.
- **Including failures:** using the existing 130 s deadline as the cap for
  time without a correct answer, mean C7/native is **25.81/37.82 s** on
  the first schedule and **21.54/49.80 s** on the wider one. This includes
  all scheduled wrong answers, not measured 130 s runtimes or retries.
- **FP32 Dm ablation:** disabling BF16 only on the same native ELF, including
  prefix creation, did not recover C7's 14/14. FP32 and BF16 each solved
  **10/14**, with six shared successes and four unique to each. In 12/14
  attempts the first query request already differed. Do not locate the cause
  at the final return or treat the three widths after a failed first action as
  independent quality losses. [Full-schedule ablation](H-qwen4-uma-agentops-gfx1103/README.md#does-disabling-bf16-routed-storage-recover-the-wider-archive-tasks).
- **64K crossed public histories:** each prior warm message, submitted from
  empty to either Dm policy at seed 0, gives a real call, +241 fresh return and
  correct result (4/4). Does not reproduce the natural FP32 first-action miss:
  the public messages are not a substitute for the live warm GEN history.
- **Retained vs empty, FP32:** same 65,849-ID initial query wire, same public warm
  history. Live and freshly restored 65,738-ID frontiers both chose the wrong tool;
  the earlier zero-resume replay passed. RESTORE is not necessary for this miss.
  A subsequent same-wire capture differs at raw output index 1 (6171 vs 1156),
  but only the empty worker received STOP. A separate **no-STOP** test now
  reproduces that difference: both independent restores of the real parent produce
  all 512 live warm IDs with W2 236/274; the empty run produces 220 with W2
  104/115. With proposals disabled only during that query (zero offers on both
  roots), each full sequence and finish stays identical to its own default. The
  difference does not require query-time speculation; the saved history still used W2.
  A forced one-output priming GEN also changes the first two outputs
  versus empty on C7 and C0, but does not reproduce the full warm C0 generation.
  Separately, on two [long repair workflows](H-qwen4-uma-agentops-gfx1103/README.md#two-long-context-repair-workflows-with-real-tool-returns),
  native BF16 passed both vs one for C7. Keep workflow grades and exposure separate.
- **One natural 64K trajectory, full factorial:** all four native FP32 Dm settings
  with U1 off and authentic C7 passed; all four with U1 on called the wrong
  tool, as did the `111` repeat. In `000` vs `010` the warm inputs/outputs and
  query GEN (65,738 reused + 111 fresh) match; the first query output already
  differs. Two other arms reread the prefix. This isolates an attention-policy
  effect on this task, not the responsible layer/row, an operator defect, or a
  population success rate. [Natural trajectories](H-qwen4-uma-agentops-gfx1103/README.md#which-switch-changes-the-natural-64k-archive-outcome).
- **Warm vs query attention on the same tape:** the no-STOP replay reproduced
  both natural arms' warm IDs, retained frontier and first query ID; patched
  `00`/`11` also matched the complete original no-STOP endpoints. `00`/`01`
  begin with `6065`, `10`/`11` with `760` (bits are warm/query U1). Changing
  query U1 alone first changes ID 19 or 11, depending on warm policy. The
  first-ID change follows the policy used to build the warm state in this one
  case. No task grade, TTCC, layer attribution or release rule follows.
  [Controlled replay](H-qwen4-uma-agentops-gfx1103/README.md#separate-warm-state-attention-from-query-attention).
- **Full restored archive, FP32 Dm and U1 off:** `101` recovered all four `111`
  misses at 64K/128K, but lost one 193K seed on symbol/evidence after a warm
  +3,487 return. Correct: C7 **14/14**, `111` **10/14**, `101` **13/14**.
  Mean 130 s failure-capped cost including RESTORE: **21.54 / 51.89 / 25.98 s**;
  historical controls, not timing ABBA. Test other workflows, not a depth cutoff
  fitted to this family. [Receipts and limits](H-qwen4-uma-agentops-gfx1103/README.md#u1-off-on-the-full-restored-archive-panel).
- **Historical return matching:** C7 vs `101` matched result bytes and fresh width
  on 14/14 warm returns (51.039 vs 43.528 s summed prompt time), but no full public
  return request matched. Faster processing of those results did not remove the
  near-cap wrong answer. These records do not bind every native result span.
- **BF16 repair returns:** complete native suffix digests matched at seed 0 for
  both real repairs across C7 / `111` / `101`. U1 off was slower than on for
  +3384 (5975 vs 5809 ms) and +3675 (7027 vs 6588 ms), though faster than C7
  for both. Keep the seed-42 model failure and infrastructure abort in the record;
  equal suffixes do not prove equal prior state. `repair-101-paired-frontiers-v1.json`.
- **Wire check:** in a separate instrumented 196,608/one-line/seed-0 run,
  C7/native **FP32** Dm both consumed all 22 result IDs in a +34 fresh GEN
  (197521/197377 reused). Their prefixes differ; not state-byte or speed parity.
  [Pipe and DONE evidence](H-qwen4-uma-agentops-gfx1103/README.md#live-tool-result-accounting-keep-the-evidence-levels-separate).
- **Revisit:** use distinct sealed families and report correct completion,
  cached/fresh, retrieval evidence and generated work, not only PP. Do not
  tune on this dev family's observed answers or attribute the changed behavior
  to BF16 staging alone without an arithmetic ablation.
- **Evidence:** [Live archive tool appends](H-qwen4-uma-agentops-gfx1103/README.md#live-archive-tool-appends--higher-pp-did-not-lower-paired-ttcc).
  [Wider live matrix](H-qwen4-uma-agentops-gfx1103/README.md#wider-live-archive-matrix--large-returns-faster-four-candidate-only-failures).

### H-phoenix-k3-device-grouping — existing host overlap leaves little exposed work

- **Verdict:** defer the unbuilt stable device sort; no paid A/B result.
- **Conditions:** gfx1103 pinned native BF16 `c0d57332…`, all-mapped K3,
  append GPU rows 2047/4095, both B legs at retained 32K–196K.
- **Result:** `host grouping` rounds to **3 ms per pass**. The separate
  post-chunk draft/progress work is **40/85 ms**, not route packing. A
  bounded schedule would add roughly 98–100K empty workgroups per pass on
  the earlier R2 196K counts; neither that overhead nor the sort was timed.
- **Revisit:** show a removable queue gap not covered by the phase buckets,
  or a shape where the host path is on the critical path. Price stable
  packing and padded launches separately before promotion.
- **Evidence:** [Device-side route packing](H-qwen4-uma-agentops-gfx1103/README.md#device-side-k3-route-packing--not-enough-exposed-work-in-the-trace).

### H-phoenix-qsa-mid-dot-reject — missing K32 groups leave the bound too wide

- **Verdict:** no HIP work justified for this bound, even with a free cutoff.
- **Conditions:** laptop CPU screen on six real R2 128-query captures, L0/5/9
  at 32K and 196K, original sample floor, all six fixed pairs of K32 groups.
- **Result:** zero visible pairs reject with the sample floor, and no whole
  16×16 tile skips even with the optimistic cutoff and free FP64 partial dots.
  The ideal issue saving is **0%**, below the **25%** gate. No production change.
- **Revisit:** show a materially tighter admissible upper bound for missing
  contributions and charge its own work before writing a device variant.
- **Evidence:** [Mid-dot selector screen](H-qwen4-uma-agentops-gfx1103/README.md#mid-dot-selector-rejection--no-skip-opportunity).

### H-phoenix-native-prefill-phase-budget — one leaf cannot close the 900 PP gap

- **Verdict:** estimate from recorded measurements, not a speedup or a hardware limit.
- **Conditions:** two qprep-on `6d6c5ba1…` arms, original weights, low-power gfx1103,
  32,976/195,880 retained and +2,048/+4,096 fresh; separate R2 pad counts remain
  a different recipe.
- **Result:** +4096 needs **344/894 ms** less wall time to reach 700 PP and
  **1,644/2,194 ms** less for 900 PP (32K/196K). At 196K, subtracting the entire
  measured routed phase would still leave only **742 PP**. Its useful math per
  measured second is 6.71 TF/s; the GDN projections account for 7.40 (QKV+Z)
  and 4.97 (out), versus a register-only FP16 roof of 16.115 TF/s. These are not
  kernel-issue rates and savings cannot be added across experiments.
- **Revisit:** use same-recipe shape and route evidence; price changed dataflow
  including staging and downstream work. Leave the throughput and AgentOps quality
  gates independent.
- **Evidence:** [Routed work and budget](H-qwen4-uma-agentops-gfx1103/README.md#routed-work-and-router-membership-on-fixed-inputs).

### H-phoenix-native-routed-cohort-lds — cross-wave fragment handoff loses

- **Verdict:** reject this 32-output-pair split-cohort dataflow.
- **Conditions:** gfx1103 original IQ3_XXS GU / IQ3_S down, full real L0 bank,
  4,095 captured rows at 196K; same-ELF alternating ABBA/BAAB.
- **Result:** paid GU + stock down **30.877 → 44.420 ms**; H/Dm bits and
  canaries exact, no nonfinite values. **101 → 183 VGPRs**, **4 → 2** active
  blocks per multiprocessor. This does not invalidate the separate serial wide
  tile or other ways to reuse weights without the shared fragment barrier.
- **Revisit:** show lower issued handoff cost and enough resident waves, or use
  a different mechanism, not a second run with the same LDS exchange.
- **Evidence:** [Routed leaves](H-qwen4-uma-agentops-gfx1103/README.md#routed-leaves-driven-by-real-196k-appends).

### H-phoenix-qsa-physical-tile-bound — no early selector skips on the six captures

- **Verdict:** no HIP work justified on these physical K16 envelopes.
- **Result:** all three CPU bounds (centroid-radius, coordinate box, fixed H128
  box) cut zero waves on all six original R2 L0/5/9 captures at 32K/196K,
  even with the looser exact-target-only criterion and no cost charged.
  The sample cutoff is reconstructed, not a device bit capture.
- **Revisit:** materially different grouping or a stronger bound plus a paid
  summary/scan cost; not different rounding or a near-identical centroid.
- **Evidence:** `r2-qsa-physical-tile-cpu-result/price.jsonl` (`7023c582…`),
  [goal](H-qwen4-uma-agentops-gfx1103/README.md#how-much-exact-qsa-rescoring-can-a-two-sided-interval-avoid).

### H-phoenix-u1-scale-on-p — lower isolated PV error, now priced on QK2

- **Verdict:** partial. No GPU price under the original FP16-QK gate.
- **New premise:** frozen Q uses two-digit QK. On 780M, compensating the
  scaled P in spare FP16 rows improved all 768 real heads vs FP64 on stored
  Q4. p95 **0.013413 → 0.001281%**. Synthetic T4095 L0/L9 **+9.77/+6.91 ms**.
  Not a quality verdict. [Paid replay](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#coding-failure-boundaries-and-attention-precision-2026-12-12).
- **Result:** on 768 heads (48 actual operand rows), full-reference p95
  **0.02405 → 0.02081%** with fixed FP16 QK, **0.01358 → 0.00128%** with
  fixed two-digit QK. The first is only **13.47%** better, below 15%; neither
  is a service quality or speed result. Distinguish the raw-LDS layout idea
  from moving scale to P with a new numerical policy.
- **Evidence:** `u1-pv-scale-on-p-cpu-v1/report.json` (`1bcc61c0…`),
  [goal](H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).

### H-phoenix-native-qk2-interval-stack — deep wall win, 32K not established

- **Verdict:** accept as a private deep-append R&D baseline, not a cutover.
- **Conditions:** one `da2570cd…` ELF, low-power gfx1103 ABBA, format and
  placement unchanged; authenticated own-policy roots and separately paid setup.
- **Result:** +4096 over 195,880 retained **614.9 → 634.8 PP**; prefill wall
  **−197/−222 ms**, TTFT **−253/−226 ms**, IDs differ from index 0 across
  arithmetic policies. At 32,976 retained, selector and attention improve but
  wall pairs split and TTFT worsens. Short +8 dispatch declines; not a
  short-append speed result. No service quality inference.
- **Evidence:** [native combined screen](H-qwen4-uma-agentops-gfx1103/README.md#native-two-digit-qk-plus-certified-interval-selector).

### H-phoenix-native-static-dataflow-triage — no device spend on these layouts

- **Verdict:** static opportunity screens, **not** measured losses. Do not book
  latency or extrapolate a platform limit.
- **U1 raw PV LDS:** local staging leaves global V unchanged. LDS stores
  **32 → 9 KiB** per query/head/rank64, but B-fragment decode moves behind the
  wait; modeled extra issue **4.1–5.3 ms** per deep L9 versus an illustrative
  **5.4 ms** of saved peak-rate LDS service. No ~50 ms append case without
  evidence of an occupancy step or exposed V LDS stalls.
  `U1-pv-raw-local-price-v1.md` (private artifact).
- **U1 canonical rank128:** same K/V and WMMA work with query-local arithmetic,
  **165 → 68** CTA fences at width 2051 (52 with additional overlap), LDS
  **17,760 → 17,408 B**. For 125 ms deep attention savings the modeled
  exposed saving per removed fence arrival is ~119–130 wave-cycle equivalents
  (102–112 with overlap); not corroborated by the paid rank64 ISA alone.
  Reopen if measured stalls/residency can cover the gap.
  `U1-rank128-static-price-v1.md` (private artifact).
- **K3 token-major Dm:** incumbent compact combine already preloads slot IDs;
  D128 striping reduces pages per combine wave **8 → 1** but fans out expert
  down stores **64 → up to 512 pages/panel**. It saves no mandatory bytes; the
  favorable modeled saving is <1 ms/layer. Price an actual stalled consumer
  first, not another scattered epilogue based on the old generic combine.
- **GDN out fixed split-K:** same S128 math/loads/decode/WMMAs, no added resident
  waves; two independent 8-wave CTAs become one 16-wave CTA with **33,792 B**
  vs 16,896 B LDS and ~64 MiB more logical LDS at T4095. The favorable
  ownership-only estimate gives **0%** at T4095, before the final reduction.
  Reopen only on proven exposed dependency stalls and a viable schedule.
  `gfx1103-gdn-khalf-static.N2IP8jiN/README.md` (private artifact).

### H-phoenix-u1-absolute-k16 — fixed tiles erase sparse-pair savings

- **Verdict:** no HIP run under the frozen 10% opportunity gate.
- **Conditions:** laptop CPU model, all ten original R2 L0–L9
  195,880/4,095 physical prefill row captures, both adjacent-query offsets.
- **Result:** canonical absolute K16 consumes **1.399–1.400×** the stock
  issued K16 count; a fixed absolute sparse tail consumes **2.073×**. Retaining
  a query-local rank tail saves **3.6%** of K16 issues, but costs **5.3–6.1%**
  more under all three charged work mixes; even with free control and softmax
  the proxy saves only **2.64%**. Counts/proxies, not latency or numerical proof.
- **Revisit:** show a materially denser canonical shared region before coding.
  `agentops-k123-qual-20261210/u1-absolute-k16-deep-cpu-v1/raw.jsonl`
  (`fd213e04…`; both phases, per-layer counts and capture identity).

### H-phoenix-hc-upmix-two-cohorts — sharing weight fragments loses occupancy

- **Verdict:** reject this 256-token CTA. Not the earlier wave-owned kernel.
- **Conditions:** original L0 Q6_K attention/FFN HC weights and norm,
  seeded activations, same gfx1103 ELF, six alternating ABBA/BAAB quartets, all four
  output images or the three half-format images. Stock 128-token CTA.
- **Result:** all FP32/BF16/FP16/low-BF16 bits, tail/null output cases and
  signed zeros match. At T4095 without FP32 output, attention/FFN
  **4.252 → 4.544 / 4.340 → 4.608 ms**; with FP32 **4.639 → 5.211 /
  4.653 → 5.251 ms**. All T2047 medians also regress. LDS unchanged
  **17,408 B**, no spills; **72 → 106 VGPRs**, reported occupancy **12 → 9**.
- **Revisit:** demonstrate shared fragments without doubling live output
  accumulators, not a second run with the same storage. Production unchanged.
- **Evidence:** `agentops-k123-qual-20261210/hc-wave-cohorts-v2-result-guard/command.log`
  (`e81fe20e…`); matching `COMPLETE` and build ISA in `hc-wave-cohorts-v1-result`.

### H-phoenix-qsa-f16-integer-lattice — conditional exactness, missing hardware proof

- **Verdict:** no certified HIP path yet. The lattice differs from multiplying
  general real-valued half operands under a provisional forward-error bound.
- **Condition:** widening the original K8 codes is lossless. With query codes
  rounded to integer-valued half and capped at 8192, every exact K16 partial
  sum is bounded by **16,646,144**; the two K16 sums may be rounded once
  when joined. The proof still needs WMMA to preserve representable products
  and partial sums. RDNA3 documentation gives F32 C/D and RN-even but does not
  specify the required internal precision. Tapes/canaries cannot certify it.
- **Opportunity, not measured:** **64 → 32** WMMA issues per full key/query
  tile, ~137 ms of register-only roofline difference for 196K/+4096.
  A 12.5–12.8 MB raw-half image must be built once per layer, not per
  128-query sub-batch. Keep the existing certified split-IU8/interval path.

### H-phoenix-native-k3-odd-iu8-k256 — activation error blocks the wide dot

- **Verdict:** no HIP run for K256 one-byte operands under the frozen numerical gate.
- **Conditions:** laptop CPU replay of 4,095 original 196K L0 input rows and
  actual routes, 16 stratified experts, original IQ3_XXS GU / IQ3_S down;
  independent ggml decode plus FP64 chain.
- **Result:** pooled H/down relative RMS **0.0330/0.0410%** for the K3 FP16 model,
  **0.755/2.486%** with A8 alone, **0.970/2.648%** for the full variant. Fixed
  and adaptive odd-code shifts coincide; no clipping or nonfinite outputs.
  The A8-only arm already fails **0.2/0.3%**. No regression in speed was measured.
- **Revisit:** materially different activation representation, not a second
  weight-shift sweep at K256. [Evidence](H-qwen4-uma-agentops-gfx1103/README.md#routed-leaves-driven-by-real-196k-appends).

### H-phoenix-native-gdn-quad4c — recurrence improves, package not selected

- **Verdict:** hold this separately keyed FP32 recurrence. No deep re-prime
  or cutover based on a small attributable phase gain and lower observed TG.
- **Conditions:** B2 norm in both arms, same-ELF low-power gfx1103 32K/+4096 ABBA,
  actual 4095 batched rows, own retained policy roots; leaf uses T1025/T4097.
- **Result:** FP64 and split oracle pass, non-identical arithmetic. Recurrence
  **404/390 → 367/369 ms**, but concurrent changes in other phases prevent
  attributing the full PP difference; TG **36.58/36.55 → 22.62/29.82**.
  Within-policy IDs/W2 deterministic; cross-policy first difference at index 0.
- **Evidence:** [GDN leaf and native screen](H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).

### H-phoenix-native-deep-dispatch-budget — actual bottlenecks after QK2 and interval

- **Verdict:** live dispatch attribution only. Profiling adds ~582 ms to
  prefill wall and does not price a candidate.
- **Conditions:** `da2570cd…`, low-power gfx1103, own 195,880-token root,
  +4,096 fresh, all 16 greedy IDs and W2 7/7 match the untraced control.
- **Result:** split-IU8 collect alone **668 ms** (320 dispatches, 144 VGPR),
  qk2 attention **753 ms** (10). K3 GU and down **795/400 ms**; GU128's
  measured exact layer format covers only 8 of 40. HC D4 writer already
  avoids the proposed global FP16 round trip, and the stock Q5 GDN out
  still spends **274 ms** in 30 nonresident calls. The S128 leaf's measured
  delta extrapolates to just ~11 ms before integration.
- **Static stop for direct Q6 K16 A8:** even granting free A8 setup and full
  ISA issue, per-K16 scale reconstruction cannot be shared across the Q
  and out operands. The most favorable L3 Q+out extrapolation is ~279 ms
  with ~132 ms of unchanged WMMA issue and over 3.47B added issue slots.
  No HIP run. Reopen only if scales can move out of K16 without the routed
  K256 failure mode, or materially less work is needed.
- **Evidence:** [native dispatch trace](H-qwen4-uma-agentops-gfx1103/README.md#native-near-cap-dispatch-trace-after-the-qsa-stack).

### H-phoenix-native-q5-out-s128 — paid phase gain, no append win

- **Verdict:** no selection or deployment. Same-arithmetic leaf and
  integrated phase gain, not an end-to-end speedup.
- **Conditions:** low-power gfx1103, same `054f6b3a…` ELF, native two-digit
  QK + interval, own-policy restored roots, 32,976 and 195,880 retained,
  +4,096 fresh ABBA, +8 near-cap decline.
- **Result:** GDN out saves **8–15 ms** in every pair. Near-cap wall is
  **18 / 8 ms slower**, 32K **27 / 848 ms slower**, with lower TTFT in neither
  pair. IDs, W2, finish and compared full near-cap SAVEs match.
- **Revisit:** material operator/dataflow change, not another end-to-end
  repeat for ~11 ms. [Evidence](H-qwen4-uma-agentops-gfx1103/README.md#resident-q5-gdn-output-on-the-combined-qsa-stack).

### H-phoenix-key-owned-interval-scan — lower VGPRs and latency, below integration gate

- **Verdict:** working certified leaf; defer engine integration. No production change.
- **Conditions:** same ELF on low-power gfx1103; old interval versus key-owned
  transpose, full selector with original split-IU8 bound and weighted exact cut;
  six real 128-query tapes and 127-row error/tail controls.
- **Result:** ordered exact lists, packed interval payloads and fallback decisions
  match. **144 → 127 VGPRs**, 77 → 62 static VM instructions, same IU8 WMMA count,
  no LDS or scratch. Deep median saves **0.260/0.261/0.273 ms**, below the
  **0.3125 ms** gate. The 32K L0 leg has run-order drift. No E2E timing claim.
- **Revisit:** remove a material fraction of the epilogue issue or shared metadata
  traffic without reopening rejected precision tiers; don't repeat the same leaf.
- **Evidence:** [native interval transpose](H-qwen4-uma-agentops-gfx1103/README.md#key-owned-native-interval-scan-a-leaf-win-below-the-integration-gate).

### H-phoenix-p1-packed-query-tiling — fewer query line addresses, small leaf gain

- **Verdict:** no integration; same certified output, below the paid gate.
- **Result:** on gfx1103, six real 128-query tapes plus tails, poison and
  overflow, prep/sample/collect share a tiled Q view with exact metadata,
  fallback and ordered FP32 IDs. Full-wave Q line addresses per load
  **16→2**, but the same full-loop distinct lines and 77 static VM ops.
  The full deep selector median gains **0.074/0.093/0.049 ms**, below
  **0.3125 ms**. 32K L0 showed large order drift and a slower pooled median.
- **Revisit:** address executed scan work, not another Q-only stride
  retune. No price claim for combining this with the key-owned transpose.
- **Interior/fringe-only split (static hold):** would leave the full-wave Q/K
  reads, numerical certificate and 64 IU8 WMMAs. Budgeting 200 serialized
  cycles/wave for removed guards/address work gives ~60 ms gross at an
  illustrative 2.2 GHz, below 100 ms. No dynamic ISA count or HIP measurement;
  only revisit for a proven larger cost or residency step. The interior cut
  requires minimum committed `bid`; never elide poison/certificate tests.
- **Evidence:** [coalesced Q](H-qwen4-uma-agentops-gfx1103/README.md#coalescing-packed-selector-q-does-not-remove-much-selector-time).

### H-phoenix-native-k3-f16-odd-k256 — moving the base scale pays for another accumulator

- **Verdict:** no HIP for the full BN64 proposal. Static price, not a GPU loss.
- **Mechanism:** exact FP16 odd-times-grid lattice for IQ3, original FP16
  activations, FP32 WMMA K256 subtotal and one FP32 FMA with original GGUF
  scale. Not the A8 input scheme. IQ4_XS would need a separate RNE error gate.
- **Result:** optimistic 64 removed packed adds per lane/K256 versus 8
  scale gathers and 32 FP32 FMAs on full BN64, before reset/setup. Predicted
  VGPRs exceed the 128 ceiling for four CTAs unless enough live state is
  removed elsewhere. No new numeric replay or elapsed-time claim.
- **Revisit:** show a reduction/state schedule that avoids the extra live
  accumulator without duplicating quant decode, then pay the same real routes.

### H-phoenix-native-wave64-wmma — no compute advantage; FP16 lattice is not exact

- **Verdict:** no wave64 rewrite based on compute alone. The integer-lattice
  exactness premise for FP16 WMMA is contradicted on gfx1103.
- **Conditions:** one ELF, equal useful tiles and four unique FP32/int32
  accumulator chains, actual wave-size ISA, warm low-power gfx1103 ABBA/BAAB.
- **Result:** register-only FP16 **14.53→14.41 TF/s**, signed IU8
  **13.84→13.82 TOP/s**. From zero C, both FP16 wave modes differ in **113/256**
  integer-valued results despite exact FP16 operands; −9 comes back as
  `-0x1.1ffffcp+3`. IU8 and output guard words are exact. This does not price
  native tensor delivery or constrain the accuracy of other FP16 operators.
- **Revisit:** show a useful dataflow benefit for wave64; for a certified selector
  use an independent rigorous error bound, not ideal FP32 lattice accumulation.
- **Evidence:** [device counterexample](H-qwen4-uma-agentops-gfx1103/README.md#wave64-wmma-and-the-selector-integer-lattice-counterexample).

### H-phoenix-native-q5-nband — one decode per band is not cheaper GEMM

- **Verdict:** reject bounded B256 for dense GDN QKV/Z. No B128 repeat.
- **Conditions:** low-power gfx1103, original layer-0 Q5_K/conv, same ELF,
  native fused resident S64 versus one reused 1 MiB FP16 band, warm ABBA/BAAB.
- **Result:** paid full projection+conv+L2 **25.79→57.31 ms** at T4095 and
  **12.89→29.02 ms** at T2047; all operands, outputs/history, tail guards exact.
- **Revisit:** remove repeated X sweeps and show a useful way to reuse decoded
  weights without forfeiting native raster/cache delivery. No E2E trial.
- **Evidence:** [native column-band replay](H-qwen4-uma-agentops-gfx1103/README.md#q5-column-bands-decoding-once-did-not-pay-for-the-repeated-x-sweeps).

### H-phoenix-native-k3-sign-permute — centered-byte fold still adds VALU

- **Verdict:** no HIP for the simple register-only sign port from gfx1031.
- **Result:** packing `128 ± grid` is exact without inter-byte borrow for the
  admitted nonzero codebook. Two words cost at least eight vector operations
  instead of six plus one sign-LDS read; later half conversion remains.
  This is a static estimate, not a timed loss on gfx1103.
- **Revisit:** price a different bank-friendly layout on native IQ3_S GU;
  avoid attributing the gfx1031 MMQ result to this FP16 dataflow.

### H-phoenix-native-pmc-banks — large QK2 and IQ3_S conflict signals

- **Verdict:** scoped layout leads, no speedup claimed. Low-power gfx1103,
  native combined 195,880 +4,096. Split-IU8 collect has no LDS; sparse
  QK2/PV and IQ3_S GU report ~41% and ~24% bank-conflict events, versus
  ~0.53% for IQ4_XS GU. Some counter payloads are missing and the parser
  failed a wave-count assumption; these are not fractions of kernel time.
- **Revisit:** change only the proven same-policy LDS layout and price the
  whole leaf uninstrumented. Do not retry failed raw PV staging or a rank
  policy based on a counter ratio.
- **Evidence:** [counter controls and limits](H-qwen4-uma-agentops-gfx1103/README.md#native-memory-counters-test-the-existing-lds-layout-not-a-new-arithmetic-tier).

### H-phoenix-native-iq4-xs-pair-lut — compact lookup still needs eight LDS reads

- **Verdict:** no HIP for the simple pair LUT on the original byte layout.
- **Result:** stock half decode is 64 instruction sites per lane/K32 before
  metadata; a 1 KiB pair LUT trades about 20 VALU sites for eight dependent
  LDS reads. The ~160-site whole loop limits that static estimate; it is not
  a timing or occupancy prediction. Direct on-disk byte indexing pairs
  K with K+16, not adjacent half values. A sparse 16 KiB LUT risks residency.
- **Revisit:** show a more useful index/load dataflow or overlapping LDS
  latency, not merely a different lookup width. Keep half scale, native
  WMMA order, and FP32 accumulation; don't port legacy MMQ.


### H-phoenix-native-qk2-lds-skew — aligned query/PV LDS layout clears the leaf gate

- **Verdict:** retain in the near-cap R&D stack. Integrated phase and paired
  prefill wall gains; no broad TTFT win or cutover. Identical query-local arithmetic.
- **Result:** **MICRO** same-ELF L9 **73.660→64.886 ms** at 196K and
  **72.986→63.991 ms** at 32K, actual 4,095 distinct ranks with synthetic Q/KV.
  All ten same paid-object near-cap replays save **89.732 ms** summed paired
  medians, every full panel exact. Original 48 real outputs, fallback/poison
  and signed digits also checked. Same registers, explicit LDS and retry ISA.
- **E2E:** same-ELF low-power gfx1103 195,880/+4096 ABBA, retained own-key
  prefixes: **616.6→625.1 PP**, QSA attention **771/773→680/680 ms**, prefill
  wall **52/129 ms** saved. TTFT mixed; 32K aggregate regressed, with one
  positive pair. IDs/W2/finish and full near-cap SAVE hashes match, +8
  declines, guard `[]`. No phase or wall gains booked across unmatched runs.
- **Evidence:** [native LDS layout screens](H-qwen4-uma-agentops-gfx1103/README.md#native-lds-layout-screens-qk2-clears-the-gate-iq3_s-sign-pairs-do-not).

### H-phoenix-native-k3-sign-pair — narrower gather, small paid gain

- **Verdict:** hold under the frozen 1.5 ms/layer gate, despite exact GPU bits.
- **Result:** **MICRO** original L8 IQ3_S GU + stock IQ4_XS Down, real 196K
  4,095-row input and 256-expert bank, **0.844 ms** median paid saving. The
  sign gather shrinks b128→b64, LDS 15,360→13,312 B, 107 VGPRs unchanged;
  the two grid lookups remain. No basis to multiply conflict% by GPU time.
- **Revisit:** solve both indexed gather streams or widen actual layer
  coverage with a materially different layout before paying for integration.

### H-phoenix-native-k3-wide-iq3s — fewer tiles, below the paid gate

- **Verdict:** hold. Extending the serial 128-token GU to IQ3_S does not
  clear 1.5 ms per tested layer. Do not extrapolate to IQ4_XS GU.
- **Result:** **MICRO** 780M, same original L8/196K 4,095-row route and
  activation tape as the IQ3_S sign-pair experiment. GU tiles 666→425,
  155 VGPRs, 24,576 B LDS, no scratch. GU + unchanged IQ4_XS FP32 Down
  saves **1.255 ms** paired median (1.212–1.286 ms); H/Dm and guarded
  transition cases exact. No paid BF16 combine or E2E.
- **Evidence:** [native LDS layout screens](H-qwen4-uma-agentops-gfx1103/README.md#native-lds-layout-screens-qk2-clears-the-gate-iq3_s-sign-pairs-do-not).

### H-phoenix-native-qk-iu4-digits — a faster opcode is not a faster PV chain

- **Verdict:** hold before HIP. This estimate covers packed sparse QK,
  not the previously measured routed Q4_K IU4 down path.
- **Result:** **EST** pack two signed nibbles of a signed Q8 code into the
  idle GQA rows. K needs the physical Q4 lane swizzle; the centered low
  Q digit requires an exact `8 * sum(K)` correction. At the measured
  register-only IU8/IU4 roofs, the examined L9 panel's QK matrix work
  alone projects **8.87→4.77 ms**; even that ideal **4.1 ms** saving is
  less than the **8 ms/layer** review gate before packing, correction,
  softmax and PV. A 12-bit variant issues two IU4 WMMAs, above the single
  IU8 issue-only time. No operator-quality or throughput claim.
- **Revisit:** show a reduction in full attention work, not an IU4 TOPS
  extrapolation or a downgrade to one-byte Q without a quality case.

### H-phoenix-native-hc-bridge — selective BF16 moves enough bytes at T4095

- **Verdict:** positive 32K integrated screen, mixed attributed phase gain;
  hold private. No 196K screen or cutover yet.
- **Result:** **MICRO** D4 write, original Q6_K upmix, D4 write with seeded
  finite inputs, **13.250→11.822 ms** at T4095 (paired 1.422 ms),
  **6.695→5.912 ms** at T2047. Original FP32 final residual preserved as a
  format; relative L2 change 0.1523% for the short fixture. CPU RNE shadow,
  FP64 samples and both D4 canaries passed.
- **E2E:** same-ELF 32,976/+4096 gfx1103 ABBA with 38 admitted pairs and
  actual native Q8 consumers: **665.1→675.5 PP**; PP wall saved **142/47 ms**,
  TTFT **168/266 ms**, HC read+combine **−6/+59 ms**. Other phases also moved.
  +8 declined, same-policy IDs and W2 repeated, cross-policy first ID differs,
  guard `[]`. No standalone gain booked at 196K.
- **Revisit:** combine with a materially faster native package before paying
  a deep ladder solely for this bridge. Use its own numerical key and root;
  check cuts, short tools, vision and real task quality before release.
- **Evidence:** [leaf](H-qwen4-uma-agentops-gfx1103/README.md#compact-hc-bridge-clears-the-long-panel-leaf-gate),
  [32K integrated result](H-qwen4-uma-agentops-gfx1103/README.md#native-hc-bridge-priced-at-32k-phase-gain-not-isolated).

### H-phoenix-native-ple-first-join — the combine interval includes a host gather wait

- **Verdict:** native near-cap critical-path lead; more blocking threads
  improve both pairs but miss the frozen first-panel gate. No default change.
- **Trace:** same own-key restore and tape twice in fresh skew gfx1103 worker,
  195,880/+4096. L0 FFN-write to L1 PLE dispatch gap **409.543→78.908 ms**;
  combine interval **685→355 ms**, whole-GEN GPU interval union only
  **24.76 ms** apart. Source joins the PLE future at L1. The trace is not a
  PP price or attribution to disk service alone.
- **E2E:** untraced 16/32/32/16 `O_DIRECT` submitters, two requests per
  process. First prefill wall savings **122.5/155.7 ms**, repeat
  **58.9/41.4 ms**; 150 ms required in both first pairs. All IDs, W2,
  finish, admitted panel and original bounded Q8_0 representation match;
  guard `[]`, production active. Same-tape repeat is not a new tool result.
- **CPU screen:** bounded Linux AIO with 256 outstanding requests works
  on the original file but loses **238–277 ms first**, **78–81 ms repeat**
  to 16 blocking threads in the same actual 4,095-row gather; matched raw
  and decoded hashes and 45,380 reads in each first panel. Not GPU wall.
- **Revisit:** only with a dataflow that cuts genuinely required IO or
  overlaps the first gather; don't repeat queue-width sweeps or integrate
  this AIO schedule on facility support alone.
- **Evidence:** [dispatch gap and paired screening](H-qwen4-uma-agentops-gfx1103/README.md#the-first-near-cap-append-waits-for-the-engram-gather).

### H-phoenix-native-pv-small-mass — negligible whole panels are rare across GQA heads

- **Verdict:** no HIP. Even an optimistic offline upper bound does not
  support a material rank64 PV skip under the chosen mass budget.
- **Result:** 48 actual rows at 32K/196K, final denominator known for free,
  all eight heads must qualify. At 196K L0/L5/L9 the necessary filter
  allows **0/2/0 of 528** at mass 0.001, and none at 0.0005 or 0.0001.
  Below the 25% gate; no new numerical mode or timing implied.
- **Evidence:** `u1-v-panel-mass-oracle-v1-result/report.json` (`211bce97…`).

### H-phoenix-native-projection-traffic-triage — preserve the useful existing dataflow

- **Verdict:** static stops, not measured regressions. For S64 Z, a dedicated
  producer-wave K32 pipeline adds **512 MiB** of logical activation reads and
  **1.5 GiB** of useful LDS transactions for **192 MiB** fewer logical raw
  weight reads, and the proposed 64-column slice is too narrow for the fused
  complete-head QKV consumer. For an activation transpose, stock waves
  already fully populate four aligned 128 B spans; the copy adds 32 MiB.
- **GDN Z consumer:** fused Z→B2 must add no more than about **0.63 ms** to
  projection to save 1.5 ms/layer against 63.786 ms of measured B2 over 30
  calls. No credible head-wise epilogue yet; independent branch overlap is
  a different mechanism.
- **K3 IQ4_XS wide payload loads:** b128 already present in native ISA;
  8/24-byte payload offsets and 136-byte stride do not prove 16-byte
  alignment. No new alignment hint or HIP run.
- **Evidence:** [native static screens](H-qwen4-uma-agentops-gfx1103/README.md#native-layout-opportunity-screens-that-did-not-warrant-hip-work).

### H-phoenix-native-gdn-z-overlap — distinct streams, too little paid overlap

- **Verdict:** no integration for the tested fork/join. Original L0 Q5 weights,
  seeded input/state, same native gfx1103 device images and output consumer.
- **Result:** end-to-end leaf ABBA/BAAB save **0.635 / 0.671 ms** at T4095
  with LD4160, **0.675 / 0.712 ms** at LD4096, and **0.357 / 0.332 ms**
  at T2047. Serial reorder alone is neutral. All checked output/state/history
  bits, canaries and FP64 oracle pass. Below the **2.5 ms/pair** gate; no
  instrumented overlap or full-engine timing inference.
- **Evidence:** [paid GDN fork/join leaf](H-qwen4-uma-agentops-gfx1103/README.md#gdn-z-and-recurrence-overlap-only-a-small-fraction-of-their-cost).

### H-phoenix-native-q5-subnormal — exact packed decode, small Z leaf gain

- **Verdict:** no Q5 integration. Reusable measured opcode result on gfx1103:
  `v_pk_fma_f16` preserves the tested subnormal operands at mode 3/RN.
  This offers no proof about FP16 WMMA summation.
- **Result:** three shifts each pass 157,696 software RN16 words and the
  deliberately flushed control. Paid original L0 Z S64, seeded X, T4095:
  pooled **8.177→7.983** or **8.149→7.952 ms** with `2^21`/`2^20` scale
  lift; the `2^20` reversed pair loses with a slow first leg. All original
  FP16 operand bits, FP32 outputs and padding pass. Good quartets save ~0.2 ms,
  far below the combined **80 ms** opportunity gate. A `2^21` exception is
  rare per wave but present in every QKV and out tensor; a fallback vote is
  not free. No more Q5 shifts or integrated replays on this evidence.
- **Evidence:** [opcode, original-weight census and Z price](H-qwen4-uma-agentops-gfx1103/README.md#packed-fp16-subnormal-operands-work-but-the-q5-z-gain-is-small).

### H-phoenix-native-k3-xreuse4 — X reuse doubles accumulator pressure

- **Verdict:** no device launch. Four-wave BN64 IQ3_S with two output
  groups per wave cuts repeated LDS X addresses, but pinned gfx1103
  device compilation uses **189 VGPRs / five estimated waves per SIMD**
  (stock 107 VGPRs), outside the ≤168 / ≥6 gate. Do not select or infer
  output parity from the unchanged per-output K16 order.
- **Revisit:** shorter live accumulator or decode ranges without extra
  product traffic, not a larger CTA retaining the same live state.
- **Evidence:** [native K3 register screen](H-qwen4-uma-agentops-gfx1103/README.md#routed-activation-reuse-hits-the-register-limit).

### H-phoenix-gdn-qk-cta-order — Q/K locality is real; wall savings are small

- **Partial, Radeon 780M:** on the native H13 + Z-retire carrier (32 value heads,
  16 Q/K heads), grouping four CTAs per Q/K head cuts T4095 fetches from
  213.22 to 164.24 MiB, but the complete L0 chain saves only 0.021 / 0.023 ms
  at LD4160. State, history, raw Y, B2 and output remain byte-identical.
- The deep ABBA wall gain did not repeat in BAAB (688.9 → 688.8 PP first,
  683.9 → 682.7 PP repeat); slice-interleave also lost on repeat. No new frontier.
- An eight-wave CTA sharing a single Q/K load across sibling heads is exact but
  **loses** 0.754 / 0.776 ms in recurrence. No additional sync or wider-CTA
  dispatch. [Mappings, integrated comparisons and receipts](H-qwen4-uma-agentops-gfx1103/gdn-qk-cta-order.md).

### H-phoenix-native-gdn-factored-decay — VOPD reduces the removable issue cost

- **Verdict:** static stop. With 45 removable issue slots per admitted
  row and 75% ideal admission, the 327 ms recurrence gives **28–41 ms**,
  or **46 ms** with optimistic re-pairing, before reciprocal and control.
  Below the **50 ms** gate. The deep gate fixture is not a model histogram.
- **Evidence:** [native arithmetic triage](H-qwen4-uma-agentops-gfx1103/README.md#stop-two-more-native-arithmetic-screens-before-gpu).

### H-phoenix-native-pv-iu4-digits — native issue roof does not pay for packing

- **Verdict:** static stop against QK2 + skew, not a measured regression.
  Deep L9 optimistic **~8.5 ms gross** at peak rates and fully exposed
  additive savings for a **>8 ms net** gate, before new P scaling/digits,
  V transpose and reconstruction. Accuracy thresholds were not tested.
- **Evidence:** [native arithmetic triage](H-qwen4-uma-agentops-gfx1103/README.md#stop-two-more-native-arithmetic-screens-before-gpu).

### H-phoenix-native-k3-iq3s-subnormal — real L8 gain below the gate

- **Verdict:** no integration. Original IQ3_S p4, unchanged FP16 operand
  math and IQ4_XS Down, real T4095 196K L8, two actual GU launches.
- **Result:** 659 fast tiles, seven stock fallback tiles. Corrected GPU
  code matches H/Dm bits and guards; **1.197 ms** paired full-chain gain
  plus **1.93 µs** extra host packing, short of the **1.5 ms** gate.
- **Reusable finding:** the initial Clang 24 build narrowed the lifted
  odd factor itself to FP16, yielding Inf and all-NaN fast outputs. Check
  emitted operand precision; explicit FP32 VGPR materialization fixes
  this case. Do not retry the same precision/shift or infer append PP.
- **Evidence:** [signed-subnormal K3 price](H-qwen4-uma-agentops-gfx1103/README.md#signed-subnormal-k3-decode-saves-120-ms-on-one-real-layer).

### H-phoenix-native-reset-package — deep paired gain, not an absolute PP record

- **Verdict:** accept this measured R&D package point, not a serving cutover or
  proof of 700 PP. Two-digit QK/interval with paid LDS skew, BF16 HC bridge and
  wider direct Engram scheduling measured together, not summed leaves.
- **Result:** same-ELF guarded gfx1103 ABBA, own restored roots, 195,880/+4096
  **595.9 → 623.5 PP**; PP wall −285/−324 ms, TTFT −577/−324 ms. 32K wall
  pairs split. Attention phase −92/−94 ms deep; combine includes host PLE wait.
  The absolute near-cap value is lower than the historical 634.8 PP run. Same
  recipe IDs/W2 repeated; minimum free VRAM 2,428.8 MiB; no quality claim.
- **Warm-worker ABBA:** same ELF/roots/flags, 32K ahead of both deep requests:
  near-cap **639.1→654.9 PP** first-at-depth, **634.1→650.2 PP** same-tape
  repeat. Wall −99/−212 and −113/−206 ms respectively. Deep TG is 2–3%
  lower with 7/7 W2 unchanged. 32K B **690.4 PP**; one slow A leg prevents
  a typical percentage claim. Guard `[]`, min free VRAM 2,427.6 MiB. This is
  the new measured native landmark, not a cutover or 700 PP.
- **Evidence:** [fresh-worker package](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#paid-package-deep-pairs-win-prior-absolute-best-still-stands),
  [warm-worker frontier](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-warm-worker-frontier-6549-pp-at-196k).

### H-phoenix-selector-true-cut — sample floor is only part of the one-byte problem

- **Verdict:** CPU oracle; do not promote one byte or the tested projection
  certificate. Per-32 scales could support a different cheap *exact* filter
  if a strong paid cutoff is available.
- **Result:** six 128-query real R2 tapes, true weighted kth score supplied
  free. Single-scale L5 7,960 → 3,193 mean candidates but 8/128 rows still
  exceed 4,096; L9 7/128. Per-32 L5 free-cut 2,274 mean and zero overflow,
  but rescoring 1,024 keys from one exact anchor per 16 rows still overflows
  69/128. Rank-96 query PCA plus residual-norm bound, even with free exact
  cutoff, overflows all near-cap rows.
- **Evidence:** [cutoff and projection oracles](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#qsa-omission-screens-the-cutoff-matters-but-the-cheap-proof-must-be-paid).

### H-phoenix-pv-key-compaction — arbitrary key omission is not a small perturbation

- **Verdict:** CPU oracle on 48 original rows; no small-error 25% pre-QK
  omission path established. This is not a task-quality regression result.
- **Result:** near-cap per-layer median worst-head omitted mass lower bound
  **0.93–2.62%** to remove a quarter of keys even with independent optimum
  per head; the common-set free-score heuristic changes output **0.56–1.80%**
  relative L2 by layer median. Do not retry fixed-panel skips on this basis.
- **Evidence:** [QSA omission screens](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#qsa-omission-screens-the-cutoff-matters-but-the-cheap-proof-must-be-paid).

### H-phoenix-native-dense-whole-image — whole FP16 staging loses with both GPU consumers

- **Verdict:** no integration. Original Q5_K L0, gfx1103/ROCm 10.2/low-power.
  The full image removes repeated decode and the old strip's serial X sweeps
  but does not reduce paid latency with either tested consumer.
- **Result:** with per-call expansion, rocBLAS Z/out/raw QKV at T4095
  **8.09/9.13/16.29 → 43.00/46.66/86.52 ms**; staged native WMMA with the
  original X raster and fused QKV consumer **25.79 → 37.52 ms** (T2047
  **12.98 → 19.70 ms**). The latter matches QKV/conv/L2, Z and history bits;
  the library variant passes sampled FP64 and guards, not stock bit parity.
- **Revisit:** show a more compact representation or different material
  on-chip reuse. Don't repeat this FP16 storage/raster or infer a vendor
  kernel's ISA from latency. [Evidence](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#dense-whole-matrix-staging-removing-repeated-decode-still-loses).

### H-phoenix-selector-self-seed — current-query midpoint witnesses recover the cutoff

- **Verdict:** positive CPU work/contract screen, not an engine win. Changes
  the premise of the rejected one-byte selector, not a retry of the old anchor.
- **Result:** 64-bin histogram around the top 768 per-32-scale midpoints,
  exact seed scores and full weighted cutoff reproduce all 768 real ordered
  lists. Deep 845–864 mean seeds and 1,345–2,274 unique exact scores; no final
  over-cap rows. Pre-seed peak is 10,240 records, so bounded staging is new
  cost. Cheap lower-endpoint cutoff alone still overflows 124/100 rows on
  L5/L9. Existing split+interval may exact-score fewer keys; only the full
  cheap-scan-plus-seed route could pay for this new stage.
- **Evidence:** [native self-seed screen](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#a-stronger-cutoff-from-the-current-query-not-a-prior-anchor).

### H-phoenix-selector-self-seed-postscan — compact passes still leave no scan budget

- **Verdict:** no selector integration of the tested postscan. The midpoint
  witness works, but the executed GPU stages are too expensive relative to
  full split+interval on the same tapes.
- **Result:** 384 real 196K ordered lists match on gfx1103. Compact seed/survivor
  lists reduce postscan medians to **2.087/3.127/2.652 ms** at L0/5/9 from
  5.262/7.042/6.247 ms raw-grid. These omit the cheap scan and final ordering.
  Historical whole selector **3.118/3.675/3.007 ms**, leaving **1.031/0.548/
  0.355 ms** for the missing work; ~0.41 ms arithmetic alone at measured IU8
  peak is a scale estimate, not a paired GPU price or hard bound.
- **Revisit:** substantially different witness/transport with fewer record
  and exact scoring stages. No width/histogram sweep under the same design.
  [Evidence](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#paying-for-the-self-seed-after-the-scan).

### H-phoenix-native-k3-wide-three-formats — FP32 width wins; packed sums fail the precision gate

- **Verdict:** accept exact FP32 width for integration screening only;
  reject the tested full-K packed FP16 sum. No end-to-end conclusion.
- **Result:** original 196K/4,095-row L0/8/16 chains on gfx1103 with BF16
  Down and a fixed-weight combine proxy: bitwise FP32 BN128 savings
  **2.50/2.19/1.50 ms**; packed FP16 **3.93/3.83/2.56 ms** but
  **0.560–0.604% H, 0.585–0.688% Dm** relative RMS. No nonfinite/guard
  errors. Pack width does not account for the whole speedup; compare to the
  exact BN128 control. The prior single-format GU-only leaf omitted the
  Down/packing effects.
- **Revisit:** use FP32 wide as the exact comparator; change accumulator
  lifetime without accumulating the full K in FP16. Do not extrapolate leaf
  time directly to PP.
- **Evidence:** [structural routed cycle](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#structural-routed-cycle-wider-register-reuse-with-precision-separated).

### H-phoenix-native-k3-delivery-and-retirement — narrower handoffs do not accelerate the paid chain

- **Verdict:** no integration for striped transit, register-only Down stores,
  K32 ping-pong, output-slab retirement or GU/Down launch cohorts. Keep the
  exact BN128/64 span as the positive routed result.
- **Conditions:** low-power gfx1103, original L0/L8/L16 banks, real
  196K/T4095 inputs, BF16 Dm and paid FP32 slot gather, alternating GPU-event
  ABBA/BAAB. Every checked output bit and canary matches.
- **Result:** K64-striped transit loses **0.36–0.44 ms** against stock; X-only
  loses **0.51–1.01 ms**. Against wide, register Down stores lose
  **0.22–0.36 ms**, ping-pong K32 loses **2.58–3.02 ms**. Down slabs of 512/128
  columns lose **0.52–0.92 / 12.78–15.32 ms**; 16 GU/Down tile cohorts lose
  **1.60–2.28 ms**. These differences are between paired medians within each
  leaf suite, not integrated wall-time predictions.
- **Revisit:** show a reduction in issued operand work or delete mandatory
  Dm traffic; shrinking the retirement interval or moving the same bytes
  between LDS and lane exchanges is not sufficient.
- **Evidence:** [structural routed cycle](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-routed-span-and-delivery-controls).

### H-phoenix-native-k3-compact-half-lut — less decode arithmetic, slower chain

- **Verdict:** no integration. Do not retry the same wider LDS lookup.
- **Conditions:** low-power gfx1103; exact BN128/64 control, L0/L8 original
  full banks and real deep T4095 route tapes, paying BF16 Down and combine.
- **Result:** local binary16 magnitude lookup and packed sign masks keep
  the same global image and outputs bitwise, but lose **0.919/0.584 ms**
  on L0/L8. All settled quartets lose, guards and canaries pass.
- **Revisit:** remove dependent loads or enable materially different
  register reuse without returning to a widened global weight image.
- **Evidence:** [structural cycle](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-exact-span--selector-transpose-6742-pp-at-196k),
  `k3-compact-lut-v1/{COMPLETE,guard-L0-lut,guard-L8-lut}`.

### H-phoenix-native-k3-combine-hc-retire — deleting `bo` does not repay serial HC rows

- **Verdict:** no integration for the one-token-CTA sequential HC consumer.
- **Conditions:** low-power gfx1103; same-ELF span + selector transpose,
  both arms with 32K primer and identical 195,880-token B roots; +4,096 ABBA.
- **Result:** eliminate the FP32 combine buffer on 38 trunk layers;
  first-depth **676.1 → 671.4 PP**, repeat **671.9 → 667.7 PP**.
  Greedy IDs, W2 and finish match; guard passes. The route BF16 Dm
  stream remains, and no full-state or task qualification was attempted.
- **Revisit:** remove substantially more mandatory traffic or show a
  retirement layout that retains independent HC parallelism.
- **Evidence:** [structural cycle](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-exact-span--selector-transpose-6742-pp-at-196k),
  `k3-hc-retire-paid-v1-result{,-guard}`.

### H-phoenix-native-k3-nibble-lift — exact code lift saves repeat decode, not yet integrated

- **Verdict:** two positive paid IQ3 leaf controls; no model-wide dispatch result.
- **Conditions:** low-power gfx1103; original 256-expert L0/L8 weights and
  real 196K/T4095 inputs, same BN128/64 F32 accumulation and BF16 Dm.
- **Result:** same-size row-16/K64 byte permutation saves **0.30–0.39 /
  1.00–1.02 ms** in settled quartets. The 4.1875-bit nibble image (up from
  3.0625/3.4375) saves **1.85–1.87 / 2.58–2.84 ms** in separate settled
  quartets. The lift keeps the exact signed IQ3 magnitudes and scales but
  bypasses separate IQ3 grid/sign LUTs; not a new quantization. All H, Dm,
  combine and canaries match. Conversion, memory and decode not priced.
- **Revisit:** one admissible backing layout, or a bounded lift whose cost
  and overlap are paid. Add non-IQ3 coverage before claiming whole-chain gain.
- **Evidence:** [structural cycle](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-exact-span--selector-transpose-6742-pp-at-196k),
  `k3-compact-lanes-v1`, `k3-nibble-lift-v1`.

### H-phoenix-qsa-q4-low-digit — partial low correction still floods the selector cutoff

- **Verdict:** CPU work screen fails for the tested cap/sample policy; no HIP price.
- **Mechanism:** exact IU8 high product, approximate signed IU4 low product,
  Cauchy residual certificate in addition to the stock key/query bound.
- **Result:** original six tape score intervals contain the FP32 tree and
  all certifying rows retain ordered IDs. With the best tested step 16 K32
  bound, deep fallback counts **1/75/24 of 128**, versus split **0/1/0**;
  L5 mean candidates **4,253 vs 2,958**. Aggregate and step 12/20 are no better.
- **Revisit:** substantially cheaper certificate or cutoff/overflow dataflow;
  do not implement the same candidate work in HIP hoping for an IU4 gain.
- **Evidence:** `qsa-q4low-hybrid-v1/report.json`.

### H-phoenix-native-k3-independent-waves — skipping staged X/H is much slower

- **Verdict:** no integration for duplicated canonical global activation loads.
- **Conditions:** low-power gfx1103; archived real L0/L8/L16 near-cap T4095
  panels. Exact FP32 BN128/64; same weight image within each pair (lifted
  IQ3 at L0/L8, original IQ4_XS/Q4_K at L16), same BF16 and combine.
- **Result:** remove main-loop CTA barriers, keep the same output layout.
  Settled B-minus-A **14.51–14.57 / 14.55–14.63 / 15.17–15.20 ms**;
  all output bits and canaries match. Not a rejection of removing a
  barrier while still sharing one copy of each operand.
- **Revisit:** show a shared ingress that retains the original load reuse.
- **Evidence:** `k3-independent-waves-v1/{COMPLETE,guard-L*-direct}`,
  [structural cycle](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-exact-span--selector-transpose-6742-pp-at-196k).

### H-phoenix-native-k3-k64-double-bank — one shared ingress barrier saves a little

- **Verdict:** accept small exact leaf gain from K64 LDS double bank, not
  from reordering the low and high products across N16 accumulators.
- **Conditions:** low-power gfx1103; exact original-byte BN128/64 and
  BF16/slot-combine, actual 196K/T4095 L0/L8/L16. Stable quartets only;
  the first A of each series was anomalously slow.
- **Result:** K64 double-bank saves **0.26–0.34 / 0.21–0.24 / 0.21–0.27 ms**,
  whereas K16 product interleaving loses **0.48–0.57 / 0.71–0.77 /
  0.73–0.79 ms**. Bitwise H/Dm/combine and guards. Unlike the failed K32
  ingress, K64 matrix and weight grouping are unchanged.
- **Evidence:** `k3-wmma-interleave-v1/{COMPLETE,guard-L*}`.

### H-phoenix-native-qsa-stream-overlap — selector and attention slices do not repay the fork

- **Verdict:** no integration for 8×512 stream overlap. No demonstrated
  wall improvement against a stable matched control.
- **Conditions:** low-power gfx1103; span/transpose in both arms, skew QK2,
  32K primer then 195,880/+4096 and repeat, same ELF and roots, ABBA.
- **Result:** summed deep QSA phase vs first serial worker **+25–27 ms**
  and **+17–20 ms**; wall **+75–85 / +58–72 ms**. The second serial worker
  slows in unrelated phases too, so aggregate deep means cannot establish
  an overlap win. IDs/W2/finish match and guard `[]`.
- **Revisit:** show a more complementary producer/consumer resource mix or
  remove work; don't sweep slice sizes on this ambiguous mean.
- **Evidence:** `k3-qsa-overlap-paid-v1-result{,-guard}`, `COMPLETE`.

### H-phoenix-native-k3-signed-grid — original-byte lookup wins are small and format-dependent

- **Verdict:** no integration. Original IQ3 bytes, SGN-normalized LUT replacing
  both sign expansion and magnitude gather; not the separate FP16 magnitude
  and sign-mask LUT.
- **Result:** L0/L8 196K/T4095 chain, matched BN128/64 and postops. Signed-byte
  form loses **0.02–0.07 ms** on L0 and saves **0.21–0.28 ms** on L8; signed
  half form saves **0.16–0.27 ms** on L0 and loses **2.57–2.72 ms** on L8.
  Bitwise outputs and canaries; settled quartets, low-power gfx1103.
- **Evidence:** `k3-signed-grid-v1/{COMPLETE,guard-*}`.

### H-phoenix-native-k3-span192-256 — less repeated weight delivery, slower compute

- **Verdict:** reject larger exact FP32 spans on this 8-wave mapping.
- **Conditions:** same real original three banks and T4095/196K routed replay;
  split by actual expert counts, leave BN64 and BN128 on short/remainder spans.
- **Result:** BN192 loses **6.84–6.90 / 7.93–8.03 / 8.17–8.20 ms** (L0/8/16),
  BN256 loses **9.00–9.03 / 10.58–10.73 / 10.00–10.05 ms**. Outputs match
  bitwise; guards clean. No E2E run for either rejected plan.
- **Revisit:** meaningfully less accumulator live state or different reuse
  without these per-cell FP32 register costs; not broader tail geometry.
- **Evidence:** `k3-span-256-v1/{COMPLETE,guard-*}`.

### H-phoenix-native-k3-bf16-block-retire — earlier packing and grouped retirement are format-sensitive

- **Verdict:** no selected epilogue. Packing BF16 before the block exchange
  and issuing vector8 stores for 32/64 token rows at a time avoids some
  barriers, but is not a material chain win. Original weights, BN128/64.
- **Result:** settles at +0.17–0.21 ms on L8, loses 0.22–0.29 ms on L0 and
  0.06–0.19 ms on L16. Three real 196K/T4095 layers; bit parity and canaries.
- **Evidence:** `k3-bf16-retire-block-v1/COMPLETE`, clean guards.

### H-phoenix-native-k3-half-scale-formation — removing FP32 metadata round-trips does not pay

- **Verdict:** reject standalone half-scale formation. For finite original
  blocks the small scale coefficient is exactly representable in half, so one
  packed half multiply emits the same FP16 scale/bias. K16 ordering unchanged.
- **Result:** 0.01–0.19 ms losses on three installed native format pairs.
  Combining it with K64 double-bank saves 0.06–0.32 ms vs stock, no better
  evidence than double-bank alone. All outputs and guard words bitwise.
- **Evidence:** `k3-scale-direct-v1/COMPLETE`, clean guards.

### H-phoenix-native-k3-k128-direct-ingress — same weights, selective route gain

- **Verdict:** eligible for an integrated screen, not runtime selection yet.
  Two K64 segments use one directly staged K128 activation tile; no doubled
  live FP16 operands across iterations, original quant bytes and K16 products.
- **Result:** settled L0/L8/L16 gains **0.39–0.40 / 1.11–1.28 / −0.09 to
  +0.01 ms**. All H, Dm, combine bits and canaries match. Not a PP price or
  an IQ4_XS→Q4_K improvement. This is native K3, not the earlier MMQ K128 plan.
- **Evidence:** `k3-k128-direct-stage-v1/COMPLETE`, clean guards.

### H-phoenix-native-k3-token-major-retire — better combine locality does not pay for scatter

- **Verdict:** reject both tested token-major layouts. The claim that the
  ordered combine would repay scattered Down retirement now has a paid test.
- **Result:** with the true-size BF16 vector gather and original order,
  expert→token/rank costs **0.14–0.31 ms** extra on all three original pairs;
  interleaving the eight ranks by D128 increases losses to **0.45–0.66 ms**.
  Reads/writes remain mandatory; exact H/Dm/combine, clean canaries and guards.
- **Evidence:** `k3-token-retire-v1/COMPLETE`.

- **Integrated ingress follow-up:** selective K128 plus K64 double-bank on the
  exact span+selector baseline measured **673.6→678.7 PP first**,
  **669.6→675.7 PP repeat** at 195,880/+4096. Details, outlier and attribution:
  [strategic reset](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-selective-ingress-6787-pp-at-196k).
  This is a joint policy; no independent E2E speed claim for either ingress.

### H-phoenix-native-k3-fixedpoint-retire — Dm eliminated, global rank updates cost more

- **Verdict:** no selected policy. Deleting the BF16 Dm buffer and ordered
  gather is not a win with one global atomic per weighted rank contribution.
- **Conditions:** real 196K/T4095 L0/L8/L16 banks/captures, unequal
  diagnostic weights, BF16-rounded terms, bounded Q23 accumulation with a
  charged clear and FP32 unpack. Not live router weights or exact residual math.
- **Result:** exact H; combine relative RMS **0.00030–0.00041%**. The first
  control was slow; settled direct-register quartets lose **3.40–3.92 ms**,
  LDS-coalesced quartets lose **0.94–1.18 ms**. Canaries, term bound and guards
  pass. Do not retry per-rank global atomics without less issued update work.
- **Evidence:** `k3-fixedpoint-retire-v1/{COMPLETE,bench.log,guard-*}`,
  timing log `33834717…`.

### H-phoenix-native-k3-16wave — sharing activation across more output rows loses

- **Verdict:** reject 512-thread output-row supertiles. No extra accumulator
  chains per lane, unlike the previous multi-output wave experiments.
- **Conditions:** full paid IQ3_XXS, IQ3_S, IQ4_XS chains on real deep panels.
  Matched BN128/64 and ingress policy; double paired GU rows or Down rows
  per CTA, not N/token expansion. All output bits and canaries match.
- **Result:** after the first cold quartet, GU-only loses **2.55–6.00 ms**,
  Down-only **1.40–2.67 ms**, paired **4.57–7.59 ms**. Keep the 8-wave mapping
  over these 16-wave variants on gfx1103; less global activation reuse did
  not mean lower latency. No E2E run.
- **Evidence:** `k3-16wave-v1/{COMPLETE,guard-*}`, guard `[]` for all nine cases.

- **Inverse wave-count control:** 128-thread tiles halve output rows and
  allow finer block placement, but cost **6.19–13.15 ms** across the same three
  paid chains with both stages changed. Each stage loses separately too,
  after cold controls. Bitwise H/Dm/combine and guards pass.
  `k3-4wave-v1/{COMPLETE,guard-*}`. No wave-count sweep under the same plan.

### H-phoenix-selector-four-head-lane-pack — smaller register live state does not repay shorter key tiles

- **Verdict:** no selector integration. Packs four query heads along the
  WMMA dimension, four queries per wave, and keeps eight instead of 32
  live FP32 head results per lane. Preserve the integer score, original
  head summation order and interval certificate. Tests direct key reads
  and a shared 2 KiB key tile across four query waves.
- **Result:** debug endpoint/record fixtures and six original ordered tapes
  match. Both narrower tiles lose against the incumbent key-owned transpose
  on all three settled deep tapes, by roughly **0.16–0.32 ms per 128 queries**
  in whole-selector event pairs/runs. Direct/LDS kernels use **71/70 VGPRs**
  and no scratch; register count alone did not predict the chain.
- **Evidence:** `k3-qsa-head-packed-v1-result{,-guard}`, `COMPLETE`.

### H-phoenix-native-k3-aligned-fetch — alignment hints alone do not cut the routed path

- **Verdict:** no dispatch change. Original 196K L0/L8/L16 banks on the
  selective-ingress plan, identical H, BF16 Dm, ordered combine proxy and
  canaries. IQ3 alternates proven-aligned dwords with half pairs; IQ4_XS
  and Q4_K use the proven 8/16-byte payload alignment.
- **Paid settled pairs:** L0 saves **0.06–0.11 ms**; L8 ranges **−0.07 to
  +0.01 ms** and L16 loses **0.04–0.17 ms**. This changes neither logical
  read count nor cross-row layout. Receipt `k3-compact-aligned-ingress-v1`.

### H-phoenix-native-k3-branchless-fragment — unmasked tail work and shorter B scopes lose

- **Verdict:** no integration. Full tile loop, independent K16 activation
  reads, same ascending FP32 WMMA order, activation ingress and original
  compact weights, including on partial tiles whose extra rows are zero.
- **Paid settled pairs:** routed leaf loses **9.50–9.58 / 9.10–9.25 /
  7.52–7.71 ms** on L0/8/16. Bitwise H/Dm/combine and clean guards.
  This measures the combined schedule, not the separate cost of the guards
  or the load lifetimes. `k3-compile-fragment-v1/COMPLETE`.

### H-phoenix-native-k3-untraced-control — selective ingress remains a small warm gain

- **Verdict:** no instrumentation explanation for the remaining wall gap.
  Same ELF, 32K primer, B roots, transposed selector, span and W2 on both
  arms; no prefill GPU timeline. Turning on selective ingress takes the
  deep ABBA mean **674.3→674.9 PP**, repeat **670.5→671.3 PP**; pairs
  **+20.1/−9.8 ms** first, **+13.3/+1.2 ms** repeat. All IDs, admission,
  acceptance and finish match. Use the spread across both traced and
  untraced controls; the earlier ~55 ms is not a guaranteed wall gain.
- **Evidence:** `k3-activation-untraced-v1-result{,-guard}`, report
  `d5f4685c…`, guard `[]`, serving restored. The >700 PP 32K primer is
  not the near-cap target.

### H-phoenix-native-route-mass — negligible Qwen4 rows at a small omission budget

- **Verdict:** no small-mass pruning candidate. Real 195,880/+4096 B trace,
  all 40 MoE layers and all 4,095 batched rows, original top-8 normalized
  router weights read back as BF16. An oracle that drops the smallest
  weights while staying within each row's budget removes **0.066%** of
  assignments at 4% mass, **0.507%** at 6%, and **3.110%** at 8%.
  Removing **22.0%** of assignments takes a budget as high as 20% mass;
  the trace does not show downstream error or task safety for that policy.
  These are row counts, not measured speed or ceilings accounting for tile
  rounding. Do not copy Inkling's cold-expert threshold to this router.
- **Evidence:** `k3-route-mass-v1-result{,-guard}`, report `9a5735ed…`,
  all 16 B IDs match; capture is instrumented and not a PP comparison.

### H-phoenix-native-k3-nibble-live — four live IQ3_S side banks fail to transfer the replay win

- **Verdict:** no integration. Original B roots, selective-ingress span +
  transpose in both arms, four IQ3_S GU layers (L8–11) using 1.047 GiB mapped
  4.1875-bit/weight image in B. Same ELF, 32K primer then 196K and repeat.
- **Result:** check dispatch on all four layers and exact 16 IDs/W2/finish.
  First deep **675.73→675.83 PP**, repeat **672.14→671.86 PP**; negligible
  matrix phase change, 2.00 / 6.57 s one-time paid pack. The offline packed
  replay gain does not predict this worker. Disk-backed replacement rather
  than additional pins, or a more compact consumer cost, would be a changed
  premise; repeating the warmed duplicate cache is not warranted.
- **Evidence:** `k3-nibble-live-paid-v1-result{,-guard}`, report `7ace83a4…`,
  guard `[]` and service restored. `k3-nibble-live-v1/build.py` produces the carrier.

### H-phoenix-selector-i8-sparse-outlier — better query scale does not rescue the cheap bound

- **Verdict:** no HIP variant justified at the stock weighted sample floor.
  One signed IU8 digit plus exact-in-model sparse coordinates (with a
  conservative floating-point bound), scale optimized for residual L2,
  global or per-K32. Six R2 query/key tapes, 128 rows each.
- **Result:** with two sparse corrections per K32, deep L0/L5/L9 fallback
  **3/106/68** of 128 versus **0/1/0** for split. Mean deep L5 survivors
  **4,982 vs 2,958**, before paying sparse correction gathers. Checked
  interval containment and ordered IDs for certifiable rows. Reduced
  outlier scale alone does not recover the sampled lower floor.
- **Evidence:** `k3-qsa-outlier-scale-v1/report.json`, `1dabaecf…`.

### H-phoenix-native-k3-parallel-hc-retire — parallel rows improve phase, not reliably wall

- **Verdict:** no selected addition. The per-token CTA eliminates `bo` and
  keeps original Dm and normalization order; parallel groups differ from
  the earlier serial HC rows. Same ELF, selective ingress enabled, 32K
  primer, 196K/T4096 with repeat, guarded ABBA for each group count.
- **Result:** four-group combine saves 23–39 ms on first and 24–35 ms on
  repeat; wall savings −43/+53 and −32/+58 ms, respectively. Two groups
  save 10/82 ms repeat but one first leg is a 6.925 s outlier, and the
  remaining B first leg splits the controls. IDs, W2 and finish equal.
- **Evidence:** `k3-hc-parallel-retire-g{2,4}-paid-v1-result{,-guard}`,
  reports `549f52a9…` and `e17235e9…`, `COMPLETE`, service active afterward.

### H-phoenix-selector-h13-integer-half — paid full selector wins without a second digit

- **Verdict:** positive guarded leaf and paired provisional worker; not certified.
  Keep split-IU8 for sampling. Collect with integer-valued binary16 queries
  bounded by ±4096 and exact signed key bytes; K32 integer magnitude ≤2^24
  before FP32 dequantization. This bounds ideal FP32 intermediates, not
  actual WMMA accumulation. The counterexample in
  `H-phoenix-native-wave64-wmma` applies: H13 currently lacks a separate
  hardware error term and is not certified or snapshot-key interchangeable.
- **Result:** six 128-query real R2 tapes, all ordered IDs and canaries
  match. Direct conversion saves roughly 0.35–0.44 ms per deep 128-query
  selector (including rescoring/fallback) versus key-owned split; per-call
  key image comparable. Deep L0/L5/L9 fallbacks 0/3/0 vs 0/1/0.
- **Evidence:** `k3-qsa-h13-paid-v1-result{,-guard}`, `COMPLETE`, command
  log `4bc313e1…`; CPU H12 screen `k3-qsa-h12-exact-v1/report.json`.
- **Paid integration:** selective-ingress warm ABBA (one ELF, 32K primer,
  195,880/+4096 first and repeat) **673.4→685.1 PP / 667.7→682.6 PP**.
  Both deep visits match all 16 greedy B-frontier IDs, W2 7/7, guard `[]`.
  Paid selector phase drops 111–124 ms. **127/149 ms** remain to 700;
  snapshot-key compatibility and quality are unqualified. `k3-qsa-h13-integrated-v2-result`,
  report `080a9f33…`.

### H-phoenix-native-gdn-z-retirement — direct B2 store removes Z traffic

- **Verdict:** positive guarded full-GDN leaf and matched deep append; not a cutover.
- **Mechanism:** use unchanged S64 Z dot and original recurrence; after
  recurrence retire FP16 B2 from Z registers/LDS. A separate exact RMS
  scale uses another raw-Y read but no FP32 Z workspace traffic.
- **Result:** original L0 weights, seeded activations, gfx1103 T4095: paired
  **0.917/0.904 ms** LD4160, **0.761/0.715 ms** LD4096; T2047/LD4160
  **0.632/0.568 ms**. B2, output, state, history, padding exact, Z unwritten.
  `k3-gdn-z-retire-v1-result{,-guard}/COMPLETE`.
- **V2:** put the exact RMS wave reduction in the complete-head Z CTA.
  Eliminates the separate raw-Y pass. Guarded exact leaf paired
  **1.453/1.446 ms** T4095/LD4160, **1.500/1.422 ms** LD4096,
  **0.786/0.668 ms** T2047/LD4160. `k3-gdn-z-retire-v2-result/COMPLETE`.
- **Paid integration:** both arms H13, 30 B retirement witnesses per panel.
  **684.7→692.3 / 680.7→690.1 PP** first/repeat at 195,880/+4096, same
  16 B IDs and W2 7/7. 32K primer noisy. Need **65.0/83.5 ms** more for
  700, not achieved. Fixed-input R&D comparison only; H13 still unqualified.
  `k3-gdn-z-retire-integrated-v4-result/COMPLETE`, report `5c168af3…`.

### H-phoenix-selector-cold-branches — compact fallback does not move the paid selector enough

- **Verdict:** no worker integration. Six actual tapes, same-ELF H13
  full selector with fallback compacted to 4 pair slots × 64 CTAs and
  a GPU queue pass, or lazy Q loads in interval rescore, or both.
- **Result:** ordered IDs match. Compaction changes H13 median L0/5/9
  **2.37/2.96/2.30 → 2.33/2.90/2.27 ms**, with comparable movement in
  the split control; relative win not established. Lazy/combined not
  reliably better either. No general statement about workloads with
  more fallback rows or separately different rescore algorithms.
- **Evidence:** `k3-qsa-cold-branches-v1-result{,-guard}/COMPLETE`,
  command log `efc9cd00…`, guard `[]`.

### H-phoenix-native-k3-sign-xor — compact sign operations save a fraction of a millisecond

- **Verdict:** no selected addition. Packed-half sign XOR on original
  IQ3 bytes preserves H/Dm/combine on the three near-cap banks. Settled
  saves 0.14–0.21 ms L0 and 0.14–0.15 ms L8; L16 neutral. A pre-expanded
  FP16 magnitude-table and sign-XOR variant loses 2.53–2.61 ms L0 and
  0.60–0.67 ms L8 exactly. Control already includes the selected staged
  activation layouts. Neither changes the principal traffic.
- **Evidence:** `k3-compact-sign-xor-v1/COMPLETE`, `e3af9215…`.

### H-phoenix-selector-coarse-endpoint — loose error sum fails as endpoint, weak as prefilter

- **Verdict:** no worker addition. On six actual R2 tapes, aggregate
  error replacing per-head error increases near-cap L0/L5/L9 full
  fallback counts from 0/3/0 to 11/18/0 for H13; exact split model 0/1/0
  to 9/12/0. H13 mean candidates +750/+445/+81. CPU bound sensitivity
  does not certify the underlying H13 WMMA.
- **GPU follow-up:** coarse bound used only to skip entire 32-lane
  packets with no possible upper hit; keep original endpoints otherwise.
  Lower-bound-only deferral also tested. All ordered IDs match on the
  six tapes; no material consistent control-relative leaf speed gain.
- **Evidence:** `k3-qsa-h13-aggregate-v1/report.json`, `a3f37881…`;
  `k3-qsa-h13-reject-v1-result{,-guard}/COMPLETE`, command `554c9d0c…`.

### H-phoenix-native-dense-weight-raster — larger dense token groups lose on 780M

- **Verdict:** no selected map. Native original Q5_K GDN chain and Q6_K
  K128 Q/out, same ELF and bits, T4095 / T2047, ABBA/BAAB on gfx1103.
- **Result:** 512/1024-token groups cost 8.05–8.19 / 10.68–10.69 ms on
  the paid T4095 GDN chain. 512 with four-row interleave still costs
  0.29–0.36 ms GDN and 1.07–1.13 ms Q; QSA-out alone saves 0.42–0.45 ms
  on ten calls (~4 ms phase sensitivity, no wall result).
- **Revisit:** meaningfully different L2 or cache footprint, not the
  donor's gfx1151 thresholds. `k3-dense-raster-v1-result/COMPLETE`, `2ef9c7bd…`.

### H-phoenix-hc-compact-carry-recompute — compact carry pays in leaf; recompute does not

- **Verdict:** do not port the bridge deletion. Test compact carry with
  materialization separately; it changes arithmetic vs the frontier.
- **Conditions:** two HC→FFN→HC transitions, both D4+K1 consumers and
  ordered BF16 Dm combination; original Q6_K/norm weights, L16 route
  order and seeded activations, not a whole-model timing.
- **Result:** current / compact with bridge / compact recomputing bridge
  **37.288 / 34.702 / 34.842 ms** at T4095. Recompute loses every settled
  pair vs the same precision materialized arm; C bridge poison intact,
  both carries and all four D4/K1 products bitwise equal B/C.
- **Evidence:** `k3-hc-carry-recompute-v1-result{,-guard}/COMPLETE`, `104af07b…`.

### H-phoenix-native-k3-exact-span-bins — eliminating inactive predicates costs more

- **Verdict:** reject fixed 16-row-specialized stock-width span bins.
  Exact H/Dm/combine on original L0/L8/L16 near-cap banks; T4095 settled
  costs +6.30–6.45 / +6.70–6.84 / +6.96–7.02 ms, respectively.
- **Evidence:** `k3-exact-span-bins-v1/COMPLETE`, `f1d3dadd…`.

### H-phoenix-selector-h13-keyscale — folding key scale into the key image does not pay

- **Verdict:** no worker addition. Per-K32 pre-scaled half keys remove
  four FP32 tile updates, but paid prep and full selection on six real
  tapes do not consistently beat the existing unscaled H13 path. All
  ordered IDs match. This does not certify FP16 WMMA error.
- **Evidence:** `k3-qsa-h13-keyscale-v1-result{,-guard}/COMPLETE`, `8be1ca31…`.

### H-phoenix-native-hc-materialized-carry — closer to 700 PP, repeat still below

- **Verdict:** experimental frontier only; both deep ABBA means stay
  below 700. New arithmetic requires its own compatible snapshot policy.
- **Conditions:** gfx1103 original split GGUF, 32K primer and matched
  195880/+4096 first and repeat, same ELF and old root. H13 and GDN Z
  retirement in both arms. B keeps the bridge and compacts just 37
  inter-layer transitions, not the PLE/final boundary.
- **Result:** 692.4→696.8 PP first, 689.1→693.7 repeat. 74 writes and 37
  attention K1 reads, all 16 greedy IDs and W2 7/7 identical; mixed paired
  wall response. Mean distance to 700: 27/53 ms. Guard clean and service restored.
- **Evidence:** `k3-hc-bf16-carry-paid-v1-result{,-guard}/COMPLETE`,
  report `d0ed258c…`. Not a credit for bridge recompute.

### H-phoenix-selector-two-key-rescore — exact narrower groups do not pay

- **Verdict:** keep one candidate per wave. Two 16-lane groups reproduce
  the XOR16 sum in registers before the untouched tree; exact packed
  bounds, rescore keys and ordered IDs on six real tapes with prepared
  H13 and split-arithmetic synthetic fixtures.
- **Result:** settled deep pairs neutral or slower, typically +0.02–0.12
  ms/128 queries. No integration. Guard complete.
- **Evidence:** `k3-qsa-h13-two-rescore-v1-result{,-guard}/COMPLETE`, `4aafacd2…`.

### H-phoenix-native-k3-dm-i8-groups — less traffic does not pay for in-epilogue quantization

- **Verdict:** reject group16/32 INT8 Dm with FP32 scales. Both groups
  quantize rounded BF16 in the existing Down epilogue and keep ordered
  vector4 combine; no extra matrix pass. Dm falls to 62.5%/56.25% of BF16 bytes.
- **Result:** near-cap original L0/L8/L16 GU→Down→combine settled pairs
  neutral or +0.03–0.27 ms; H exact; Dm/combined relative RMS 0.48–0.64% /
  0.37–0.52% on unequal diagnostic weights and actual assignments. All guards
  and canaries pass. Exclude cold first A in each ABBA.
- **Evidence:** `k3-dm-group-i8-v1/COMPLETE`, `630f9016…`.

### H-phoenix-native-k3-packed-short-sums — K-split improves accuracy, not the paid cost

- **Verdict:** no integration. Separate packed-FP16 contiguous K sums plus
  FP32 fold, no full-K half dependency. Same selective ingress control,
  three gfx1103 original near-cap banks and paid BF16 Dm plus ordered combine.
- **Result:** two parts gain at most 0.13 ms settled, H/Dm relative RMS
  0.34–0.42%/0.41–0.51%. Four parts reduce that to 0.20–0.29%/0.30–0.39%
  but lose 5.02–7.47 ms. Guard/canaries clean. Do not retry contiguous
  split-K packing without substantially different live ranges or reuse.
- **Evidence:** `k3-half-split-k-v1/COMPLETE`, `7132d066…`.


### H-phoenix-native-hc-carry-own-root — independent arithmetic prefixes repeat below 700

- **Verdict:** same-policy fixed-tape determinism passed; full speed and
  release qualification remain open. No serving changes.
- **Result:** own H13 + BF16-carry policy keys differ from the legacy root.
  Four fresh workers, each 32K primer, 195,880/+4096 then repeat:
  **698.38 / 685.33 / 681.25 PP** by mean wall, ROCm 10.2 low-power gfx1103.
  All eight deep ID lists and W2 7/7 match. First output ID differs from
  prior fixed-root screen, not proof of quality gain or loss. The wall
  comparison to that screen is unmatched; 126/161 ms remain to 700 here.
- **Evidence:** `k3-carry-key-prime-v1-result{,-guard}/COMPLETE`,
  report `aae691f9…`; [bounds and timings](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#independent-roots-confirm-determinism-not-700-pp).

### H-phoenix-native-gdn-factor4-paid — factored decay is slower than VOPD

- **Verdict:** reject this four-token, globally rescaled state schedule.
- **Result:** gfx1103 gated 4-token factor, synthetic recurrence inputs:
  **+1.93 ms** recurrence and **+1.97 ms** with B2 at T4095; **+1.02 ms**
  recurrence at T2047. FP64 drift and guards pass in both arms. Different
  sliding window cuts are not bitwise for the changed arithmetic.
- **Revisit:** remove renormalization/dependent issue and show the actual
  paid schedule, not the static multiply count.
- **Evidence:** `k3-gdn-factor4-v1/{COMPLETE,guard-v3}`, command `d070942c…`.

### H-phoenix-selector-h13-vector-ingress — coalesced half tiles do not pay

- **Verdict:** no stack change. Layout-only interleave of vector8 records
  across 16 queries or both queries and prepared keys. Same H13 layout
  admission and original split sample. Inline key fallback also matches.
- **Result:** original six tapes, identical candidate/cut bits, ordered
  IDs and canaries. Deep settled median deltas (L0/5/9, ms/128 queries)
  **+0.036/+0.001/+0.085** for Q and **+0.035/−0.002/+0.081** for Q+K
  where key scratch admits prep. Clean guard. Not a proof of H13 math.
- **Evidence:** `k3-qsa-h13-ingress-layout-v1-result-v2/COMPLETE`,
  command `cd656108…`.

### H-phoenix-ple-cache-working-set — same-tape deep visits benefit from retaining raw rows

- **Verdict:** conditional paid win. 32,768→262,144 Q8_0 raw rows, +37.2 MiB
  payload capacity plus metadata. Same ELF, own H13/carry roots, fresh
  workers, same 32K primer and shared append tape. Not cold holdout evidence.
- **Result:** **696.10→700.80 / 692.73→698.76 PP** at 195,880/+4096 first
  and repeat. Both deep pairs win, one 32K B primer combine outlier. Same
  IDs/W2/finish and clean guard. Repeat short by 10.4 ms; no cutover.
- **Evidence:** `k3-carry-key-cache-v1-result/COMPLETE`, report `dd17a7d2…`.

### H-phoenix-native-k3-k256-header-hoist — reuse unchanged scale headers within a block

- **Verdict:** selective measured leaf win; carry only IQ4_XS→Q4_K
  BN64/128 to worker test. Uses original weights, staged act, H, BF16 Dm
  and slot gather. Reuses K256 header registers across four stages.
- **Result:** settled L16 **−1.31–1.37 ms**; mixed-bank L0/8 within 0.08 ms
  either way. Centered IQ4 LUT alone **−0.09–0.25 ms** L16, not selected.
  Bitwise outputs and canaries on all three original T4095 banks. Cold
  first quartet excluded. Clean guards.
- **Evidence:** `k3-k256-headers-v1/COMPLETE`, `guard-L16-header/command.log`.
- **Paid integration:** GU only (Q4_K Down was unreachable in the GU
  dispatch; the 16 witnesses were selection logs). L16–31, own roots and 262,144 cached
  Engram rows in both arms. ABBA+BAAB first **703.23/705.14 PP** vs
  **700.91/701.87**; repeat **696.89/699.41** vs **699.84/697.42**.
  Routed phase falls, repeat wall mixed. All 16 witnesses, deep IDs,
  W2 and guard pass; experimental only. Receipts
  `k3-k256-headers-paid-v1{,-baab}-result/COMPLETE`.

### H-phoenix-ple-unique-projection — reuse key/value rows, not query or history
- **Verdict:** accepted for the experimental same-tape frontier. Both
  counterbalanced deep quartets exceed 700 PP on each visit by mean wall;
  the tight repeat margin and one slow worker per visit remain visible.
- **Conditions:** native gfx1103 experimental header/H13/carry stack, own
  roots, 262,144 cached raw rows, shared-tape 32K primer. In each subbatch
  deduplicate exact trigram inputs to the PLE key/value GEMM; charge the map,
  compaction and indirect postops. Keep token-specific query, residual,
  gating and convolution.
- **Result:** 4,095 bulk rows → 3,288 unique at depth; full PLE R/history
  witness byte-identical. ABBA 695.56→700.40 PP first, 699.45→700.55 repeat;
  BAAB 698.97→707.23 first, 697.26→701.34 repeat. Pooled B **703.80 / 700.94**,
  primer **717.63→718.10**. All token IDs, W2 and guard checks pass. Same-tape
  results only; neither a cold-append result nor proof of H13's certificate.
- **Evidence:** `k3-ple-unique-v1{,-baab}-result{,-guard}/COMPLETE`, reports
  `c1f517cb…` and `d2ca3649…`; [frontier](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#deduplicate-engram-keyvalue-projection-work-not-the-residual).

### H-phoenix-ple-compact-postops — gated-image removal failed the exactness gate
- **Verdict:** no integration; no timing verdict. Both fused gated RMS and
  four-token dilated convolution retirement were enabled in the same arm.
- **Result:** large deep 4,095-row subbatch on own-policy roots uses 3,288
  representatives in both arms. Full PLE R/history digest `a384dafb…`
  differs from candidate `1299f921…`; driver stops before paired pricing.
- **Revisit:** isolate RMS and rolling convolution with independently checked
  output intermediates and the original contraction and reduction order.
  Do not lower exactness to keep this change in the same policy.
- **Evidence:** `k3-ple-compact-postops-v1-result/witness.json`.
- **Retry:** explicit loop-carried RMS FMA changes candidate digest to
  `695bb57e…`, still not reference. `k3-ple-compact-postops-v2-result/witness.json`.

### H-phoenix-ple-primer-overlap — warm PP depends on primer content
- **Verdict:** conditional. Shift just the primer by 4096 tokens; 999 shared
  trigrams. Same ELF, own roots and deep request, ABBA **704.92→684.86**
  first, **701.00→699.95** repeat. First combine including join +129–141 ms;
  routed matrix flat. Exact deep IDs/W2. Do not extrapolate same-tape 700.
- **Evidence:** `k3-ple-warmth-holdout-v1-result/COMPLETE`, `e394beda…`.

### H-phoenix-k3-role-quartet — select header reuse and unroll independently
- **Verdict:** original routed banks, exact H/Dm/combine. Reuse on L0 saves
  1.23–1.29 ms; unrolling instead loses 0.91–0.95 ms. On L16 unroll saves
  0.32–0.39 ms over both-role hoist. L8 within 0.08 ms. Layer selection
  logs alone cannot qualify launch paths; count GU and Down separately.
- **Evidence:** `k3-k256-constant-quartet-v1/COMPLETE`, `f5acdb52…`.
- **Paid two-role integration:** after correcting the Down dispatch and
  counting launched tile spans for GU and Down independently, same-ELF
  ABBA **699.54→704.03 / 697.24→702.66 PP**. Routed matrix −18–26 ms
  first and −18–24 repeat, one slower repeat wall pair. Same deep IDs,
  W2 7/7. `k3-role-pair-v1-result/COMPLETE`, `e8ec5d80…`.
- **Reversed BAAB:** 702.28→709.61 / 700.92→707.93. Pooled with ABBA,
  **700.91→706.81 / 699.08→705.29 PP**. All eight deep pairs reduce
  routed matrix plus combine by 8–40 ms, including the host join; seven
  reduce wall. Seven of eight B visits exceed 700 individually. Same-tape
  32K primer, own H13/carry roots only, not a release certificate.
  `k3-role-pair-v1-baab-result/COMPLETE`, `3ac46849…`.

### H-phoenix-ple-bulk-direct — blocking sharded reads lose on misses
- **Verdict:** rejected. Shifted primer, 32 direct readers bypass job
  submission/collect and publish rows to the same cache. 29,152 read jobs,
  446–454 ms read. GU-only worker ABBA 679.92→650.13 first and
  703.27→701.49 repeat. Same IDs/W2. Do not retry merely changing queue
  management; test a change to the critical dependency or bytes instead.
- **Evidence:** `k3-ple-bulk-v1-result/COMPLETE`, `78b8f6e5…`.

### H-phoenix-ple-first-slice — partial overlap on shifted content
- **Verdict:** partial. Two-role worker, shifted primer ABBA. Gather tail
  while processing 2,304 tokens. 683.20→691.61 first, 699.19→699.93 repeat.
  First join bucket −137–145 ms, PLE +71–73 ms; both first walls improve,
  repeat mixed and primer regresses. Full residual/history SHA, IDs, W2
  match. Do not equate join savings with wall or claim 700 on new content.
- **Evidence:** `k3-ple-first-slice-v1-result/COMPLETE`, `fe60b56d…`;
  [two-role and holdout results](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#shifted-primer-check-of-the-two-role-stack).

### H-phoenix-iu8-packed-cert — exact collector reduces atomic traffic
- **Verdict:** positive replay, not a release qualification. Keep H13 experimental.
- **Conditions:** gfx1103 split-IU8 transpose, 50,002-block cap, separate
  weighted tail, 16-bit candidate and certified-block counts. Magnitude
  outliers must request full scoring; do not extend beyond the count bound.
- **Result:** 25→17 static atomic sites, 127 VGPR unchanged; six ordered-ID
  replays pass, deep L0/5/9 time falls 4.86/5.44/2.71%. Transfer during the
  campaign; remeasure integrated wall independently.
- **Evidence:** [release screen](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#release-integration-integer-selector-own-roots-not-yet-qualified).

### H-phoenix-qk2-four-wave-softmax — deep win, 32K unsettled

- **Verdict:** retain for integrated screening, not qualified. Same arithmetic,
  four fresh workers per build alternating original and shifted 32K primers,
  restored 195880/+4096 on low-power gfx1103 with integer selector.
- **Result:** `rc1-b-result` → `rc1-c-result`, 680.23/680.94 → 689.44/688.70 PP
  first/repeat. First attention bucket 680–698 → 632–634 ms. 32K original
  718.35 → 685.16, shifted 714.90 → 649.40 including 6868.9 ms outlier.
  No transfer during these runs. Same raw IDs and W2 as A3 on each tape.
- **Evidence:** both COMPLETE receipts, `rc1-wave-result`, [integration](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#release-integration-integer-selector-own-roots-not-yet-qualified).

### H-phoenix-hc-channel-stripes — no deep gain from compact 32-wide stripes

- **Verdict:** reject `[c,d/32,t,32]` vs C token-major BF16 carry. Same
  D4 and K1 arithmetic, all greedy IDs and W2 match on both primers.
  `rc1-d-result/COMPLETE`, gfx1103 195880/+4096 first/repeat **689.55/688.52**
  vs **689.44/688.70**. 32K recovered to 722.19/710.20; no attribution.

### H-phoenix-qk2-peer-four-wave — one less barrier does not win

- **Verdict:** reject register exchange for packed K and removal of the
  pre-score barrier with four-wave softmax. 48 real outputs exact, unchanged
  W2 and greedy IDs vs C. `rc1-peer-result`, `rc1-e-result` gfx1103 195880
  +4096 **686.11/685.18** vs **689.44/688.70 PP**. No spills, six barriers.

### H-phoenix-selector-cta-query-reuse — load split digits once for four key waves

- **Verdict:** positive replay on gfx1103. Unlike Q-only repacking, the
  CTA fetches each 16 KiB query panel once across four waves into XOR LDS.
  117 VGPR, no scratch. Same six ordered lists and synthetic checks.
- **Result:** `rc1-lds-result` deep L0/5/9 full 128-query selector medians
  2.866→2.598 / 3.326→3.017 / 2.710→2.492 ms vs unpacked-counter transpose.
  `rc1-team-result` eight waves 2.617/3.143/2.503; no further gain.
- **Worker:** `rc1-f-result`, four alternating workers, 551.07 first /
  685.60 repeat PP, deep selector 799–824 ms vs 841–854 in C. No wall win:
  GDN 5471 ms on shifted first leg 1, QSA attention 1047 ms on original
  first leg 0. Unit swap peak 168.4 MiB; no causal attribution. Same IDs.
- **Follow-up:** `rc1-seed-result`, high signed dot ×256 as WMMA C operand
  for the low dot. Exact IDs, 113 VGPR, 2.555/3.064/2.480 ms; mixed vs
  four-wave LDS. No reason to serialize those dots in the worker.

### H-phoenix-gdn-v-lane-time — parallel V fetch barely moves recurrence

- **Verdict:** no worker test. On gfx1103 with VOPD permute output,
  distribute four V time steps across the four eight-lane groups instead
  of loading all on group zero. `rc1-v-result-guard/command.log` seven
  ABBA quartets, T4095 10.523→10.451 ms, T2047 5.256→5.228 ms; raw state,
  norm and split checks pass. Not a solution to multi-second stalls.

### H-phoenix-frontier-reclaim — deep outliers coincide with reclaim

- **Verdict:** partial, not causal. `rc1-g2-result` F with ring 32 on
  gfx1103 frees another 104 MiB at startup vs F. First/repeat 673.29/691.86
  PP; IDs match. Shifted 6529.3 ms first coincides with 129860 pages scanned
  by kswapd and 6 compaction daemon wakes vs zero on 6008.2 ms shifted
  first. No worker major faults on either; 123 MB read in each. 32 expert
  slots instead of 256 correctly reject the old root (`rc1-g-result`);
  do not use that change with these snapshots.

### H-phoenix-iu8-pack8 — fewer atomic sites, mixed latency

- **Verdict:** hold. `rc1-pack8-result` batches eight disjoint reservations
  per half-wave; 10 static atomic sites, 115 VGPR, no spills, exact six
  tapes and synthetic checks. gfx1103 deep 2.522/3.045/2.541 ms versus
  2.598/3.017/2.492 in separate four-wave LDS replay. No consistent win.

### H-phoenix-hc-fragment-packing — direct FP16 fragment loads lose

- **Verdict:** reject. Materialized BF16 control vs transient 4 MiB per
  Q6_K upmix packed in WMMA fragment order and traversed token-first,
  without LDS staging. Two HC cycles on gfx1103, including pack, D4,
  K1 and ordered combine: T4095 34.65–34.74→160.65–161.08 ms, T2047
  17.19–17.30→72.44–72.90 ms. All edge checks pass. `rc1-hpack-result`.

### H-phoenix-qk2-tight-slab — reclaim slack beyond the skewed V fragment

- **Verdict:** positive target phase. Same four-wave softmax, 65 rather
  than 80 rows per wave including one skew row. On gfx1103 14,816 B LDS,
  122 VGPR, no scratch. `rc1-stride-result`: all 48 original rows exact.
- **Worker:** `rc1-h-result` vs ring-32 G2, attention 605–610 ms on the
  first near-cap calls. 689.83/695.18 PP first/repeat across four workers,
  725.91/719.02 on the original/shifted primer. Same A3 IDs and W2.
  First leg still 5991.1 ms; not qualified. No assertion about occupancy.

### H-phoenix-qk2-vpair — transposing pairs of ranks costs more

- **Verdict:** reject on gfx1103. Dropping the upper rescale and using
  negative-zero padding failed L0 bit parity. With positive-zero padding
  and the full rescale all 48 outputs pass but VGPR rises 122→139. Deep
  attention 605–610→662–666 ms, first/repeat 689.81/688.51 PP vs H,
  same greedy IDs/W2. `rc1-i-result`; revert to the tight slab.

### H-phoenix-gdn-32col — more CTAs do not pay for shorter chunks

- **Verdict:** reject. Same VOPD output permute, HT4/64 columns → HT2/32,
  `rc1-c32-result-guard/command.log` seven ABBA medians 10.404→12.344 ms
  at 4095 and 5.219→6.205 ms at 2047, gfx1103. State and split checks pass.

### H-phoenix-bf16-staged-projections — K32 cooperative X/W, same K16 chain

- **Verdict:** positive seeded screen, gfx1103. Specialize the existing S23
  128×256 panel for BF16, not the quantized dense raster. Four ABC/CBA
  rounds against 64×64 and 128×128, K2048, FP32 output bytes identical.
  `rc1-bf2-result-guard/command.log` 1983×8192 36.34→16.64 ms, 1465×2048
  5.19→3.76, 4095×256 1.42→1.15, 4095×128 1.22→0.71. Keep 64×64 for
  4095×512 (2.11→2.64). `rc1-gate-result-guard/command.log`: uniform
  BF16 weight row for 4095×1 1.012→0.626 ms; parity also at T2047/129.
- **Worker J:** four new workers alternating same/shifted 32K primer, own
  A3 roots, `rc1-j-result/COMPLETE`. 195880+4096 first **698.72** (5742.0,
  6012.6, 5762.6, 5931.4 ms), repeat **707.00** PP. Same primer PLE
  113–115→51–56 ms and router+shared 272–277→246–250 across first visits.
  Shifted primer still pays 123 MB of reads and 183–255 ms in PLE. Same
  A3 greedy IDs and W2 on all legs. Not yet stable on changed content.

### H-phoenix-compact-retire — ordered Dm directly into BF16 carry
- **Verdict:** positive leaf. Four parallel rows, two features per lane,
  no global `bo`, BF16 carry unlike prior FP32 G4, ordered eight-slot FMAs.
  Two cycles with both K1 consumers on gfx1103 34.61–34.66→32.95–33.05 ms
  at T4095; saves 0.73–0.81 ms at T2047. Four D4/K1 outputs and both
  carries bitwise equal at T33/2047/4095 (`rc1-hret-result/COMPLETE`).
- **Rejected alternative:** shrinking K1 LDS 17→16 KiB by XOR of 16-byte
  banks with same gates hurt every round: +0.49–0.56 ms T4095 and
  +0.21–0.26 ms T2047 (`rc1-hxor-result/COMPLETE`), same parity.
- **Worker K:** `rc1-k-result/COMPLETE`, same A3 IDs and W2 on all tapes.
  702.52/706.98 PP first/repeat, but the two shifted first visits took
  5871.7/5890.2 ms. Same-primer combine 278/277 ms vs 277/276 in J;
  the PLE join changes too. Do not attribute this to the retire kernel or
  keep it on leaf evidence alone. Original 32K primer outlier 7922.5 ms.

### H-phoenix-ple-registered-rings — positive CPU screen, limited leverage
- **Verdict:** partial. Replay of 65,520 requests on the original Btrfs Q8
  file, 45,380 reads, 262144 cached rows, bracketed by 32 pread workers.
  Four independent io_uring rings, each 32 fixed-buffer reads deep, took
  366/349 ms vs 401/404 ms to decoded output. Eight: 361/364; sixteen:
  355/359 ms. Same raw and decoded hashes. `rc1-uring-result/COMPLETE`
  on phoenix-nxm. This does not price the shifted 29K misses in the worker.
- **Selector issue:** `rc1-u2-result/isa.json` unrolling two scale groups
  at once on four-wave LDS incurred 48 B scratch, 160 VGPR; no GPU timing.
- Keeping four K groups live and iterating by head instead also spilled
  (724 B, `rc1-head4-result/isa.json`). Retain the single-scale scan.

### H-phoenix-q5-resident-unroll — minor gains against a slower control
- **Verdict:** no worker edit. Uniform four-way replay on gfx1103 with
  original QKV/conv and Z retirement; unroll K128 loop twice saves
  0.131/0.141 ms, packed scale/min via FP16 alone loses 0.506/0.364 ms,
  both save 0.259/0.289 ms (T4095, ABBA/BAAB; `rc1-q5-result`). Parity
  passes but control ~46.5 ms versus ~45 in the earlier unbranched-body
  screen. Do not book the delta across builds.

### H-phoenix-qk2-early-k — issue all K blocks before the LDS exchange
- **Verdict:** small paid win, `rc1-kp2-result` 48 real outputs bitwise,
  135 VGPR, no scratch. Worker L on gfx1103 with the ring-32 recipe:
  near-cap first attention 589–601 vs J 600–605 ms; 701.09/706.70 PP
  overall, but shifted first 5894.2/5912.1 ms. Same A3 IDs and W2 on
  all legs. `rc1-l-result/COMPLETE`. Not release qualification.

### H-phoenix-hc-k1-16waves — more waves per decoded panel do not pay
- **Verdict:** reject. Unlike two cohorts, 512 threads keep one set of
  accumulators each and share one LDS weight panel. Bitwise, but two
  complete compact HC cycles cost 34.65–34.83→38.82–39.14 ms at T4095
  and 17.20–17.25→19.26–19.36 at T2047. `rc1-h512-result/COMPLETE`.

### H-phoenix-q5-two-seams — reuse resident QKV over two conv segments
- **Verdict:** positive leaf for QKV only. Keep both 64-token seams and
  recycle the original LDS flush buffer. Original L0, gfx1103, LD4160,
  exact outputs, history, state and guards. T4095 ABBA/BAAB save 1.504/
  1.605 ms; T2047 0.581/0.631 ms. Widening Z alone costs 0.016/0.007
  and 0.185/0.184 ms respectively. `rc1-wide-result/COMPLETE`.
- **Worker M:** `rc1-m-result/COMPLETE`, ELF `65d97f9d…`, same A3 IDs
  and W2. Deep first GDN 506–519 vs L 561–572 ms. Alternating primers
  709.24/715.82 PP overall. Shifted first 5851.1/5875.8 ms, still below
  700 PP on average. No trace-free qualification implied.
- **Trace-free M, new prime:** `rc1-fresh-result/COMPLETE`, same IDs/W2 as
  A3 across four workers. First 5726.5/5935.4/5732.2/5995.2 ms, **700.49**
  overall, **686.6** shifted (123277312 B read each), repeat **711.55** PP.
  Freeze rejected. No evidence of swap-out during these four appends.

### H-phoenix-iu8-k32-lookahead — no incremental gain
- **Verdict:** no worker edit. Coalesced key certificate and next K32
  fetched before issuing current head WMMAs, `rc1-look-result/COMPLETE`.
  Same six lists and synthetic checks. Deep L0/5/9 2.592/3.022/2.507 ms
  vs 2.598/3.017/2.492 in the earlier four-wave LDS replay on gfx1103.

### H-phoenix-gdn-static-out — constant pitches, clamp inactive token loads
- **Verdict:** positive guarded leaf. Original Q5_K GDN output, 780M,
  K4096/N2048, same K order. S128 six waves/EU despite 12 bytes scratch:
  settled BAAB T4095 9.09→7.71 ms, T2047 4.49→3.81 ms. Five waves/EU
  slower (8.47 and 4.15 ms). `rc1-{so,so5}-result/COMPLETE`.

### H-phoenix-hc-direct-d4 — four adjacent RMS stripes per lane
- **Verdict:** small win. Four HC rows/CTA, same reduction tree, direct
  D4 instead of LDS FP16 exchange, both consumers and ordered combine
  charged. Bitwise T33/2047/4095. T4095 two complete pairs save 0.48–0.61
  ms vs compact control; T2047 0.20–0.28. `rc1-hc4-result/COMPLETE`.

### H-phoenix-qk2-early-v — fetch four V ranks before unpacking
- **Verdict:** replay passes on gfx1103 with early K, 137 VGPR, no scratch,
  same stock retry ISA and all 48 rows bitwise. `rc1-vp-result/COMPLETE`.
- **Worker N** (early V plus [static GDN out](#h-phoenix-gdn-static-out--constant-pitches-clamp-inactive-token-loads)):
  `rc1-n-result/COMPLETE`, ELF `c84a6350…`, clean guard, 2428 MiB minimum
  free. Traced, A3 roots, matching 32/16 IDs per tape and W2. Deep first
  attention 567–572 ms vs M 589–594; GDN output 375–377 vs 422–425 ms.
  718.97/724.98 PP, shifted first 5782.2/5773.1 ms. Not the fresh-prime gate.
- **N without tracing** `rc1-fresh2-result/COMPLETE`, new 32K and 196K roots,
  first/repeat **711.01/718.79**. Shifted first mean 700.20 but one of the
  two legs was 699.76. Clean guards, `rc1-life-result/COMPLETE` passed both
  cross-key rejections, STOP, retry, park and SAVE comparisons. Improve the
  margin before release; this was not a check of task quality.

### H-phoenix-q6-static-out — constants for contiguous Q6_K projections
- **Verdict:** positive on output, near neutral on Q. `rc1-sq-result/COMPLETE`
  on 780M. Six waves/EU, clamp inactive token loads, original banks, exact
  outputs. Final BAAB 4095 QSA out 10.36→9.77 ms, Q 17.34→17.21 ms;
  2047 out 5.19→4.84 ms. Keep alignment fallback in the worker. Integrated
  effect must be measured, not inferred by adding phase wins.
- **Worker O (plus direct D4):** `rc1-fresh3-result/COMPLETE`, ELF
  `7993b6b2…`. Fresh roots and clean guard. First / repeat 708.76 / 718.05
  PP, but shifted first took 5957.2 and 5840.6 ms (694.37 PP) with ~123 MB
  worker reads, no swap-out. Original 5667.1/5651.6 ms. Same IDs and W2 as
  A3 across both primers. Freeze rejected. Do not select by combined mean.

### H-phoenix-hc-upmix-k64 — smaller LDS slices cost more barriers
- **Verdict:** rejected. `rc1-h64-result/COMPLETE`, same parity and paid
  path as the four-row HC replay. One K16 per lane and four 64-wide slices
  instead of two 128-wide slices. Both cycles slower in every pair:
  +0.29–0.44 ms T4095, +0.15–0.22 ms T2047 on gfx1103.

### H-phoenix-ple-striped-direct — interleave sorted SSD runs
- **Verdict:** positive CPU screen, not proof of wall. Phoenix NXM-1TB,
  Q8 Engram T4095 first gather, 45,380 reads, 32 threads, 262144 row cache.
  `rc1-stripe-result/COMPLETE` ordered 402.9/382.0 ms to decoded vs 32
  sorted bands interleaved 330.8/371.8; 4 bands 363.2/378.7; 256 bands
  338.9/443.2. Removing sort entirely costs 493.5/512.0 ms, even 2/4/8
  registered rings take 452.7–457.6 (`rc1-unsort-result/COMPLETE`). Same
  raw and decoded hashes, repeats and boundary checks.
- **Worker P** `rc1-p-result/COMPLETE`, ELF `a8c21ffe…`, O plus interleaving
  for batches above 4096 unique aligned offsets. A3 roots, phase timing on,
  identical IDs and W2. Deep 722.37/726.61 PP. Shifted first 5720.8/5749.1
  ms with 123.27/123.29 MB of reads and 148/148 ms PLE vs N's 188/189 ms.
  Different builds and time of run: not a paired attribution of wall speed.

### H-phoenix-gdn-kv-permlane — broadcast only the final ordered sum
- **Verdict:** positive. `rc1-kvperm2-result/COMPLETE`, gfx1103 VOPD leaf.
  Use permlane16 and permlanex16 to assemble the four terms in the first
  eight lanes; two final shuffles distribute the sums. No grid reordering.
  State, raw FP32, norm FP32/16, guards and signed zero checked through
  T257 and split T33. Seven ABBA quartets: T4095 10.557 → 10.033 ms,
  T2047 5.302 → 5.010 ms vs the original VOPD output permute schedule.

### H-phoenix-qk2-disjoint — reuse V storage without K/score alias
- **Verdict:** passes replay. Keep the four K exchanges beyond the eight
  score rows, load V before softmax, reuse the row-map barrier. Two fewer
  barriers, 135 VGPR, 14816 B LDS, no scratch. All 48 real outputs bitwise,
  retry ISA unchanged. `rc1-hoist-result/COMPLETE` on gfx1103.
- **Worker Q** `rc1-q-result/COMPLETE`, ELF `a95c59de…`, P plus disjoint
  QK2 and KV permlane. Four traced workers, same 32/16 IDs per tape as A3,
  W2 unchanged. Deep attention 541–550 vs P 569–572 ms, recurrence 562–581
  vs 577–593 ms. Deep first/repeat 727.44/731.63 PP. First shifted 32K
  primer had a 1279 ms PLE outlier (211.7 MB reads, no swap-out during GEN),
  6461.5 vs 5597.6 ms on the second, both retained. Guard clean.

### H-phoenix-frozen-q — both primers clear 700 on fresh and paired deep visits
- **Verdict:** accepted for worker throughput and tested lifecycle, not a
  quality verdict. `b7c76aa2`, 780M low-power, split IU8 (no H13), Q8
  Engram, original split UD-IQ3_S. Untraced fresh Q 719.98/725.38 PP on
  195,880 + 4,096. Paired C7 468.12/472.91 vs Q 723.29/727.17. Every
  deep visit above 700; original 32K primer in paired series only 656.38
  and TG 23.03 → 22.25. At 32K original, IDs first differ at 0; shifted
  and deep match. STOP/retry and incompatible snapshot rejection passed.
- [Conditions, receipts and timings](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#frozen-q-against-deployed-c7).
- **Lab cutover:** the operator chose the measured trade-off and short
  tests. Same Q ELF, 65,536 + 4,096 first/repeat **753.48 / 767.60 PP**,
  identical 16 greedy IDs, 7/7 W2. Guarded trial and permanent HTTP checks
  passed including 64K RESTORE. One image-only CPU/VRAM fallback is expected
  in the vision smoke. Do not confuse it with zero mapped layers at boot.
  [Deployment and rollback](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#qwen4-lab-cutover-on-phoenix-nxm-2026-12-12).
- **Faster checks:** [replay the exact 64K SAVE](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#repeat-the-check-without-rebuilding-the-prefix)
  under the guard, not a shortened append. 83.815→28.693 s through the
  restart command; same 16 IDs and W2 7/7 on both visits. Not task grading.

### H-phoenix-q-archive — RESTORE alone still cannot recover a divergent rendered turn
- **Verdict:** material dev regression, not evidence about the independent suite.
  Frozen Q (`b7c76aa2`) vs deployed C7, same 780M, `high`, seeds 0/42,
  64K +241 and 193K +3,487, authenticated own parents. C7 solved 4/4,
  Q 3/4. Both Q 64K queries restored 65,768 tokens but matched 65,733;
  both paid 65,841 fresh instead of C7's 111. TTCC including RESTORE
  17.43/18.10 → 105.20/109.13 s. On 193K both queries and returns were
  warm, seed 0 improved 28.61 → 26.77 s, seed 42 failed evidence alone
  after normal stop (29.68 s). Text, image and tool smoke passed.
- Do not change prefix equality, tune on this archive or attribute the grade
  to a particular kernel. A resident-only mark is gone after disk RESTORE.
  Test binding a bounded mark to the validated SAVE and price its lifetime
  independently of task grades. `rc1-archive-result/{paired.json,B/worker.log,
  B/smoke.json,COMPLETE}`, guard `[]`. The initial Q warm request had a
  97.70 s decode outlier (18 windows); separate from the query miss.

### H-phoenix-q-loaded-repair — live reuse holds, restored short turns vary

- **Verdict:** positive dev repair, not release qualification. Frozen Q vs
  C7, high effort, 131,897-ID root: both solved, 314.64 → 202.67 s, six →
  five turns, every follow-up reused its live prefix. Separate untraced
  ABBA at 195,880 + 34/241/2048 improves GEN wall by 19/188/1445 ms. At
  32,976 + 34 wall regresses 484 ms despite higher PP. Do not equate
  throughput with restored-task latency or infer the cause from two legs.
- **Evidence:** [widths and paired repair](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#loaded-repair-and-restored-widths-on-q).

### H-phoenix-q-1k-ingress — reduce work, not only instruction counts

- **Verdict:** partial (gfx1103, frozen Q `b7c76aa2`, low-power). Live
  QK2 byte transpose saves 0.69–0.84 ms per observed deep layer with exact
  bytes. Reject shifted dot and quad transpose; KV grouping mixed. Avoid
  9-bit resident Q5 expansion at this reuse: 2.07–2.64 ms slower at T4095
  before packing. Query-owned IU8 reservation cuts atomic sites to three
  but raises VGPR and saves only 0.002–0.083 ms/deep 128, loses shallow.
- **Revisit:** different reuse across tiles or fewer selector dot products,
  not just fewer atomics. [Private controls and receipts](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#first-1000-pp-screens-against-q).

### H-phoenix-q-1k-operators — common-key bound and precomputed WY

- **Verdict:** partial, low-power gfx1103 with Q. Six tapes support one
  radius for all 16 ReLU subsets, not byte-only queries or coarser scale
  groups. Deep L5 2958 → 1794 mean candidates (CPU), still needs outward
  arithmetic and paid scan. Precomputed WY saves 4.30 ms per synthetic
  T4095 recurrence vs Q incl B2; reject ping-pong WY with or without extra
  compensation. Test raw WY with Z retirement as a new arithmetic policy,
  not as an exact substitute. **Withdraw** the E4M3 result in `6f536e4b`:
  generated BN128 Down still wrote BF16. Require both store sites and
  a second fill pattern; the previous CPU oracle shared unwritten bytes.
- **Evidence:** [arithmetic and power screens](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#arithmetic-and-power-screens-on-q).
- **Corrected E4M3 replay (H-phoenix-q-1k-operators):** reject for now.
  `rc1-kmini2` both stores, second-fill check and CPU combine passed;
  only 0.354–0.480 ms median saved per T4095 layer with 1.84–2.50% combine
  relative RMS. [Setup](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#corrected-routed-byte-replay-with-c7-available).

### H-phoenix-frozen-q-fixed-quality — a holdout tie hides an archive loss

- **Verdict:** partial, not authorization to switch. `b7c76aa2` vs C7 on
  low-power gfx1103, locked `high`, four seeds. Dev 11 → 14/28, holdout
  15 → 15/68. Tools 14 → 15/16, mean TTCC 30.62 → 27.97 s on 13 common
  holdout successes. Archive 1 → 0/24 including a greedy loss at 196K.
  The independent series was stopped between cases for service availability;
  require complete independent results, not pooling or tuning on these misses.
- **Evidence:** [morning checkpoint](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#morning-checkpoint-frozen-q-on-the-fixed-suites).

### H-phoenix-joint-reconstruction — joint bounds change the K128 premise

- **Verdict:** partial CPU screen, six Phoenix R2 captures. With a joint
  subset radius and fitted K128, two query digits need 2276/2140/1883
  candidates and zero fallback rows on deep L0/5/9 (128 rows each). Three
  split heads also fit, two overflow 5/7/0 rows. Reject one byte alone at
  this cut even with per-32 fitted query scales or a free prefix correction.
- **Revisit:** single reconstruction after all integer dots; include paid
  key prep. [Numbers and receipts](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#fewer-iu8-products-or-fewer-reconstructions).

### H-phoenix-joint-gpu — one common radius cuts exact rescores

- **Verdict:** positive selector replay only, `rc1-kbound-result`, gfx1103.
  Against Q deep L0/5/9 save 0.235/0.827/0.380 ms per 128. Shallow L0
  loses 0.019 ms. Ordered indices match FP32. Keep K32 joint as control
  for K128; require outward review and worker test before promotion.
- [Oracle scope and timings](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#paying-for-the-joint-radius).
- **K128 follow-up:** `rc1-k128-result`, same joint radius on both sides.
  Reject one amax/reconstruction as a general replacement: +4.2% time
  deep L0, −5.4/−4.3% L5/9, slower on all shallow tapes, more rescores.
- **HRA worker, partial:** joint K32 plus fused HC and watchdog recheck
  665.87/667.88 → 706.95/710.58 PP, shifted first **699.59**. Timing
  guard failed in a later dump-offset check. New clean causal capture
  matched all ordered lists, routes and residual dumps at 196K, including
  a suffix intervention. Not release evidence or isolated speed attribution.
  [Scope](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#fused-hra-with-joint-k32-on-restored-roots-2026-12-12).

### H-phoenix-wy16-z-vector — drain the previous chunk as vectors

- **Verdict:** positive seeded GDN chain only, `rc1-kwyleaf-vec` on 780M.
  Precompute WY into dead Z space and use wave-local LDS for raw FP32
  output. Save 2.377/2.393 ms ABBA/BAAB at T4095 vs archived quad2c +
  Z retire, with a large timing outlier. Scalar writes save under 1 ms;
  reject extra cache touches. Vector matches scalar WY, not quad2c.
- **Next:** own-policy worker checks; never reuse control roots. [Inputs,
  omissions and errors](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#wy16-with-vector-writes-before-z-retirement).

### H-phoenix-q-quality-attribution — two different archive failure mechanisms

- **Verdict:** format loss identified; no attribution of all misses to precision.
- Frozen Q vs C7 fixed holdout: the 196,730-token greedy miss is a Markdown
  fence around the correct object. Strict Track 3 remains 1/24 vs 0/24;
  diagnostic bodies alone 8 vs 12 correct, including one C7-only. Wrapping
  is neither necessary nor sufficient for fencing. No judge or prompt change.
- Separate 193K dev seed 42: Q points to constructor not class. Same warm
  live+KV bytes and wrong final answer on historical two-digit B. FP16 A
  recovered it but lost another. Do not assume reverting recent scheduling
  or weakening JSON checks solves the problem. Compare paid numerical error
  on identical operands, not distance from another generated trajectory.
- [Evidence and receipts](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#disentangling-strict-format-from-evidence-loss-2026-12-12).
- **Coding:** both directions have three-read batch violations (limit two).
  All 48 fixed diff replies lack final LF already in SSE. Diagnostic LF alone
  restores raw diff syntax for 20 C7 vs 15 Q; not an alternate grade. See
  [paired traces](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#coding-failure-boundaries-and-attention-precision-2026-12-12).
- **Onset:** all nine strict flips matched initial cache counts; both holdout
  losses cold. QK2 vs FP16 first changes QSA 1 saved K/V at exactly 32,000;
  C7 vs Q diverges already at QSA 0 token 0. Stock-attention/FP32-Dm `101`
  still has similar early distance from C7. Do not select a QK rollback from
  these distances. [Crossed controls](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#where-saved-trajectories-separate-2026-12-12).
- **Measured vs reference:** Q is closer than C7 to FP64→Q4 at the first
  attention layer on 61/64 and 124/128 initial rows. Forcing the nearest
  8/9 boundary en masse explains only one of four high-error rows on the
  latter input. [Early oracle](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#early-layer-reconstruction-and-the-missing-carry-2026-12-12).
- **Correction to dispatch:** frozen Q does not use BF16 HC bridge/carry.
  The q4_lite geometry makes `gr_unfused()` true; no K1 or bridge consumers
  in the host object. The private carry worker used a different guard.
  Keep measured Q as-is for comparisons, new policy identity if re-enabled.
- **Counterfactual:** forcing FP64 top-8 IDs in the mixed proxy cut early
  pre-Q4 relative L2 from 1.66/1.61% to 0.20/0.20%; the reverse reproduced
  six of seven actual Q outlier rows. On real L0/8/16 operands FP16 router
  GEMM reduces membership mismatches 91→12, but a router-only substitution
  does not improve the two propagated prefixes. Prioritize HC input precision
  over more router digits. [Route intervention](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#route-intervention-not-just-close-logits-2026-12-12).
- Combined HC+router FP16 reduces top-eight changes from 15 to 1 in an
  overlapping 192-row dev proxy. Original-weight HC FP16 leaf pays 8.384 ms
  including conversion and injection at T4095. Separate down from inject
  before assuming that every wide projection needs replacing. [Screen](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#paying-for-upstream-precision-2026-12-12).
- **Correction:** modeling Q8 activations for narrow GDN alpha/beta limits
  the improvement from HC+router alone. Linking actual candidate HR+AB
  projections into three early reconstructions cuts reference membership
  differences 62→16/1,728 and Q4 outliers 30→7. Adding AB to HR regresses
  C++ while improving prose and dev archive. Do not equate this with task
  recovery. [Linked operators](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#putting-narrow-gdn-gates-back-in-the-precision-test-2026-12-12).
- **40-block test:** forcing reference expert IDs cuts KL over 98% on
  each 64-position prefix; top-1 changes 16→1. Linked HC+router+AB instead
  gives 16→12, regressing C++ KL even though NLL improves. HRA not a
  sufficient fix. [Full vocabulary intervention](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#does-routing-still-matter-after-all-40-blocks-2026-12-12).
- **Continuation:** three common appended inputs on real matched C7 and Q
  histories show substantial independent GDN and QSA K/V effects. Forcing
  both token-layer expert IDs and attention cells after the boundary leaves
  KL .210/.118 at 32K/196K. [Do not add intervention effects](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#which-saved-history-moves-the-next-distribution-2026-12-12).
- **Recurrent oracle:** reject zero-start 1,024-token suffix as a long-state
  reference. Full 195,880-input L0 scan puts Q closer than C7 to FP64;
  the common last verifier QKV row explains 94.85% of squared discrepancy
  between all-batched proxy and actual Q. Keep verifier semantics unchanged.
  [Full history](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#first-layer-recurrent-state-and-the-last-input-2026-12-12).
- **Paid HRA:** 659.31/662.28 PP deep on independent roots vs historical Q
  719.98/725.38. No deep leg met 700. Keep as a precision control. Fusing
  four FP16 inject projections into down using one 16-row slice per wave
  cuts the T4095 leaf from 7.974 to 5.037 ms with identical output bytes on
  four shapes. [Worker and leaf](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#hra-on-independent-roots-and-fused-injection-2026-12-12).
- **Worker intervention:** actual HRA vs Q lowers initial KL on all three
  inputs (including C++), but does not reduce total top-1 changes (13→14).
  Forcing reference route membership in the worker reduces these to 3.
  Later archive teacher NLL worsens 2.843→2.879→2.923 (C7/Q/HRA); numerical
  agreement cannot replace task checks. [Actual worker](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#route-intervention-inside-the-actual-worker-2026-12-12).

### H-phoenix-watchdog-resume — stall reports can outlive a stall

- **Verdict:** confirmed on Phoenix HRA dev v1; infrastructure failure,
  not a task score. The worker saved its 163-token checkpoint during the
  two-sample report and was verifying at 251 when the watchdog still
  released waits and aborted. Why the save took 71 s is unresolved.
- **Decision:** revalidate the heartbeat, busy flag and allowance after
  diagnostics. Do not increase every request's timeout or blame GPU prefill.
- [Evidence](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#watchdog-fired-after-the-worker-resumed-2026-12-12).

### H-phoenix-agentops-wire-fit — predict the prompt from the serialized body

- **Verdict:** confirmed on the deployed Qwen4 frontend. Sorting nested tool
  keys in the HTTP client's JSON added seven tokens vs a direct Python dict
  on 48/48 tool requests, zero on 80/80 others. Both engines saw the same
  lengths. Reconstruct the client bytes before rendering; never add a fixed
  token allowance to an equality check. The failed guard stays failed.
- **Evidence:** [wire preflight, hashes and offline comparison](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#independent-panel-wire-preflight-failure-2026-12-12).

### H-phoenix-swift-first — a compatible split does not imply reusable expert offsets

- **Verdict:** confirmed at pack construction on Phoenix. Swift's first
  shard has the same 15,518,924,800 routed bytes but different offsets and
  dense payload. Rebuild the expert map **and** dense pack, not only the
  `--native` path. All five tokenizer files match the original.
- **Evidence:** [first-shard controls and release criteria](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-first-shard-ab-decision-and-controls-2026-12-12).
- **Effort:** a Qwen4 `high` control cannot stand in for `xhigh`. Explicit
  API `xhigh` already rendered correctly; config validation refused it and
  the budget loader did not require a matching profile. Keep the two
  profile hashes and results separate. [Tests and fit](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-effort-switch-2026-12-12).
- **Dev screen (partial):** Q `b7c76aa2`, 780M, `xhigh` on both arms:
  original → Swift 10 → 9 passes in 28, mean TTCR 35.57 → 44.63 s on
  eight common successes. The 12% aggregate token saving came from the
  all-failed diff track; common successes used 25% more tokens. Compare
  identical solved pairs as well as misses, not total tokens alone.
  [Dev evidence and limits](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-xhigh-dev-screen-2026-12-12).
- **Independent (rejected for release):** matched `xhigh` 40 → 30/64,
  tools 14 → 4/24. Common-pass mean time fell 94.78 → 84.07 s but mean
  deadline-charged cost rose 207.43 → 225.21 s. All 13 Swift turn-limit
  misses already had invalid calls. More turns alone cannot repair those
  transcripts. [Independent evidence](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-xhigh-independent-screen-2026-12-12).
- **Retired by operator:** [holdout interrupted](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#swift-retired-original-quality-track-resumed-2026-12-12)
  before a single pair. No more Swift trials. Use the original weights
  for quality stabilization; do not merge `xhigh` and `high` scores.

### H-phoenix-w4-owner-reuse — one-pass Q5 and direct GU cut wide fallback costs

- **Verdict:** partial, leaf only. 780M `gfx1103`, `b7c76aa2`, Swift first
  shard, seeded inputs. Exact W2×2 output bits. W4 Q5 GDN 16.809 → 9.099
  ms over 90 projections. Fused 1–4-owner GU wins all 21 generic-W4 bins,
  but loses against two W2 calls on disjoint top-8. Only revisit wider
  serving with real paid verification and sufficient proposal survival.
- [Evidence and conditions](H-qwen4-uma-decode-accel-gfx1103/README.md#w4-projection-and-gateup-replay-2026-12-12).

### H-phoenix-cleanup-policy — unreachable carry did not mean an unused SAVE key

- Verdict: accepted for Qwen4 Q on `gfx1103`, `q4_lite` only.
- `b91e8f64` removed the compact BF16 HC bridge, impossible under Q's geometry guard.
  The fingerprint field, startup checks and eager workspace admission have independent
  effects and remain. The cleaned worker restored the old Q 64K SAVE and matched the
  pinned greedy IDs and W2 on both visits. Do not enable a different carry under that key.
- `c792c802`: use the compiled head count for GDN parity, not a fixed 48 on this model.
  Keep cold page-ins and driver suspensions visible alongside repeat measurements.
- [Scope, build and qualification evidence](2026-12-12-inference-cleanup.md#qualification).

### H-phoenix-service-restart-budget — a restart command is not a loaded worker

- Verdict: rejected as a health check. After the lifecycle checks on the lab 780M,
  unmodified `b7c76aa2` restarted repeatedly under concurrent host memory use.
  One registration sample had 13,896,495,104 bytes available, below 15,518,928,896
  required plus the 3 GiB reserve. The mixed worker correctly refused to run on
  CPU/VRAM fallback. An ABBA precondition failed before the GPU test began.
- Check loaded loopback health, PID and actual 40-layer admission. Preserve the
  reserve and snapshot identity; do not make a failed start pass by accepting a
  different placement. [Qualification](2026-12-12-inference-cleanup.md#qualification).
- Follow-up: `qualified` ran at 25,158 MiB available before the first launch.
  The cleaned binary cleared 700 PP on four visits and matched all pinned IDs.
  The old binary also saw a 427.60 PP outlier. Neither build has a demonstrated
  minimum under memory pressure. [ABBA](2026-12-12-inference-cleanup.md#paired-replay-december-13).
- `roll-dbca6062-a`: successful trial and live RESTORE did not guarantee the next
  request progressed. A 91.694 s open KFD suspension coincided with concurrent
  memory use. No new kernel records; command exit 124; promotion rolled back.
  A fresh HIP probe passed. Require real post-switch traffic under the same lease
  rather than extending a deadline. [Evidence](2026-12-12-inference-cleanup.md#cutover-conditions).
- Resolution on 2026-12-13: after overlapping builds ended, verified the previous
  Q, trial and persistent `dbca6062` and a subsequent clean restart. Installed
  `ae552df4…` matched both pinned 64K visits (749.28 / 798.35 PP, W2 7/7),
  RESTORE, text, vision and tool follow-up. No OOM or guard stops in these checks.
  Preserve both rollbacks. [Production receipt](2026-12-12-inference-cleanup.md#production-receipt).
