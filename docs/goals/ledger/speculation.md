# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## Speculation and model changes

### H-gfx1103-iq3s-draft — neither tested drafter beats bare W1 on the 780M pilot

- **Verdict:** rejected.
- **Conditions:** Radeon 780M / TheRock 7.13, IQ3_S target with Q5_K head, 4K documentation prompt, 128 greedy IDs, fixed 3 GiB reserve and no swaps. Separate loaded-W1 controls; DFlash2 used a scratch RDNA3/Q5_K admission patch.
- **Result:** **E2E** bare W1 **13.36–13.46 tok/s**; DSpark **12.14–12.15**, DFlash2 **12.71–12.76**. DFlash2 p90 **147.9–244.2 ms** vs **77.2 ms** loaded W1 even with **59/66** or **86/119** accepted. Both drafters' speculative arms first differed from their respective loaded W1 at ID 49.
- **Why:** **TRACE** DFlash2 proposal **29.4/36.1 ms** vs target verify **113.3/203.7 ms** per draft round (K=1/K=3). ID divergence cause not isolated. This is a one-workload rejection, not an architecture-wide result.
- **Revisit:** establish loaded-W1 equivalence, then qualify real tool and chat workloads including token gaps. This is separate from the RDNA2 fixed-placement results.
- **Evidence:** [Radeon 780M decode trace and drafter pilot](../../RADEON_780M.md#inkling-serial-decode-trace-and-drafter-pilot).

### H-gfx1103-ragged-iq-verifier — reusing weights helps K3 but does not restore W1

- **Verdict:** faster verifier on one trajectory; not qualified for release or production speculation.
- **Conditions:** Phase 2, gfx1103 with P0+adaptive, H2 off; same Q4_K-mixed DFlash2, 4K IDs, 2506 resident experts, swaps off, 128 greedy outputs, scratch RDNA3/Q5_K admission.
- **Result:** **E2E** loaded W1 **17.06**, stock K3 **20.15**, grouped K3 **21.56 tok/s**; both K3 take **91/103** and match 128/128 each other, not W1 (first ID 40, `68120 → 68199`). Gap p90 **58.66 / 175.80 / 164.99 ms**. K7 grouped paid more for worse acceptance and fell to **19.67 tok/s / 267.88 ms p90**. Bare W1 was **17.36–17.43**.
- **Why:** reuse sign/codebook decode when a real IQ2/IQ3 weight pointer repeats; **36%** of K3 slot entries are duplicates within the launch. The ungrouped verifier already differs from W1. A better grouped kernel changes neither that contract nor the round's burstiness.
- **Follow-up:** [exact grouped verifier](../2026-12-01-gfx1103-dflash2-verifier.md) traced both projection mismatches. Using W1-ordered Q6_K and Q8_0 restored 128/128 greedy IDs on two prompts, but the exact 4K grouped K3 rate was **18.67 tok/s / 170.21 ms p90**, and at 8K **14.94 tok/s / 176.44 ms** versus bare W1 **17.52 tok/s / 58.16 ms**. Do not use the first, nonexact 21.56 result as its speed floor.
- **Revisit:** 8K exact K3 averages **149.89 ms target / 23.49 ms propose / 0.90 ms commit** with **2.625 kept rows**. Break-even against bare W1 needs roughly **25 ms/round** or better acceptance at equal cost. K2 lowers p90 by 31–32 ms but loses throughput at 8K; budget 155 with lookup ends at **17.16 tok/s** vs bare **17.52**, still paying for the draft's resident-slot and prefill loss. Target verification, not the commit sync, is the next lever. W16 was only a leaf workload, not engine verification.
- **Discriminator:** forced 39-token continuation keeps the ID 40 split at `STRATA_RDNA3_MMVQ=0`, reversing the direction. Wave32 dense projection arithmetic affects logits but disabling it does not restore parity.
- **Evidence:** [Phase 2 grouped verifier and donor review](../rdna3-phase2/experiments.md#dflash2-scratch-rdna3q5_k-admission-not-deployed).

### H-gfx1103-packed-iq-signs — preserve dot4 and the XOR tree but use fewer instructions

- **Verdict:** accepted opt-in for the tested IQ2/IQ3 slot shapes.
- **Conditions:** gfx1103/TheRock 7.13, GSQ-RCO-IQ3_S, Q8_0, 4K/128 greedy W1 tokens, all qualified prefill flags on.
- **Result:** **E2E** control **17.37–17.42** vs packed **17.71–17.73 tok/s**, all 128 IDs exact, prefill in the same **267–269 tok/s** spread. **LEAF** eight real experts per IQ type, reduction **4–21%** and bitwise-equal float outputs. **TRACE** slots **24.25 → 22.79 ms/token** at unchanged dispatch count. `iq_multi_parity` passed.
- **Why:** pinned IQ2/IQ3 grids have no zero byte, so adding per-byte one after complement does not carry. Permlane/DPP retains the stock descending XOR tree. No LDS lookup, weight copies or approximation.
- **Revisit:** slots remain about **22.8 ms/token** in this trace; distinguish mapped weight traffic from decode overhead, and do not assume further arithmetic savings at the same dispatch count scale the same way.
- **Evidence:** [Phase 2 slot experiment](../rdna3-phase2/experiments.md#third-screen-rco-gateup-dense-wmma-and-ragged-verification).

### H-gfx1103-rank64-wmma — split halves accelerate prefill but miss the precision screen

- **Verdict:** no production rank-64 or BF16-rel WMMA from this design.
- **Conditions:** gfx1103/TheRock 7.13, GSQ-RCO-IQ3_S, Q8_0 and qualified prefill switches on; rank-only F32 loop controllers.
- **Result:** **E2E** 4K **266.8–269.7 → 276.4–277.8 tok/s**, all 128 IDs fixed. Held-out 8K **256.0 → 264.6**, first split ID 49 (`151632 → 220`). **LEAF** actual 4608→64, relative L2 **2.997e-5**; scaled residuals **1.462e-5**, still misses the **1e-5** pilot gate. BF16 relative-only lost E2E.
- **Revisit:** prefer a distinct exact strategy (e.g. adjacent-gate epilogue fusion) or show that a more accurate split survives the complete held-out replay before proposing it for production.
- **Evidence:** [Phase 2 controller measurements](../rdna3-phase2/experiments.md#third-screen-rco-gateup-dense-wmma-and-ragged-verification).

### H-dspark-draft — acceptance must repay first guess, verification and displaced experts

- **Verdict:** rejected.
- **Conditions:** early IQ4_XS sampled DSpark k3 against plain production, three seeds; later model/verifier series are separate below.
- **Result:** **E2E** tool/code/JSON mean **+16%**, below +25% gate; Russian **−7%**, failing −3% tolerance. Drafter displaced ~130 experts. **MICRO** first guess **4.3 ms short / 6.9 ms at 4.3K**, later guesses ~0.43 ms each; oracle windows were not achieved DSpark speed.
- **Why:** low overlap on sampled Russian trajectories could not amortize setup/verification. Faster full-vocab sampling was an independent non-speculative gain. Deployment remained without `--draft-model`.
- **Revisit:** a qualified live verifier and task-specific net time-to-correct, not pooled acceptance; the original bounded top-1 checks were not full exactness.
- **Evidence:** [DSpark checkpoints and completion](../2026-11-21-inkling2-dspark.md#checkpoint-history).

### H-dspark-fixed — attention wins survive only within their verifier contract

- **Verdict:** partial.
- **Conditions:** later Bartowski Q4_0, frozen placement/schedule, 64K restored DSpark; draft V reuse/cache specialization and target layout measured independently.
- **Result:** **E2E** direct combined draft changes **25.928→27.800 tok/s** at 64K; separate target chunk-adjacent A/B **29.540→31.178** with checked IDs/logits/proposals/state. Do not add these percentages. Live exact W2 later still lost **41.137→39.097** at 2K and **34.047→33.449** at 64K.
- **Why:** verifier replay cost and live placement divergence remained after attention sped up. Wider expert tiles reduced traced GPU sums but lost ~3–4% untraced throughput.
- **Revisit:** solve the live serial-policy cost first; persistence restores committed prefixes cheaply but does not qualify faster decode.
- **Evidence:** [exact-throughput closeout](../2026-11-24-inkling2-dspark-exact-throughput.md#closeout), [disk and restore](../2026-11-24-inkling2-dspark-disk.md#evidence).

### H-dspark-shortlist — a cheap head does not repair verifier or proposal quality

- **Verdict:** partial.
- **Conditions:** donor RECON, DSpark Q8_0/F16 head, target unsloth Q4_0 (not Tideglass). Three distinct experiments: indexed 32K projection leaf, masked-full-head proposal replay and a separate Dynamic K engine control.
- **Result:** **MICRO** three-row indexed head **1.111→0.205 ms warm**, **1.704→0.554 ms evicted**. **SIM** masked full-head replay on common serial JSON history: first-match **65/78→59/78**, no shortlist speed measurement. Separately, **E2E** Dynamic K control: attached W1 **16.38 ID/s**, K≤2 **12.71**, K≤7 **14.33**, both speculative modes first differed at output **60 (1-based)**. That control did not measure an integrated shortlist or its E2E effect.
- **Why:** shortlist normalization changes confidence/proposals; preserving global IDs and leaf values cannot make the target verifier W1-equivalent. Zero-copy avoids an extra shortlist-weight allocation, not the entire drafter footprint.
- **Revisit:** exact live verifier, then common-history proposal quality and complete-round cost before changing K or vocabulary.
- **Evidence:** [shortlist micro/replay/engine checks](../native-donor-recon/dspark.md).

### H-polaris-kit — the denominator is the cost of the target round

- **E2E:** RX 6700 XT / 5700X, Ablit49 IQ4_XS, same four greedy prompt ID lists. Across 337 post-first-ID steps: production HIP W1 **43.37 ID/s**, Polaris Vulkan W1 **20.90**, full Kit **29.25**. The Polaris arms used a 4600 MiB hot spare, 4K context, F16 KV and six CPU threads. Production used its installed 200K Q8 KV, live placement and cold-skip policy. Only plain vs kit isolates speculation.
- **TRACE:** across the four greedy requests plus one sampled, the kit returned 2.67 tokens per verifier round, but spent **86.05 of 93.60 ms** in target processing. Shortening a 4.24 ms draft can't recover this gap. On sampled drafts, an exit that conditions on the current drawn ID also needs a different proposal distribution for exact rejection sampling.
- **Retained:** a Vulkan CPU-result join and device-resident scale tables took a five-row graph from 94 destination waits to two. Patched mixed greedy **43.68 / 45.29**, production **49.00 / 48.70**. On a completed 323-ID conversion, the 6500 MiB history-only kit at K≤6 accepted 274/278: **85.69 vs 54.08–54.31 ID/s, 4.62 vs 6.61–6.62 s** on identical output. The 83-ID first request took longer than production; placement history matters.
- **Revisit:** require live-placement verifier evidence against HIP W1 and cost on the *observed* proposal widths. A perfect-proposal W5 ceiling is not a native kit result. [Three-way comparison, memory and task receipts](../2026-12-03-polaris-draft-kit.md).
- **First request:** 5900 MiB, non-resizing banks, `-ub 32`, seeded from the native expert counts. The 323-ID conversion improved from **7.33 s** production and **9.46 s** unseeded/resizing to **5.87 s** from a freshly loaded worker (repeat 5.97 s). Ordinary chat with 20 records and a held-out 16 passed in both orders; not an improvement claim for other tasks.

### H-native-paid-window — production-like target windows are cheaper, not a native proposer

- **SIM/TRACE:** RX 6700 XT / 5700X, Ablit49, 5300 MiB experts+KV cap, Q8 growing 200K. Paying every real Polaris proposal row with a commit-only slot lease, row skip and wide mixed GPU math gave **59.00/60.51** ID/s on code and **103.57/105.51** on the 20-record tape; **54.10/55.37** and **97.44/99.16** after donor draft time. Forced IDs and donor keeps, not achieved native acceptance. Free suffix lookup was slower than W1.
- **MICRO/E2E:** same-bit 32-slot kernels qualified opt-in for existing native exact windows. On E4 lookup, powered by **37 W4** rounds on the same correct 323 IDs, completion **9.09/8.42→8.77/8.18 s**. W1 kept its dispatch and remained faster on the tested AgentOps tool workflow. [Paid rows, rollback at SWA wrap, and free comparisons](../2026-12-03-native-verifier-shadow.md#p1-lease-the-slots-keep-the-prefix).
- **Revisit:** use accepted-prefix cost rather than rejected-suffix-free ceilings. Prior kept-row misses help predict window cost, but that did not improve admission at fixed replay anchors. A native proposer needs a credible yield signal, especially on code and mixed traffic.

### H-dspark-round-lease — use the existing native proposer against a cheaper target

- **E2E:** RX 6700 XT / 5700X, 5300 MiB experts+KV, native F16-head DSpark unchanged. Leasing placement across each round, keeping production per-row cold-skip and the fitted stage, and widening resident kernels moved four greedy prompts **49.86–50.58→55.46–57.55 ID/s** vs same attached proposer. 323 equal correct IDs in **5.49–5.52→4.92–4.95 s**. Bare W1 was **43.92–44.32 ID/s** on the short mixed screen, but TTFT on the parked task was lower. Billing repair solved in **22.91 s** vs W1 **32.37 s**, and an authenticated parked tool return passed in **9.77 vs 10.46 s**. Live IDs do change, including greedy code at ID 6.
- **Boundary:** accept opt-in on one RDNA2 Inkling DSpark worker; not a new default or universal 60+ mode. Fixed-placement restart after partial accepts across SWA wrap preserved the canonical SAVE. Instrumented target still uses ~88% of round time. [Comparisons and binary receipt](../2026-12-03-native-verifier-shadow.md#p4-real-native-speculation-with-a-production-aware-target).
- **Deep control:** at 64K, correct time-to-result **9.22 s bare W1 / 9.72 loaded W1 / 9.94 lease**. At 197K, loaded W1 **17.06 s**, lease **18.07**, stock DSpark **20.29**, same 323 IDs; no bare W1 measured there. Common request on restored SAVEs, prior restore excluded. At the 200K allocation only 344 exact expert slots remain under the fixed cap. Compare both loaded and bare W1 before taking a long-context hypothesis to production.

### H-shadow-budget — low-bit cold tiers can displace useful hot experts

- **TRACE/MICRO:** same Ablit49 cap, named donor GU/original down 768 MiB held 247 shadows but lost 173 original slots, with no W1 gain. Full sign GPU pack removed most CPU expert work at 2800 MiB, but changed code/reasoning argmaxes early and reached only **50.14/50.99** forced ID/s. The guarded sign leaf itself passed. Shared rank-128 down basis + rank-32 residual saved 20.2% of full expert bytes at 88.0% median held-out local error. [Shadow controls and memory](../2026-12-03-native-verifier-shadow.md#p2-gpu-shadows-displaced-useful-originals).
- **Revisit:** require enough error reduction at the same cap, enough new offloads to repay the lost exact residency, and a reclaim/reload policy for deep KV. Do not select by codec density or GPU leaf latency alone.

### H-dflash2 — high fixed-placement acceptance did not qualify interactive serving

- **Verdict:** partial.
- **Conditions:** five native DFlash2 profiles; fixed 709-slot zero-swap billing vs natural 2 GiB reserve/live swaps and SSE are distinct regimes.
- **Result:** **E2E** fixed billing loaded W1→K3 **40.33→33.73 s**, 643 equal IDs and 118/118, but p90 **45.6→104.2 ms**. With natural reserve all five draft profiles lost short reasoning throughput to W1; live 64K coding **18.90→24.32 s**, same 350 IDs/grade. Interactive P4 failed; production W1 retained.
- **Why:** replay on backend transitions, draft footprint, cadence and commit cost dominate outside stable maps. **MICRO** standalone full-SWA replay reduced all-proposal wall time **14–17%**; separately, **TRACE** attention compute **3.87→2.25 ms**. Neither that replay nor offline proposal rankings predict live SSE. Normal cold-prefill W1/W1 parity itself failed one control at ID 92.
- **Revisit:** independently reproducible prefill baseline, qualified live verifier and natural-reserve time-to-correct with p90 limits; no LoopCD warm-state qualification follows from these tests.
- **Evidence:** [DFlash2 checkpoint and finish-line decision](../2026-11-26-native-dflash2.md), [standalone proposal and attention timings](../../../rdna2-rnd/dflash2/native/opt/README.md#rx-6700-xt-gfx1031-results).

### H-weight-transplant — valid tensor replacement did not establish a better model

- **Verdict:** inconclusive.
- **Conditions:** Bartowski Q4_0 H0→H1/H2/H3 selective precision restoration, A1 OrcaRouter attention outputs; eight documents ×256 NLL targets, bounded task checks, no finalist timing.
- **Result:** **E2E** H0 NLL **1.093820**, H3 **1.089813**, A1 **1.102403 nat/token**; all reported paired-document intervals crossed zero. A1 worsened 6/8 documents; false-refusal symptom not reproduced on H0/H3. Final decision **keep H0**, A1 experimental only, not Ablit49 evidence.
- **Why:** a large gain on one document failed to generalize; offline geometry/hash and finite-logit smoke prove integrity/loadability, not quality or speed. CoW retained tensor bytes despite different offsets/full hashes.
- **Revisit:** a reproducible target symptom and independent quality benefit before expensive timing or promotion; D0/A2 were not opened.
- **Evidence:** [final precision decision](../inkling2-weights/f0-precision-report.md), [refusal baseline](../inkling2-weights/orca-low-baseline-report.md), [execution closure](../2026-11-24-inkling2-weights-execution.md#final-decision).

### H-tideglass-v3 — fewer reasoning tokens, not a demonstrated engine-speed gain

- **Verdict:** accepted.
- **Conditions:** Tideglass Unbound v2.1→v3 compact Q4_0, post-reboot matched engine/settings; verified Q8 donor fallback, not a verified BF16 master and not Ablit49.
- **Result:** **E2E** natural **55/58→55/58**, median time on 53 common successes **3.318→2.928 s**, reasoning IDs **9,712→7,896**. Forced throughput was small/mixed; 197K decode **22.02→21.90 tok/s**, one long measurement per arm. v3 solved billing high/42 but lost an exact-format Python case and 197K seed79 case.
- **Why:** a model change shortened some trajectories without raising aggregate success in this set. Payload provenance and separate model-specific slots matter; an engine optimization is not the explanation.
- **Revisit:** independent long-context/formatting and image quality; no universal reasoning or throughput improvement follows. Pre-/post-reboot timings were kept separate; storage incident root cause was not assigned to a hardware component.
- **Evidence:** [post-reboot results](../2026-11-27-tideglass-unbound-v3.md#post-reboot-results), [model-only deployment](../2026-11-27-tideglass-unbound-v3.md#deployment-and-rollback).

### H-rdna3-native-decode — Wave32 kernels, GPU IQ1_S and UMA zero-copy beat planar repacking and standalone GPU routing on gfx1103

- **Verdict:** accepted.
- **Conditions:** Radeon 780M (`gfx1103`, 12 CU, Wave32, UMA DDR5), Ryzen 7 7840HS, HIP/TheRock 7.13; `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (Q5_K head, `IQ1_S` `blk.0-2` experts), 4K prompt, 128 greedy IDs, Q8_0 KV, `--vram-reserve-mib 3072 --expert-swaps 0`.
- **Result:** **E2E** decode **13.49→17.37 tok/s** (+28.8%, p50 **73.065→56.336 ms**, p90 **74.533→57.388 ms**) with RDNA3 CU-matched decode attention chunks (`a7096225`), GPU `IQ1_S` (`a1a4676e`), UMA zero-copy experts (`6c6790d8`) and Inkling fusion flags (`NORM_Q8`/`TAIL_MOE`/`ROUTE_DUAL`); prefill **154.1→188.5–190.4 tok/s** (TTFT **26.58→21.51–21.74 s**); GPU experts **50.5%→100.0%**, CPU experts **2.6→0.0 ms/token**. Rejected leaves on `gfx1103`: planar Q5_K head (−26%), planar IQ4_NL (−3%), LDS-staged `IQ2`/`IQ3` slots (0% to −2.4%), standalone device top-8 routing (−1.7% to −3.0%), and 48-visit HIP Graph capture with `MmvqIds` (56.550 vs 56.549 ms p50, 0% net).
- **Why:** Wave32 `uint4` BF16 GEMV, 2-row/wave `IQ4_NL` slots (`__builtin_amdgcn_perm` + `sudot4`), Strata Wave32 `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` + `segments`, GPU `vec_dot_iq1_s_q8_1`, CU-matched decode attention chunks (12 blocks = 1 block/CU on 780M vs 128 default), and opt-in `STRATA_RDNA3_UMA_EXPERTS=1` (`cudaHostRegisterReadOnly|Mapped`) removed launch geometry waste, CPU expert stalls, excess partial reduction traffic, and host copies. Planar repacking split DRAM/TLB streams; HIP Graph capture's ~1 ms untraced host-launch saving was fully offset by `MmvqIds` indirection + 45 GPU router launches.
- **Revisit:** qualify WMMA DFlash2 verification (`P6`) after isolating ID-49 divergence.
- **Evidence:** [RDNA3 native decode RECON and iterative E2E results](../2026-12-01-rdna3-native-decode-recon.md#4-iterative-e2e-implementation-results-gfx1103-4k--128-greedy).

### H-gfx1103-exact-weight-stationary — choose geometry by actual slot use

- **Verdict:** accepted for measured IQ kernels; reject grouping Q2_0 on the tested shape.
- **Conditions:** Radeon 780M `gfx1103`, real GSQ-RCO-IQ3_S matrices and 48 exact W4 rounds at 8K, fixed cache placement, no swaps. The replay uses seeded activations; end-to-end compares real greedy IDs and actual DFlash2 acceptance.
- **Result:** **MICRO/E2E** IQ4_NL had **39.6%** repeat pointer occurrences. Four rows per Wave32 cut full C4-max launch **715→471 μs**, whereas one row per wave lost. At C4 max, grouped packed-sign IQ3_S **1,212→837 μs**. Q2_0 independent Wave32 **913→445 μs** across separate runs; grouping that geometry still cost **501 μs**. Integrated exact fixed K3 **18.59→19.76 tok/s** at 4K, **15.05→15.88** at 8K versus old exact grouped; **128/128** IDs on each prompt. Bare 8K W1 still **17.47 tok/s**.
- **Why:** reuse requires the old per-output lane and FP32 tree, not the old workgroup. Q2_0's four spillover K terms can fold into the first wave without LDS while retaining that tree. More reuse does not make the higher-pressure grouped kernel faster.
- **Revisit:** use full routed launch shapes, including singletons and mapped weights. Do not rank widths by max multiplicity alone or count the faster independent Q2_0 kernel as a grouping gain.
- **Evidence:** [exact engine, routed replay and round timing](../rdna3-exact-engine/experiments.md#p1-stationary-routed-weights).

### H-gfx1103-serial-tree-multiquery — share global Q8 KV, not SWA halo

- **Verdict:** accept global sharing as an opt-in verifier kernel; reject shared SWA halo.
- **Conditions:** Radeon 780M `gfx1103`, dense Q8_0 KV, same W1 chunk geometry. Real 8K model E2E; donor port's read-flushed 8K/64K/199K attention tests.
- **Result:** **MICRO/E2E** global shared W4 **1.185→0.771 ms** per visit at 8K, **9.308→6.235 ms** at 64K. Global-only improved **13.93→14.60 tok/s**; SWA-only **13.67**. All 64 IDs and 35/79 acceptances match. The exact small-M release also passed all 21 real-weight W2–W8 cases with the W1 Q5_K/Q6_K/Q8_0 trees.
- **Why:** cooperate on dense K/V loads within equal chunk geometry. At short SWA spans the extra shared staging and workgroup sync do not pay.
- **Revisit:** use multi-query attention as a verifier building block, not a reason to default to wider speculation.
- **Evidence:** [attention and projections](../rdna3-exact-engine/experiments.md#p2-shared-kv-on-phoenix).

### H-gfx1103-draft-cost-per-kept-row — verify below 125 ms is not a rollout gate

- **Verdict:** no production speculative rollout for this model/workload; keep the two independent W1 gains.
- **Conditions:** Radeon 780M `gfx1103`, GSQ-RCO-IQ3_S, DFlash2 Q4_K mixed, 128 greedy IDs on 4K/8K, reserve 3072 MiB, swaps off. Compare loaded W1 independently from bare.
- **Result:** **TRACE/E2E** 8K W4 verify **149.75→124.26 ms**, proposal **23.06 ms**, commit **0.89 ms**, **78/144** accepted. Matched release 8K K3 **17.87 tok/s / 148.63 ms p90**, bare W1 **17.98 / 56.43 ms**. The restored 64K W4 **11.65 / 188.62 ms**, bare W1 **14.45 / 70.62 ms**, same 128 IDs. Prompt shortlist saves **6.40 ms** proposal but lowers useful acceptance and throughput at 8K. D-cut replay **17.54→17.72** with more paid proposals, not a live win.
- **Why:** low-yield rounds still pay both GPU passes; cadence is worse even when accepted rows/s roughly tie. A cheap pre-proposal gate needs a held-out signal, not confidence computed by the very draft it might skip.
- **Revisit:** a predictor that actually skips expensive low-yield calls, or a drafter/target change with matched-placement E2E gains on longer contexts. Not another fixed K sweep.
- **Evidence:** [compact draft and acceptance](../rdna3-exact-engine/experiments.md#p4p5-cost-to-the-speculative-consumer).
