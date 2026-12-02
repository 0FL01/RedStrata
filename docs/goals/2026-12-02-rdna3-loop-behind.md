# Inkling native loop-behind on Phoenix

Status: active. Start: `bdaccdb8`, 2026-12-02. [Request](rdna3-loop-behind/request.md).

## Contract and initial plan

Work on the first unresolved experimental question; change direction on evidence. Record negatives as well as wins. 30 tok/s is a research landmark, not a release gate.

| Outcome | Acceptance / evidence | State |
|---|---|---|
| P1, recurrent computation | Real GSQ-RCO-IQ3_S on gfx1103; early coda on pass 1/2 vs stock, distinguish immediate logits from causal history, routing and effects on graded tasks/time. | measured: [P1](#p1--what-the-next-token-actually-used) |
| P2/P3, deferred depth | Price W2/W3 on observed routes; test causal fill, drain, when a completed KV becomes visible, and whether separate K and V substitutions actually preserve useful predictions. Independent KV first; a skip alone is not a pipeline. | measured: [wavefront](#p2p3--a-working-native-wavefront-and-the-history-it-needs), [4K/8K](#long-context-attention) |
| P4/P5, execution and selection | Reprofile the working pipeline, choose shared weight/grouped expert or adaptive execution experiments from costs and quality. | implementations and negative controls measured; qualifying the exact path |
| Release and handoff | Guarded, same-day E2E and greedy ID comparison; qualify a winning configuration before deploying it on phoenix-nxm. Commit and push reproducible evidence, ledger and qualified implementation; identify the final ELF, quality, cumulative speed and outstanding bottlenecks. | pending |

Envelope: private diagnostics, Inkling HIP paths/benchmark harness and existing Phoenix service. No Qwen, no default change based only on a leaf timing, no shared production caches for an altered model. Keep raw logits, snapshots and build products under the profiling host's private run root. At most two general agents, with independent review. GPU work uses the common guard, shared lock and restores the service.

Initial route: (1) compare three native readouts on identical token, position, convolution and prior KV; (2) compare forced and free continuations with independent histories; (3) use the measured routing multiplicities and readout quality to choose between a diagonal runner, historical K/V crossover or exact verification; (4) reprofile and qualify on real tasks before changing the service. This is the initial plan, not a claim that the parallel schedule is exact.

## Starting checkpoint

Phoenix runs the `48b48d298a16-gfx1103` worker. The previous [exact width tests](rdna3-exact-engine/experiments.md) measured consecutive verifier tokens, not different passes. The [LoopCD prototype](2026-11-29-native-adaptive-loopcd.md) measured an independent one-pass reference on RDNA2. Neither establishes early-coda quality or diagonal route overlap on Phoenix. First falsifier: do the first and second pass, with the *full* coda, recover the full model's greedy decision on the same history?

## P1 — what the next token actually used

Phoenix run root `~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-loop-behind`. Gfx1103/TheRock 7.13/private Release using `rdna3-swa-hot/public-end-clean-01/build` objects, **not** the installed worker. Dense Q8_0, fixed 2048 context, batch 256, CPU share/swaps 0, reserve 3474 MiB, W1, no draft, 2896 resident + 176 GPU-mapped experts in the natural pilot. This is short-context inference. Every GPU run is guarded.

The paired driver cuts at logical 18/30 **before** bank publication and residual restart. Coda reads the whole current residual/depth stack. No controller is bypassed inside a pass. It restores all convolution taps before each arm, makes only current-position KV writes and commits the canonical arm last. For the three short no-wrap prompts, `history-02` matched every FP32 depth-3 logit, all 140 IDs, and the complete final native state + live global KV bytes against a separately linked stock implementation with **no** shadow or rollback. The natural stock GEN also matched the initial 48/48/44 IDs. This does not qualify SWA wrap, resumable sessions, or changed policies.

| low-effort fixture | rows | top-1 matches on stock history, pass 1 / 2 | mean entropy 1 / 2 / 3 (nats) | KL(full ∥ early) 1 / 2 | top-1 matches on own forced history 1 / 2 |
|---|---:|---:|---:|---:|---:|
| shelf inclusion/exclusion | 48 | 38 / 38 | .631 / .459 / .182 | .750 / .553 | 34 / 34 |
| Python integer ceiling expression | 48 | 37 / 33 | .781 / .663 / .139 | .585 / .857 | 37 / 32 |
| linked C++ debug, first tool request | 44 | 42 / 38 | .108 / .204 / .034 | .105 / .405 | 33 / 32 |

`paired-01` recorded logits/route trace; `history-02` repeated with the native prompt-final predictor, then fed each fixed-depth model the stock IDs. Giving pass 1 its own history changed the actual pick vs its stock-history readout on **10/7/9** rows; pass 2 on **8/11/7**. The prelude and completed core passes cannot read the coda: on identical tokens the shortened graph changes the coda's historical KV/conv, not its weights. These two arms do not separate the three history components. Confidence is a candidate for *verification*: on stock history, p ≥ .9 covered 78/140 pass-1 rows, all agreeing, and 79/140 pass-2 rows, 77 agreeing. The tool syntax is unusually predictable. This is neither a held-out threshold nor permission to commit shallow picks as exact.

`grades-01`, untraced natural greedy (192 tokens per turn, NOT a full-budget suite): stock solved **3/3** in **4.62/11.25/12.61 s**, with 68/192/166 generated and 60/171/74 reasoning IDs; actual tool sequence `test.log → batch.cc`, then the correct condition. Both fixed-depth alternatives capped on the first turn on **all three**, no correct completion and no dispatched tool. The shelf request's generation loop alone took 3392.5 ms/68 stock, 7268.4 ms/192 depth 2, 4837.4 ms/192 depth 1. Faster wrong streams are not task speedups. First greedy difference on canonical history (zero-based): depth 1 **5/5/2**, depth 2 **3/3/2**. Do not deploy plain truncation.

**Next decision:** full native prompt (including its first readout), then a true oldest-first decode wavefront. Test independent history as the negative control: a deferred pass with private KV and no return path to today's coda is dead to the readout. Compare shared K only, V only and both with the same per-visit conv state. Price mixed-pass MoE only against its *own* sequential LB policy. A cold queue drops pending rows at EOS; keeping a prefix would require drain or checkpointing pending banks and their epochs.

### Reproduction

Copy the scripts in `rdna3-loop-behind/` to `$run/src` on Phoenix, source `../rdna3-780m/paths.sh`, set `PYTHONPATH` to the release `source` tree and run from `$run`:

```bash
python src/build.py ../rdna3-swa-hot/public-end-clean-01/build build
"$py" src/tasks.py render inputs
bash src/run.sh history bash -ec '
  mkdir "$out"/{stock,paired,own1,own2}
  LB_SINGLE=3 LB_STATE=1 build/stock-probe "$model" "$out/stock" 48 inputs/{0,1,2}.ids
  LB_STATE=1 build/paired "$model" "$out/paired" 48 inputs/{0,1,2}.ids
  for i in 0 1 2; do cmp "$out/stock/case$i.state" "$out/paired/case$i.state"; done
  for d in 1 2; do LB_SINGLE=$d LB_FORCE="$out/stock" build/paired "$model" "$out/own$d" 48 inputs/{0,1,2}.ids; done'
"$py" src/scores.py history/paired
bash src/run.sh grades bash -ec 'for d in 3 2 1; do "$py" src/tasks.py grade "$out/d$d" "$PWD/build/depth-worker" "$model" $d; done'
```

## P2/P3 — a working native wavefront and the history it needs

[Donor source pins](rdna3-loop-behind/donor-notes.md): LB changes prediction policy, whereas RLT's WCPB can schedule known prompt rows at full depth. Neither donor supplies an exact unverified W1 decode speedup. Our [diagonal](rdna3-loop-behind/diagonal.inc) keeps per-position residual/stack and immutable banks, and **visit-specific convolution**, runs each physical core layer oldest first, and runs the coda only on the newest row. A shared plane takes its codes **and scales** from pass 3's canonical prompt history, then older visits overwrite just their row before younger queries read it. No wrap, disk sessions, or live-cache reuse. EOS discards pending refinements, not a drain suitable for saving. In the first grouped prototype only the routed MoE was a flat multi-row launch; the other operations were still independent W1 launches. No claim of whole-layer fusion.

`diagonal-03`, same three tasks, each GEN prefills from scratch at full depth. First pick always stock. Aggregate engine decode = Σ(produced−1) / Σ(decode seconds), **not** task throughput. Compare only within this series:

| decode policy | decoded tok/s | passed / 3 | decisive observation |
|---|---:|---:|---|
| Stock W1, 3 serial passes | 19.07 | 3 | Cold tool returns included. |
| Just pass 1 | 38.83 | 0 | All capped. |
| LB3, independent K/V, per-row MoE | 19.59 | 0 | **576/576** IDs identical to just pass 1. Deferred compute has no path back to a later P1 query. |
| LB3, last-loop K+V, per-row → flat MoE | 19.66 → 19.94 | 0 → 0 | All **518** IDs identical between MoE schedules. Linked tool order recovered, answer `row < count` instead of required `row<count`. |
| LB2, last-loop K+V, flat | 26.14 | 0 | No gain in correctly completed tasks. |
| LB3, only K shared, flat | 19.65 | 0 | All capped. |
| LB3, only V shared, flat | 19.87 | 1 | Shelf correct in 107 IDs / 6.39 s vs 68 IDs / 5.10 s stock. Python capped; tool spacing still wrong. First changed ID vs stock: 18/30/5. |

**How much weight can actually be reused?** [Actual canonical routes](rdna3-loop-behind/leaf.md), three evenly spaced windows per case/layer/width; 216 gate-up/down products per width, four repeats per timing leg in ABCCBA (ABBA for fallback). The [433-line receipt](rdna3-loop-behind/leaf-01.csv) includes declined formats. W2/W3 unique expert pointers were 78.1/72.3% of slots. Mean GPU µs for independent/flat/weight-grouped with flat fallback: **458/442/370** for W2 and **668/654/531** for W3. Every supported product matched the independent FP32 outputs bitwise. This is warm matrix traffic on real weights with seeded activations; neither activation preparation nor the rest of the model disappears.

**Causal crossovers:** `cross-04` runs on three stock trajectories, predictor rows 3/12/24/36 each. [Analysis of all 408 full-vocabulary readouts](rdna3-loop-behind/cross-04.json). Swapping only the **six coda visits'** K, V and conv from shallow history into stock history reproduced the naturally shallow readout **bit-for-bit at all 12 positions** (same forced input). Separately moving K/V/conv changed 2/3/0 of 12 early greedy decisions; KL(early ∥ replacement) **.594/.383/.047**. Effects are not additive. This identifies a causal history difference, not merely a low byte-match rate.

Taking pass 3's historical **V** only for the ten SWA physical core layers moved the mean KL(full ∥ early) from **.2341 to .00366** on these 12 rows, matching all 12 stock picks. Global-only V gave .1723, local/global K gave .3006/.3043. KV-head substitutions had different signs; per-head V intervention 2 gave .0543, head 6 gave .3953. This is a fixed-stock-history counterfactual, *not* 12 independent tasks or a learned head rule. Single-row zeroing both banks on pass 2/3 gave KL(full ∥ probe) **.000086/.000755**, bypassing the respective current-row controllers **.00154/.000431**, no changed picks. That is a reason to test one final pass with its own strong historical features; it does not prove that banks/controllers can be removed autoregressively.

Reproduce: `python src/build.py RELEASE/build B diagonal` (or `cross`); run `src/tasks.py grade` under `run.sh` with `LB_WIDTH=1..3 LB_PLANES=0..3 LB_GROUP=0|1` (K=1, V=2). For the paired interventions run `B/cross "$model" inputs history-02/stock "$out"` under the guard, then `src/cross-scores.py "$out" history-02` with the Phoenix venv. See [leaf preparation](rdna3-loop-behind/leaf.md) for matrix replay. The first cold-worker SHA was `7d3b775dcb402d93006d3e27c9ea1f59770c8811958623f74a8bee3f85b74908`. Later revisions enforce cold-only use and reject out-of-range requests before emission. No experimental binary was installed.

## Long-context attention

`long-14` ([driver and checks](rdna3-loop-behind/long.md)): same C++ tool prompt suffix, full prefill, then hold the first generated input ID 200001 fixed. All 24 single-layer perturbations kept the same next marker 200008. This was an easy token: largest KL relative to stock was only 3.10e−6 at 4096 and 4.78e−6 at 8192. Nevertheless the actual gated attention vectors **before** output projection changed substantially. Relative L2 after P3 historical K-only / V-only substitution at physical layer 10 (SWA) was **.344/.500** at 4K and **.348/.442** at 8K; at global 17 it was **.276/1.186** and **.294/1.185**. Verified current Q/K/V, previous selected plane, unmodified upstream attention, restored conv and all 1023 needed SWA rows. A matching greedy pick is not proof of interchangeable attention vectors.

## P4 — reprofile after integration

On the V-only LB3 trajectory, `phase4-06` ran the actual weight-reusing grouped kernels, not just flat slots. Throughput rose **19.92 → 21.24 tok/s**; all 477 generated IDs stayed identical. In separate rocprofv3 traces of the last eight complete inter-softcap intervals, summed device kernel time fell **48.42 → 44.88 ms/row**, still 1043 dispatches/row. Paired IQ gate/up kernels moved 7.93 ms/row in the new trace; Q5/Q6 projections still ran separately across visits. Next, `proj-11` splits at the attention/output-projection boundary, batches the physical output projection (including the native Q6_K small-M path) and resumes independent per-row conv/FFN. Ragged with/without this split **22.12/21.13 tok/s**, same 477 IDs, still only 1/3 tasks. Serial head/control work and repeated projections remain. Do not count those ratio improvements on top of a different target policy or claim a production W1 gain. W2 with *two* immediate passes plus a deferred third (`late-depth-16`) solved 0/3 with private KV, 0/3 with shared V and 1/3 with shared K+V.

## P5 — which part of the middle pass earns its cost?

The middle pass supplies **two** block results to the final pass. F2 replaces only the first six layers of pass 2 with pass 1's already computed first block, runs the back half of pass 2, then the whole final pass and coda on their own histories. F3 keeps the opposite half. In the 192-ID pilot, F2 solved **2/3**, F3 **0/3**. The F2 code task needed **196** tokens, not 192. The [full natural receipts](rdna3-loop-behind/grades.json) preserve capped vs wrong/solved outcomes and actual tool actions.

`budget-08`, seven natural low-effort tasks at their 384/512 or default 512 bounds, all turns cold with full native prefill and frozen placement `7ba4762c566c8965`. Stock → F2: **7/7 → 7/7, 69.88 → 60.92 s, 985 → 931 IDs, 19.37 → 22.06 decode tok/s**. Every task got faster on that run. It is an approximate graph: stock vs F2 first divergence on shelf/Python/C++ was at ID **22/2/8**, and all seven trajectories changed. Running only the final pass on its own pretrained historical KV/conv with zero banks exceeded the speed landmark (**35.47 tok/s**) but solved **1/7** and took **77.84 s**. Removing its controllers or using raw prelude as both banks solved 0/3 in the initial screen. [Prompt-fitted bank pairs](rdna3-loop-behind/bank-fit.md), mean or dual ridge on native prefill, both scored 0/3. Fitting took 1.6–6.7 ms/turn for ridge, but the predicted autoregressive trajectory, not the fit cost, failed the gate.

**Do not deploy the cold result.** Canonical full prompt plus approximate decode leaves holes in skipped visit histories when future native prompt turns read them. In `drain-10` the worker withholds generated rows from the conversation cache, rewinds the prompt boundary, then processes the emitted suffix at full depth before publishing a completed tip. Against native warm W1 both solve 7/7 but the total reverses: **64.01 → 66.33 s**. Also, on a separate held-out billing repair, native reached the test tool and the correct expression in **560 tokens / 34.85 s**; F2 read both files but capped on its third turn **without testing**, **1136 tokens / 65.20 s**. Passing the first seven tasks does not qualify an alternative target. A uniform fold in prefill too, dynamic prior-logit margin with per-visit historical repair, fixed alternating depth and full thinking→light answer transitions are separate policies; none inherits F2's grades. A 30-visit interleave computing P3's first half, then P2's second half, then P3's second half reached **28.86 tok/s / 6 of 7**; C++ capped. Computing P2's second half first gave **28.95 / 5 of 7**.

### Exact alternative: pay for the early pick as a draft, never as the answer

`spec-09`, no additional model, frozen same-worker stock W1 vs P1 + native verified W2/W4, 63/63/43 generated steps after the initial prompt pick. All natural IDs matched the matched W1. W2 accepted **27/36, 25/37, 21/22**; W4 **41/64, 35/78, 31/36**. W2 wall **3587/3725/2214 ms** vs W1 **3317/3312/2254**. W4 **4103/5053/2309 ms**. Pure host conv rewind was only ~0.5 ms/round. A paid ~26 ms native proposal and ~72 ms W2 target don't break even on mediocre spans.

`recycled-12` retains the anchor's actual first 18 W1 visits (conv/KV, depth and prelude) on device, runs those layers only for the candidate, then joins both rows in the exact verifier. W2 **3179/3440/2025 ms** vs its own W1 **3182/3259/2230 ms**, identical IDs/acceptance. The tool span is a real local win; the Python span still loses. Research focus changes to the admission/verification boundary, not another ungated approximate rollout. Reproduce with `build.py RELEASE/build B spec` (or `recycle`), `STRATA_RDNA3_EXACT_MULTI=1 STRATA_RDNA3_RAGGED_MOE=1` inside `run.sh`, and `LB_RECYCLE=1` only in the recycled W2 run. Results refer to the Phoenix model SHA `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.

## Qualification checkpoints

- **Actual LB route distribution, not just extrapolated stock routes:** `actual-routes-24` recorded W1 routes at their true per-lane position/visit during the V-sharing LB3 run. [Real-weight replay](rdna3-loop-behind/actual-routes-24.csv) with `--max-per-layer=3`, four repeats per leg: W2/W3 unique slots **80.6/68.5%**. Independent/flat/grouped µs **453/443/382** and **664/646/507**. It is an upper bound on weight opportunity, not observed DDR traffic. `wmma-22` remapped the prior int8 Wave32 down fragment onto the actual sampled **canonical** routes; all core downs in this selection were IQ4_NL. [WMMA receipt](rdna3-loop-behind/wmma-22.csv): WMMA vs grouped dot4 **334 vs 284 µs** at W2, **472 vs 403** at W3. Relative L2 up to **1.34e−7**, not bit-exact. WMMA got a separate early timing leg, not the balanced grouped/flat order; it did not earn live dispatch.
- **Batch the remaining projections:** `qkv-26` packs the mixed visit-specific Q/K/V rows (including their Q8 activations), runs one physical projection per group, then restores independent conv/KV/attention. On the same ragged + grouped-output baseline, **22.09 → 24.39 tok/s**, all 477 generated IDs equal. This reduces wall for this policy's three tasks from **30.34 to 28.41 s**, still only **1/3** passed. First LB3 V-only screen **19.87** vs latest **24.39** is a same-policy before/after, not a drift-free production A/B. The paired per-change numbers above are the stronger evidence.
- **Approximation generalization:** in `fast-drain-18`, retaining early W1 activations for a late-only replay raised displayed decode from **17.53 to 18.75**, but warm 7/7 task time was **66.89 → 66.51 s**, **910 → 981** IDs. The new warm continuation differs; this is *not* an isolated same-trajectory gain. Uniform F2, including prefill (`learned-13`), also passed 7/7 at **67.70 s**, but its separate 8K-allocation cold holdout (`uniform-holdout-19b`) lost billing: **3/3 → 2/3, 83.88 → 87.76 s**. An earlier 2K attempt failed the request-length check, not a quality result. Under medium effort, T=1, seed 79, `sampled-27` stock vs 30-visit F13: **7/7 → 5/7, 85.37 → 98.23 s**, 1201 → 2119 emitted IDs. The cold greedy 6/7 is not a sampled-agent-mode qualification.
- **Can we synthesize the deep V history?** `vfit-20` reuses pass 3's true SWA V from the prompt, then publishes each new shallow V **after** it serves its own query. Compared no sharing, identity publication and per-layer/per-channel regularized affine V1→V3 calibrated on up to 48 same-position native prompt rows. All three capped on 3/3 tasks. A good teacher-forced swap is not a recipe for maintaining useful deep V autoregressively.
- **Long exact verifier:** `long-spec-21` (4K/8K real tool suffix, batch 2048, same fixed W4 allocation) kept all 63 post-prompt IDs at both lengths but recycled W2 took **3808/3735 ms**, W1 **3455/3545**. Acceptance **24/38 and 26/37**. The all-GPU-accessible bounded allocation is a verifier control, **not** the installed 200K growing-KV profile.
- **Ordinary GEN:** `spec-grade-25` moved the provisional coda rewind entirely onto the GPU and used a complete native W1 suffix when the paid P1 margin was below 3. All 985 IDs and stops matched on the seven cases. On the W4 allocation, stock / tool-span-only / all-admitted totals **70.00 / 69.34 / 68.35 s**, **19.37 / 19.48 / 19.43** decode tok/s; one pass each. Tool-only accepted all 58 actual W2 offers, but most tokens were outside those spans. No elapsed time in this cold experiment tests prefix parking or the production worker. Next gate: bare W1 vs matched W1 vs candidate on a warm, unseen tool workflow beyond the SWA wrap, including latency. Do not select by the 9.2% short tool-span gain alone.
