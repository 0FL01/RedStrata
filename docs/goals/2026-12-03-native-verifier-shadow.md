# Native decode on RX 6700 XT: price the target, not the drafter

Status: active. Target: Ablit49 UD-IQ4_XS, gfx1031 / Ryzen 7 5700X, 32 GiB. Baseline: installed HIP worker, Q8 growing KV with 200K capacity, production placement and cold-skip. Not the 5900 MiB Vulkan worker.

**Finish line.** Improve mixed AgentOps time to a correct answer, not the rate of forced IDs. Report decode after the first token, TTFT, completed outcomes, quality/greedy differences, failed mechanisms and remaining constraints. Qualify, build and push reproducible gains, then reprofile; do not install an oracle or promote an unqualified approximation. Real runs under the GPU guard, one at a time. Never modify the model files or another worktree's experiments.

**Working hypotheses.**

- P1: only publish routes from the kept prefix, lease placement for a *round*, apply the production cold decision separately to each row, and retain every recurrent snapshot. Compare the same sequence of paid widths/keeps against W1 and the no-policy control. A round lease is a new target policy, not proof of serial parity.
- P2: trade some original slots for a GPU-resident cold tier. Price the *lost hot slots* as well as shadow reads, numerical error and any remaining CPU join. First test actual matrices and routes. Core weights are physical-layer weights; caching expert outputs across the three different inputs would not be equivalent.
- P3: price the unique **cold** physical experts, repeated reads and rejected rows; an oracle's future routes are not a deployable admission signal. Test only causal information in a proposer. P4: prefer a W1 improvement if it beats the whole speculative round.

**Starting evidence.** [Polaris closeout](2026-12-03-polaris-draft-kit.md) at `c0728823`: 86.05 of 93.60 ms/round in target process on the initial screen. Fixed HIP perfect W5 was 59.39/57.04 ID/s code/reasoning; replaying observed widths/keeps against mean costs reduced the zero-draft estimate to 39.78/40.06. The [ledger](ledger.md) records failed live-parity, CPU-ready and placement experiments. In current native code `verify_next` can invalidate rows after publishing an intervening trade; `keep` already restores the recurrent snapshot without a forward pass when every row is snapped. Stage bytes also belong to prompt MMQ and checkpoint packing. Removing the guards by itself is not a verifier design.

**Checkpoint.** Wide exact-window resident math and the DSpark round lease are separate opt-ins. The lease wins short mixed work with an unchanged proposer. Keep production W1: restored 64K and 197K runs do not support a default change. Runs: `~/.cache/opencode-tmp/opencode/polystrata-runs/native-verifier-20261203/` (`R`), original receipts in sibling `polaris-20261203/`.

## The verifier pays for rejected tokens as well

The original Polaris logs omit 64 rejected suffix IDs across the archived code/logic cases. The initial prefix-only probe ran the actual kept IDs, gave 60.02/75.16 ID/s vs native W1 44.00/47.02, and **did not** price those rejected rows. [Diagnostic capture](native-verifier-shadow/POLARIS_TAPE.md) records the actual target input batch after truncation, including rejection. New K4 mixed tape: **537 paid / 432 kept** positions across five requests; seeded K6 records: **329 / 322**, 42 W7 rounds, all 323 output IDs match the correct production answer. The capture ran with the GPU guard; the timed donor record answer took **6.43 s**, with logging on. Use the full tapes for window costs.

### P1: lease the slots, keep the prefix

Lab patches [round lease](native-verifier-shadow/round-lease.patch) and [wide dispatch](native-verifier-shadow/wide-lookup.patch). The follower takes one placement decision at the anchor. Guesses cannot publish evidence; decay and route counts advance only for the kept prefix. Between commits the stage is a lease, not size added to permanent expert storage. The production 12% rule runs independently per evaluated row; a partial keep restores its snapshot rather than rerunning those tokens. This is **not** per-token live placement and cannot claim serial arithmetic parity. Production exact windows still invalidate a checked row if its next W1 publication changes its CPU/GPU backing. Inkling visits the physical core weights three times, but the convolution and KV state belong to each visit. General `Engine::window()`'s two-halves CPU/GPU scheduler is not entered by `Inkling2::run_visits()`.

Release HIP scratch, RX 6700 XT / 5700X, Q8 growing KV 200K, same 5300 MiB experts+global-KV cap and initial **1175** slots, moving placement. Actual tape input and forced continuation, after the first ID. Rates with draft are estimates: add the **measured donor draft span for that answer** to the native wall time, assuming an otherwise free bridge and unchanged keeps. See [`summarize_rounds.py`](native-verifier-shadow/summarize_rounds.py) and `R/full-summary.json`.

| Request | Native W1 ID/s | Lease, no production skip | Wn + row skip/stage | Wn + wide mixed kernels | Wide, billed donor draft |
|---|---:|---:|---:|---:|---:|
| Code | 44.43 / 45.90 | 48.64 | 53.79 / 56.05 | 59.00 / 60.51 | 54.10 / 55.37 |
| Reasoning | 47.91 / 47.74 | 57.40 | 61.85 / 56.58 | 66.66 / 57.69 | 62.19 / 54.32 |
| 20 records | 52.12 / 51.66 | 87.49 | 91.70 / 91.19 | 103.57 / 105.51 | 97.44 / 99.16 |
| JSON colours | 41.86 | — | — | 66.46 | 62.22 |
| Tool call | 40.59 | — | — | 60.18 | 57.06 |
| Sample tape, forced greedy scoring | 43.29 | — | — | 52.22 | 48.88 |

Short W1 A/A itself differs at output ID 91 (code) and 43 (reasoning), 1-based. On the full `wide-b` arm the first common-history differences from W1 are at **37 / none / 16 / 36** for code, JSON, tool, reasoning. One code and one reasoning window would reject before the *donor* keep. Records had **322/322** matching argmaxes after the unscored first token; the capped text runs are not completed task grades. The sample tape times real work, but comparing its greedy picks to the donor's sampled IDs is not an acceptance test.

**Rollback isolation.** Replaced all 23 rejected code IDs while holding widths, kept IDs and fixed placement constant. Both states saved **95,139,760 bytes** with identical SHA-256 `d11fb104bf98f88402f5d88ea140ef4e469da4a4765cd1edcafe9ec9d046d7ce` and identical scored argmaxes (`R/causal-*`). This first check is short, before SWA wrap. No rerun in `keep`; synchronized completion of the copy is charged on the next step. Skip counts are the paid batch, including rejects, not a count of committed CPU misses.

**At SWA wrap.** Prepend 989 real source IDs to the code prompt. Its first partial W3 now starts at 1026; the rejected row writes at **1028**, wrapping the compact buffer. `R/wrap-*`: poison all 23 rejected IDs again. The **112,360,324-byte** committed files and **76,022,040 bytes** of full committed logits compare equal (`3ff53ffb…` and `c34ef121…`). This checks that the discarded suffix does not leak into retained positions at that boundary, not serial-vs-window or free-trajectory parity.

**Do not enable the lease for suffix lookup alone.** Free lookup (not Polaris, no model proposer) on the same rebuilt worker: four greedy requests **46.46 → 43.44 ID/s** weighted; correct 323-ID result **7.67 → 8.32 s**. TTFT and individual task data are in `R/free-*`. With the aggressive paired GPU GU split by identical weight pointers, code/logic/records gave **57.72/65.77/102.33** then **60.15/68.43/105.27**. The simpler wide path's own variation does not establish a gain from pairing. The existing grouped CPU path already places repeats adjacent; its faster explicit `cpu_experts_reuse()` branch is restricted to Q4_0/Q4_1 and does not apply to the target's main NVFP4/IQ4_NL and NVFP4/Q5_1 layers. The CPU real-matrix replay did not establish a width-four gain from simply reordering calls by pointer.

**Keep only the resident kernel dispatch.** `STRATA_INKLING_MIXED_VERIFY=1` takes up to 32 resident slots in a multi-row exact window, retaining the stage, CPU route, SiTU, slot order and W1 dispatch. The guarded 32-slot leaf compared **28,311,552 FP32 results** exactly (actual layer-0 weights, separately seeded Q8_1 rows). On 128 rotating experts, GU **303.72 → 274.33 µs**, IQ4_NL down **267.90 → 150.81 µs**. In the clean Release build, E4 lookup on the correct record conversion went from **41.06/44.71 to 42.50/46.04 ID/s**, TTFT **1.25/1.22 → 1.19/1.18 s**, end-to-end **9.09/8.42 → 8.77/8.18 s** (ABBA). All four runs used the same 323 IDs and 237 W1 + 15 W2 + 37 W4 calls with zero placement replays. The bare W1 recorded earlier was faster. DFlash2 off/on ABBA on four greedy prompts: **29.65/28.90 → 30.11/29.20 ID/s** (pooled wall/ID), not a broad improvement, with live placement differences in the streams. All four emitted a valid `lookup({"key":37})`; before enabling the flag, live A/A already differed on code at ID 37. The flag is not an exactness claim about switching target policies.

Authenticated loopback parked tool workflow (`R/agentops`): all three runs called `lookup_card` with `blue`, answered `MARBLE` on the switch, then gave `cobalt-73` after reusing **2858** IDs. Bare W1 / E4 off / E4 wide completed in **10.46 / 11.57 / 11.50 s**, with first TTFT **4.11 / 4.26 / 4.29 s**, return TTFT **1.10 / 1.16 / 1.16 s**, and return engine decode ~**49.4 / 44.1 / 44.1 ID/s**. W1 had 1326 original resident slots at start under its natural budget, E4 had 1108 under the cap, so use the first comparison as a serving observation rather than a kernel isolation. The installed worker was left unchanged.

With speculation absent, fixed placement and the `MIXED_VERIFY` switch off/on, W1 matched all **437** generated IDs in the four greedy cases plus one fixed-seed sampled case. That first Release `gfx1031` binary is `R/strata-poly-mixed-verify`, SHA-256 `d9aa74eed04957ada759e8c45dc9825c20643c54de2972de59183eb9282433e7`. It uses the installed ROCm libraries; no service install or config flip was done.

### P4: real native speculation with a production-aware target

The newer Kit GGUF contains BF16 Markov weights and no `dspark_hidden_out.weight`; the native loader expects the earlier F16-head contract. To test the target without porting the dictionary or tuning a drafter, use the existing `dspark-Inkling-2-Mini-Q8_0-F16-head.gguf` in **both** arms. `--window 7 --draft-max 6 --lookup 0 --ram-experts-mib -1`, Q8, 200K configured, **5300 MiB** experts+KV cap, eight CPU threads, 64 live swaps and production staging settings. The lease changes the target's placement and cold policy, not the proposer. When a window is admitted, hold its backing constant until `keep` and update recency only for kept rows. One row's cold-skip rule cannot spend another row's budget. Snapshots avoid recurrent forward replay; proposals cannot grow the KV allocation.

Clean Release ABBA, `R/final-ds-*`. Rates from the wire after the first token; the first four are greedy, stable sort is one fixed seed at T=1.

| Request | Stock DSpark ID/s | Leased native target ID/s | First ID difference, two pairs |
|---|---:|---:|---|
| Code | 43.09 / 42.28 | 49.56 / 45.52 | 6 / 6 |
| JSON colours | 60.34 / 60.41 | 68.09 / 65.98 | none / 63 |
| Tool call | 55.94 / 55.98 | 65.90 / 63.89 | none / none |
| Reasoning | 51.26 / 50.01 | 57.32 / 57.20 | 36 / 43 |
| Four greedy, weighted | **50.58 / 49.86** | **57.55 / 55.46** | — |
| Stable sort sample | 42.44 / 47.27 | 59.04 / 53.10 | 27 / 27 (not distributional parity) |
| 20 records, 323 identical IDs | 74.86 / 74.99 | **85.84 / 85.94** | none / none |

On the record conversion, TTFT **1.22/1.20 → 1.17/1.20 s**, time-to-correct **5.52/5.49 → 4.92/4.95 s**. Same correct result on the installed production worker: **7.56 s**, **1.12 s** TTFT. This is free generation, not the >100 ID/s forced tape. On short mixed traffic, same-build bare W1 controls were **43.92–44.32 ID/s** over the four greedy cases (natural memory budget), or **46.46** in the earlier same-day bare probe. Candidate first-token latency was **0.64–1.12 s** among the four short greedy requests; the first installed code leg included a cold host delay (2.51 s) and is not a TTFT win claim. The tool arguments passed; these capped code/reasoning outputs do not substitute for the task grades.

Output is burstier: p90 wire gaps on the four greedy requests are **24.4–26.7 ms** on bare W1 (`R/qualify-w10-a`), **42.8–73.8 ms** with stock DSpark and **41.0–56.9 ms** with the lease in the ABBA above. A higher average decode rate is not lower streaming jitter.

**Completed tasks.** Same prompt fixtures, greedy, seed 17, low reasoning. Installed W1 / stock native DSpark / lease (`R/grades-*`), seconds to correct:

| Grade | W1 | Stock | Lease |
|---|---:|---:|---:|
| Reasoning `2k-logic-04` | 2.50 | 2.66 | 2.49 |
| Code `2k-py-05` | 4.53 | 4.19 | 3.56 |
| Two-read DevOps fix | 5.33 | 6.32 | 5.22 |
| Multi-turn billing repair | 32.37 | failed in 35.76 | 22.91 |
| Authenticated parked tool return, separate probe | 10.46 | 11.26 | 9.77 |

These are individual measurements, not failure rate estimates. The billing repair solver also changed length: **1464 → 1282** generated IDs vs W1. On the parked case, all arms dispatched the right tool, returned the right value and reused 2858 IDs. First response TTFT was **4.11/4.42/4.43 s** and return TTFT **1.10/1.36/1.29 s**, respectively. Return decode spent **1255/969/874 ms** on 62 generated IDs; decode gained, first token did not beat W1. On the unrelated switch the stock/lease returned the correct word after **121/73** tokens, another reason not to identify end-to-end speedup with per-token speedup.

Seven additional held-out grades passed in both installed W1 and lease (Python, Rust, Russian list, reasoning, nested JSON, mocked tool payload, two-read C++ fix). Totals for these individual turns/tasks, not pooled decode: **28.51 → 21.85 s**, with **1105 → 977** generated IDs. The two-read C++ fix was **7.80 → 5.47 s**; `2k-logic-02` generated **85 → 96** IDs yet finished **2.39 → 2.24 s**. `grade_native.py` reuses the repository validator and never executes model output.

**Restart and deep KV.** With fixed placement, a 1025-input live code request reached past the 1030-slot SWA ring, accepting **33/40** draft IDs. At position 1120, the **119,280,520-byte** canonical file restored and saved byte-identically (`6fb0590a…`). With a 43-input follow-up and one further W1 step, uninterrupted/restarted outputs and committed files also matched (`1b002f22…`). The earlier adaptive 32-output follow-up matched IDs but not the file (25/25 vs 5/8 draft IDs); fixed placement does not force the same width decisions. No claim that arbitrary adaptive trajectories preserve float state. At 64K the same 1.38 GB DSpark SAVE read into both modes, mapping **1363673088** KV bytes through row 69632 and leaving **896** original expert slots. One capped 96-ID continuation matched completely and improved **29.5 → 32.0 ID/s** over stock DSpark, with only **6/12** proposed IDs accepted (control **20/26**). This is not a full task grade at 64K.

Full 20-record continuation from the same 65,536 prefix IDs (`R/complete64-*`): all three answers correct and **323 identical IDs**. Bare W1 used its own native SAVE and natural residency; both DSpark modes restored the same DSpark SAVE under the 5300 MiB cap. W1 / stock DSpark / lease **38.80 / 32.28 / 36.14 ID/s**; request TTFT from the restored prefix **0.92 / 1.05 / 1.03 s**; time-to-correct **9.22 / 11.03 / 9.94 s** (exclude prior disk restore in all arms). The lease improves the attached proposer but **loses to W1 at 64K**. Comparing against only stock DSpark would hide this regression.

Near the configured limit (`R/complete197-*`), both attached modes restored **197,021** common IDs and only read **132** fresh IDs. Both returned the same correct 323 IDs. Stock → lease **17.35 → 19.64 ID/s**, TTFT **1.72 → 1.68 s**, request time **20.29 → 18.07 s**, excluding prior disk restore. Both remapped **3,916,800,000 bytes** of global target+draft Q8 up to the **200,000-position** allocation with **344** exact expert slots; the shared DSpark SAVE occupied 3,956,611,292 bytes logically. The VRAM cap trims original slots rather than silently shortening the context. This is a placement and workload check, not a bare-W1 comparison at 197K.

Holding the DSpark worker, budget and SAVE fixed, `--draft-max 0 --lookup 0` kept all 323 correct IDs, at **37.21 ID/s / 9.72 s** at 64K and **20.93 ID/s / 17.06 s** at 197K. `--draft-max 1` still actually proposes and gave **37.30 ID/s / 9.65 s** and **19.84 ID/s / 17.91 s**, respectively. These are one measurement per depth and setting. The fast W1 result at 197K still pays for DSpark allocations and writing its context, so it only isolates the cost of *asking for and verifying guesses*. Even the improved wide target cannot repay that cost on these long-prefix runs. No K sweep or new long-context default.

**Reprofile.** Instrumented live proposer without changing it (`R/profile-ds-*`, `LAB_LIVE`). Across four short greedy requests total native target spans **6.37 → 5.23 s**, proposal **0.592 → 0.639 s**, complete rounds **6.99 → 5.89 s**; the control emitted four fewer kept inputs on the tool case. Records: target **3.894→3.332 s**, proposals **0.426→0.452 s**, total **4.336→3.801 s**. The target still takes **~88%** of active round time after the change. More proposer dictionary work alone cannot yield another large step. Code remains low-yield: 46 of 67 traced lease calls were W1. Physical loops must still execute the unique residual path at every visit; faster resident slots did not remove the CPU join, dense projections, or attention.

At the code case's W1 median **20.73 ms**, 60 ID/s needs either faster single rows or more useful windows. Its W3 paid median **37.02 ms**, kept **2.10** on average (needs **2.22** at that cost); W5 paid **59.51 ms**, kept **2.00** (needs **3.57**). W4 kept all four but occurred only four times. These are small, adaptive samples, not width-tuning targets. In records, 44 W6 calls kept **5.91** on average at **57.97 ms** median. This is the difference a future pre-draft gate would have to predict without knowing target routes or acceptance.

**Next useful question.** A deeper deployment needs a causal gate that beats the *loaded-W1* control on held-out turns before paying draft cost, and then has to beat *bare W1* with the drafter's KV and expert-slot opportunity cost included. No further widening, fixed cap sweep, or fixed shadow tier until there is such evidence. Broad speedup is still open; the clean binary is a reproducible short-task opt-in, not a universal baseline replacement.

Clean `gfx1031` ROCm 7.13 Release with the reviewed reset and commit-only skip accounting: `R/production/strata-poly-fb62b30c`, SHA-256 `e02b3d50ed025bb16e1ea8b3a61ed19d31bd6f00e731ae08b541ff2c29afde15`. Retest on those exact bytes reproduced **5.56 → 5.05 s** on the correct 323-ID result. Frozen default W1 matched the previous Release on all **437** generated IDs, including the sampled case. No production service install or settings change.

### P2: GPU shadows displaced useful originals

At the same **5300 MiB** cap, 768 MiB of named donor gate/up with original down bought **247** shadows, but cost **173** exact slots; **417/554** actual shadow calls on 95/127 code/reasoning outputs. Forced W1 **47.02/48.58 → 46.13/48.42** on the paired controls. That is not a GPU-first win. A 2800 MiB binary tier moved much more off the CPU: **2359** shadows + **545** original slots, **6845/7236** calls, CPU-expert host spans down from **575/600 to 252/279 ms** per answer, but only **50.14/50.99 ID/s**. Argmax differences vs native serial: **13/20**, first at **22/3**. GU-only sign with authoritative down and 16% router-share cap was **41.99/47.71**, not faster. Even the intentionally wrong zero-cost cold branch (drop **all** cold contributions) reached **56.16/55.75 ID/s**: the rest of W1 still costs ~18 ms/position at this cap. Different routed histories make this a diagnostic, not a mathematical speed ceiling.

[Real-weight error and memory](native-verifier-shadow/shadow_probe.md), [1.25-bit pack and HIP leaf](native-verifier-shadow/sign-probe.md), [low-rank and clustering holdout](native-verifier-shadow/low-rank.md). GU-only target-derived Q3_K with exact down was the best numerical leaf control; weaker direct donor quant and Q2 down were worse. The sign kernel passed slots 1–32 on gfx1031, but accuracy and additional launches dominate the feasibility decision. Shared rank 128 plus per-expert rank 32 saved **20.2%** of whole-expert bytes for eight L0 experts at **88.0% median** held-out output error. A physical core weight can be stored once for all three loops; no evidence here that caching its output or reducing down rank is a sound substitute. A fixed-size short-context shadow bank must not receive the 200K label: global Q8 takes roughly **3320 MiB** near 199K and a permanent 2800 MiB tier under a 5300 MiB cap leaves too little even for KV alone.

### P3: budget work before drafting; use actual routes only after routing

[S²-MoE](https://arxiv.org/abs/2608.15018) predicts incremental expert bytes from a sparse MoE draft the proposer actually ran. DSpark/Kit has no corresponding MoE routes. [MoE-Spec](https://arxiv.org/abs/2602.16052) ranks and drops/replaces target experts; that is approximate execution after route selection, not an exact admission rule. [Speculating Experts](https://arxiv.org/abs/2603.19289) overlaps CPU→GPU fetch using proposed experts; it measures against on-demand transfer and uses the predictions in the timed execution. Native HIP already overlaps actual CPU expert work with resident GPU work. A separate Ablit49 trace attributed **~96%** of exposed CPU completion lag to visits with ≥2 CPU experts (34% of visits). Estimate *co-miss and reuse cost*, not just the union of physical expert IDs. Future target routes and accepted prefix lengths are labels, not causal inputs.

Archived cost screen (`native-verifier-shadow-p3/{REPORT.md,cost.json}`): with frozen native target costs and measured donor drafting, the width-only gate trained on the other case offers **zero** windows at production W1 prices (still paying the draft to see width). Perfect hindsight *after* paying draft gives **47.71/48.53 ID/s** vs real W1 **48.51/49.45**. This does not bound the new verifier, but it explains why tuning a width cap on the old one could not rescue it.

On the new wide verifier, trace the host experts **after** the per-row skip, by physical layer, visit and row. Across four leave-one-case-out folds (`R/profile-wide-*`, [`route_cost.py`](native-verifier-shadow/route_cost.py)), width-only → width plus previous *kept* rows' miss and multi-miss rates reduced absolute cost prediction error **8.94→5.34 / 9.58→4.96 / 6.34→6.23 / 8.21→6.03 ms** for code, reasoning, JSON, tool. Actual current-route labels gave **4.38/5.10/5.98/3.23 ms**. There were 5 of 102 within-reasoning W4/W2 pairs where W4 cost less (0 of 116 in the other requests). Lower MAE did **not** make a better admission policy: the post-draft simulation with other cases' yield priors reduced admissions **120→111**, but its target work grew from **5.20→5.27 s** on the fixed anchors, **7.17 s** priced serial. It uses recorded placements and prior kept rows, not a counterfactual cache; draft is a sunk term for both gates and these are instrumented costs. Need a more accurate yield estimate and a real proposer, not a selection rule that inspects the actual future routes.

## Исходный запрос

Нужно найти silver bullet для ускорения decode Inkling-2-Mini на RDNA2.

Изучи результаты предыдущего R&D Polaris Draft Kit, итоговый коммит `c0728823`, ledger, последние коммиты и текущую архитектуру native PolyStrata.

`docs/goals/2026-12-03-polaris-draft-kit.md`

Polaris доказал что на нашем железе можно получать 76–88 t/s на структурированных задачах, но универсального ускорения нет. Основной bottleneck — target execution / verification, а не drafting.

Поэтому меняем вектор исследования, больше не пытаемся оптимизировать весь Polaris, атакуем фундаментальные ограничения native engine.

Target:
`/home/stfu/.lmstudio/models/unsloth/Inkling-2-Mini/Tideglass-OrcaRouter-Inkling-2-Mini-UD-IQ4_XS-Ablit49.gguf`

Дополнительный донор для исследования:
`/home/stfu/.lmstudio/models/unsloth/Inkling-2-Mini/Tideglass-OrcaRouter-Inkling-2-Mini-GSQ-RCO-IQ3_S-Ablit49.gguf`

Железо: RX 6700 XT 12 GiB, Ryzen 7 5700X, 32 GiB RAM.

**Действуем агрессивно, риски приняты. Минимум бюрократии. Не ограничивай себя существующей архитектурой engine.**

### P1. Production-aware native verifier

В `src/poly/engine.cpp` при включении speculation отключаются cold-skip, decode-stage и часть преимуществ mixed W1 execution.

Получается что мы пытаемся ускорять заведомо более медленную версию собственного engine.

Исследуй как перенести преимущества production W1 на W2–W7:

- Per-row cold-skip.
- Decode-stage и live expert placement.
- Grouped CPU expert execution.
- Mixed-precision GPU kernels.
- Переиспользование весов экспертов между токенами и loop passes.
- Rollback без дорогостоящего повторного исполнения.

Не нужно просто снять ограничения в коде, выясняй почему они существуют, прототипируй альтернативную архитектуру.

Начни с oracle verifier на сохранённых реальных траекториях, используй receipts Polaris с фактическими width / accepted prefix length.

По предыдущим расчётам нам нужно сократить стоимость native verifier примерно на 25–40%, что бы выйти на существенный профит относительно production. Это ориентир, не жёсткий потолок.

### P2. GPU Shadow Experts

Это один из основных векторов поиска silver bullet.

Вместо того что бы постоянно считать cold experts на CPU и ждать CPU/GPU synchronization, исследуй возможность держать компактные аппроксимации холодных экспертов непосредственно на GPU.

Hot experts — оригинальные веса.
Cold experts — дешёвые GPU shadow weights.
CPU — fallback для важных экспертов, где дешёвая аппроксимация не подходит.

Изучи варианты:

- Mixed-precision expert tiers (IQ1/IQ2/IQ3/NVFP4).
- Low-rank expert approximations.
- Shared bases + low-rank residuals.
- Кластеризация экспертов внутри физических слоёв.
- Dynamic precision по router weight, expert importance и residency.
- Замена слабых cold contributions дешёвыми аппроксимациями вместо полного skip.

Не нужно сразу переквантизировать всю модель. Начни с реальных expert matrices, временных прототипов, измерения latency, error и вклада в итоговые logits. После расширяй эксперимент.

Исследуй отдельно насколько эффективно можно переиспользовать shared weights Inkling между тремя loop passes.

Нас интересует не просто размер весов, а реальное устранение CPU с critical path.

Исследуй бюджет VRAM с учётом нашего production context 200K, возможность динамического перераспределения памяти между KV, hot experts и shadow tier.

Если низкобитные эксперты медленные из-за unpack/dequantization — профилируй, пиши экспериментальные kernels, меняй layout, чини.

Если качество низкое — исследуй откуда ошибка, какие матрицы и эксперты чувствительны к аппроксимации, меняй precision policy.

Не ограничивай себя существующими GGUF quant formats, если можно получить более эффективное представление именно для cold experts.

### P3. Expert-budgeted speculative decoding

Изучи идеи:

- https://github.com/angerybob/S2-MoE
- https://arxiv.org/abs/2602.16052
- https://arxiv.org/abs/2603.19289

Не нужно слепо портировать реализации.

Нужен verifier, который оценивает стоимость окна не только по количеству токенов, но и по количеству уникальных экспертов, cold misses, weight reuse и ожидаемому времени исполнения.

W4 с хорошим expert overlap может быть дешевле W2 с плохим overlap.

Исследуй admission policy, ragged execution, expert-budgeted windows, adaptive precision, повторное использование уже оплаченных вычислений.

Особенно интересна комбинация P1 + P2 + P3, где speculative verification перестаёт постоянно платить за дорогие CPU misses.

Draft Kit можно использовать как готовый proposer, но не трать время на повторное исследование дефолтного DSpark, DFlash2 и очередных вариантов сокращения словаря, пока не решена проблема target execution.

### P4. Silver bullet

Не воспринимай P1/P2/P3 как независимые задачи, которые обязательно нужно выполнить последовательно.

Ищи синергию между ними, комбинируй удачные гипотезы.

Возможно наилучшим результатом будет native GPU-first expert execution вообще без speculation. Возможно гибридный verifier, возможно новая архитектура размещения и исполнения экспертов.

Не привязывайся к конкретному решению, привязывайся к измеренному профиту.

Цель — универсальное ускорение реального AgentOps workload, а не красивые t/s на одном JSON.

### Организация R&D

Используй максимум два параллельных сабагента @general, декомпозируй RECON на независимые векторы, используй их для исследования и ревью.

Во время планирования ТЕБЕ нужно уже проводить профилирование, писать временные скрипты, микробенчмарки, экспериментальные kernels и прототипы, что бы на низком уровне понять откуда берётся bottleneck и как его устранить.

Чтение кода и научных работ это только треть дела, основной профит будет от эмпирического R&D на нашем железе.

Создай документ с целью в `docs/goals/`, скопируй туда мой запрос, карту гипотез, результаты RECON.

Помни что документ с целью это глина, её можно мять как угодно по ходу работ, в эту глину пиши удачи/неудачи, измерения, новые гипотезы. Не превращай документ в бюрократический отчёт.

Переходи от RECON к реализации цели, план работ это GPS навигатор, а не рельсы (глиномес).

Работай автономно длинными циклами:

профилирование -> гипотеза -> временный прототип/бенчмарк -> измерение -> анализ -> рефлексия -> следующий эксперимент.

Если что-то не работает, выясняй почему, профилируй, прототипируй и чини. Неудача это источник информации для следующей итерации, а не повод завершить R&D.

Не зацикливайся на одном направлении. Изучай ledger, не повторяй старые отрицательные эксперименты без новой гипотезы.

Разрешены агрессивные архитектурные изменения, approximate execution, экспериментальные quant formats, изменения memory layout, scheduling и execution graph. Риски приняты, но измеряй компромисс между качеством и перфомансом, не путай деградацию модели с ускорением.

Старые amdgpu gfxhub page faults игнорируй, GPU использовать разрешено. Новые реальные сбои исследуй и устраняй. GPU-бенчмарки последовательно.

Не перезаписывай оригинальные веса, не перетирай изменения других агентов.

Если профит воспроизводимо получен — интегрируй, проверяй E2E, коммит и пуш в main, сборка production бинарника. Далее это будет baseline для последующих правок (закрепляем результат и идём дальше).

После существенных изменений перепрофилируй бинарник, bottleneck может переместиться.

Не останавливайся на +2–5%, ищи архитектурный скачок. 60/70/80+ t/s на смешанном workload — ориентиры для исследования, а не повод подгонять бенчмарки.

Продолжай исследование и реализацию пока остаются перспективные проверяемые гипотезы.

В финале покажи измеренный decode t/s, TTFT, время до правильного результата, качество, неудачные подходы, оставшиеся фундаментальные ограничения и готовую сборку бинарника.

Используй @general для ревью.

Cleanup мусора после RECON и экспериментов.

Приступай, начинай с P1, параллельно исследуй P2. Приоритеты меняй по результатам измерений.

и коммиты пуши делать
