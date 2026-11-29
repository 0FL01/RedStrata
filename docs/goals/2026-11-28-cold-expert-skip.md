# Goal: Inkling-2-Mini calibrated skip of weak cold experts on the CPU critical path

Status: complete
Source: [user request](cold-skip/request.md), 2026-11-28
Last updated: 2026-11-29

## Objective

Real served decode of the unmodified Ablit49 GGUF (SHA-256 `0b71de41…3f6c1a`) on the RX 6700 XT / Ryzen 7 5700X gets noticeably faster because a calibrated policy stops computing weak experts that are cold (not in VRAM, including the decode-stage lease) on visits with several CPU misses. Practical quality stays: no noticeable loss on answers, code, tools or long context. The chosen policy is measured, qualified, committed, pushed and installed.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied. The plan is clay: replan when a measurement changes the case.

## Frozen Contract

### Required Outcomes

- R1: production-path data and shadow replay
  - Source: "Начни с настоящих данных текущего production-пути … shadow policy и воспроизводимый replay"
  - Acceptance: per decode visit on the production worker: original router IDs and weights, logical visit, permanent / lease residency, CPU count, CPU/GPU branch readiness and each expert's weighted contribution. A replay states which skips a policy would make, how much exposed CPU wait they can remove and what error they introduce.
  - Primary evidence: private diagnostic logs and replay script output, summarized below.
  - Status: verified
  - Evidence: "Production-path data (R1)" and "CPU/GPU join, traced" below.
- R2: calibrated policy with a measured working point
  - Source: "калибруй по данным …", "рабочая точка «качество / время до готовности CPU / реальный decode»"
  - Acceptance: compared policy forms (threshold, contribution score, visit scope, max skips, mass cap, renormalization) on separate calibration and holdout inputs; full-logit KL distribution and tail on identical teacher-forced tokens against a perturbation (jitter) floor; CPU join and real decode measured for the chosen point.
  - Primary evidence: KL/top-1 tables, traced CPU join, untraced paired decode.
  - Status: verified
  - Evidence: calibration, holdout and 64K KL tables, join after the change, untraced forced decode below.
- R3: practical quality and end-to-end result on the binary
  - Source: "Проверяй код исполнением, DevOps диагностикой, инструменты настоящими tool-return сценариями, длинный контекст и RESTORE …", "парные прогоны decode …, TTFT, prefill, количество токенов до правильного решения и полное время задания"
  - Acceptance: free-running graded tasks with production sampling, real tool returns, long context and RESTORE show no noticeable degradation; paired decode, TTFT, prefill, tokens and time to correct answer reported.
  - Primary evidence: task harness outputs and paired release benchmarks.
  - Status: verified
  - Evidence: graded tasks (280 runs per arm), served production bench and agent-over-HTTP below.
- R4: rollout and reprofile
  - Source: "Успешные изменения … интегрируй в production-бинарник, коммить и пушь в main … перепрофилируй CPU/GPU join"
  - Acceptance: a repeatable win with normal quality is committed and pushed to `origin/main`, installed with a tested rollback, then the join is reprofiled; or the document records why no candidate qualified.
  - Primary evidence: commit hash, installed binary SHA-256, live smoke, post-rollout profile.
  - Status: verified
  - Evidence: "Rollout (R4)" below: `dacc440e`, SHA-256 `178a8f3d…0775af`, live smoke, rollback tested, post-rollout join.
- R5: final report in this document
  - Source: "В финале покажи выбранную политику, измеренный decode и время до правильного ответа, проверку качества, отрицательные результаты и готовую сборку."
  - Status: verified
  - Evidence: "Final report" below.

### Constraints

- C1: RDNA2 HIP only; gate RDNA2 code with the family helpers, not one gfx name (AGENTS.md).
- C2: the new behavior is opt-in; with it off the default path stays byte-identical (same IDs, same logits at frozen placement).
- C3: follower statistics keep the full original routing; executed and skipped experts are counted separately.
- C4: guarded GPU runs (`rdna2-rnd/scripts/run_guarded.py --warn-amdgpu-faults`); private inputs, logs and binaries stay in `~/.cache/opencode-tmp/opencode/polystrata-runs/cold-skip-20261128/`; dedupe after writers stop.
- C5: serving stays on `127.0.0.1` with its API key.

### Non-goals

- Qwen, other backends, model conversion, GGUF or KV/session format changes, new serving protocol.
- Prefill / prompt MMQ skipping; speculative windows.

## Change Envelope

- Target: Inkling serial decode MoE in `src/poly/engine.cpp` (`Engine::moe`), `src/poly/engine.hpp`, `src/poly/inkling2.{cu,hpp}` (load-time rejection, visit index), `src/poly/main.cpp` only if a flag is needed; docs: this goal, `docs/DETAILS.md`/`docs/INKLING2.md` settings if a flag ships.
- Allowed: env-gated policy, private diagnostic patches outside Git, replay scripts in the run directory, a small repository tool if it is the reproducible replay.
- Forbidden: unconditional default changes without measurement; weight changes.

## Initial hypotheses (to be reshaped by data)

- H1. Skipping one weak cold contribution on visits with `n_host >= 2` removes a large share of the 3.557 ms/token exposed on multi-miss visits: CPU call cost drops ~45–51% at 2→1 and ~28–31% at 3→2 (EPYC, from the request).
- H2. Late core passes (visits 18..41) tolerate it best; start there, then test wider scopes.
- H3. 2→1 additionally enables the deployed mixed W1 GPU kernels (`n_host <= 1` rule), so the GPU branch also gets shorter on those visits; measure together.
- H4. Router share `w/sum(w)` below ~6–8% is a usable first criterion; a contribution estimate (share × typical output norm of that expert at that visit, or relative to the visit's total output) may choose safer experts than share alone.
- H5. Not renormalizing the remaining weights keeps the output closer than renormalizing (to be compared).
- H6. Any change of history shifts Inkling's logits by a fixed floor (memory note: teacher-forced KL 0.004–0.013 for tiny noise). The quality screen needs a jitter/placement-drift control arm; small mean KL alone is not evidence.

## Donor notes

- Upstream Strata `4560d037`: `STRATA_INK_TAIL_SKIP` off by default; custom spec defaults to ranks 7–8, share ≤5%, visits 18–41, renormalize; `turbo` ≤8%, ranks 7–8, visits 30–41, no renorm; `turbo-max` ≤8%, ranks 6–8, all visits, renorm. Neither preset is cold-only; `cold=1` uses CUDA tier residency. CUDA drops slots in the router before CPU doorbell and cache-demand planning. **HIP has no cold-only hybrid path**: its gate requires an all-GPU layer and carries no residency. `ink_tail_kl.h` replays identical IDs, reports KL(exact‖candidate), ΔNLL and top-1 per row and means only; p99/max are derived offline. Reported cold=1: +4–6% on 8/12 GB hybrid cards, KL 0.002–0.004 (SKUs not named). NVIDIA numbers are not RDNA2 measurements.
- TensorRT-Edge-LLM `1f27b65`: steps of ≤4 tokens, uncached experts at rank > N whose unbiased sigmoid share of the original top-8 sum is strictly below a cutoff, no renorm by default; replaced before CPU admission.
- faster-edge-llm-poc `0eb6749`: RTX 4060 laptop, 33.3 → 28.0–31.6 ms/token for N=6…N=4, top-50 KL vs BF16 0.002–0.010; HumanEval 153 → 156/164.

## Mechanism (opt-in, `dacc440e`)

`STRATA_INKLING_COLD_SKIP` (parsed in `Inkling2::load_geometry()`), applied in `Engine::moe()` after the full route has been counted into `use_`/`recent_` and before `pool_take()` / `cpu_experts()`: only serial steps (`n == 1`, no block pass, no exact verify window). Per logical visit (`Inkling2::moe_visit()` = `visit_`, not the physical layer): if at least `host` experts are cold — `L.slot[e] == nullptr` at that moment, so a decode-stage lease counts as resident — leave out up to `max` of the cold experts whose share `w/Σw` (unbiased sigmoid weights) is below `share`, weakest first, together under `cap`. `renorm=1` rescales the kept weights; `shadow=1` only counts. Tiers separated by `;` give each visit range its own values. Skipped experts are counted in `Stats::tail_experts` ("left out"), shadow decisions in `Stats::cold_shadow`. When a skip leaves one CPU expert, the existing `n_host <= 1` mixed W1 rule switches on by itself.

## Measurements so far (RX 6700 XT gfx1031, Ryzen 7 5700X 8 threads, ROCm 7.13, Ablit49, Q8 KV)

Private run directory `cold-skip-20261128/`. Forced trajectories: production args and env, profile seed of the previous campaign, 5460 MiB expert+KV cap, stable prefill (`--cpu-share 0 --stage-ahead 0`, prompt prefetch off), `--window 1 --lookup 0 --no-draft`, decode-stage lease on. Diagnostic worker `mkdiag.py` (outside Git) adds per-visit `SKV` lines (IDs in selection order, share, residency cold/permanent/lease, decision; optionally CPU-reference `|w·y|` of all eight experts), `PHASE` CPU call clocks and a full-logit tape.

**Production-path data (R1).** Forced 2K, 192 decode steps, 9216 visits: CPU rows 10,022 (same as the final profile of the arena campaign). Visits with 0/1/2/3/4/5/6+ CPU experts: 4181/2415/1344/629/349/181/117. Multi-miss visits per group (prelude 0–5 / core 6–17 / 18–29 / 30–41 / coda 42–47): 440/483/464/730/503. Residency of the 73,728 routed picks: 10,022 cold, 60,261 permanent, 3,445 lease. Inkling's shares are flat (mean 12.5%): a cold candidate under 5% exists on 0.4–23% of multi-miss visits per group, under 8% on 26–69%, under 12% on nearly all. Cold experts under 8% share still carry a median 8–12% of the visit's MoE output norm. The weakest by share is the weakest by `|w·y|` on 79% of multi-miss visits; choosing by `|w·y|` among candidates would remove only 5% less output norm (0.139 → 0.132 of `|S|`). Per-(visit, expert) output norm per unit share varies with CV 0.20.

**CPU/GPU join, traced** (rocprofv3 kernel trace + PHASE; exposed = CPU finish − last GPU expert kernel end): base **3.862 ms/token** exposed (median 2.876); by executed CPU count 1/2/3/4/5/6: 0.184/0.938/0.924/0.784/0.555/0.358 ms/token; by group 1.04/0.595/0.527/0.907/0.792. A CPU call costs ~130 µs per expert (median 141/271/397/525/649 µs for 1–5 experts), ~7 ms CPU per token in total. One skip can save at most ~130 µs: a noticeable gain needs ~10 skips per token. Share <8% on all visits (5.8 skips/token) gave 3.278 ms/token exposed (−15%).

**Teacher-forced full-logit KL** (KL(base‖arm) over the 200,058-token vocabulary). Calibration set: `cold2048` (193 IDs recorded by an earlier build), own greedy answers of the stock build to `2k-py-01` (148), `2k-logic-01` (110), DevOps debug prompt in Russian (95), a 3K slice of the 197K coding history (384): 930 positions. The base repeated itself bit for bit; the floor is a **placement-only jitter arm** (cap 5400 or 5520 MiB instead of 5460, no skip).

| Arm (host ≥ 2) | skips/token | KL p50 | p90 | p95 | p99 | top-1 |
|---|---:|---:|---:|---:|---:|---:|
| jitter 5400 / 5520 | 0 | 0.00004 | 0.0038 / 0.0037 | 0.009 / 0.008 | 0.12 / 0.06 | 98.92 / 98.82% |
| <12%, max 1, visits 0–5 | 3.13 | 0.00005 | 0.0055 | 0.015 | 0.29 | 97.96% |
| visits 6–17 | 2.05 | 0.00007 | 0.0060 | 0.013 | 0.29 | 98.71% |
| visits 18–29 | 2.11 | 0.00006 | 0.0051 | 0.014 | 0.43 | 98.71% |
| visits 30–41 | 3.35 | 0.00005 | 0.0045 | 0.009 | 0.11 | 98.82% |
| visits 42–47 | 2.62 | 0.00003 | 0.0028 | 0.007 | 0.13 | 99.14% |
| <15%, max 2, visits 30–47 | 11.66 | 0.00012 | 0.0115 | 0.025 | 0.24 | 98.28% |
| same, renormalized | 11.67 | 0.00012 | 0.0105 | 0.024 | 0.24 | 98.60% |
| <20%, max 2, visits 30–47 | 12.42 | 0.00020 | 0.0153 | 0.046 | 0.98 | 97.74% |
| <15%, max 3, visits 30–47 | 13.66 | 0.00019 | 0.0123 | 0.026 | 0.24 | 97.85% |
| 30–47 <15% ≤2; 18–29 <12%; 0–17 <8% | 16.65 | 0.00017 | 0.0126 | 0.030 | 0.66 | 98.06% |
| **<12%, max 1, visits 0–47** | 13.32 | 0.00012 | **0.0093** | **0.021** | **0.16** | 98.28% |

Means are dominated by a few positions of the off-trajectory `cold2048` IDs (the jitter arm alone has max 6.3 nats there), so they are not used to rank. Error grows faster with the number of skips **in one visit** than with spreading one skip per visit over the depth.

**Untraced forced decode**, production binary, three blocks (forward, reverse, forward), tok/s:

| Arm | cold2048 | review4k | review8k |
|---|---|---|---|
| base | 43.39 / 42.35 / 40.49 | 40.26 / 39.55 / 37.11 | 42.00 / 41.91 / 38.84 |
| <12%, max 1, visits 30–47 | +3.5% | +4.5% | +2.8% |
| <15%, max 2, visits 30–47 | +6.1% | +7.8% | +8.5% |
| <12%, max 1, visits 0–47 | +9.6% | +14.1% | +11.2% |

The host drifted between blocks; the order base < a < b < d held inside every block.

**Holdout** (not used to choose anything above): own greedy answers of the stock build to `2k-tool-01` (173), `tool-result-replay` (78), the C++ and billing tool prompts (46 each), a 16K source review (384), plus `review4k`/`review8k` (193 each, earlier build): 1113 positions. **64K**: RESTORE of the earlier 65,536-token review SAVE, 129 fresh tokens, 161 IDs teacher-forced on the stock build's greedy answer (`PS_FOLLOW` in serve mode).

| Arm (<12%, all visits, host ≥ 2) | holdout skips/token | p90 | p95 | p99 | max | top-1 | 64K p90 | 64K p99 | 64K top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| jitter (cap 5400) | 0 | 0.0022 | 0.0046 | 0.016 | 0.13 | 98.74% | 0.023 | 0.15 | 97.52% |
| visits 30–47 only | 7.33 | 0.0039 | 0.0091 | 0.024 | 0.17 | 98.65% | | | |
| **max 1 (d)** | 16.14 | 0.0068 | 0.0124 | 0.035 | 0.12 | **98.74%** | 0.029 | 0.32 | 96.89% |
| max 1, renormalized | 16.30 | 0.0080 | 0.0136 | 0.040 | 0.14 | 98.38% | 0.039 | 0.17 | 96.27% (max 10.9) |
| + 2nd skip at ≥4 CPU (e4) | 19.60 | 0.0092 | 0.0156 | 0.054 | 0.44 | 98.11% | 0.039 | 0.41 | 96.89% (max 11.1) |
| + 2nd skip at ≥3 CPU (e3) | 22.97 | 0.0094 | 0.0167 | 0.057 | 0.41 | 98.47% | 0.040 | 1.33 | 96.89% |

Renormalization lost on calibration, holdout and 64K: keep the router's weights. On the calibration set e4/e3 measured p90 0.0100/0.0114, p99 0.22/0.50 against d's 0.0093/0.16.

**Graded free-running tasks** (`qtasks.py`): the 32-task corpus (Python/Rust executed or token-checked, JSON, tools, Russian, logic) + C++ and Russian DevOps debugging with real `read_fixture` returns + the iterative billing repair with `test_expression`; production sampling (temperature 1), low reasoning effort, adaptive prefill, same binary, eight seeds per arm interleaved: 280 runs per arm.

| Arm | solved | tokens / solved | s / solved | serve decode tok/s | C++ | billing | DevOps | Russian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base (9 seeds) | 296/315 (94.0%) | 145 | 3.64 | 48.36 | 5/9 | 2/9 | 9/9 | 72/72 |
| visits 30–47 | 273/280 (97.5%) | 162 | 3.97 | 49.16 | 7/8 | 5/8 | 8/8 | 64/64 |
| **d** | 267/280 (95.4%) | 149 | 3.58 | **51.19** | 6/8 | 4/8 | 8/8 | 63/64 |
| e4 | 269/280 (96.1%) | 149 | 3.55 | 51.72 | 7/8 | 4/8 | 8/8 | 64/64 |
| e3 | 266/280 (95.0%) | 155 | 3.64 | 52.39 | 6/8 | 5/8 | 8/8 | 63/64 |

(The base arm also includes the trial seed 42; without it 263/280.) Decode tok/s is token-weighted over answers of at least 32 IDs, from the engine's own per-request line. No arm is worse than base on solved tasks; differences are within the noise of 280 sampled runs and cannot prove a quality rate.

**Join after the change**, traced, 192 steps, base → d: exposed CPU wait **3.960 → 2.677 ms/token** on `cold2048` (−32%; median 2.813 → 1.766), **4.089 → 2.709** on `review8k` (−34%). CPU rows 10,022 → 7,665 and 11,186 → 8,452; multi-miss visits 2620 → 1468 and 2872 → 1457. The remaining wait moved to visits with one CPU expert (0.16–0.23 → 0.46–0.52 ms/token; 19–22 such visits per token) and the prelude (0.82–0.86 ms/token over six visits).

**Second skip on heavy visits**, forced decode, production binary, three blocks: d +8.2/+12.1/+10.4% (cold2048/review4k/review8k), e4 +10.0/+14.7/+12.8%, e3 +12.1/+16.5/+14.5% over base.

**Default path unchanged:** with the variable unset, the new build and the installed `strata-poly-0c929bae` (same sources apart from this change) generated identical greedy IDs on the DevOps prompt (96) and the 3K history slice (160) with live placement, and on the DevOps prompt with frozen placement; the diagnostic base tapes of the policy-off builds matched bit for bit across rebuilds.

**Served, production settings** (`servicebench.py prod`: adaptive prefill, no cap, 2048 MiB reserve, live swaps and lease; 160 wire gaps; order base / d / d / base; one worker per column):

| Request | base tok/s | d tok/s | gain | TTFT base / d (ms) | request total base / d (ms) |
|---|---:|---:|---:|---|---|
| 64K RESTORE + 129 fresh | 35.26 / 35.58 | 38.04 / 38.48 | +8.0% | 923, 909 / 918, 921 | 5462, 5407 / 5124, 5079 |
| 4K source review | 34.02 / 34.18 | 39.68 / 39.28 | +15.8% | 4211, 4208 / 4206, 4215 | 8914, 8889 / 8238, 8288 |
| 2K coding history | 41.70 / 42.13 | 46.62 / 47.52 | +12.3% | 2036, 2029 / 2042, 2028 | 5873, 5827 / 5474, 5395 |
| same + 97 fresh | 43.69 / 44.32 | 47.94 / 49.25 | +10.4% | 522, 517 / 518, 508 | 4184, 4127 / 3855, 3757 |
| history, 33 IDs | 47.69 / 47.59 | 51.68 / 50.17 | +6.9% | 45, 45 / 49, 47 | 716, 717 / 668, 685 |
| after SAVE/RESTORE, 33 IDs | 35.65 / 38.12 | 42.30 / 43.82 | +16.7% | 576, 563 / 576, 583 | 1473, 1402 / 1332, 1313 |

Gain is the ratio of the two arms' mean rates. Prefill and TTFT did not change; the policy does not touch prompt batches.

**Agent over HTTP** (`agent_probe.py auto`: authenticated server, lookup enabled, 34,359-token lookup → tool call `lookup_card` → unrelated request → parked tool return 36,011 tokens, 34,358 reused / 1653 read): all four runs called the tool, answered `MARBLE` and returned `cobalt-73`. Time to the correct answer base 46.10 / 45.54 s, d 45.32 / 45.30 s (−1.3%); the cold 34K prefill (36.7–36.9 s) dominates. Return answers 51/49/51/51 IDs.

**Decision:** ship d as the measured working point: `share=0.12,visits=0-47` (host 2, max 1, no renorm). It keeps holdout top-1 at the placement floor and the 64K tail closest to it. e4/e3 stay documented opt-ins: more speed for a heavier KL tail.

## Rollout (R4)

- `dacc440e` on `origin/main` (code + this goal + `docs/AMD_HIP.md`). Installed worker `~/.config/strata/inkling2-mini/strata-poly-dacc440e`, SHA-256 `178a8f3db0d9de74e211b04788148a3d93e0bc3660e1cd2a5db13b7a4a0775af` (identical to the benchmarked `cand4-strata-poly`). Live config changed only `exe` and `env.STRATA_INKLING_COLD_SKIP=share=0.12,visits=0-47`; host `127.0.0.1`, API key unchanged.
- Guarded sequence (`guard-rollout2`, no stop reasons): activate → authenticated live smoke (tool call, switch, `cobalt-73`, 2858 reused / 124 read) and the worker's environment checked → rollback to `0c929bae` → smoke on the old worker → rollback → reactivate → smoke. Time to correct in the three live smokes 9.93 / 10.04 (old) / 10.45 s.
- The `strata` user unit was found **inactive and disabled**; it was left inactive. Start it with `systemctl --user start strata`. Roll back with `python ~/.cache/opencode-tmp/opencode/polystrata-runs/cold-skip-20261128/install_cold.py dacc440e rollback` (restores `rollout-dacc440e/rollback.json`, 0600).
- Post-change join profile: see "Join after the change" above (same binary, diagnostic relink).

## Next iteration (closed 2026-11-29: no candidate beat d)

Remaining exposed wait with d (traced 2K/8K): 2.68/2.71 ms/token; 0.46–0.52 on visits with one CPU expert (19–22 per token), 0.82–0.86 in the prelude (visits 0–5), ~1.5 on visits that still have 2+ CPU experts.

| Candidate | set | skips/token | p90 | p95 | p99 | max | top-1 |
|---|---|---:|---:|---:|---:|---:|---:|
| d (shipped) | calibration | 13.32 | 0.0093 | 0.0210 | 0.159 | 10.4 | 98.28% |
| f1: d + 2nd skip at ≥4 CPU on visits 30–47 only | calibration | 14.65 | 0.0087 | 0.0199 | 0.218 | 18.1 | 98.49% |
| d (shipped) | holdout | 16.14 | 0.0068 | 0.0124 | 0.035 | 0.12 | 98.74% |
| f1 | holdout | 18.04 | 0.0069 | 0.0153 | 0.043 | 0.22 | 98.74% |

f1 spec: `share=0.12,visits=0-29;share=0.12,visits=30-47,heavy=4,heavymax=2`. Its p90 and top-1 equal d's; p95/p99 are 20–25% higher. **Not measured:** f1 speed, f1 64K, f1 tasks; f3 (`share=0.12,visits=0-47;share=0.08,visits=0-17`, a gentler prelude/first core pass) was stopped mid-calibration — no result. Earlier, e4 (second skip at ≥4 on all visits) measured about +2% forced decode over d.

**Forced speed against d** (2026-11-29, `cand4-strata-poly`, `cold2048`/`review4k`/`review8k`, order d, f1, f3, f3, f1, d, two blocks: four runs per arm, tok/s):

| Arm | cold2048 | review4k | review8k | left out (cold2048/4k/8k) |
|---|---|---|---|---|
| d | 46.84 / 47.74 / 47.78 / 47.82 | 44.98 / 45.46 / 45.58 / 45.58 | 46.45 / 46.49 / 46.68 / 46.55 | 2528 / 3330 / 2728 |
| f1 | 48.10 / 47.85 / 48.31 / 48.31 (+1.3%) | 46.15 / 43.51 / 46.07 / 46.06 (+0.1%) | 46.90 / 45.81 / 47.27 / 47.08 (+0.5%) | 2818 / 3687 / 3104 |
| f3 | 46.91 / 46.90 / 46.98 / 46.93 (−1.3%) | 44.53 / 44.32 / 44.57 / 44.66 (−1.9%) | 45.52 / 45.79 / 45.84 / 45.90 (−1.7%) | 2026 / 2751 / 2262 |

f1 stays under the 2% bar set before the run, with a heavier calibration and holdout tail than d; f3 is slower than d, and d's holdout top-1 already sits at the placement floor, so f3's quality was not measured further. Both dropped. Guard `guard-s5`: no stop reasons, no amdgpu faults.

## Final report (R5)

- **Policy:** `STRATA_INKLING_COLD_SKIP=share=0.12,visits=0-47` (d): on every serial decode visit with at least two cold experts, leave out the one cold expert with the lowest router share if it is under 12%; kept weights are not renormalized. Off by default; switched off under an exact verifier or a draft.
- **Decode, served at production settings** (RX 6700 XT gfx1031, Ryzen 7 5700X, Ablit49, same binary with the flag off → on): 64K RESTORE 35.4 → 38.3 tok/s (+8.0%), 4K review 34.1 → 39.5 (+15.8%), 2K coding 41.9 → 47.1 (+12.3%), append 44.0 → 48.6 (+10.4%), short 47.6 → 50.9 (+6.9%), after SAVE/RESTORE 36.9 → 43.1 (+16.7%). TTFT and prefill unchanged; request time −5…−8% for 160 tokens. Forced trajectories +8.2/+12.1/+10.4% (2K/4K/8K). Exposed CPU wait 3.96 → 2.68 ms/token.
- **Time to correct answer:** graded tasks 3.64 → 3.58 s per solved task (tokens per solved 145 → 149); 34K agent over HTTP 45.8 → 45.3 s (the cold 34K prefill dominates).
- **Quality:** holdout top-1 98.74% = placement jitter floor, KL p90 0.0068 vs floor 0.0022, 64K p99 0.32 vs 0.15; tasks 267/280 vs base 263/280 on the same seeds; DevOps, Russian, tool return and RESTORE checks passed.
- **Negative results:** renormalizing (worse on every set), two or three skips on late visits only (slower and worse than one skip everywhere), choosing by `|w·y|` instead of share (5% less removed norm, needs the CPU result first), f1 (second skip at ≥4 CPU on visits 30–47: +0.1…+1.3%), f3 (gentler first 18 visits: −1.3…−1.9%). e3/e4 (second skip at ≥3/≥4 CPU everywhere) buy +2…+4% more forced decode for a 2–3× heavier holdout and 64K tail; they stay opt-in spellings, not shipped.
- **Build:** `dacc440e`, installed `~/.config/strata/inkling2-mini/strata-poly-dacc440e` (SHA-256 `178a8f3d…0775af`); rollback `install_cold.py dacc440e rollback` from the private run directory. Remaining wait: one-CPU visits (~0.5 ms/token) and the prelude (~0.85) — a different mechanism than skipping.

## Material Decisions

- 2026-11-28: the attachment named in the request was not present; preliminary CPU numbers are quoted from the request, not reproduced.
- 2026-11-28: the starting hypothesis "late core passes first" was replaced by "one skip on every multi-miss visit": per-visit sensitivity differed less than the cost of a second skip in one visit, and the prelude holds the largest exposed wait.
- 2026-11-28: no renormalization (lost on all three quality sets); visits 0..47, share 12%, host 2, max 1.
- 2026-11-28: an exact verifier (DFlash2, lookup epochs) or a draft switches the policy off at load: their windows compute every expert and must reproduce the serial step (independent review finding).

## Checkpoint History

- 2026-11-28: contract frozen.
- 2026-11-28: R1 shadow data and join; R2 calibration (two rounds), holdout and 64K; R3 tasks (5 arms × 280), served and agent gates passed for d.
- 2026-11-28: R4 `dacc440e` pushed, installed with tested rollback (unit left inactive as found); f1 KL measured, f1/f3 speed not; paused by the user.
- 2026-11-29: f1/f3 forced speed vs d: +0.1…+1.3% / −1.3…−1.9%, both dropped; R5 written; run directory deduplicated.

## Completion

- Resolved outcomes: R1–R5 verified; shipped working point d.
- Commands and artifacts: private run directory `cold-skip-20261128/` (series scripts `q1/c1/c2/c3/h1/q2/q3/f1/s5.sh`, guard logs `guard-*/command.log`); deduplicated 2026-11-29.
- Constraint and diff-scope check: opt-in flag, default path identical (C2), follower statistics keep full routes (C3), guarded runs (C4), loopback + key (C5); only gfx1031 tested.
- Final status: complete.
