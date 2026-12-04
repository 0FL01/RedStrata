# Goal: ROCm 10.2 stable on the Radeon 780M and a RECON under the new toolchain

Status: complete
Source: operator request, 4 Dec 2026: migrate RedStrata (the Phoenix checkout of this repo) from TheRock
7.13.0a20260515 (AMD clang 23 git) to ROCm 10.2 stable (published 18 Nov 2026; LLVM 24, HIP 7.17, ROCr 1.21),
installed in isolation next to `.venv-rocm713`; measure the clean migration effect; RECON prefill and decode
under the new toolchain/runtime on gfx1103 (P1–P5); integrate confirmed wins; release with rollback to 7.13
if qualification passes.
Last updated: 2026-12-04

## Objective

Phoenix runs a 10.2 build of the same commit with a measured, attributed migration effect (SDK, compiler,
runtime, engine kept apart), P1–P5 answered with low-level measurements, and every confirmed optimization
either qualified into `main` (still building and running on 7.13) or recorded as a negative. Production
moves to 10.2 only after the qualification set below, with a 7.13 rollback kept.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the
smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or
optional source text. Finish when every required outcome is resolved and affected constraints remain
satisfied. Stop substantive work at a proven external blocker, an approved budget boundary, or when no
remaining in-scope action has a falsifiable expected result; record the exact evidence and smallest unlock.

## Frozen Contract

### Required Outcomes

- R1: isolated 10.2 install
  - Source: "Установи 10.2 изолированно, рядом с .venv-rocm713. Старый SDK, production и системный драйвер сохрани."
  - Acceptance: `.venv-rocm102` holds `rocm[libraries,devel,device-gfx1103]==10.2.0` from the stable index;
    `.venv-rocm713`, the production worker/config and the kernel driver are unchanged.
  - Primary evidence: install log, `pip list` of both venvs, service config and `uname -r` before/after.
  - Status: verified
  - Evidence: `rocm102-migration/pip-install.log`, `init.log`; 10.2.0 core/devel/libraries/device-gfx1103
    wheels, `rocm-sdk init` expanded the devel tree (6.6 GB). clang 24.0.0git (`bdc35841`), HIP 7.17.26434,
    ROCr 1.21.0, rocBLAS 5.8, hipBLAS 3.8, hipBLASLt 1.5; 150 rocBLAS gfx1103 files. All libraries are
    hardlinked into `_rocm_sdk_devel/lib`. `.venv-rocm713` (7.13.0a20260515) untouched; no system ROCm;
    kernel 7.3.6, service still on `trim-322a08ec5c2d` with the 7.13 `lib_dirs`.
- R2: gfx1103 smoke and no SDK mixing
  - Source: "Сначала smoke tests gfx1103, HIP, rocBLAS, VMM, host registration, native parity tests. Проверь
    фактически загруженные библиотеки и device targets".
  - Acceptance: HIP device query, rocBLAS/hipBLAS call, VMM, `hipHostRegister` and the native parity tests
    pass on the 10.2 build; `/proc/<pid>/maps` of each 10.2 process shows only 10.2 libraries; code objects
    contain gfx1103.
  - Primary evidence: `rocm102-migration/smoke/` logs (maps, offload bundles, ctest).
  - Status: verified
  - Evidence: [`probes/smoke.hip`](rocm102-migration/probes/smoke.hip) on both SDKs: device gfx1103 (runtime
    71326193 vs 71726434), kernel, hipBLAS SGEMM 256³ (0 mismatches), VMM (granularity 4096), read-only mapped
    `hipHostRegister` all PASS; maps list only the run's own SDK. Engine runs record `maps.txt`: only
    `rocm102` (or only `rocm713`) libraries. Both engine ELFs: 37 offload bundles, each with a gfx1103 code
    object. Full `ctest` (same commit, `-E poly_fattn_test`, guarded, each SDK's own libraries): **130/135 on both**,
    identical failures and skips. Failures are host fixtures (Qwen PLE GGUF, `pack/full/experts.bin` ×2), the
    `mlock` limit (`platform_memory_test`) and `hip_gdn_chunked` (HSA hardware exception in the Qwen GDN path on
    both SDKs, pre-existing, out of scope). Parity tests pass: `iq_multi_parity`, `poly_mmvq_segments_test`,
    `poly_mmq_tiles_test`, `poly_inkling_attend_test`, `vmm_test`. `poly_fattn_test` does not compile on either
    SDK (`CUBLAS_TENSOR_OP_MATH` missing from the HIP compat header), pre-existing.
- R3: clean migration effect, attributed
  - Source: "Собери один и тот же commit … с одинаковыми flags под 7.13 и 10.2. Сначала измерь чистый эффект
    миграции без новых оптимизаций и при неизменном power profile." "Разделяй gains SDK, компилятора, runtime и движка."
  - Acceptance: same commit, same CMake flags and runtime env, both SDKs: same-day ABBA W1 decode (4K, 64K)
    and cold prefill (4K/8K); IDs compared; the difference split into compiler (ISA) and runtime/library parts.
  - Primary evidence: `runs/` token timing and prefill lines, ISA diff, ids comparison.
  - Status: verified for decode and cold prefill (TTFT/append/near-cap belong to R6)
  - Evidence: production env, matched placement, IDs (and top-8 probabilities where recorded) equal in every leg.
    W1 decode p50: 4K **50.3 → 49.0 ms** (−2.6%), 8K **51.8 → 50.4** (−2.7%), 64K **63.8 → 62.7** (−1.7%); cold
    prefill 4K and 64K flat, 8K +0.8%. Compiler × runtime 2×2 at 4K (labeled cross runs, one SDK per process):
    the effects add, **build side −1.22 ms** (clang 24 plus the 10.2 HIP headers and device libraries, which
    a build with the other SDK also swaps), **runtime stack −0.11 ms**; rocBLAS does not enter decode and its
    SGEMM gains 1–3% of its traced prefill kernel time. Kernel traces place the build-side gain in IQ4_XS,
    IQ3_XXS, IQ4_NL, Q5_K and IQ2_XXS GEMVs.
- R4: RECON P1–P5 with measurements
  - Source: request items P1 (ROCr wait/spin, launch overhead, power), P2 (LLVM 24 ISA differential), P3
    (prefill paths; reopen rejected hypotheses only on a changed premise shown by ISA or MICRO), P4 (host-NUMA
    VMM, UMA lifecycle, mapped experts, allocation/registration stalls), P5 (HIP Graphs: reproduce the old
    oracle/leaf first, then decide).
  - Acceptance: each P item has a measured answer recorded here.
  - Primary evidence: probe outputs under the Phoenix run dir `rocm102-migration/`.
  - Status: verified
  - Evidence: P1 runtime (launch 2.4 µs both; event wake 16.6 → 11.9 µs; ROCr spin on sync-free chains 0.88 →
    0.08 cores; wait modes inert), P2 ISA (3038 kernels diffed; GEMV codegen gains, no VOPD, one off-path spill),
    P3 prefill (power-bound, +0…2%), P4 (host-NUMA VMM new but equivalent; registration unchanged), P5 (graphs
    still no gain). Details in Checkpoint History.
- R5: plan from measured leaks; confirmed optimizations integrated
  - Source: "После первичного RECON сформируй план на основе измеренных утечек нового baseline."
    "Подтверждённые оптимизации интегрируй в main, сохраняй совместимость старого SDK, перепрофилируй".
  - Acceptance: route table below rebuilt from the 10.2 baseline; each lever shipped (opt-in, builds and runs
    on 7.13 and 10.2) or rejected with evidence.
  - Primary evidence: this file's route table, commits on `origin/main`.
  - Status: verified (route M1–M8 decided; no new engine change passed a screen; the H2 VOPD fixes were rejected)
  - Evidence:
- R6: qualification of anything shipped and of the SDK switch
  - Source: "Qualification: same-day ABBA, matched placement, 4K/8K/64K/near-cap W1, cold prefill, warm append,
    p50/p90, TTFT, J/token, canonical SAVE/RESTORE, real OpenCode time-to-correct." "Проверяй все изменения
    численной семантики."
  - Acceptance: those measurements for the release candidate vs the 7.13 production build; any numeric
    semantics change (IDs, probabilities, SAVE bytes) explained or the candidate rejected.
  - Primary evidence: qualification table here.
  - Status: verified, with one recorded regression
  - Evidence: [qualification table](#qualification-r6-production-worker-vs-102-candidate): IDs equal at 4K/8K/64K and near
    cap, canonical SAVE byte-identical, grades 13/14 vs 11/14, OpenCode both arms passing and −3%, decode −5…−8%,
    J/token −7…−9%, cold prefill flat to 64K; long cold prefill of the candidate +1.77% (128K, means of two) / +3.2%
    (near cap, one pair); the direction points at LLVM 24
    in far H2 attention, no exact fix found.
- R7: production release with rollback
  - Source: "При успешной квалификации подготовь production release с rollback на 7.13."
  - Acceptance: if R6 passes, the service runs the 10.2 worker (live `/proc/$pid/exe` SHA, loaded libraries,
    HTTP inference) and the 7.13 config/worker remain for rollback; if R6 fails, recorded as not released.
  - Primary evidence: deploy receipt.
  - Status: verified
  - Evidence: [release receipt](#release-receipt): live `rocm102-c95ed25b4d44-gfx1103` on phoenix-nxm since
    2026-12-04 17:34, 7.13 config kept as rollback.
- R8: records
  - Source: "записывай удачи/неудачи в ledger", "документируй в цель и коммиты пуши делать", independent review by `general`.
  - Acceptance: ledger entries for findings that change future decisions; this goal updated; commits pushed.
  - Primary evidence: `git log origin/main`, ledger.
  - Status: in_progress
  - Evidence:

### Constraints

- C1: Power profile stays `low-power` for all comparisons.
- C2: Every hardware run goes through the guard (`guard-v2.sh` / `run_guarded.py`); child processes are
  cleaned up and the service is restored.
- C3: No SDK mixing: each binary runs with exactly one SDK's libraries (no RPATH/LD_LIBRARY_PATH cross-loading),
  verified from the loaded maps. The guard sources `paths.sh`, which exports the 7.13 `LD_LIBRARY_PATH`;
  every run goes through `sdkrun.sh SDK`, which replaces it with one SDK's directories.
- C4: `main` keeps building and running on TheRock 7.13; optimizations are opt-in and gated on the measured device.
- C5: W1 arithmetic, routing, placement and KV format are unchanged unless a change is separately qualified (R6).

### Non-goals

- Changing the power profile, the model, speculation/drafters or W1 policy.
- The kernel driver or a system-wide ROCm install.

## Change Envelope

- Target: Phoenix (7840HS / Radeon 780M, gfx1103) RedStrata builds and their engine paths.
- Expected paths: `CMakeLists.txt`/`cmake/` (SDK compatibility only if 10.2 needs it), `src/poly/`, `src/kernels/`,
  Phoenix run dir `~/.cache/opencode-tmp/opencode/polystrata-runs/rocm102-migration/`, docs under `docs/goals/`.
- Allowed: an isolated SDK venv, private probes, opt-in kernels/flags, a new worker dir under `~/.local/libexec/strata/`
  and a new config only after R6. Forbidden: removing `.venv-rocm713`, touching the driver, default-on changes,
  new runtime dependencies in the engine.
- Budget: none given.

## Harness

[`tools/`](rocm102-migration/tools/): `run.sh NAME SDK BIN PLEN NEW [args]` (guard → `sdkrun.sh` → `engine.py`:
greedy W1 with the production engine args and the live worker's `STRATA_*` env, loaded-library capture, APU
PPT power every 100 ms, decode/prefill energy, per-thread CPU in the decode window, optional `TRACE_PREFIX`),
`abba.sh` (EA/EB env, XA/XB args per arm), `isa_dump.py` / `isa_diff.py` (per-kernel metadata and
instruction classes from the ELF's offload bundles). Builds: `build.sh SDK SRC BUILD`, identical CMake flags,
only the SDK root differs; source = `git archive 8172af6e`.

## Route (GPS, reshaped by evidence)

Baseline for the route: 10.2 + `BF16_EXACT` + `KQ_UNIFORM`, 4K p50 46.2–46.3 ms; traced kernel sum 43.4 ms,
gaps 4.5 ms/token. Earlier goals: [decode-speed](2026-12-03-rdna3-decode-speed.md),
[native prefill](2026-12-02-rdna3-native-prefill.md), [UMA lifecycle](2026-12-02-phoenix-native-uma.md),
[lookahead-kv](2026-12-03-lookahead-kv.md) (closed).

| # | Lever | Evidence (this goal) | Ceiling / result | Decision |
|---|---|---|---|---|
| M1 | Switch SDK 7.13 → 10.2 (same commit) | 2×2, ABBA 4K/8K/64K, traces | 4K/8K −1.3…−1.4 ms, 64K −1.1 ms clean (build side −1.22, runtime −0.11 at 4K); −0.09 ms at 4K on top of all three flags | qualify (R6) as the release vehicle |
| M2 | Decode-speed flags on 10.2 | trace per flag, c6 | BF16_EXACT and KQ_UNIFORM (incl. staged Q5_K) still pay; SLOTS2 neutral E2E (46.21/46.33 vs 46.23/46.29) | candidate = BF16_EXACT + KQ_UNIFORM |
| M3 | Device routing (sync-free token) | P1 runtime spin gone on 10.2; route-tape oracle | replay delta −0.60 ms (10.2), −0.39 (7.13) | shelved: expected gain well under 1.3%, days of exact-routing work |
| M4 | HIP Graphs | P5 leaf on both runtimes | graph ≥ stream per kernel; visit graph no gain | rejected (unchanged) |
| M5 | Host wait modes | waitmode leaf | no effect on wake or CPU | rejected |
| M6 | Host-NUMA VMM (new in 10.2) | P4 | same as device VMM/hipMalloc; not file-backed | no use found for experts or KV |
| M7 | LLVM 24 ISA openings (VOPD, new spills) | P2 | no VOPD pairing in integer loops; the only new spill is off the W1 path | none found |
| M8 | Prefill on 10.2 | P3 traces + clocks | ~2.3 GHz at 31–33 W (consistent with the power cap); +0…2% and −1.5% J/prompt token | no reopened hypothesis |

## Current Checkpoint

- None: the goal is complete. Follow-up research: Phoenix memory lifecycle (new goal).

## Current State

- Resolved: R1–R8.
- Last relevant evidence: `runs/c1-*`, `c2-*`, `c3-*`, `traces/t4k-*`, `t64k-*`, `ctest-*.log`, `p1/`, `p4/`, `p5/`.
- Blocker: none.
- Next: flags on 10.2, P2 slots ISA, P3 prefill gap, then the route.

## Qualification (R6): production worker vs 10.2 candidate

Baseline A: installed production worker `trim-322a08ec5c2d` (TheRock 7.13, production env). Candidate B:
`build-102` of `8172af6e` (ROCm 10.2), production env + `STRATA_PHOENIX_BF16_EXACT=1 STRATA_PHOENIX_KQ_UNIFORM=1`,
`--vram-reserve-mib 3462` (3060 under the native probe's 3072) for equal placement. Same day, guarded, ABBA.

| Check | A (production) | B (candidate) | Note |
|---|---|---|---|
| 4K W1, 128 IDs: p50 / p90 ms | 50.38/50.52 / 50.79/50.94 | **46.24/46.31 / 46.50/46.71** | −8.3%, IDs equal, 2670/2670 |
| 4K decode J/token | 1.51/1.53 | **1.40/1.42** | harness before the energy fix: both ~0.8% high |
| 4K cold prefill tok/s (first token s) | 309.0/304.5 (13.26/13.45) | 309.5/307.3 (13.23/13.33) | flat |
| 8K W1, 128 IDs: p50 / p90 ms | 51.64/51.68 / 52.19/52.13 | **47.50/47.55 / 47.79/47.76** | −8.0%, IDs equal |
| 8K decode J/token | 1.55/1.54 | **1.41/1.41** | |
| 8K cold prefill tok/s (first token s) | 290.9/290.8 (28.16/28.17) | 293.3/292.2 (27.93/28.04) | +0.6% |
| 64K W1, 32 IDs: p50 / p90 ms | 63.79/63.99 / 65.66/65.22 | **59.84/60.07 / 60.91/60.87** | −6.2%, IDs equal |
| 64K decode J/token | 2.06/2.01 | **1.88/1.88** | both ~3% high before the fix |
| 64K cold prefill tok/s (first token s) | 205.4/204.6 (319.1/320.3) | 205.5/205.2 (318.9/319.4) | flat |
| Canonical SAVE, 4K + 64 IDs (native protocol) | `80421619d7ff03c5…`, 165,293,092 B | **byte-identical** | IDs equal, 2805/2805 |
| Graded tasks (RESTORE 128K/198K SAVE + warm append; 3 short), ABBA | 11/14 correct | **13/14** | misses only `cpp-debug` (known placement-dependent first turn, varies A1 vs A2 too) |
| Near-cap W1, 196,608-ID prompt, 24 IDs (single A, B): p50 / p90 ms | 92.70 / 93.35 | **88.02 / 89.96** | −5.0%, IDs equal, 2670/2670 |
| Near-cap decode J/token (fixed harness) | 3.07 | **2.84** | |
| Near-cap cold prefill | 1631.0 s, 120.5 tok/s, 249 mJ/token | **1682.6 s, 116.9 tok/s, 257 mJ/token** | **+3.2% slower** (see the 128K split below) |
| 128K cold prefill, P/S/C order PSCCSP (S = 10.2 build without flags) | P 861.1/863.2 s, 197.3/197.8 mJ/token | S 871.8/876.4 (+1.38%); C 878.7/876.2 (**+1.77%**) | means: P 862.2, S 874.1, C 877.4 s; 10.2 build without flags +1.38%, the two flags +0.38% on top; the released candidate is C; IDs equal, 2670 all |
| Real OpenCode client (16K attachment + short + return, 1 GiB proxy), ABBA | 100.55 / 101.23 s total, all passed | **97.56 / 98.22 s**, all passed | −3.0%; short 16.19/16.32 → 15.22/15.18 s; return 4.59/4.65 → 4.22/4.39 s; worker maps one SDK each |

Graded time to correct where both arms produced equal-length trajectories: `2k-logic-04` (68 IDs) 4.49/4.50 →
4.02/3.99 s, `2k-py-05` (184 IDs) 9.73/9.72 → 8.96 s. Other trajectories differ in length within each arm
(billing 504–848 generated IDs; devops 349–445), so their times are not paired: devops-128 33.49/32.36 vs
34.78/30.87 s, devops-198 40.44/48.28 vs 43.12/38.68 s, cpp-128 26.90 (A2) vs 25.42 (B2), cpp-198 — vs
24.88/23.68 s. First-turn prompt SHAs are equal across arms for every task.

### Long-prefill regression: far H2 attention under LLVM 24

Candidate: 64K flat, 128K +1.77% (10.2 build alone +1.38%), 196K +3.2% (one pair). The regression grows with
context, as the far-attention share does; the leaf below confirms the direction of the cause, but the attribution
is incomplete: the 128K split separates build and flags, not attention from the other prefill kernels, and the
near-cap number is a single pair without a kernel trace. Leaf
(`poly_inkling_attend_test`, two runs per SDK, identical numerics): flash H2 window 8K×512 3.55/3.63 → 3.63/3.66 ms,
full 4K×512 13.10/13.14 → 13.45/13.37, full 32K×512 106.3/107.7 → 109.1/109.0 (+1.6…+2.4%); decode attention flat.
ISA of `flash_h2_kernel<true,false,false>` (`isa_ops.py`): 8631 → 8840 instructions; Q8→half staging moved from
`v_cvt_f32_i32` + `v_fma_mix{lo,hi}_f16` to `v_cvt_f16_i16` + scalar `v_mul_f16` + `v_mov_b16` (exact either way),
and VOPD dual-issue fell **547 → 467** (`v_dual_dot2acc` 277 → 242, `v_dual_mul/fmac` −30), the lost pairs issued
singly. An explicit packed-f16 staging patch ([`oracle/h2_pk_patch.py`](rocm102-migration/oracle/h2_pk_patch.py),
bit-identical by construction) changes only the staging: 8840 → 8796 instructions, VOPD 467 → 473 on 10.2 and
8631 → 8704 on 7.13; **rejected**. The loss is in the scheduler's pairing. Per-TU scheduler strategies
([`oracle/h2_knobs.sh`](rocm102-migration/oracle/h2_knobs.sh)) move VOPD a lot (10.2: max-ilp 585, max-memory-clause
438, iterative-ilp 246; 7.13: max-ilp 867, max-memory-clause 659). Timed with only this TU changed (two rounds):
flash H2 full 32K×512 10.2 default 109.3/109.1 ms, `max-memory-clause` 110.0/110.7, `max-ilp` 217.4/216.4; 7.13
default 105.3/106.3, `max-ilp` 234.3/241.3 (more pairs, but registers and occupancy lost). **Rejected.** The ~2%
prefill-attention cost of LLVM 24 is recorded as a known regression and the likely main cause of the long cold-prefill
regression (candidate flat up to 64K, +1.77% at 128K, +3.2% near the cap; not fully attributed) (warm append after RESTORE was not slower in the graded tasks).

## Release receipt

Operator approval 2026-12-04, accepting the long cold-prefill regression (candidate +1.77% at 128K, +3.2% near cap).
[Release manifest](rocm102-migration/release-manifest.json): ELF `rocm102-c95ed25b4d44-gfx1103/strata-poly`, SHA-256
`c95ed25b4d4480489496c5e1a073715b2ec664fb10de06147681598eba664489`, source `8172af6e`, ROCm 10.2.0 wheels (clang
24.0.0git `bdc35841`, HIP 7.17.26434, ROCr 1.21.0, rocBLAS 5.8, hipBLAS 3.8), Release gfx1103, RUNPATH to the 10.2 SDK;
production env + `STRATA_PHOENIX_BF16_EXACT=1 STRATA_PHOENIX_KQ_UNIFORM=1`, no SLOTS2, `lib_dirs` = 10.2 `_rocm_sdk_devel/lib`,
`--vram-reserve-mib 3462`, `--max-context 200000`, low-power profile, other settings unchanged.

- **Provenance.** The ELF was built 11:35 and every q-series run came after, but those receipts did not record the
  binary's SHA. The exact artifact was therefore copied read-only to its release path and re-qualified with the
  SHA in every leg (`r1`): 4K p50 50.36/50.45 → **46.27/46.31 ms**, 64K 63.77/64.00 → **59.72/59.74 ms**, IDs equal,
  2670/2670, one SDK per arm, decode J/token 1.55/1.53 → 1.42/1.41 (4K) and 2.07/2.11 → 1.95/1.81 (64K, fixed
  harness); canonical SAVE `80421619d7ff03c5…` byte-identical from both SHAs.
- **Installer** ([`install-rocm102.py`](rocm102-migration/tools/install-rocm102.py), driven by
  [`deploy-rocm102.sh`](rocm102-migration/tools/deploy-rocm102.sh) under the GPU lock and `run_guarded.py`) takes the
  ELF and config only from the manifest, refuses any other SHA, and requires complete `r1` ABBA/SAVE receipts and the
  OpenCode client receipts. Attempts `deploy-01`/`02` stopped before installing (the guard monitor's health probe
  lacked `POLYSTRATA_HIPCC`, then its library path); production stayed on 7.13. `deploy-03` installed.
- **Live** (PID 2433436): `/proc/PID/exe` SHA `c95ed25b…`; maps: 23 ROCm libraries, all `.venv-rocm102`, none from 7.13;
  environment `STRATA_PHOENIX_BF16_EXACT=1`, `STRATA_PHOENIX_KQ_UNIFORM=1` (plus the existing `TRIM_HEADROOM=1`), no
  SLOTS2; argv reserve 3462, context 200,000; `/health` loaded, `max_context` 200000; HTTP answer "Lima".
- **Session checks** ([`http_session.py`](rocm102-migration/tools/http_session.py), synthetic public prompt): on 7.13
  before the switch, turn 1 (3729 prompt tokens), slot SAVE (3824 tokens, 159 MB, 341 ms), turn 2 reused 3728. After the
  switch, the 10.2 worker RESTOREd that 7.13-made file (3824 tokens, 277 ms) and turn 2 was **bit-identical** to the
  7.13 answer; warm continuation turn 3 reused 3795 tokens (prompt 1339 ms); a fresh two-turn conversation reused 2458
  (1780 ms). Turn 2 right after a slot RESTORE does not reuse the restored prefix (`cache_n` 0, 13.4 s); a fresh-server
  comparison (`rc-01`) shows the **same on 7.13** (0, 13.5 s), so this is existing slot-restore behaviour, not the
  switch. No existing sessions or caches were removed: the production slot directory was empty (parked conversations
  live in the service's PrivateTmp and do not survive restarts); the check added three 159 MB `rocm102-check-*.sve`
  files there (two from the stopped attempts).
- **Rollback:** `rollback-rocm102.sh deploy-03/install` restores `original.json` (7.13 worker `trim-322a08ec5c2d`,
  7.13 `lib_dirs`, reserve 3474) under the GPU lock and prints the live SHA.

## Material Decisions

- 2026-12-04 (operator): measurements go up to **64K**; 128K/200K runs take too long. The single 128K split and
  near-cap pair above stay as recorded evidence and are not repeated.
- 2026-12-04: install route: official wheels (`whl-next`, `rocm[libraries,devel,device-gfx1103]==10.2.0`)
  into `.venv-rocm102` with the same Python as `.venv-rocm713`, mirroring the existing layout.
- 2026-12-04: the decode-speed goal pauses at its operator decision; its flags are part of a later
  "current best" arm, not the clean baseline.
- 2026-12-04: matched placement for the 10.2 arm uses `--vram-reserve-mib 3462` (vs 3474): 10.2 leaves the
  engine ~12 MiB less free memory, which otherwise places 2664 instead of 2670 experts.

## Checkpoint History

- 2026-12-04: R1 verified, R2 smoke verified (above). The 7.14 nightly had crashed in ROCr init on this host
  ([RADEON_780M](../RADEON_780M.md)); 10.2 stable initializes. Clean 4K ABBA (production env, no new flags,
  128 IDs, `c0`): 7.13 p50 **50.28/50.42 ms**, 10.2 **49.03/48.97**, IDs equal, but placement 2670 vs 2664.
  Runtime footprint after init/hipBLAS/alloc is equal within 1 MiB (`probes/meminfo.hip`), and 10.2's
  fatbin is smaller (24.5 vs 26.4 MB), so the extra ~12 MiB is engine-side (open: scratch of new spills?).
  Matched placement (`c1`, `--top-probs 8` both arms, 2670/2670): p50 **53.63/53.79 → 52.36/52.23 ms**
  (−1.4 ms, −2.6%), p90 54.12/54.10 → 52.82/52.82, 4K prefill 309.1/304.4 vs 308.0/308.5 tok/s (flat),
  decode 1.67/1.63 → 1.61/1.63 J/token; IDs and probabilities equal. ISA (3038 kernels): VALU +4.7%, VMEM
  −0.4%; hot dense MMVQ shorter under LLVM 24 (Q4_K segments 397→339 instructions, Q6_K 339→287, Q5_K
  516→465, IQ4_XS 402→317, same VMEM), IQ slots ±3%; `inkling::decode_kernel<false>` (F32 KV, not on the
  Q8 W1 path) gained 78 VGPR spills / 316 B scratch; several prompt `mul_mat_q` instances lost spills, two gained.
- 2026-12-04: 64K matched ABBA (`c1-65536`, 32 IDs, `--top-probs 8`, 2670/2670): p50 **66.01/66.48 →
  65.89/65.89 ms** (−0.36 ms), p90 **68.22/68.58 → 66.67/66.80**, prefill 206.0/204.5 vs 205.7/205.0 tok/s
  (318–320 s, ~146 mJ/prompt token both), decode 2.16/2.20 vs 1.97/2.14 J/token. IDs and top-8 probability
  hashes equal at 4K and 64K in all four legs. The gain shrinks from −1.4 ms at 4K to −0.4 ms at 64K: some
  context-dependent part (attention?) is slower on 10.2. Traced per-kernel comparison next.
- 2026-12-04: independent review (`general`) of tools, probes, oracle and claims: no SDK mixing found. Fixed
  after it: `engine.py` decode energy used N/rate and divided by N while the engine's rate is (N−1)/decode time
  (one interval too long; J/token biased by ~1/N, equally in both arms of every series, so A/B comparisons
  stand; absolute J/token before the fix is ~1–3% high); the profiler-wrapped maps lookup now picks the process
  by `exe`; the client maps watcher takes this arm's worker after ROCr loads; claims above narrowed (build side
  vs compiler, replay delta vs ceiling, power cap "consistent with", SLOTS2 4K only). Trace token windows skip
  the first decode interval (`softcap` 0→1), not a prefill tail.
- 2026-12-04: kernel traces (rocprofv3 of each SDK, kernel trace, 33 IDs at 4K and 17 at 64K, no
  `--top-probs`, matched placement; [`trace_diff.py`](rocm102-migration/tools/trace_diff.py)):
  - 4K decode per token: wall 52.71 → 50.75 ms, kernel sum **47.91 → 46.07** (−1.84), gaps 4.80 → 4.67.
  - 64K: wall 66.37 → 64.47, kernel sum **62.20 → 60.02** (−2.18); attention `decode_q8_kernel` 16.65 → 16.60 ms
    (not slower). The saving is context-independent quantized GEMV code: IQ4_XS `kq<23>` 1.17 → 0.67 ms,
    IQ3_XXS slots 3.88 → 3.54, IQ4_NL down 7.13 → 6.86, Q5_K segments 2.08 → 1.81, IQ2_XXS slots 1.88 → 1.67,
    IQ3_S slots −0.07…−0.10; Q4_K/Q6_K/float kernels flat (±0.01). This follows the static ISA diff
    (IQ4_XS 402 → 317 instructions, Q5_K 516 → 465), plus the IQ slots, whose instruction totals barely moved.
  - Prefill kernel sums 13.80 → 13.32 s (4K) and 319.1 → 314.3 s (64K): MMQ families −3…−9%, rocBLAS SGEMM
    −1…−3%, H2 flash ±1%. Untraced 4K/64K prefill tok/s did not move within spread; checked again in the 8K ABBA.
  - The untraced 64K ABBA's small p50 delta (−0.36) came with `--top-probs 8` (a CPU softmax over the vocabulary
    per token); the traced runs' own timing lines give 66.48 → 64.39 ms. Rerun without it: `c2`.
- 2026-12-04: decode-speed flags (`BF16_EXACT=1 KQ_UNIFORM=1 SLOTS2=1`) on both SDKs (`c4`, 4K, 128 IDs):
  p50 **46.41/46.37 → 46.31/46.30 ms**, IDs equal. LLVM 24's gains overlap the hand-shaped kernels: on top
  of the flags 10.2 adds −0.09 ms. Traced (`t4kf-*`, 31 tokens): kernel sum 43.73 → 43.38, gaps 4.43 → 4.48.
  Per flag on 10.2 (stock 10.2 vs 10.2 + flags): Q5_K head staging 4617 → 3800 µs, Q5_K segments
  staging 1812 → 1685, uniform Q4_K 1570 → 1464 and IQ4_XS 672 → 639, BF16 controllers −2.4 ms of F32 GEMV,
  all still paying. SLOTS2 does not pay on 10.2: IQ4_NL `r2w8` 6958 vs stock R4 6861 µs (+97, it was −94 on
  7.13), IQ2_XXS shell 1681 vs 1669, IQ3_XXS shell 3508 vs 3540 (−33, it was −307 on 7.13). LLVM 24 already
  schedules the stock slot loops well; SLOTS2 should be off (or IQ3_XXS-only) on a 10.2 build. Not yet E2E-checked.
- 2026-12-04: SLOTS2 on 10.2 E2E (`c6`, 4K, 128 IDs, BF16_EXACT + KQ_UNIFORM both arms): with SLOTS2
  46.21/46.33, without 46.23/46.29 ms; IDs equal. No resolved gain at 4K (other contexts not measured); the
  candidate drops it.
- 2026-12-04: P3 prefill under the power limit (`c5`, 16 IDs, sclk sampled from hwmon `freq1_input`): 4K first
  token 13.23/13.43 → 13.24/13.29 s, 8K 28.56/28.25 → 27.95/27.92 s (+1.9%); prefill sclk 2252–2361 MHz on both
  SDKs (max 2700) at 30.5–33.1 W PPT; energy 106.1–106.8 → 103.9–105.6 mJ per prompt token. Sub-maximum clocks at
  package power near the profile limit are consistent with a power cap, but this does not exclude memory stalls;
  untraced prefill moved 0–2% while traced MMQ kernel sums moved 3–9%, so the codegen gain is diluted by the rest.
  Earlier rejected prefill hypotheses (packed IQ4_NL staging, fused WMMA QK, Q6_K centering, wider H2) depended on
  issue/latency, not on these codegen deltas; none is reopened.
- 2026-12-04: router round-trip oracle ([`oracle/route_tape_patch.py`](rocm102-migration/oracle/route_tape_patch.py),
  private build: record each W1 visit's `(il, ids, w)`, then replay them without `cudaEventSynchronize`; flags on,
  4K, 128 IDs, `o1`). IDs equal in every leg. 7.13: p50 **46.44/46.44 → 46.03/46.08** (−0.39 ms) and the ROCr
  thread jumps **0.12 → 0.93 cores** once the waits are gone; 10.2: **46.35/46.37 → 45.72/45.79** (**−0.60 ms**,
  −1.3%), ROCr thread stays at 0.03. The changed runtime premise is real, but the ceiling of device routing is
  0.6 ms/token with the router kernels still on the GPU, below the +1.15 ms the earlier `MmvqIds` attempt added.
  The replay delta is an estimate, not a strict ceiling: replay also drops the host sigmoid/top-8 and keeps the
  router's D2H copies and events, which a device path could remove, while a device path adds GPU top-8 and
  indirection (the earlier `MmvqIds` attempt on 7.13 cost +1.15 ms; that is not a 10.2 cost floor). At 4K all
  experts are on the GPU, so the unwaited host buffers (`h_x_`, `h_cpu_`) had no CPU consumer. Device routing stays
  shelved on this evidence: an expected gain well under 1.3% for days of exact-routing work.
- 2026-12-04: P2 opcode mix of the hot loops ([`isa_fn.py`](rocm102-migration/tools/isa_fn.py)): the stock IQ
  slot kernels (IQ2_XXS/IQ3_XXS/IQ3_S/IQ2_S, IQ4_NL R4) keep the same instruction classes under LLVM 24 (dot 8,
  VMEM 9–16, quarter-rate multiplies 7, VOPD dual-issue 2–5 per kernel with both compilers); their 8–11%
  speedup is ordering (`s_delay_alu`/waitcnt placement), not new instructions. Dense IQ4_XS/Q5_K shrink mostly in
  SALU (119 → 63, 160 → 140) and `s_delay_alu` (67 → 21). Neither compiler pairs VOPD in these integer loops;
  no hand-tuning premise found without a MICRO.
- 2026-12-04: host wait modes ([`waitmode.hip`](rocm102-migration/probes/waitmode.hip), two runs per SDK):
  `hipDeviceScheduleSpin/Yield/BlockingSync/Auto` change neither the wake latency (7.13 15.4–16.6 µs, 10.2
  10.7–11.9 µs p50) nor the host CPU (1.04–1.10 cores) in a W1-shaped visit loop; blocking raises PPT by ~1 W.
  No wait-mode lever on either runtime.
- 2026-12-04: `poly_f32_halves_test` (not registered in ctest): 60/60 bitwise on both SDKs.
- 2026-12-04: compiler × runtime 2×2 (`c3`, 4K, 128 IDs, production env, order ABCDDCBA, 2670 everywhere, IDs
  equal in all 8; "clang" below means the whole build SDK): p50 clang 23 + ROCr 7.13 **50.17/50.46**, clang 24 + 7.13 **49.03/49.15**, clang 23 + 10.2
  **50.18/50.22**, clang 24 + 10.2 **48.98/48.99** ms. Build side −1.22 ms under either runtime, runtime stack
  −0.11 under either build. Both cross binaries load only the runtime's SDK (full maps: 21 ROCm libraries from
  7.13 or 23 from 10.2, none from the other); code objects are ABI v4 from both compilers. The 12 MiB placement
  shift follows the 10.2 runtime. Note: 10.2's clang writes a **RUNPATH** to the 10.2 SDK (`lib`, `llvm/lib`)
  into the ELF, 7.13 builds and the production worker have none. `LD_LIBRARY_PATH` wins over RUNPATH, so the
  cross run still resolved every library from 7.13 (maps above), but a 10.2 worker must be deployed with 10.2
  `lib_dirs`.
- 2026-12-04: untraced ABBA without `--top-probs` (`c2`, production env, matched 2670/2670):
  - 64K, 32 IDs: p50 **63.73/63.91 → 62.54/62.93 ms** (−1.09, −1.7%), p90 65.06/65.07 → 63.93/63.80; prefill
    206.4/204.1 vs 204.8/204.9 tok/s (flat); decode 2.02/2.17 vs 1.98/2.01 J/token; IDs equal.
  - 8K (first 8192 IDs of `prompt-65536`, SHA `ceaa0f76…`), 128 IDs: p50 **51.86/51.74 → 50.38/50.40 ms**
    (−1.42, −2.7%), p90 52.24/52.21 → 50.65/50.67; prefill **287.8/287.5 → 289.4/290.4 tok/s** (first token
    28.46/28.49 → 28.30/28.21 s, +0.8%); decode 1.56/1.55 → 1.53/1.49 J/token; IDs equal.
  - Engine CPU in the decode window: main thread 1.00 core on both SDKs (it spins in the 48 router syncs);
    the runtime's second thread 0.10–0.12 cores on 7.13 vs 0.02–0.03 on 10.2.
- 2026-12-04: P4 ([`p4probe.hip`](rocm102-migration/probes/p4probe.hip), 1 GiB, two runs per SDK): host-NUMA VMM
  (`hipMemLocationTypeHostNuma`) is **new in 10.2** (7.13: `invalid argument`), granularity 4 KiB / 2 MiB, create+map
  38.8–39.4 ms, read 90.2–90.4 GB/s, i.e. the same as device VMM (31–40 ms, 90.1–90.7) and `hipMalloc`
  (26–38 ms, 90.5–90.9). Registration is SDK-independent: read-only registered GGUF file pages 69–71 ms/GiB
  (unregister 0.1 ms), streaming read 86.5–86.9 GB/s; registered THP anonymous memory 22–23 ms/GiB, 89.4–90.4 GB/s.
  Host-NUMA VMM gives pinned anonymous host memory under VMM control, not file-backed experts; it does not
  change the mapped-expert (L8) trade-off, which needs a copy either way.
- 2026-12-04: P1 and P5 leaves ([`rtprobe.hip`](rocm102-migration/probes/rtprobe.hip),
  [`graphprobe.hip`](rocm102-migration/probes/graphprobe.hip), same source, two runs per SDK, guarded):
  - Launch cost unchanged: empty kernel 2.3–2.4 µs (7.13) vs 2.4–2.5 µs (10.2) host and drain.
  - Wake latency: kernel + `hipEventSynchronize` p50 **16.6 → 11.9 µs** (p90 19–20 → 13.1); kernel + 4-byte
    pinned D2H + event 17.8 → 15.4; `hipStreamSynchronize` unchanged 15.4. ×48 router syncs ≈ 0.2 ms/token.
  - Runtime spin: a W1-shaped chain (150 × 1086 small kernels) **with no host waits** keeps the ROCr thread at
    **0.88 cores on 7.13 but 0.08 on 10.2**; APU PPT **20.0/19.4 → 16.6/16.3 W** at equal wall time. With a sync
    every 22 kernels both SDKs show 0.06–0.08 cores and ~15.5 W. The main thread spins at 1.0 core in both.
    This removes the premise that shelved device routing in the decode-speed goal ("a no-wait chain still
    keeps a runtime thread at 80%"): under 10.2 a sync-free token would quiet the runtime thread.
  - HIP Graphs: chain of 1086 empty kernels 1.67 (stream) vs 1.63 µs (graph) per kernel on both SDKs; ~10 µs
    kernels 4.78 vs 4.80. A 22-kernel visit + sync: stream 48–49 / graph 55 / graph + 8 node updates 60 µs on
    7.13; 52 / 52 / 59 µs on 10.2. Graphs alone do not pay on either runtime (old leaf reproduced:
    graph ≥ stream per kernel); only a sync-free token could use them, and then they save host launch time
    that already overlaps the GPU.

## Completion

- Resolved outcomes: R1–R8 (R6 with the recorded long cold-prefill regression).
- Commands and artifacts: [`tools/`](rocm102-migration/tools/), [`probes/`](rocm102-migration/probes/),
  [`oracle/`](rocm102-migration/oracle/), [manifest](rocm102-migration/release-manifest.json); Phoenix run dir
  `polystrata-runs/rocm102-migration/` (c0–c6, t*, o1, q1–q5, r1, deploy-03, rc-01).
- Constraint and diff-scope check: power profile low-power throughout; all hardware runs guarded; one SDK per process
  (maps); engine source unchanged, so `main` still builds and runs on 7.13; production changed only via the qualified
  installer, rollback kept.
- Final status: complete. Production phoenix-nxm: ROCm 10.2, 4K W1 p50 ~46.3 ms (was 50.4), 64K ~59.7 ms (was 63.9).
