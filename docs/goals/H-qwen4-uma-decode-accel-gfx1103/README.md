# H-qwen4-uma-decode-accel-gfx1103

Status: active. [Operator request](request.md), 2026-12-08. Continues the
[UMA decode roofline goal](../H-qwen4-uma-decode-roofline-gfx1103/README.md) and the
[GSQ-RCO decode attribution](../2026-12-08-qwen4-gsq-rco-780m.md#decode-optimization-route-operator-follow-up).

## Contract

Single-stream decode of the original Qwen4-35B-A3B UD-IQ3_S on phoenix-nxm (Ryzen 7 7840HS, Radeon 780M gfx1103,
UMA, ROCm 10.2). First milestone: sustained 40+ TG on real workloads; not a ceiling.

Fixed: original UD-IQ3_S, native W2, physical 200K Q4_0 KV, IQ4_NL Engram (direct SSD PLE), mapped GGUF roles,
exact target arithmetic, the measured PP. Out of scope: DFlash2, MTP3, DMTP, Engram R&D, another model.

Acceptance: sustained TG and a shorter full W2 round, not only kernel time; matched A/B with acceptance/yield, raw
target IDs, placement, clocks, power profile and memory footprint; exact W1 fallback, rejection, STOP/retry, prefix
reuse, SAVE/RESTORE; no material PP, long-context or AgentOps regression; the GPU guard and
`rdna3-prefill-next/gpu.lock`. Leaf wins are not E2E wins; overlapping intervals and independent percentages are
not added.

## Environment

- Run directory on phoenix-nxm: `~/.cache/opencode-tmp/opencode/polystrata-runs/qwen4-uma-decode-accel-20261208/`.
  `src/` is a private git checkout fed from the development host (branch `main` = origin/main `1e7e9f53`, branch
  `uma-decode-accel` = experiments), `build/` the gfx1103 q4_lite Release build with the production options
  (`STRATA_PREFILL_MMQ=ON`, `STRATA_MMQ_KQUANTS=ON`, ROCm 10.2 clang). The stale laptop checkout
  `~/ai/agent-frameworks/RedStrata` is untouched; only its `.venv-rocm102` SDK is used, as every earlier goal did.
- Harness (copied from the GSQ-RCO run, adapted): `prepare.py` (production `server.json` with an ELF/env override;
  drops `--no-spec-split`, removed by `b28ce2a5`, whose value was the default), `perf.py` (fresh-prompt requests),
  `decode-hold.py` (restored 32,680-cell English/code prefix, three 192-ID continuations, one unrecorded warm-up),
  `ab.sh` (same ELF, env off/on/on/off), `trace.sh` (rocprofv3), `summ.py`, `ids.py`, `round_seq.py`, `api_window.py`.
  Every GPU run goes through `guarded.sh` (lock + recovery-aware guard, service stopped and restored).
- A default HIP configure of main does not link `strata` (`prefill.cpp` references `fused::role_wmma_supported` and
  `experts_role_wmma_f16`, compiled only with `STRATA_PREFILL_MMQ=ON`). Production builds set the option.

## Baseline (main `1e7e9f53` vs installed production)

`base01`: production config (`qwen4-780m-native-turn-cache/server.json`), 780M, low-power profile, AC, PPT ~30 W.
Main ELF `eb4a29f2…` (`strata-main-1e7e9f53`), production ELF `ced92be7…`. Fresh worker per arm, ABBA.

| arm | 4,352 fresh (first request) TG | 32,680 fresh (second request) PP / TG | ms/window = verify + commit/emit + proposal |
|---|---:|---:|---|
| main | 32.96 / 25.69 | 374.02 / 33.15, 358.94 / 33.05 | 52.18 = 47.76 + 2.09 + 2.33 |
| production | 23.19 / 32.13 | 375.02 / 33.12, 371.60 / 33.08 | 52.23 = 47.82 + 2.09 + 2.32 |

All 8 × 128 IDs equal between ELFs; 54/73 drafts accepted, 1.73 IDs per window. The first request in a fresh worker
varies 23–33 TG (verify up to 70 ms/window); later requests are stable. Restored 32,680-cell holdouts, main:
34.50 TG pooled (35.01 / 34.89 / 33.62), 85/105, 85/105, 82/109 drafts, ~51.3–51.9 ms/window. The production ELF
refused the main-written session ("model fingerprint differs"): a slot saved by the deployed ELF may not restore on a
main ELF. Check before cutover.

`STRATA_DECODE_TIMING`'s `verify` starts after the NextN proposal; the proposal is the remainder
(ms/window − verify − commit/emit − draft).

## Where a W2 round goes (historical trace, re-read)

`gsq-rco…/decode-attrib-01-A`, deployed ELF, 4,352 fresh IDs, one late round (`round_seq.py`): 55.51 ms traced,
1,689 dispatches. Inside the verify graph every dispatch is followed by a 2.1–3.0 µs gap; the round's positive gaps
sum to 7.28 ms. Per layer the mixer is five launches (`hc_post_norm_q8`, Q8_0 inject/down pair, `hc_silu_q8`, Q6_K up,
`pre_gated`), the MoE block about 14 more. Layer 1 waits **537 µs** in `wait_flag_ge` for the host's PLE rows, then
reads `ple_key` (33.5 MB BF16, 499 µs). After the graph: the saved GDN commit (1.70 ms), then the NextN work
**launched eagerly** on its own stream: ~100 `hipLaunchKernel` per round with 30–50 µs between kernels under the
tracer, three host synchronizations, and a host round trip for the drafter's expert IDs. Untraced, the proposal costs
2.17–2.33 ms and commit/emit 2.08–2.10 ms of the 52.2 ms window.

Largest kernels (ms per round, traced): Q6_K `q6k_kernel<2,2,4>` 11.24 (head 4.87 at ~86 GB/s; 80 HC-up 2.2 at
~62 GB/s; shared experts ~1.4 at ~72 GB/s; attention Q ~1.6 at ~85 GB/s), Q5 pair 8.81 (~78 GB/s), routed GU 6.31 and
down 5.24, Q8_0 inject pair 2.90 (179 MB, ~62 GB/s), attention 3.2, BF16 GEMV 1.92, GDN step 1.35.

## Findings so far

| Hypothesis | Result | Evidence |
|---|---|---|
| H1: run the commit beside the NextN work (NextN stream at the highest HIP priority, `wait_commit` deferred to before the next verify) | **Rejected.** commit/emit 2.10 → 1.65–1.80 ms, proposal 2.2 → 2.5–2.6 ms: the wait moved, the round did not shrink. The drafter's short kernels still queue behind the commit's workgroups, so the commit is on the critical path. All 12 requests' IDs equal. | `h1ab-*`, ELF `strata-h1a` |
| P1: compact Q6_K K=256 HC up, two rows per Wave32 | **Leaf reproduced, shipped opt-in.** 80 real matrices, 2 columns: 2.34 → 2.07 ms per sweep including `hc_silu_q8`; 1,310,720 FP32 outputs bit-identical. A store under `lane == 0` inside the row loop stopped the compiler hoisting the next row's loads (first version: no gain). | `hcup/`, `hcup01..03-guard` |
| SiLU + Q8_1 folded into the HC up launch (prologue per block) | **Rejected.** Bit-exact, but every block recomputes 512 SiLU/quantizations: 1 row/wave 7.71 ms, best (8 rows × 8 waves) 2.38–2.42 ms vs 2.34 stock. | `hcup02/03` |
| P2a: GPU reads of registered GGUF pages lose to TLB/page locality | **Not a lever.** 1 GiB of real IQ3_S experts, `hipHostRegister(ReadOnly|Mapped)` as the engine does: 87–89 GB/s streamed (hipMalloc copy 92), 83–85 GB/s in shuffled 768 KiB slices (hipMalloc 87). Re-reading the pages sequentially vs in random 4 KiB order changes this by 1–3%. The routed kernels' ~72–75 GB/s is a kernel limit, not a page limit. | `p2a/`, `p2a01-guard` |
| Existing exact switches on gfx1103 (`STRATA_LFUSE` + `STRATA_MMVF_ROWS` + `STRATA_TSUM` + `STRATA_VERIFY_QDEDUP`) | **Shipped (with P1).** LFUSE's shared-gate row needs `MMVF_ROWS`; QDEDUP is ignored when `STRATA_SH_STREAM` forks the shared expert. Three-way ABCCBA on one ELF, 4,352-ID steady requests: production 46.80, +SH_STREAM bundle 46.72 (two requests at 47.75/53.31), +QDEDUP bundle **45.91 ms** verify. | `b3-*` |
| Q8_0 HC down+inject pair (8192 → 256 + 4, 80 a round) | **Shipped opt-in** (`STRATA_PHOENIX_Q8_PAIR_NB`). ISA: each row's loads sat in its own basic block behind `row0 + i < n_out`, six loads then `s_waitcnt`, twice per iteration. Without the branch: 2.62 → 2.38 ms per sweep (69 → 76 GB/s), 41,600 outputs bit-identical; LDS row staging was slower (3.68 ms), unrolling did not help. In the engine −0.15 ms verify. | `q80/`, `q80-01..03-guard`, `b5-*` |
| Early PLE prefetch of the next anchor (`STRATA_PLE_EARLY`) | **No gain now.** Host PLE time 0.70 → 0.48 ms per window, verify unchanged (45.83 vs 45.95): the rows arrive before layer 0 finishes at the current speed. Kept out of main; retest when layer 0 gets faster. | `b4-*` |

| HC up + `pre_gated` + Q8_1 of mixed in one launch (`STRATA_PHOENIX_HC_UP_PREGATED`, R&D branch) | **No E2E gain; not promoted.** Bit-exact (mixed, products, Q8_1 bytes) after writing pre_gated's accumulation as compiled: HIP's `__fadd_rn`/`__fmul_rn` are plain ops and the add for streams 1–3 contracts into `v_fmac` (checked in the engine's object too). The trace confirms 80 fused launches and ~120 fewer dispatches, but the fused kernel is ~3 µs slower per call than the two-row kernel (block of 32 positions × 4 streams), so steady verify moved 45.61 → 45.49 ms, within noise. | `hcf/`, `b6-*`, `tr-fuse1` |
| P0 in the engine: fold the W2 GDN state commit into the next W2 window (`STRATA_GDN_FOLD_COMMIT`) | **Shipped** (`8543e094`). Session SAVE files byte-identical with the fold on/off after 160 decoded IDs, after a prefix-reuse continuation and after STOP + retry (`st1..st6`). Writing the state back in every window (H = 1): commit/emit 2.12 → 0.48 ms but verify +1.30 ms (the 32-block step kernel writes 2 MB a layer at ~48 GB/s), window −0.31 ms. A four-slot ring that writes back once the ring is full: window −0.78 ms (verify +0.85, commit −1.64). Per round the step kernel costs ~43 µs base, 50–54 / 56–60 µs with one / two pending windows and 75–82 µs with three plus the write-back. Staging keys in LDS (+1.01), prefetching all pending operands (+0.96), `__ldg` or scalar key loads (+0.85–1.0) did not lower it. | `b7`–`b12`, `tr-fold` |
| GDN step over 4 blocks per head (existing `STRATA_GDN_SPLIT`) | **Rejected on gfx1103.** Step 1.24 → 2.12 ms per round plus 30 norm launches. | `tr-split` |
| Routed gate/up two rows per pass (`STRATA_PHOENIX_GU_RP2`) | **Rejected.** +0.27 ms verify; the IQ gate/up gains from occupancy, not per-wave ILP. | `b11` |
| Several rows a wave for the routed downs (`STRATA_PHOENIX_DOWN_ROWS`, `STRATA_PHOENIX_DOWN_HALF_ROWS`) | **Shipped** (`64728f15`). The downs ran at 48–62 GB/s with one K = 512 row a wave / half-warp. Four Q4_K rows a wave: verify 46.34 → 45.80 ms (2 rows 46.00, 8 no better); plus two IQ rows a half-warp: 45.38 (4 rows 45.52). IDs and state equal. | `b13`, `b14`, `st6` |

### Qualified package 1 (`q1`)

ELF `strata-cand1` = origin/main `1e7e9f53` + the two opt-in kernels, SHA-256 `08351672…e775`. Production env vs
production env + `STRATA_PHOENIX_Q6_HC_COMPACT=1 STRATA_LFUSE=1 STRATA_MMVF_ROWS=1 STRATA_TSUM=1
STRATA_VERIFY_QDEDUP=1 STRATA_PHOENIX_Q8_PAIR_NB=1`, ABBA, fresh worker per arm, 780M low-power, AC.

| arm | 32,680 fresh PP | 32,680 fresh TG | verify ms/window | restored holdouts, pooled TG |
|---|---:|---:|---:|---:|
| base | 370.37 / 376.24 | 33.59 / 33.40 | 47.88 / 48.16 | 34.09 / 34.46 |
| package | 378.59 / 375.12 | **34.29 / 34.24** | **46.80 / 46.86** | 34.42 / 34.65 |

All 8 cold requests (4,352 and 32,680 fresh, 128 IDs) and all 12 restored 192-ID tasks have the same IDs in every arm;
acceptance 54/73, 55/71 and 85/105, 85/105, 82/109 throughout. STOP after the first prompt batch returns `cancel` with
no output; the retry reuses 8,192 cells and reads 24,491; SAVE → RESTORE repeats the same 32 IDs (13/18 drafts) in
every arm. Worker RSS 16.19/16.27 GiB, GTT 6,571 MiB, VRAM 1,666 MiB in every arm. No guard stop. First requests in a
fresh worker stay noisy in both arms (24.8–33.4 TG at 4,352; one package arm spent 12 ms/window in the proposal of
its first request), as in the baseline.
Independent review of the kernel diff: no defects (bit-identity, launch geometry, preprocessor guards).

### Production cutover 1 (2026-12-08)

`strata.service` on phoenix-nxm (127.0.0.1:8080) now loads
`~/.local/share/strata-deployments/qwen4-780m-decode-accel-a986482c/` through
`~/.config/systemd/user/strata.service.d/95-decode-accel.conf`: ELF from main `a986482c` (code `7afa0da4`), SHA-256
`083516727778a8dd1ebef6a9af2e7a17005cb69013d1f036157d7e66a190e775` (bit-identical to the qualified `strata-cand1`),
the previous `qwen4-780m-native-turn-cache/server.json` plus the six package switches, and without `--no-spec-split`
(removed by `b28ce2a5`; its value was the default). Rollback: delete the 95 drop-in, `systemctl --user daemon-reload`,
restart; the previous ELF `ced92be7…` and its config are untouched. The slot directory was empty, so no saved slot is
stranded by the session fingerprint change.

Live HTTP, same request as the earlier UMA receipts (prompt-16k doubled, count to 800; 32,722 fresh IDs, 512 greedy
outputs, 255/255 drafts), a restart before each pair, `livepair1` = old then new:

| config | first request after restart TG / PP | second request TG / PP |
|---|---:|---:|
| `ced92be7`, production env | 37.1 / 382.0 (`live-pre1`), 37.4 / 380.7 | 37.6 / 378.3 |
| `08351672`, package env | 36.8 / 378.1 (`live-post1`), 36.0 / 374.5 | **38.6 / 380.1, 38.5 / 377.0** |

The steady request is 2.5–2.7% faster; the first request after a restart is 0.3–1.4 TG slower in this sample (one-time
start costs; not investigated yet). `smoke.py` after the cutover: text 323, vision "green", text after vision 323, a
forced tool call and its follow-up `FERN-29`; no guard stop.

### Qualified package 2 (`q2`) and production cutover 2

ELF `strata-cand2` = main `8543e094`, SHA-256 `a943770da193e5c66fe86b9d3f6280d6564926575844d64ac8f06036201626db`.
Deployed package env vs + `STRATA_GDN_FOLD_COMMIT=1 STRATA_PHOENIX_DOWN_ROWS=1 STRATA_PHOENIX_DOWN_HALF_ROWS=1`, ABBA.

| arm | 32,680 fresh PP | 32,680 fresh TG | window ms | restored holdouts, pooled TG |
|---|---:|---:|---:|---:|
| package 1 | 379.66 / 376.93 | 34.32 / 34.24 | 51.09 / 51.21 | 34.96 / 35.23 |
| package 2 | 377.49 / 376.54 | **35.45 / 35.55** | **49.46 / 49.32** | **36.65 / 36.63** |

All cold and restored IDs and draft counts equal (and equal to the main baseline's holdouts); STOP/retry and SAVE/RESTORE
replays equal across arms; RSS and VRAM unchanged, GTT +6 MiB. No guard stop.

`strata.service` now loads `~/.local/share/strata-deployments/qwen4-780m-decode-accel-8543e094/` through drop-in 95
(package 1 deployment kept; rollback = point 95 back at `qwen4-780m-decode-accel-a986482c` or delete it for
`ced92be7`). Live HTTP, same 32K counting request, `livepair2` (restart before each pair): package 1 **37.8 / 38.6**,
package 2 **39.7 / 40.0 TG** (first / second request), PP 376–383; smoke (text, vision, text after vision, tool call
and result) passed.

### Package 3 (`q3`) and production cutover 3

Screening on one ELF (ABC-CBA, steady 4,352-ID requests, IDs equal throughout): `STRATA_ATTN_LANECELL=1` (existing
bit-identical score path, previously off here) 45.40 → 44.93 ms verify; branch-free attention value loop
(`STRATA_PHOENIX_ATTN_NOMASK`, `f06a6139`) −0.20 alone, 44.55 with lane cells; forked shared expert
(`STRATA_SH_STREAM=1`, QDEDUP then inert) 44.42 → 44.09; Q6_K shared-expert gate+up pair (`STRATA_PHOENIX_Q6_PAIR`,
`5f2d5746`) 44.08 → 43.94; the folded GDN step bounded to 8 waves per SIMD (`c07cb20c`: 138 → 107 VGPRs, two blocks
per WGP instead of one) 44.25 → 43.66. Rejected: two-row Q6_K kernel for the K = 512 shared-expert down (no gain),
NextN expert plan on the device (no gain), 12-wave bound (45 spilled VGPRs, slower).

Qualification, production ELF `a943770d` + env vs `strata-cand3` + the four switches, ABBA: 32,680 fresh
**35.68 / 35.54 → 36.89 / 36.86 TG** and **378 / 374 → 398 / 396 PP**; restored holdouts 36.48 / 36.12 → 37.77 /
37.24. All IDs, drafts, STOP/retry and SAVE/RESTORE replays equal; session SAVE files byte-identical to the unfolded
main engine; GTT/VRAM unchanged, RSS +17 MB. Review findings on NOMASK (row 0 contents, PRE75 priority, parity
kernels) fixed before the release build; the release ELF reproduced the state hashes.

`strata.service` now loads `qwen4-780m-decode-accel-f06a6139/` (ELF SHA-256
`d6634dbbe874ddbe221369c4d40d0f942b83315d118623cd643a445e612c3d01`) through drop-in 95; rollback = point it at
`qwen4-780m-decode-accel-8543e094`. Live (`livepair3`, 32K counting request, 512 outputs): package 2 39.8 / 40.1,
package 3 **41.2 / 41.6 TG**, PP 376–382 → 397; request wall 99 → 95 s; smoke passed.

## Live plan

1. Count dispatches in the bundle trace; drop what does not fire on the direct-role path.
2. Remove launches from the verify graph where the arithmetic stays bit-identical: `pre_gated` + Q8_1, top-k + plan,
   combine folded into the next `hc_post_norm_q8`, the beta/alpha pair, the HC SiLU as the last wave of each Q8_1 group.
3. NextN: device-side expert plan (no host round trip), then capture the proposal and the accepted-row appends.
4. P0 chained GDN state: the commit is on the critical path (H1), so its 1.7 ms is a real target.
5. P2: Q8_0 inject pair (62 GB/s), routed GU/down, page locality of the registered GGUF (fragment size of the GPU
   mapping), PLE row latency before layer 1.
