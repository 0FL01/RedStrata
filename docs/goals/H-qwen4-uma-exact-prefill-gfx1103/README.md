# H-qwen4-uma-exact-prefill-gfx1103

Status: active. [Operator request](request.md), 2026-12-09. Predecessors: [approximate prefill roofline](../H-qwen4-uma-prefill-roofline-gfx1103/README.md)
(570+ PP, rejected by the [stabilization](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md) qualification),
[decode acceleration](../H-qwen4-uma-decode-accel-gfx1103/README.md) (production baseline).

## Contract

- Exact prefill of original Qwen4-35B-A3B UD-IQ3_S on the Radeon 780M (gfx1103, Ryzen 7 7840HS, UMA, ROCm 10.2,
  `low-power`): native W2, physical 200K Q4_0 KV, T4096 chunks, mapped GGUF roles. Milestone 450 PP at 32K, research
  target 500+.
- Exact means the same target arithmetic as production: every changed kernel reproduces the production bits (scratch,
  outputs), checked bitwise in leaves on captured and synthetic inputs, then end to end by raw IDs and SHA-256 of the
  SAVE payload after fresh prompts, STOP/retry, prefix reuse and SAVE/RESTORE.
- No regression of TG, PP at other lengths, long-context appends, vision, tool calls or memory. Phoenix tests ≤ 64K.
- Opt-in switches; default path byte-identical. Qualified packages go to production with a rollback.

## Baseline (production `qwen4-780m-decode-accel-e73cf99a`, ELF `b5746304`)

Fresh 32,680-ID English/code prompt, warm worker, `STRATA_PREFILL_TIMING=1`: 81.0–82.0 s, **398–403 PP**. 4,352 IDs:
~10.2 s (424 PP, warm). GPU phases at 32K (ms): qsa attn 20,700 (25.6%), gemm gate/up 10,800, hc read 8,800,
gdn (Q5_K qkv/gate projection) 7,800, qsa proj 6,500, gemm down 5,700, gdn recurrence 3,600, gdn out proj 3,600,
router+shared 3,600, qsa select 2,800, combine 2,800, gdn conv 1,500, ple 1,400.

Recon trace (`gufo-prefill-recon-CDppb3AS/trace32`, same ELF): MMQ 37.0 s = dense 21.1 s (Q5_K 9.7 s at ~6.8 TOPS,
Q6_K 9.0 s — the K=256 HC up projections at ~2.9 TOPS — and Q8_0 2.6 s, of which 1.0 s is the 4-row inject on a
64-row fallback tile) + routed 15.9 s (~4.1 TOPS); attention chunk 18.1 s + merge 2.8 s.

## Roofline (measured on this laptop, warm clocks)

`leaf/wmmapeak.hip`: INT8 WMMA 14.5–15.7 TOPS, FP16 WMMA 14.4 TFLOPS, FP32 FMA 5.7–5.8 TFLOPS (dual issue). The first
cold pass measured 5.6 TOPS INT8: the earlier "5.78 TOPS" roof in the prefill roofline goal was a cold-clock number.
`leaf/overlap.hip`: **WMMA and VALU do not overlap on gfx1103** (times strictly add). Exact MMQ is therefore bounded
by WMMA time plus the VALU epilogue fixed by the reference arithmetic (Q5_K: 4 VALU ops per element per K32, vec_dot
is ~97% of Q5_K time in `leaf/q5kprobe`; Q6_K: 3 float ops plus `mul24`). Dense MMQ runs at ~45% of the INT8 roof,
routed MMQ at ~27–33%, exact attention at ~10% of the FP32 roof.

Atom trace at 32K (`tr2`, package 1 + `Q6K_MUL24`, kernel sum 67.7 s): routed `mmq_tiles` 12.0 s, dense Q5_K 10.2 s,
attn x8 9.2 s, dense Q6_K 7.4 s, `gdn_rec` 3.2 s, BF16 Cijk (router/PLE/indexer) 3.1 s, `gr_write_norm_rs` 2.95 s,
`gr_mix_r` 2.6 s, merge 2.3 s (fused in package 2), `block_scores` 2.1 s, `quantize_f16` 1.8 s.

## Results

| # | Change (opt-in) | Leaf | E2E (same ELF, ABBA/ABC-CBA) | Exact |
|---|---|---|---|---|
| P0 | `STRATA_PHOENIX_MMQ_TILES=1`: compact-grid routed MMQ, each expert's J=128 tiles plus the remainder in the narrowest of 16/48/64/96/128 | per-tile cost by width (J=32 costs more than J=48 on every routed format) | routed MMQ phases −26% at T4096; 32K gate/up+down 16.5 → 12.1 s | SAVE SHAs equal |
| A1 | `STRATA_PHOENIX_ATTN_X8=1`: eight chunks a block, thread per cell for all 8 heads, scalar-loaded queries, bit-reversed partial sums | 1,640 → 804 µs per 32-query 32K batch | 32K qsa attn 20.9 → 11.9 s; 32K 420 → 465 PP | bit-exact on 5 captured fixtures + synthetic 8K/32K; SAVE SHAs equal |
| P2a | `STRATA_PHOENIX_Q6K_MUL24=1`: dense Q6_K `run_dense_q6k` across J∈{16,32,48,64,96,128} (min `ceil(rows/J)`, smallest J tie), `v_mul_lo_u32` → `__mul24` (`v_mul_i32_i24`) | 1.19–1.68× (`leaf/densecmp`) | ~−1.3 s at 32K; small-J dispatch eliminates small-append regression | bit-exact in leaf; SAVE SHAs equal |
| A2 | `STRATA_PHOENIX_ATTN_X8=1m`: last chunk block per `(query, kvh)` runs `x8_merge_tail` (caller-owned `Prefill` tickets, agent-scope release/acquire fences + `gl1`/`gl0` inv) | — | 32K qsa attn 11.86 → 11.49 s (~−0.37 s, `t7`) | SAVE SHAs & raw IDs equal |
| M1 | `STRATA_PHOENIX_SWIGLU_Q8=1`: `mmq::swiglu_quantize` (D4/DS4, `#pragma clang fp contract(off)`) straight into down `m.Hq` without FP32 `m.H` round trip | bit-exact (`leaf/swqcmp`) | 32K gate/up+down −0.45 s (`t7`) | bit-exact in leaf; SAVE SHAs equal |
| P2b | `STRATA_PHOENIX_Q8_NARROW=1`: narrow exact Q8_0 (`w_rows <= 16`, `NR=4/16`, gfx11 `sudot4`) for 4-row HC inject without 64/128-row fallback tile | 2.27 → 0.57 ms/call | 32K hc read 8,470/8,502 → 7,959/7,995 ms (−509 ms, `t8`) | bit-exact in leaf; SAVE SHAs equal |
| P3a | `STRATA_PHOENIX_Q8_REUSE=1` + `STRATA_PHOENIX_GR_MIX_TRIM=1`: layout-keyed `q8_layout()` activation reuse (`wg`/`wa`/`wb`, `wv`/`wq`, `wsu`, invalidated after `gr_mix_r`) + skip dead `m.mixed`/`m.mixed_bf` writes (~14.8 GB/32K) | — | 32K −572 ms (`t9` c1 vs c0) | SAVE SHAs & raw IDs equal |
| P3b | `STRATA_PHOENIX_HC_WRITE_Q8=1` + `STRATA_PHOENIX_HC_SILU_Q8=1`: fuse `gr_write_norm_rs` (`f16img=2`, ordered `__fmaf_rn`, `asm("" : "+v"(x))` preventing `v_fma_mixlo_f16`) → LDS FP16 → `D4` Q8_1 (skips `m.xn16` 86 GB/32K + 640 quant launches) and `gr_silu_f16` → reg `D4` Q8_1 (skips `m.lo16` + 640 launches); declined when padded FP16 GEMM or `STRATA_F16_RANGE` is active | — | combined P3a+P3b: 32K 65,827/66,246 → 64,406/64,596 ms (−1.54 s, `t9b`; hc read 8,567/7,890 → 6,790/6,794 ms) | SAVE SHAs & raw IDs equal (`da364815c384`, plus `t9pad` negative control) |

## Package 1 qualification and cutover (2026-12-09)

Main `667e98ca` (tiles) + `e7637fd1` (x8 attention; compiled only in the qualified q4_lite build), plus the existing
exact merge-v2 kernel (`STRATA_ATTN_MERGE_V2=1`). Candidate ELF `1bb6f12c…` (built from `e7637fd1`) with the package
env vs the production ELF `b5746304…` with the production env, fresh worker per arm, run dir
`qwen4-uma-prefill-exact-20261209/` (`pq1` statetest ABBA, `pq2` cold + held ABBA, `pq3` 64K ABBA, `cmpids.py`).

| Check | Production | Package 1 |
|---|---:|---:|
| fresh 4,352 IDs, PP | 403.8 / 419.2 | 493.8 / 490.6 |
| fresh 32,680 IDs, PP | 401.0 / 395.2 | 477.4 / 473.2 |
| fresh 65,280 code IDs, PP | 378.0 / 379.0 | 454.7 / 453.7 |
| 32,680 TG (128 IDs) | 37.53 / 37.40 | 37.56 / 37.31 |
| restored 32K holdouts, pooled TG (3 × 192) | 38.53 / 37.96 | 38.62 / 38.26 |

Identical in every arm: statetest IDs and SAVE SHA-256 A/B/C (`1a9ee1b0…`, `632add7a…`, `4099f5f3…`, the same as the
decode goal's reference), cold IDs at 4,352 and 32,680 with STOP/retry and SAVE/RESTORE replay, 576 holdout IDs and
drafts (85/105, 85/105, 82/109), the 64K output and its SAVE SHA-256. One first-request 4,352 decode in a package
arm ran 100 ms windows (TG 17.2); the repeat arm and all other requests were normal — the known first-request noise.

Cutover: `~/.local/share/strata-deployments/qwen4-780m-prefill-exact-e7637fd1/` via drop-in 95 (ELF SHA-256
`1bb6f12cb7d1a299c349b869b032ee0e7f56dfa832e31f241ba96e21ed73f2f0`). Live 32,722-ID counting request, two each:
PP 394.6 / 395.8 → **474.5 / 475.3**, TG 41.9 / 42.2 → 41.2 / 42.2, both answered 323. Smoke: text, solid-image
vision (green), text after vision, named tool call + follow-up (FERN-29). Rollback: point drop-in 95 at
`qwen4-780m-decode-accel-e73cf99a`, daemon-reload, restart.

## Package 2 qualification and cutover (2026-12-09)

Main `9913df06` (`Q6K_MUL24` + `Q8_NARROW`) + `ef9d08fb` (`SWIGLU_Q8`) + `facb5d91` (`ATTN_X8=1m`), reviewed via
`@general` across both `gfx1103` and `gfx1031` `q4_lite` Release builds and ISA inspection. Note: an initial fixed-`J=128`
`run_dense_q6k` (`pq2_2`) regressed small appends (`append13` 185 → 216 ms, holdouts `chunk=36..42` 293 → 310 ms);
adding narrow-`J` dispatch (`J ∈ {16, 32, 48, 64, 96, 128}`) eliminated the holdout append regression before cutover.

Candidate ELF `e883e908…` (built from `facb5d91`) with Package 1 + 2 env vs production Package 1 ELF `1bb6f12c…`
(`e7637fd1`) with Package 1 env, fresh worker per arm, run dir `qwen4-uma-prefill-exact-20261209/` (`pq2b_1` statetest
ABBA, `pq2b_2` cold + held ABBA via `qual2b.sh`, `pq2b_3` 64K ABBA, `cmpids.py`, all `stop-reasons.json == []`):

| Check | Package 1 (`e7637fd1`) | Package 2 (`facb5d91`) |
|---|---:|---:|
| fresh 4,352 IDs, PP | 487.6 / 480.0 | **501.9 / 509.7** |
| fresh 32,680 IDs, PP | 466.6 / 471.1 | **495.5 / 492.0** |
| 24,491 retry fresh IDs (on 8K prefix), PP | 467.0 / 462.5 | **485.7 / 483.6** |
| fresh 65,280 code IDs, PP | 452.2 / 452.4 | **469.7 / 471.4** |
| restored 32K holdout appends (`chunk=38/36/42`), ms | 292–295 / 289–299 / 307 | 294–295 / 294* / 304 |
| 32,680 TG (128 IDs) | 37.53 / 37.35 | 37.45 / 37.40 |
| restored 32K holdouts, pooled TG (3 × 192) | 37.67 / 38.59 | 38.55 / 38.48 |

\* One single-prompt OS/clock spike (507 ms) on `pq2b_2-held-6-P` prompt 2; all other holdout appends were 294–304 ms.

Identical in every arm and matching original `e73cf99a` (`pq1`/`pq2`/`pq3`): statetest 359 IDs and SAVE SHA-256 A/B/C
(`1a9ee1b0…`, `632add7a…`, `4099f5f3…`), cold 321 IDs at 4,352 / 32,680 / STOP-retry / SAVE-RESTORE replay, 576 holdout
IDs and drafts (`85/105`, `85/105`, `82/109`), and 64K output + SAVE SHA-256 (`307aba37ef897453…`).

Cutover: `~/.local/share/strata-deployments/qwen4-780m-prefill-exact-facb5d91/` via drop-in 95 (ELF SHA-256
`e883e908488e13683d7cb1f7c80b9efb96375ba011a782d4fe2fd8a82566fe06`), env `e7637fd1` + `STRATA_PHOENIX_ATTN_X8=1m
STRATA_PHOENIX_Q6K_MUL24=1 STRATA_PHOENIX_SWIGLU_Q8=1 STRATA_PHOENIX_Q8_NARROW=1`. Live 32,722–32,723-ID counting
(`livepair2.sh pk2-cutover`, two each): PP 477.2 / 471.4 → **493.1 / 493.4** (394.6 / 395.8 → 493.1 / 493.4 total from
`e73cf99a`, +24.8%), TG 41.3 / 42.2 → 41.3 / 41.3 (`255/255` drafts accepted), all answered 323. Smoke passed: text
(`323`), vision (`green`), text after vision (`323`), named tool call (`read_rollout_label`) + follow-up (`FERN-29`).
Rollback: point drop-in 95 at `qwen4-780m-prefill-exact-e7637fd1` (or `qwen4-780m-decode-accel-e73cf99a`),
`daemon-reload`, restart.

## Package 3 qualification and cutover (2026-12-09)

Main `50566505` (`STRATA_PHOENIX_Q8_REUSE=1`, `STRATA_PHOENIX_GR_MIX_TRIM=1`, `STRATA_PHOENIX_HC_WRITE_Q8=1`,
`STRATA_PHOENIX_HC_SILU_Q8=1`), reviewed via `@general` across both `gfx1103` and `gfx1031` `q4_lite` Release builds and
gfx1103 ISA disassembly. Note: an initial build of `gr_write_norm_rs_d4_kernel` (`t9`) differed by 1 ULP on FP16
halfway points because AMD Clang 24 contracted `(v * rs) * w` + `__float2half_rn` into single-rounded
`v_fma_mixlo_f16`; inserting `asm("" : "+v"(x))` restored stock double rounding (`v_mul_f32` + `v_mul_f32` +
`v_cvt_f16_f32`) and full bit-exact parity (`t9b`).

Candidate ELF `da52f9a1…` (built from `50566505`) with Package 1 + 2 + 3 env vs production Package 2 ELF `e883e908…`
(`facb5d91`) with Package 1 + 2 env, fresh worker per arm, run dir `qwen4-uma-prefill-exact-20261209/` (`t9pad` negative
control `STRATA_PF_PAD=1 STRATA_PF_GEMM=1`, `pq3a_1` statetest ABBA, `pq3a_2` cold + held ABBA via `qual2b.sh`,
`pq3a_3` 64K ABBA, `cmpids.py`, all `stop-reasons.json == []`, fresh guard warnings = 0):

| Check | Package 2 (`facb5d91`) | Package 3 (`50566505`) |
|---|---:|---:|
| fresh 4,352 IDs, PP | 519.5 / 514.6 | **531.8 / 527.1** |
| fresh 32,680 IDs, PP | 493.8 / 490.5 | **503.9 / 503.6** |
| 8,192 cancel fresh IDs, PP | 516.6 / 511.7 | **528.1 / 525.3** |
| 24,491 retry fresh IDs (on 8K prefix), PP | 485.6 / 479.1 | **489.7 / 494.7** |
| fresh 65,280 code IDs, PP | 470.9 / 470.3 | **479.6 / 481.8** |
| append 13 (`chunk=12`), ms | 196.0–197.6 / 191.9–192.7 | 193.8–195.2 / 191.3–194.1 |
| restored 32K holdout appends (`chunk=38/36/42`), ms | 294–295 / 293 / 307–309 | **292–293 / 290 / 304–306** |
| 32,680 TG (128 IDs, `55/71`) | 37.52 / 37.33 | 37.42 / 37.37 |
| restored 32K holdouts, pooled TG (3 × 192) | 38.52 / 37.80 | 38.06 / 37.58 |

Identical in every arm and matching original `e73cf99a` (`pq1`/`pq2`/`pq3`): `t9pad` negative control (`cfc37a4917ee`),
statetest 359 IDs and SAVE SHA-256 A/B/C (`1a9ee1b0…`, `632add7a…`, `4099f5f3…`), cold 321 IDs at 4,352 / 32,680 /
STOP-retry / SAVE-RESTORE replay (`d0d2aaaf0169`), 576 holdout IDs (`d16662215816`) and drafts (`85/105`, `85/105`,
`82/109`), and 64K output + SAVE SHA-256 (`307aba37ef897453…`).

Cutover: `~/.local/share/strata-deployments/qwen4-780m-prefill-exact-50566505/` via drop-in 95 (ELF SHA-256
`da52f9a1cd06d43e6eb91b3befa775789c85761d556ff24be814ff4720e78896`), env `facb5d91` + `STRATA_PHOENIX_Q8_REUSE=1
STRATA_PHOENIX_GR_MIX_TRIM=1 STRATA_PHOENIX_HC_WRITE_Q8=1 STRATA_PHOENIX_HC_SILU_Q8=1`. Live 32,722–32,723-ID counting
(`livepair2.sh pk3-cutover`, two each): PP 493.8 / 492.2 → **502.1 / 504.2** (**394.6 / 395.8 → 502.1 / 504.2** total
from `e73cf99a`, **+27.3%**, crossing the **500+ PP** research target), TG 41.6 / 42.1 → 41.4 / 42.1 (`255/255` drafts
accepted), all answered `323`. Smoke passed: text (`323`), vision (`green`), text after vision (`323`), named tool call
(`read_rollout_label`) + follow-up (`FERN-29`). Rollback: point drop-in 95 at `qwen4-780m-prefill-exact-facb5d91` (or
`e7637fd1` / `e73cf99a`), `daemon-reload`, restart.

## Rejected / negative

- Compact grid with J=128 only (no remainder tiles): no gain (the early-exit blocks of the group launches cost little).
- All tiles J=64: −14.5% routed MMQ, worse than P0's mixed widths. J=32 remainders: 4% slower than J=48.
- Attention, thread per cell with queries in LDS: LDS-bound (one 16-byte broadcast load per 4 FMAs), 1.08×; with 2 cells
  a thread the register file spills (256 VGPRs + scratch), 0.43×.
- Attention dot products left to the compiler's contraction: a harmless-looking restructure changed which product
  is fused and broke parity; the kernel writes the chain out (`fma(k0, q0, k1 * q1)`, then seven fused steps).
- Fused HC up + `gr_mix_r` (`STRATA_PHOENIX_HC_UPMIX_Q6K`): exact, but 14 ms vs 8 ms for MMQ + `gr_mix_r` even with an
  LDS transpose in the epilogue. Removed from code.
- Fast V dequant via f16-perm (`STRATA_PHOENIX_ATTN_X8=1v`): exact, but 1,056 vs 795 µs. Removed from code.
- Q8 narrow for `N = 64` (GDN beta/alpha): exact, but slower than stock MMQ; capped at `N <= 16`.
- Dense Q5_K at `J = 96/64` (`STRATA_PHOENIX_DENSE_J`): slower than `J = 128`. Removed from code.
- HC down + inject in one 260-row fallback tile: exact, 3.95 vs 3.31 ms.
- rocBLAS BF16 GEMM (router, PLE, indexer; ~3.1 s at 32K): not a sequential FMA chain (70% of outputs differ vs
  sequential FP32 FMA, likely StaggerU or dot2); exact replacement requires reverse-engineering Tensile `MT64x32x8`.

## Live plan

1. ~~Qualify P0 + A1 (+ exact merge v2) as package 1, cutover~~ — done, 32K 400 → 475 PP.
2. ~~Qualify `Q6K_MUL24` (multi-J) + `ATTN_X8=1m` + `SWIGLU_Q8` + `Q8_NARROW` (N≤16) as package 2, cutover~~ — done,
   32K 475 → **493–496 PP** (64K 452 → **470–471 PP**, 4K 484 → **502–510 PP**).
3. ~~Producer-fused `quantize_mmq_q8_1_f16` + HC traffic elimination (Package 3)~~ — done (`50566505`), 32K 493 →
   **504 PP** (live **502–504 PP**, 4K **527–532 PP**, 64K **480–482 PP**), crossing the 500+ PP research target.
4. Remaining optional headroom: remaining producer-fused `quantize_f16` (`gr_mix_r` → DS4 Q8_1, `gate_attn`/`gdn_out_norm`
   → Q8_1), faster `load_tiles` for IQ formats (~−1 s), exact BF16 GEMM replacement (~−2 s), `block_scores` and `gdn_rec`.
