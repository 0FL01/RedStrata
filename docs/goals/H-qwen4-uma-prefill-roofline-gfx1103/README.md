# H-qwen4-uma-prefill-roofline-gfx1103

Status: completed (deployed on `phoenix-nxm`). [Operator request](request.md), 2026-12-06.

## Summary

On **Radeon 780M (`gfx1103`, Ryzen 7 7840HS, 12 CU Wave32, 32 GiB UMA RAM, ROCm 10.2 / LLVM 24, `low-power` profile)** running original **Qwen4-35B-A3B UD-IQ3_S** (`Q4_0` KV, 200K capacity, direct SSD PLE, native W2 MTP, `--prefill 4096`), fresh 32K prefill throughput doubled from **285.79 tok/s (`114.65 s`) → 571.98 tok/s (`57.29 s`, 2.001×)** while eliminating all **120.67 GB** of logical expert weight copies and **35.57 s** of host staging.

All new paths are **opt-in**; default behavior is unchanged.

## Achievable WMMA roofline (`low-power`, gfx1103)

Measured with `wmma_roofline.hip` under the unchanged `low-power` platform profile on `phoenix-nxm`:

| Instruction | Measured throughput | Note |
|---|---:|---|
| `v_wmma_f32_16x16x16_f16_w32` | **11.12 TFLOPS** (45.27 ms) | ~2× faster than INT8 WMMA; chosen as the prefill compute primitive |
| `v_wmma_i32_16x16x16_iu8_w32` | **5.78 TOPS** (87.15 ms) | Half the rate of FP16 WMMA on gfx1103 under `low-power` |

## 32K fresh prefill progression

Fixed 32,767-token counting tape (`prompt-32k.ids`), 8 chunks of 4,096, 96 greedy decode tokens, guarded via `run_guarded.py`. Every arm matched **96/96 greedy output IDs** and **47/47 MTP drafts** against `base1`.

| Arm | Key change | Prefill ms | Prefill tok/s | Prompt copies | Host stager | Decode tok/s (p50 window) |
|---|---|---:|---:|---:|---:|---:|
| `base1` | Clean `84b011c8`, prod env | 114,653.6 | 285.79 | 120,671 MB | 35.57 s | 35.5 (51.39 ms) |
| `sw_combo0` | Existing opt-ins (`SELECT_WMMA`, `ATTN_MERGE_V2`, `GDN_HEAD/PP/NOY/CONVL2`, `PF_GEMM/PAD/HCDOWN`) | 98,092.7 | 334.04 | 120,671 MB | 35.4 s | 37.09 (51.02 ms) |
| `w1_f16q` | `+STRATA_DENSE_MMQ_F16_DIRECT=1` (direct FP16→Q8_1) | 92,494.2 | 354.26 | 120,671 MB | 35.4 s | — |
| `w3_q4wmma_v2` | `+STRATA_ATTN_Q4_WMMA=1` v2 (64-cell wave-indep K) | 87,993.0 | 372.38 | 120,671 MB | 35.4 s | 37.03 (50.93 ms) |
| `w4_uma_bf16` | `+STRATA_WMMA_GEMM=1` (BF16 WMMA dense) | 87,712.9 | 373.57 | 120,671 MB | 35.4 s | — |
| `w4_uma_gdn` | `+STRATA_GDN_CHUNKED=1` (enabled `__gfx1103__`) | 84,289.1 | 388.75 | 120,671 MB | 35.4 s | — |
| `w5_uma_live` | `+STRATA_UMA_MOE_WMMA=1` v1 (direct GGUF role pointers, 64-row) | 93,017.3 | 352.27 | **0.0 MB** | **0.0 ms** | 36.34 |
| `w6_uma_v2` | 128-row double-buffered `v_perm_b32` MoE | 84,713.1 | 386.80 | **0.0 MB** | **0.0 ms** | 36.68 (50.89 ms) |
| `w7_hc_q4v3` | `+STRATA_HC_FUSE_F16=1` + Q4 K `v_perm_b32` | 79,273.2 | 413.34 | **0.0 MB** | **0.0 ms** | — |
| `w9_pad_noq8` | LDS bank-conflict padding + Q4 V `v_perm_b32` + `NO_Q8=1` | 76,406.4 | 428.85 | **0.0 MB** | **0.0 ms** | — |
| `w10_v4` | `32N×64K` zero-spill GU MoE + wave-indep V Q4 WMMA (`NO_Q8=0`) | 71,237.0 | 459.97 | **0.0 MB** | **0.0 ms** | — |
| `w11_500` | `32N×128K` zero-spill Down MoE + full-`T` Q4 WMMA + fused `gr_write_norm_rs` (`f16img=2`) | 66,802.1 | 490.51 | **0.0 MB** | **0.0 ms** | 35.54 (51.50 ms) |
| `w12_500plus` | Q4 WMMA v4 (padded LDS, 2-block K decode, `-1032` bias, aliased `sk_w`/`sv_w`) + dense MMQ `kRows=4096` + shared `xq` (`wd`/`wi`) | 58,192.3 | 563.08 | **0.0 MB** | **0.0 ms** | 31.72–35.81 (51.15 ms) |
| `w13_down64n` | `64N`-per-block Down MoE (2×32N sub-tiles sharing `sgrid`/`ssign` LDS) | **57,287.0** | **571.98** | **0.0 MB** | **0.0 ms** | 33.37 (51.08 ms) |

## Profile breakdown (`rocprofv3`, `w12_prof`, 554.79 tok/s traced)

Total GPU kernel time fell from **110.47 s** (baseline) → **60.72 s** (`w12_prof`):

| Bucket | Baseline | `w12_prof` | Notes |
|---|---:|---:|---|
| Dense FP16 WMMA (`pfg::kernel_bk64` + `<128,32>` + `dequant`) | ~17.5 s | **17.61 s** (29.0%) | `pfg::kernel_bk64` 14.33 s (~7.75 TFLOPS, 70% of 11.12 TFLOPS roof) |
| UMA Direct-Role MoE (`moe_role_gu_silu_wmma` + `moe_role_down_wmma`) | 21.46 s GPU + 35.57 s CPU | **14.76 s** (24.3%) | 0.0 MB copies, 0.0 ms host stager, zero register spill (`V=136..168`) |
| QSA Q4_0 Attention (`attn_prefill_q4_wmma_kernel`) | 23.03 s (20,143 calls) | **6.76 s** (11.1%) | Single-pass, `n=80`, zero scratch/merge (**3.41× faster**) |
| HC `gr_write_norm_rs` + `gr_mix_r` | 10.81 s | **5.59 s** (9.2%) | ~90% of 86.3 GB/s DRAM bandwidth (231 + 210 GB) |
| Q8_0 HC projections (`mul_mat_q<8>` + `quantize_mmq_q8_1_f16`) | 10.8+ s (incl. f16→f32) | **3.56 s** (5.9%) | `n=1760` (down from 7,080), shared `xq` for `wd`/`wi` |
| GDN chunked WMMA (`conv_l2` + `wmma_scan` + `wmma_prep`) | 8.97 s | **3.14 s** (5.2%) | Enabled `__gfx1103__` in `STRATA_GDN_WMMA` (**2.86× faster**) |
| BF16 WMMA dense (`gemm_wmma_64x64_4w<bf16>`) | 2.97 s (`Cijk`) | **1.48 s** (2.4%) | **2.0× faster** |
| QSA block scoring (`block_scores_wmma_kernel`) + `block_topk` | 6.86 s | **1.60 s** (2.6%) | Enabled `gfx_arch_is_gfx11_wmma` (**4.3× faster**) |
| `moe_combine4` + misc | ~3.0 s | **~6.2 s** (10.2%) | Includes decode kernels in traced run |

## Quality, SAVE/RESTORE, and approximate arithmetic validation

Because FP16 WMMA attention, chunked GDN, BF16/FP16 WMMA GEMMs, and direct-role FP16 WMMA MoE change reduction order and intermediate rounding relative to the FP32/INT8 baseline, we validated beyond the counting tape on a **fresh 32,680-token English/code prefix (`enmix-prefix.ids`) + `SAVE` + `RESTORE` + 3 independent 128-token holdouts** (`qual-base` vs `qual-w13`, same binary, flags OFF vs ON):

- **Fresh 32,680-token prefill**: `base` **114,860.8 ms (284.5 tok/s, `experts_streamed=79624`)** vs `w13` **57,681.0 ms (566.6 tok/s, `experts_streamed=0`, 1.991× faster)**.
- **SAVE/RESTORE**: both saved and restored all 32,680 cells cleanly across all 3 holdout tasks.
- **Holdout completions (3 × 128 tokens, greedy)**:
  - Task 0 (DB index latency regression): first diff at token 32 (`"before"` vs `**before**`), 58/68 vs 57/70 drafts accepted.
  - Task 1 (Python `merge_sorted` lazy iterator): first diff at token 6 (import order `Iterable, TypeVar, Iterator` vs `Iterator, TypeVar, Iterable`), 57/69 vs 59/67 drafts accepted.
  - Task 2 (GPU buffer reuse PR review): **53 consecutive identical tokens** before first diff, 53/74 vs 55/71 drafts accepted.
  - **Pooled English/code decode**: `base` **34.89 tok/s** (168/211 = 79.6% drafts) vs `w13` **35.73 tok/s** (171/208 = 82.2% drafts).

## P7: Decode findings on gfx1103

- Steady W2 decode (`p50 51.08 ms/window`, `35–38 tok/s`) is already at **73–99% of the 86.3 GB/s DRAM bandwidth** across routed experts (63.3 GB/s), Q5 GDN projections (80.4 GB/s), and the Q6_K target head (85.7 GB/s).
- Prefill WMMA kernels (`M >= 16`) do not accelerate `M = 2` decode windows, which remain memory-bandwidth-bound.
- Repricing W3 (`--spec 3`) with direct-GGUF GPU roles + `STRATA_PHOENIX_Q6_W34=1` (4.90 ms W3 head) is a viable future path toward 40–45+ tok/s on code/structured outputs, but `--native-mtp` on `main` is currently gated to `--spec 2` and requires a qualified W3 chain/rollback implementation first.

## Failed / abandoned directions

- **`STRATA_DENSE_WMMA=1` (`dense_q_wmma_128x64_4w<8>`)**: slower than `mul_mat_q<8>` (4.70 s vs 3.29 s) because HC `inject` has `N = 4`; removed.
- **`STRATA_DENSE_MMQ_NO_Q8=1`**: routing Q8_0 dense projections to `gemm_wmma_64x64_4w<_Float16>` was +1.54 s slower net; removed.
- **MoE v3 single-buffered `raw_lds` superblock staging**: +6.29 s slower than double-buffered v2 due to 2 barriers per K-tile and halved occupancy.
- **`--prefill 8192` post-UMA**: 409.35 tok/s vs 428.85 tok/s at `--prefill 4096` (worse L2/memory pressure).
- **`STRATA_PF_BK64=0`**: 552.62 tok/s vs 563.08 tok/s with `BK64=1` (+1.10 s slower).
