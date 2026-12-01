# RedStrata — RDNA3 (`gfx1103`) Native Decode RECON & Optimization Plan

Date: 2026-12-01  
Target hardware: **Radeon 780M (`gfx1103`, 12 CU, Wave32, 4 GiB UMA carveout + 27 GiB DDR5)**, Ryzen 7 7840HS, Fedora 45 (`7.3.6-300.fc45.x86_64`), HIP/TheRock `7.13.26193` (`clang 23.0.0git`).  
Target model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11.4 GB, 704 tensors, 24 physical layers / 48 logical visits / 384 routed experts per token, raw Q5_K output head).  
Donor pins inspected: `Niko1221/Strata @ 8db8753d` (`.artifacts/donors/strata`), `RedStrata @ d99932a9`.  
Baseline (4K context, bare W1): **13.36–13.46 tok/s** (untraced), **84.83 ms/tok wall** / **68.54 ms/tok GPU kernel union** / **16.29 ms/tok uncovered gap** (traced, `rdna3-decode-pilot/baseline-trace.json`).

---

## 1. Executive Summary & Measured Bandwidth Floor

All microbenchmarks were compiled with `.venv/bin/hipcc -O3 --offload-arch=gfx1103` and run directly on `phoenix-nxm` (`gfx1103`) against **real GGUF weight tensors** from `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (rotating across working sets of 28–318 MB to exceed the 2 MiB L2 cache).

- **Measured DDR5 effective bandwidth ceiling (`hipMalloc`)**: **~79.6 GB/s** (`bf16_2rows_wave_vec8`).
- **Measured zero-copy `hipHostRegister(mmap GGUF)` bandwidth**: **45.4 GB/s** (64% of `hipMalloc` — viable for cold MoE experts without host copies or CPU fallback).
- **Combined W1 decode savings potential (4K)**:
  - Kernel optimizations (P1 + P2 + P3): **~20–24 ms/tok** off the 68.54 ms GPU kernel union.
  - UMA zero-copy + device-side routing + HIP Graphs (P8 + P5): **~8–12 ms/tok** off the 16.29 ms uncovered gap / 48 `hipEventSynchronize` stalls / 1,210 ungraphed launches.
  - **Projected 4K W1 decode throughput**: **~20–23 tok/s** (up from 13.4 tok/s, **+50–70%**), before speculative verification (P6).

---

## 2. Differential RECON & Hardware Experiments (P1–P8)

### P1. BF16 GEMV (`attn_rel.weight`) & F32 GEMV (`ffn_gate_inp.weight`)

- **Donor**: `Strata/engine/src/kernels/cuda/bf16_gemv.cu` (`8db8753`) — `bf16_gemv_warp_kernel` (1 Wave32/row).
- **RedStrata dispatch**: `src/poly/engine.cpp:4109` (`Engine::lin_raw`) -> `gemv_bf16()` -> `src/poly/kernels.cu:89` (`gemv_kernel<uint16_t>`).
- **Real shapes & frequency**: `blk.*.attn_rel.weight` (24× BF16 `2304×384`, 1.77 MB/call, **48 calls/tok**, traced **4.843 ms/tok**); `attn_sink_proj.weight` (24× BF16 `2304×24`); `attn_{k,v}_conv_proj.weight` (4× BF16 `2304×32`).
- **Bottleneck**: `sum_threads(2304)` selects **1024 threads/row** (32 waves/block × 384 blocks = 393,216 threads on 12 CUs) with scalar `uint16_t` loads and two `__syncthreads()` in `block_sum`, achieving only **21.7 GB/s**.
- **gfx1103 microbenchmark (`bench_p1_bf16.hip`, rotating all 24 real `attn_rel.weight` = 42.5 MB)**:

| Kernel | µs / call | 48 calls (ms/tok) | Effective BW | VGPR / LDS | Max abs diff |
|---|---:|---:|---:|---:|---:|
| `stock_1024_lds` | 82.11 | 3.94 | 21.7 GB/s | 10 / 128 B | 0.00e+00 |
| `bf16_warp_scalar` (donor style, 32t/r) | 39.45 | 1.89 | 45.1 GB/s | — | 2.98e-07 |
| `bf16_warp_vec8` (`uint4` 8×BF16, DPP) | 23.22 | 1.11 | 76.6 GB/s | 22 / 0 B | 2.98e-07 |
| **`bf16_2rows_wave_vec8`** (2 rows/Wave32, `uint4`) | **22.36** | **1.07** | **79.6 GB/s** | **29 / 0 B** | **2.98e-07** |
| `bf16_4rows_wave_vec8` (4 rows/Wave32) | 28.42 | 1.36 | 62.6 GB/s | 34 / 0 B | 2.98e-07 |
| `bf16_multiwave_64_vec8` (2 waves/row) | 22.62 | 1.09 | 78.6 GB/s | — | 2.38e-07 |
| `bf16_multiwave_128_vec8` (4 waves/row) | 24.20 | 1.16 | 73.5 GB/s | 20 / 16 B | 2.68e-07 |

- **F32 router check (`ffn_gate_inp.weight`, 24× F32 `2304×128`, 28.3 MB rotating)**:
  - `stock_f32_rows_256`: **15.52 µs/call** (76.6 GB/s) vs `f32_warp_vec4` **16.44 µs/call** (72.3 GB/s) vs `f32_2rows_wave_vec4` **16.91 µs/call** (70.3 GB/s).
  - **Decision**: Keep `gemv_rows_kernel` for `n_out <= 128` (more blocks per CU on 12 CUs). Deploy `bf16_2rows_wave_vec8` (3.67× speedup, **~2.9–3.7 ms/tok** E2E saving) for BF16 `n_out >= 128` and `bf16_multiwave_64_vec8` for small `n_out` (`24`, `32`).

---

### P2. Native RDNA3 MMVQ Transplant (`rdna_mmvq.cu`)

- **Donor**: `Strata/engine/src/kernels/cuda/rdna_mmvq.cu` (`8db8753`) — `rdna_q6k_kernel<NC>`, `rdna_kq_kernel<FMT, NC>` (`FMT` = 12 Q4_K, 13 Q5_K, 23 IQ4_XS, 21 IQ3_S), `rdna_q6k_mmvq2`, `rdna_kq_mmvq2`. Absent from `RedStrata`.
- **RedStrata dispatch**: `src/poly/engine.cpp:4129–4152` (`Engine::lin_raw`) -> `native_mmvq()` / `native_mmvq_segments()`. Note `head_warps_` only matches `GGML_TYPE_Q6_K`, so the raw `Q5_K` head falls through to `native_q5_k_mmvq_kernel<false>` (128t/block per row, 201,024 blocks, LDS `partial` + `__syncthreads()`).
- **Real shapes & frequency (traced)**:
  - `output.weight` Q5_K (`2304×201024`, 318.4 MB): 1 call/tok = **5.867 ms/tok** (plus 7 dense Q5_K = **0.60 ms/tok**).
  - `native_mmvq_segments_kernel<14>` (Q6_K, 43 calls/tok): **6.083 ms/tok**.
  - `native_q6_k_mmvq_kernel<false>` (32 calls/tok): **3.051 ms/tok**.
  - `native_mmvq_segments_kernel<13>` (Q5_K, 29 calls/tok): **2.718 ms/tok**.
  - `native_q4_k_mmvq_kernel<false>` (30 calls/tok): **2.527 ms/tok**.
  - `native_iq4_xs_mmvq_kernel<true, 4>` (18 calls/tok): **1.198 ms/tok**.
  - **Total K-quant / IQ4_XS dense + head**: **~22.04 ms/tok**!
- **Bottleneck**: Multi-warp-per-row blocks (`WARPS=4`, 128 threads/row) with LDS `partial[3][32]` + `__syncthreads()` instead of 1 Wave32 per row with register-level DPP `wsum32` (`__builtin_amdgcn_update_dpp` + `__builtin_amdgcn_permlanex16`), yielding only ~37–38 GB/s.
- **gfx1103 microbenchmark (`bench_p2_p4_p6_mmvq.hip`, real GGUF tensors)**:

| Tensor & Kernel | Time | Effective BW | Speedup | Max abs diff |
|---|---:|---:|---:|---:|
| `output.weight` Q5_K (`2304×201024`, 318.4 MB) — `stock_q5k_128t` (T=1) | 8.33 ms | 38.2 GB/s | 1.00× | ref |
| `output.weight` Q5_K — `rdna_q5k_1row` (T=1) | 4.90 ms | 64.9 GB/s | 1.70× | 1.43e-06 |
| **`output.weight` Q5_K — `rdna_q5k_2rows` (T=1)** | **4.85 ms** | **65.7 GB/s** | **1.72×** | **1.43e-06** |
| **`output.weight` Q5_K — `rdna_q5k_1row` (T=4 verify)** | **7.95 ms** | — | **4.19×** vs 4×stock | — |
| `attn_q` Q6_K (8× `2304×3072`, 46.4 MB rotating) — `stock_q6k_128t` (T=1) | 156.6 µs | 37.1 GB/s | 1.00× | ref |
| **`attn_q` Q6_K — `rdna_q6k_1row` (T=1)** | **80.0 µs** | **72.6 GB/s** | **1.96×** | — |
| `attn_q` Q6_K — `rdna_q6k_2rows` (T=1) | 83.4 µs | 69.6 GB/s | 1.88× | — |
| **`attn_q` Q6_K — `rdna_q6k_1row` (T=4 verify)** | **90.9 µs** | — | **6.90×** vs 4×stock | — |

- **Estimated E2E saving (W1)**: **~6.5–8.0 ms/token** (transplanting `rdna_mmvq.cu` + adding a Wave32 `segments` wrapper for Q6_K/Q5_K/Q4_K/IQ4_XS, and enabling `Q5_K` at `ncols=1` without requiring `STRATA_RDNA_KQ_ALL`).

---

### P3. IQ4_NL Down & IQ2/IQ3 Gate/Up MoE Slot Kernels

- **Donor / RedStrata**: `src/kernels/cuda/native_mmvq.cu:1782` (`native_mmvq_slots_kernel<SmallTraits<IQ4NLBlock, 4>, 2>`) and `src/kernels/cuda/iq_kernels.cu:3510` (`mmvq_slots_kernel<16/17/18/21/22>`).
- **Real shapes & frequency (traced)**:
  - **IQ4_NL down**: 21 layers (`1152×2304`, 1.493 MB/expert, 44 visits/tok) = **12.303 ms/tok** (#1 single kernel!).
  - **IQ2/IQ3 gate/up**: `IQ3_XXS` (4.475 ms), `IQ3_S` (3.450 ms), `IQ2_S` (2.621 ms), `IQ2_XXS` (2.538 ms), `IQ2_XS` (1.889 ms) = **14.973 ms/tok** total (`2304×2304`).
- **Bottlenecks**:
  1. **IQ4_NL (`K=1152`, 36 blocks)**: `blocks_per_row * T = 36 * 4 = 144 > 32`, so `native_mmvq_slots_warp_kernel` is skipped. `native_mmvq_slots_kernel` launches 8 waves/block (256 threads, `BPI=64`) where **3.5 of 8 waves do zero iterations**, yet all 8 waves pay LDS `partial[7][2][32]` + `__syncthreads()` + scalar LUT lookups.
  2. **IQ3_S / IQ2_*/IQ3_XXS gate/up**: `mmvq_slots_kernel` reads lookup grids (`iq3s_grid` etc.) from global/constant memory per lane, serializing on constant/L1 cache instead of staging the 1–4 KiB grid in LDS, and uses 128t/block (4 waves).
- **gfx1103 microbenchmarks (`bench_p3_p8_moe.hip` & `bench_p3b_iq3s_p4_q5k.hip`, real GGUF experts)**:

| Kernel (8 routed experts/visit, rotating across 64/32 real experts) | µs / visit | Est. ms/tok | Effective BW | VGPR / LDS | Speedup |
|---|---:|---:|---:|---:|---:|
| **IQ4_NL `1152→2304` (11.94 MB/visit, 44 visits/tok)** | | | | | |
| `stock_256t_rows2` (WARPS=8, 3.5 idle waves) | 562.5 | 24.75 | 21.2 GB/s | 24 / 1792 B | 1.00× |
| `stock_128t_rows1` (WARPS=4) | 375.5 | 16.52 | 31.8 GB/s | — | 1.50× |
| `rdna3_4lpb_1row_wave` (`perm` LUT + `sudot4`, 0 LDS) | 170.6 | 7.51 | 70.0 GB/s | — | 3.30× |
| **`rdna3_4lpb_2rows_wave`** (2 rows/Wave32, 0 LDS) | **162.3** | **7.14** | **73.6 GB/s** | **31 / 0 B** | **3.47×** |
| **`rdna3_2lpb_4rows_wave`** (4 rows/Wave32, 0 LDS) | **161.6** | **7.11** | **73.9 GB/s** | — | **3.48×** |
| **IQ3_S `2304→2304` (18.25 MB/visit, 32 experts = 73 MB rotating)** | | | | | |
| `stock_iq3s_slots` (const grid, 128t/block) | 716.9 | — | 25.5 GB/s | — | 1.00× |
| **`rdna3_iq3s_lds_1row`** (LDS `s_grid[512]`, 256t/block, DPP) | **330.3** | — | **55.2 GB/s** | — | **2.17×** |
| `rdna3_iq3s_lds_2rows` (LDS `s_grid[512]`, 2 rows/wave) | 386.8 | — | 47.2 GB/s | — | 1.85× |

- **Estimated E2E saving (W1)**: **~5.0–5.2 ms/tok** (IQ4_NL down) + **~5.5–7.0 ms/tok** (LDS-staged LUTs + Wave32 DPP for IQ3_XXS / IQ3_S / IQ2_S / IQ2_XXS / IQ2_XS gate/up) = **~10.5–12.2 ms/tok**.

---

### P4. Packed Layouts & Output Head (Falsified on `gfx1103`)

- **Donor / RedStrata**: `STRATA_Q8_PACKED` and `STRATA_Q6_PACKED` exist in `src/kernels/cuda/native_mmvq.cu:2352–2686` but are **not wired** into `strata-poly`.
- **gfx1103 hardware test (planar repacking vs raw)**:
  - **Planar Q5_K output head** (`w_qs` + `w_qh` + `w_scdm` planes, 318.4 MB): **6.13 ms** (52.0 GB/s) vs raw `rdna_q5k_2rows` **4.85 ms** (65.7 GB/s) — **26% SLOWER** (3 disjoint DRAM page/TLB streams across 318 MB vs 3 contiguous 64B cache lines per raw superblock).
  - **Planar IQ4_NL** (`w_qs` 16B aligned + `w_d` plane): **167.1 µs/visit** (71.5 GB/s, 35 VGPR) vs raw `rdna3_4lpb_2rows_wave` **162.3 µs/visit** (73.6 GB/s, 31 VGPR) — **3% SLOWER**.
- **Decision**: **Do NOT adopt planar weight repacking on `gfx1103`.** Raw superblocks with Wave32 DPP kernels already hit 66–74 GB/s without extra memory copies or TLB pressure.

---

### P5 & P8. Execution Graph, UMA Zero-Copy & Device-Side Routing

- **P5 Root Cause (`src/poly/engine.cpp:5568`, `4600`, `6175`)**:
  - `Engine::eval()` takes an early return for `looped_` (`Inkling2::run_visits`), **completely bypassing** `Engine::eval`'s HIP Graph capture/replay machinery (`opt_.graphs`). Only the final `tail_` logits step uses `hipGraphLaunch` (1/tok).
  - Inside `run_visits()`, all 48 visits execute ~1,210 ungraphed `hipLaunchKernel` calls (12.46 ms API overhead) and **48 unconditional `hipEventSynchronize` calls per token** (`Engine::moe()` waits for router scores on host to run the CPU/GPU expert split).
- **P8 Hardware Test on `gfx1103` (`bench_p3_p8_moe.hip`, 95.5 MB real IQ4_NL experts with `rdna3_iq4nl_2lpb<2>`)**:

| Allocation Mode | µs / visit (8 experts) | Effective BW | Notes |
|---|---:|---:|---|
| `hipMalloc` (VRAM/GTT device) | **168.7 µs** | **70.8 GB/s** | Use for hot resident experts (~83%) |
| `hipHostMallocMapped` | 270.6 µs | 44.1 GB/s | Coherent system RAM |
| **`hipHostRegister(mmap GGUF, ReadOnly \| Mapped)`** | **263.0 µs** | **45.4 GB/s** | **Zero-copy GPU execution directly from mmap GGUF!** |

- **Key architectural unlock**: Because cold experts (~17% of experts not in `hipMalloc`) can execute **directly on the GPU via `hipHostRegister(mmap GGUF)` at 45.4 GB/s** (~33 µs/expert, faster than CPU + sync!), every layer's 128 experts can be represented by a single device pointer table (`d_exp_ptrs[128]`: `hipMalloc` pointer for hot, `hipHostGetDevicePointer(mmap)` for cold).
  - This enables **100% GPU-side top-8 routing** (`sigmoid(logit) + bias`, top-8, normalize weights -> write 8 expert pointers/IDs directly on device).
  - Eliminates **all 48 `hipEventSynchronize` calls per token** and CPU/GPU split arithmetic divergence!
  - Unlocks **full-pass HIP Graph capture** across all 48 visits (cutting ~1,210 host kernel launches down to 1–4 graph launches per token).
  - **Estimated E2E saving**: **~8–12 ms/token** (plus exact GPU arithmetic across all 128 experts regardless of placement!).

---

### P6. RDNA3 WMMA — Multi-Token Decode & DFlash2 Verifier

- **Donor**: `Strata/engine/src/kernels/cuda/rdna_mmvq.cu:280` (`rdna_q80_wmma_t8_kernel`, direct `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`, zero rocWMMA dependency) and `hip_unsloth_wmma.cu`.
- **gfx1103 hardware test (`bench_p2_p4_p6_mmvq.hip`, real `blk.5.attn_output.weight` Q8_0 `3072×2304`, 7.52 MB)**:
  - `T=4`: **149.6 µs** (0.38 TOPS, 50.3 GB/s)
  - `T=8`: **149.3 µs** (0.76 TOPS, 50.4 GB/s)
  - `T=16`: **151.4 µs** (1.50 TOPS, 49.7 GB/s)
- **Impact**: Flat latency from `T=4` to `T=16`. Combined with `rdna_q6k_kernel<NC>` (**6.90×** at T=4) and `rdna_kq_kernel<13, NC>` (**4.19×** at T=4 on Q5_K head), this directly cuts the 113.3/203.7 ms DFlash2 target verification bottleneck once the loaded-W1 vs W2 divergence (ID 49) is isolated.

---

### P7. Inkling Attention (`src/poly/inkling_attend.cu`)

- **RECON**: `ink_wmma_kernel` and `ink_attend_batch` do not exist in `RedStrata` or `Strata @ 8db8753`.
- **Current dispatch**: `decode_q8_kernel<8, false, 0>` (**3.639 ms/tok**) + `decode_combine_kernel` (**0.442 ms/tok**) = **4.08 ms/tok** (5.9% of GPU time at 4K). Note `STRATA_INKLING_LANE_PROB` / `FLASH_LEAN` / `FLASH_H2` in `inkling_attend.cu:1237` are explicitly gated to `gfx_arch_is_rdna2` and disabled on `gfx1103`.
- **Priority**: Low for 4K serial decode (4.08 ms/tok). At 64K context (where decode drops from 13.4 to 10.64 tok/s = +19.5 ms/tok across the 8 global visits), KV bandwidth dominates the long-context delta; optimize **KV-group head reuse** (3 query heads sharing 1 K/V load per KV head in `decode_q8_kernel`) after P1–P3 and P5/P8 land.

---

## 3. Atomized Implementation Plan (Sorted by Expected E2E Impact on 4K Decode)

| Priority | Task | Target Files | Est. 4K Saving | Parity / Gate |
|---:|---|---|---:|---|
| **1** | **P3a: RDNA3 Wave32 IQ4_NL down slots** (`rdna3_4lpb_2rows_wave`, `__builtin_amdgcn_perm` LUT + `sudot4`, 0 LDS) | `src/kernels/cuda/native_mmvq.cu` (`launch_slots`) | **~5.0–5.2 ms/tok** | Exact greedy IDs + leaf `<1e-6`, gate `gfx_arch_is_rdna3` |
| **2** | **P3b: RDNA3 LDS-grid IQ2/IQ3 gate/up slots** (stage `iq3s`/`iq3xxs`/`iq2s`/`iq2xxs`/`iq2xs` grids in LDS, 8 waves/block, DPP `wsum32`) | `src/kernels/cuda/iq_kernels.cu` (`slots_of`, `mmvq_slots_kernel`) | **~5.5–7.0 ms/tok** | Exact greedy IDs + leaf `<1e-6`, gate `gfx_arch_is_rdna3` |
| **3** | **P2: Transplant `rdna_mmvq.cu` + Wave32 `segments`** (`rdna_q6k_kernel`, `rdna_kq_kernel<12/13/23>` for Q6_K/Q5_K/Q4_K/IQ4_XS dense + Q5_K `output.weight` head + `native_mmvq_segments` Wave32 path) | `src/kernels/cuda/rdna_mmvq.cu`, `src/kernels/cuda/native_mmvq.cu`, `src/poly/engine.cpp` | **~6.5–8.0 ms/tok** | Exact greedy IDs, enables `T=1..8` for both W1 and DFlash2 |
| **4** | **P8 + P5a: UMA zero-copy cold experts + GPU-side top-8 routing** (`hipHostRegister(mmap)` device pointers for non-resident experts + device top-8 + indirect `MmvqSlots` -> remove all 48 `hipEventSynchronize` calls) | `src/poly/engine.cpp`, `src/poly/inkling2.cu`, `src/poly/kernels.cu` | **~5.0–8.0 ms/tok** | Opt-in flag first; eliminates CPU/GPU arithmetic split |
| **5** | **P5b: HIP Graph capture for `Inkling2::run_visits`** (record/replay 48-visit graph once routing is 100% device-side, cutting 1,210 `hipLaunchKernel` calls/tok) | `src/poly/inkling2.cu`, `src/poly/engine.cpp` | **~3.0–4.0 ms/tok** | Requires Task 4 (zero host syncs inside visits) |
| **6** | **P1: RDNA3 vectorized BF16 GEMV** (`bf16_2rows_wave_vec8` for `n_out >= 128`, `bf16_multiwave_64_vec8` for `n_out < 128`) | `src/poly/kernels.cu` (`gemv_bf16`) | **~2.9–3.7 ms/tok** | Exact greedy IDs + leaf `2.98e-7` on `attn_rel.weight` |
| **7** | **P5c: Controller & norm/Q8_1 fusion** (fuse `control_out` + `rms_norm` + `q8_1`, optimize `control_out3_kernel` 1.59 ms/tok + `gemv_rows_segments_kernel` 1.22 ms/tok) | `src/poly/inkling2.cu`, `src/poly/kernels.cu` | **~1.0–1.8 ms/tok** | Leaf parity + greedy IDs |
| **8** | **P7: Long-context (64K+) attention KV-group reuse** (3 Q heads share 1 Q8_0 K/V read in `decode_q8_kernel`, qualify `LANE_PROB`/`FLASH_H2` on RDNA3 prefill) | `src/poly/inkling_attend.cu` | **~0.5 ms @ 4K / ~4–6 ms @ 64K** | Separate 4K & 64K untraced A/B |
| **9** | **P6: Multi-token WMMA verifier (`rdna_q80_wmma_t8_kernel` + `rdna_kq_kernel<NC=4..8>`)** | `src/kernels/cuda/rdna_mmvq.cu`, `src/poly/dflash2/runtime.hip` | **3–5× faster DFlash2 verify** | After isolating DFlash2 loaded-W1 vs W2 ID 49 divergence |

> **Rejected / Skipped**: P4 planar weight repacking for Q5_K (−26%) and IQ4_NL (−3%) on `gfx1103`; changing F32 `ffn_gate_inp` (`2304×128`) away from `gemv_rows_kernel` (−6%).

---

## 4. Iterative E2E Implementation Results (`gfx1103`, 4K / 128 greedy)

All runs used `strata-poly` (`build-gfx1103-rocm713`, `STRATA_INKLING_FLASH=1`, `STRATA_INKLING_DECODE=1`), `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, Q8_0 KV, `--vram-reserve-mib 3072 --expert-swaps 0 --temperature 0 --lookup 0 --no-draft`, `prompt-4096.ids`, 2,543/3,072 VRAM experts, `strata` service stopped.

| Iteration | Commit | Change | Decode (tok/s) | Interval p50 (ms) | Interval p90 (ms) | Delta vs Baseline | Decision |
|---|---|---|---:|---:|---:|---:|---|
| Baseline | `d99932a9` | Stock RDNA3 baseline | 13.49 | 73.065 | 74.533 | — | Reference |
| **Iter 1 (P1)** | `82f5b164` | Vectorized `uint4` Wave32 BF16 GEMV (`src/poly/kernels.cu`) | **14.08** | **69.851** | **72.097** | **+4.4% / −3.21 ms** | **Shipped** |
| **Iter 2 (P3a)** | `3a3d57ae` | Wave32 2-row/wave `IQ4_NL` down slots (`src/kernels/cuda/native_mmvq.cu`) | **14.75** | **66.635** | **68.598** | **+9.3% / −6.43 ms** | **Shipped** |
| **Iter 3 (P2)** | `d454fb60` | Wave32 `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` + Q5_K head + `segments` (`native_mmvq.cu`) | **15.47** | **63.554** | **65.673** | **+14.7% / −9.51 ms** | **Shipped** |
| Iter 4a (P3b) | reverted | LDS-staged `EdGrid` in `Split<16/17/18/21/22>` slots (`iq_kernels.cu`) | 15.43 | 63.692 | 65.233 | 0.0% vs Iter 3 (128/128 exact) | **Rejected** (neutral) |
| Iter 4b (P3b) | reverted | 32-lane/superblock LDS `IQ3_S`/`IQ3_XXS` slots (`iq_kernels.cu`) | 15.10 | 65.134 | 66.914 | −2.4% vs Iter 3 (+1.58 ms) | **Rejected** (scalar byte loads & LDS bank conflicts slower than stock 8-lane/sb `get_int_b2`) |
| **Iter 5 (P8)** | `6c6790d8` | Opt-in `STRATA_RDNA3_UMA_EXPERTS=1`: zero-copy `cudaHostRegisterReadOnly\|Mapped` for uncached mmap experts (`src/poly/engine.{hpp,cpp}`) | **15.76** | **62.367** | **63.477** | **+16.8% / −10.70 ms** | **Shipped** (145/145 supported uncached experts mapped; 128/128 exact vs Iter 3) |
| Iter 6/6b (P5a) | reverted | Device-side top-8 router (`MmvqIds`) without HIP Graph capture | 15.29–15.49 | 63.52–64.11 | 64.59–65.17 | −1.7% to −3.0% vs Iter 5 | **Rejected standalone** (host `router wait` already overlaps GPU; 45 extra launches + `MmvqIds` indirection adds +1.15 ms/tok; revisit only with P5b HIP Graphs) |
| **Iter 7 (IQ1_S)** | `a1a4676e` | GPU `vec_dot_iq1_s_q8_1` (`Fmt<19>`, `iq_kernels.cu` + `native_mmvq.cu`) + `STRATA_RDNA3_UMA_EXPERTS=1` | **17.18** | **56.950** | **57.888** | **+27.4% / −16.12 ms** | **Shipped** (100.0% GPU experts: 2,670 VRAM + 402 UMA; CPU experts `2.6 → 0.0 ms/tok`; prefill `154.1 → 189.3 tok/s`, TTFT `26.58 → 21.64 s`) |
| **Iter 7 + Fusions** | `a1a4676e` | Above + `STRATA_INKLING_NORM_Q8=1`, `STRATA_INKLING_TAIL_MOE=1`, `STRATA_INKLING_ROUTE_DUAL=1` | **17.28** | **56.549** | **57.588** | **+28.1% / −16.52 ms** | **Verified** (128/128 exact vs Iter 7; prefill **190.4 tok/s**, TTFT **21.51 s**) |
| Iter 8 (P5b) | reverted | Opt-in HIP Graph capture for all 48 visits (`d_pos_` + Wave32 GPU top-8 router + `TailSum::dw`) | 17.20 | 56.550 | 57.617 | 0.0% p50 vs Iter 7+F | **Rejected** (~1 ms untraced host launch saving fully offset by `MmvqIds` + 45 GPU router kernels; chunk-boundary re-captures cost ~30 ms) |
| **Iter 9 (P7)** | `a7096225` | Auto CU-matched `q8_chunk()` on RDNA3 (`clamp(multiProcessorCount, 12, 128)`, `inkling_attend.cu`) | **17.37** | **56.336** | **57.388** | **+28.8% / −16.73 ms** | **Shipped & Deployed to prod** (128/128 exact vs Iter 7+F; thermal ABBA 128→24→12→24→128 confirmed +1.1% / −0.65 ms p50) |

### Production Deployment (`phoenix-nxm`, `strata` service)

Deployed `a7096225` (`build-gfx1103-rocm713/strata-poly`) with `STRATA_RDNA3_UMA_EXPERTS=1`, `STRATA_INKLING_NORM_Q8=1`, `STRATA_INKLING_TAIL_MOE=1`, and `STRATA_INKLING_ROUTE_DUAL=1` in `~/.config/strata/inkling2-mini/strata-inkling-2-mini.json` (backup saved as `.bak-2026-12-01`).

### Remaining Opportunities

With P1 + P2 + P3a + P7 (CU-matched chunks) + P8 + GPU `IQ1_S` shipped (**13.49 → 17.37 tok/s**, **−16.73 ms/tok**, **100% GPU experts**, prefill **154.1 → 188.5–190.4 tok/s**):

1. **P6: Multi-token WMMA verifier (`rdna_q80_wmma_t8_kernel`)** — For DFlash2 K1/K3 verification once the pre-existing ID-49 divergence is isolated.
