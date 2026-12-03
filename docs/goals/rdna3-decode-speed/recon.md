# Phoenix W1 decode RECON (3 Dec 2026)

Evidence for [the decode-speed goal](../2026-12-03-rdna3-decode-speed.md). Profiling only: nothing here
changes the engine. Host `phoenix-nxm`: Radeon 780M (`gfx1103`, 12 CU), Ryzen 7 7840HS, TheRock 7.13,
`platform_profile=low-power`. Model `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, Q8_0 KV, production env of the
installed worker (`trim-322a08ec5c2d`), `--vram-reserve-mib 3474 --expert-swaps 0`, greedy, `--lookup 0`,
fresh process, prompt `prompt-4096.ids` (SHA-256 prefix `621b3709`). Build: `main` `2e03e4fe`, gfx1103
Release, `strata-poly` SHA-256 prefix `eaa5c01a`. Private run dir:
`phoenix-nxm:~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-decode-speed/` (`runs/`, `traces/`, `tools/`).
Probe sources are copied to [`probes/`](probes/).

## Baseline

| Run | Decode | p50 / p90 gap | Notes |
|---|---:|---:|---|
| 4K, 128 IDs, untraced | 19.39 tok/s | 50.21 / 50.66 ms | router wait 4.4 ms/token (host, overlapped) |
| 4K, 400 IDs, untraced | 19.61 tok/s | 50.57 / 51.02 ms | same ELF, clocks sampled below |
| 4K, 33 IDs, rocprofv3 HIP+kernel+copy | 17.32 tok/s | 52.49 / 53.01 ms | trace `traces/base4k` |
| 64K, 33 IDs, rocprofv3 kernel only | 14.99 tok/s | 66.87 / 67.45 ms | trace `traces/base64k`; prefill 203 tok/s |

During 4K decode the GPU ran at **2.34–2.40 GHz at ~30 W** package power (`power1_average`), busy 95–99%,
not at the 2.7 GHz top state: the APU is power-limited in the low-power profile. ALU-bound kernels in the
engine therefore run ~10–13% slower than the same kernels in an idle-CPU leaf.

## Ceiling and byte budget

**MICRO** `probes/bw.hip`, 1 GiB, after clock warm-up: grid-stride `uint4` reads **89.6 GB/s** from
`hipMalloc`, 87.3 host-mapped, 88.6 registered read-only. Back-to-back launches of a 12 MiB chunk:
**86.9 GB/s** device vs **76.7** registered (4K pages); 1.2 MiB launches 76.0 vs 67.6; 300 KiB 57.6 vs 43.6.

**EST** `probes/budget.py` on the GGUF inventory: one W1 token reads ~2.9 GB of weights (48 visits; the
loop controllers only in 24 message-reading visits) plus ~0.16 GB of Q8 KV at 4K and ~1.23 GB at 64K.
At 87 GB/s that is a **~35 ms** floor at 4K (~29 tok/s) against 50.2 ms measured.

## Where a 4K token goes (traced, 32 tokens)

Wall 57.7 ms traced, kernel union **48.43 ms**, 1086 launches/token. Untraced wall 50.2 ms, so untraced
idle is about **1.8 ms**. Achieved bandwidth uses the real per-call bytes of each format and shape.

| Kernel family | ms/token | calls | per call | Achieved | Owner |
|---|---:|---:|---:|---:|---|
| `iq4nl_ragged_slots<1,4>` (down) | 7.17 | 45 | 159 µs | 75 GB/s | routed down, 11.9 MB/call |
| `mmvq_slots_kernel<18>` IQ3_XXS | 4.00 | 14 | 286 µs | 57 | gate/up, 16.3 MB |
| `mmvq_slots_kernel<21>` IQ3_S | 2.89 | 10 | 289 µs | 63 | gate/up |
| `mmvq_slots_kernel<16>` IQ2_XXS | 1.98 | 8 | 248 µs | 44 | gate/up |
| `mmvq_slots_kernel<22>` IQ2_S | 1.69 | 7 | 241 µs | 56 | gate/up |
| `mmvq_slots_kernel<17>` IQ2_XS | 1.41 | 6 | 234 µs | 52 | gate/up |
| `mmvq_slots_kernel<19>` IQ1_S | 0.61 | 3 | 204 µs | 41 | gate/up |
| `kq_kernel<13>` Q5_K head | 4.22 | 1 | 4204 µs | 75.7 | 318 MB |
| dense Q4_K/Q5_K/Q6_K/IQ4_XS/Q8_0/BF16 | ~14.7 | ~190 | — | 43–85 | attention projections, 1030 MB |
| of which `kq_kernel<23>` IQ4_XS | 1.18 | 18 | 87 / 29 µs | **43** | `attn_q`/`attn_gate`/`attn_k` |
| of which Q5_K `segments<13>` | 2.09 | 29 | 78 µs | 63 | |
| F32 controllers + router | 4.75 | 168 | — | 47–79 | see BF16 below |
| `decode_q8_kernel` attention | 2.93 | 48 | 42 µs SWA | 53–55 | 12 blocks, 176 VGPR |
| ~470 tiny kernels (mix, conv, norms, heads_kv, combine, SiTU, control_in) | ~2.4 | ~470 | 3–7 µs | — | |

**TRACE gaps:** router GEMV → expert launch (host top-8 round trip) **46/token, 33 µs each traced
(~1.5 ms)**; end-of-token sampling 0.4 ms; 1037 gaps ≤ 20 µs/token, 2.6 ms traced. Steady decode has no
large stalls. The **decode-entry** interval has one: tokens 0–1 show a 122 ms gap between `hipMemRelease`
and `hipMemCreate` followed by 28 `hipHostRegister` calls of ~0.5 ms (KV growth and UMA lifecycle). That
is ~150 ms on each request's first token interval, not a per-token cost.

## 64K (traced, 32 tokens)

Kernel union **62.42 ms**, wall 66.70 ms, same 1085 launches. Attention `decode_q8` is **16.64 ms**: 40 SWA
visits at ~43 µs and 8 full visits at ~1.87 ms each, i.e. 142.6 MB of Q8 KV per full visit at **~76 GB/s**.
Everything else is the same as at 4K within 0.2 ms. At 88 GB/s full visits would save ~2 ms/token at 64K
(~6 ms at 198K); attention is already near its byte floor, so larger long-context wins need fewer bytes,
which is a quality policy and out of this goal.

## Loop controllers and router: exact BF16 storage

**MICRO** `probes/f32bits.py`: all 24 `ffn_gate_inp` and all 96 `loop_*_ctrl_{down,gain,forget}` F32 tensors
have zero low 16 bits in **100.00%** of elements (as do the small norms/convs). Narrowing them to BF16 is
lossless; widening back to F32 in the kernel restores identical values, so an unchanged summation order gives
identical outputs. `loop_msg_query`, `*_res_query` and `exp_probs_b` are not BF16-exact.

`probes/ctrl_bf16.cu`, the engine's `gemv_rows_body` and `control_out_body` shapes, 48 weight copies rotated
so nothing stays in L2, F32 vs BF16 weights:

| Shape | F32 | BF16 | Parity |
|---|---:|---:|---|
| router 2304→128 (`gemv_rows_dual`) | 16.88 µs | 9.84 µs | bitwise |
| ctrl_down 4608→64 (`gemv_rows(_segments)`) | 15.34 µs | 9.36 µs | bitwise |
| ctrl_out gain+forget 64→2304, one stream | 25.17 µs | 9.59 µs | bitwise |

**EST** per token: router 48 × 7.0 + ctrl_down 96 × 6.0 + ctrl_out 96 × 15.6 ≈ **2.4 ms** (~5%).

## Routed expert slots: what limits them

`probes/slots_bench.cpp` replays the engine's `native_mmvq_slots` on the real GGUF bytes of one layer
(eight distinct random experts per launch, rotating, Q8_1 activations), against load-only kernels on the
same bytes. Each run is preceded by ~1 s of warm-up: **sclk ramps from 800 MHz over ~1 s**, and 300
unwarmed launches made the stock IQ3_XXS kernel look 40% slower (388 vs 270 µs).

| Format (role) | Stock dev / map | Load per row (1 wave/row) | Streaming reads (`load_flat`) | L2-hot stock |
|---|---:|---:|---:|---:|
| IQ3_XXS (gate/up) | 270 / 329 µs | 197 / 236 | **174 / 187** | 194 |
| IQ3_S | 281 / 332 | 229 / 268 | 194 / 210 | 284* |
| IQ2_XXS | 228 / 280 | 141 / 171 | 119 / 128 | 245* |
| IQ2_S | 230 / 281 | 170 / 204 | 147 / 156 | 273* |
| IQ2_XS | 224 / 263 | 163 / 192 | 132 / 143 | 252* |
| IQ1_S | 187 / 216 | 114 / 139 | 90 / 98 | 133* |
| IQ4_NL (down) | **154 / 190** | 155 / 187 | **128 / 139** | 87* |
| Q2_0 (down) | 104 / 116 | 88 / 110 | 66 / 73 | — |

`*` measured with 768 rows (fewer blocks), ×3; IQ3_XXS hot used all 2304 rows. "map" is the same file
range registered read-only (UMA experts, 4K pages).

Sequence of experiments on IQ3_XXS (`probes/iq_variants.cu`, which compiles `iq_kernels.cu` verbatim; every
exact variant compared bitwise to stock on full launches):

1. Every IQ gate/up row has **72** dot calls (9 blocks × 8). Lanes 8–31 idle on the third pass, so a wave
   issues 3 passes for 2.25 passes of work. The ISA inner loop has ~105 VALU, 12 quarter-rate
   `v_mul_lo_u32` (sign expansion in `unpack_ksigns`/`negate_grid4`) and 8 divergent codebook gathers.
2. **Exact 4-rows-per-wave** (leftover calls of four rows packed into one pass; the accumulator, not the
   product, is moved so the FMA contraction matches): L2-hot **194→152 µs**, but cold dev 270→268–276 and
   map 329→357–449. Interleaving rows across the block's waves recovered part of the map loss.
3. Codebook source (exact global copy / LDS grid / diagnostic no-gather): cold 254 / 246 / 265 µs. **The
   gather is not the limit**, consistent with the earlier neutral LDS grid.
4. Whole-row prefetch prologue: +23–38% slower. Hoisting all 9 passes' weight words and sharing activations
   over the four rows (79 VGPRs, exact): hot **180 µs** but cold 357 and map 532.
5. Load-only patterns: per row 4 B or 16 B lanes 193–197 µs, 4/16-row LDS tiles 181–187 (map 220–223),
   persistent grid-stride streaming 174 (map 187). For IQ4_NL down the same split is 154/190 stock vs
   147/157 tiles vs **128/139 streaming**.

**Conclusion:** cold slot kernels are bound by the number and DRAM/TLB locality of outstanding requests, not
by one instruction class. More concurrent scattered requests per wave make them slower; long contiguous
streams per persistent block are 17–27% faster even for the memory-bound IQ4_NL down kernel. ALU removal (2)
only pays once loads stream. **EST** if down reached ~135 µs and gate/up ~max(streaming, ALU at engine
clocks) ≈ 200–220 µs: ~1.2 ms (down) + ~3 ms (gate/up) per token.

## Rejected or deprioritized in this RECON

- Codebook in LDS for decode IQ slots: ≤3% leaf (repeats the ledger's neutral result).
- More parallel loads per wave (prefetch, full hoist) without streaming: slower cold.
- PMC counters: `rocprofv3 -L` lists none for gfx1103 on this TheRock build; use leaves and ISA.
