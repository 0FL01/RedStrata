# Retired CUDA-only packages — 2026-12-08

This record preserves historical results from the inherited Strata documentation. The quoted switches and
source paths below describe the pre-cleanup source, pinned at
[`10d56855`](https://github.com/0FL01/RedStrata/tree/10d568558489135280f29a2080cc7e0382c5249b).
They are not current configuration instructions. RedStrata supports RDNA2/RDNA3 HIP; removal of these packages
makes no runtime performance claim for those devices.

## FATTN/FDEC retirement

The package was excluded on HIP and returned false, so callers already used `attend_batch()`/`attend()`.
Retirement removes its implementation, selectors, fields, targets and dedicated tests. Q8_0/FP16 caches,
attention scratch, stage batching and the HIP split attention paths are retained.

### Preserved NVIDIA measurements and implementation notes

#### strata-poly: flash attention for prompt reading (on by default; `STRATA_FATTN=0` turns it off)

For strata-poly's Qwen3.6 family, including Ornith 122B (heads of 256 values, 8 or 16 heads a group), on an
Ampere or later NVIDIA card. A prompt batch's attention runs through llama.cpp's flash-attention kernel
(`src/poly/fattn_mma.cuh`, a copy of `fattn-mma-f16.cuh` with the causal mask computed in the kernel) instead of
two cuBLAS products and a softmax over scores in memory. Under the q8_0 cache (`--kv int8`) blocks of keys are
dequantized to fp16 in the attention's existing score scratch; an fp16 cache is read where it lies. No VRAM is added.
The server logs `STRATA_FATTN: prompt attention through llama.cpp's flash-attention kernel`. Decode, Turing, HIP and
other models keep the old path, and so does `STRATA_FATTN=0`. It was opt-in (`STRATA_FATTN=1`) until two cards beside
the one below showed the same gain ([issue 107](https://github.com/VecSzn/PolyStrata/issues/107) and the measurement at
the end of the next section).

**Measured** on an RTX 3070 8 GB (PCIe 3.0 x16; Ryzen 5 2600X, 32 GB DDR4-3200; Cyber-Tiel-Coder 35B-A3B
UD-Q4_K_XL, `--max-context 262144`, q8_0 cache), a coding-agent conversation of growing turns: prompt read 1,437 -> 1,824 tokens/s at 32K of context, 749 -> 1,268 at 103K,
610 -> 1,066 at 143K (+65-85% at 103-143K against the range of earlier control runs); decode the same within 1
token/s; a 107K recall test 3 of 3. The kernel sums the value products in halves, so its results are further from
the arithmetic in doubles (up to 7.7e-3 on results up to 2.9) than the old path's (2.3e-3); `poly_fattn_test` checks
both caches. Greedy answers part from the old path's after a few dozen characters, at near-ties where the old path
also parts from itself between runs.

#### strata-poly: tensor-core decode attention (on by default from 4,096 tokens of context; `STRATA_FDEC=0` turns it off)

The decode side of the same layers: the few tokens of an answer's step (one, or a window of guesses). Once the cache
holds 4,096 positions they go through a kernel of this project's own (`fdec_q8()` / `fdec_f16()` in `src/poly/fattn.cu`)
instead of `attend()`'s score, softmax and value kernels, which write every score to memory and read it back twice.
One CUDA block takes 1,024 keys of a KV head's group for up to 4 tokens (group 8) or 2 tokens (group 16) as flash
attention on the tensor cores. The cache is read once for those tokens, and the blocks are merged by their softmax
max and sum. q8_0 and fp16 caches, heads of 256 values, 8 or 16 heads a group, Ampere or later NVIDIA.
A token gets the same bits alone or in a window, as
with `attend()`. No VRAM is added. The server logs `STRATA_FDEC: decode attention through the tensor-core decode
kernel from 4,096 tokens of context`; Turing, HIP and other models keep the old path, and so does `STRATA_FDEC=0`.
Below 4,096 positions the old path stays, since its kernel is the faster one there (below); `STRATA_FDEC=1` uses
the new one from the first position, as the opt-in did.

**Measured** on the RTX 3070 setup above (q8_0 cache, 256K, with `STRATA_FATTN=1`), the same conversation, two runs
each: decode 53.8 -> 63.9 tokens/s at 32K of context, 35.1 -> 53.0 at 103K, 29.3 -> 48.7 at 143K, 26.6 -> 45.6 at
174K; short prompts the same (62-78 tokens/s either way). With an fp16 cache at 128K (one run): 53.0 -> 62.6 at
32K, 32.5 -> 43.2 at 103K. One layer's attention at 140K of context (`poly_fattn_test dec`): 0.45 ms against 1.94
for one token with q8_0, 0.72 against 1.82 with fp16; below about 4K of context it is the slower one (0.05 against
0.02 ms a layer). The scores and values go through the tensor cores as halves, so results are within 1.8e-3 of the
arithmetic in doubles where `attend()` is within 1e-6. A long-context question set (39K to 196K tokens of this
repository's source, temperature 0) got the same 11 of 12 checkable answers right with and without it, and its
answers part from the old path's about as early as two runs of the old path part from each other. The 107K and a
247K recall test passed.

**Both, measured again before they became the default** on an RTX PRO 6000 (sm_120, CUDA 12.8) held to 12 GB with
`--vram-reserve-mib`, Qwen3.6-35B-A3B UD-Q3_K_M with setup's own flags, fp16 cache, the expert split frozen, a
prompt of this repository's documentation with a code hidden in its middle and a question about it at the end,
the median of two runs:

| Prompt | Neither: reads / writes, tokens/s | Both: reads / writes |
| --- | ---: | ---: |
| 21 tokens | 129 / 226 | 131 / 225 |
| 4,833 | 3,911 / 178 | 4,216 / 188 |
| 32,046 | 7,039 / 188 | 8,555 / 252 |
| 100,046 | 5,837 / 106 | 8,210 / 230 |

Every run at 32K and 100K answered the hidden code. With the fixed flags of a regression run the greedy answers of
both and of neither were the same 128 tokens at 32K and parted at token 85 at 100K. The RTX 4060 Laptop of
[issue 107](https://github.com/VecSzn/PolyStrata/issues/107) at 118K: 1.62x reading, 1.60x writing.


## GDN_MMA retirement

The shared CUDA library, preparation adapters and controls were excluded from HIP builds. Ordinary FP32 GDN,
snapshot handling and the main engine's qualified Phoenix recurrence are retained. The generic server env
precedence test now uses a live HIP control. The original source provenance is retained here:

```json
{
  "upstream_revision": "7182ef71e6d5dd0c8ea76486fac134fcd25025d4",
  "upstream_path": "ggml/src/ggml-cuda/gated-delta-net-mma.cu",
  "upstream_file_sha256": "b9a54b0f8a60944f948df4da0c94a3ff16eab83d50f8a65f7f409c495e19d9d2",
  "kernel_body_sha256": "ea7103b9dba784fb55c122f3dd88e906a7c253e1011a979a68d99d3b175dd84e",
  "helpers_sha256": "868710b3d9f220c5eaf61ffcd6d0a9a691cf39070bf85d688e267a94a6a3c5d8",
  "pinned_ggml_revision": "3cf03257f219afbe7334045ff7c6a06ac68c627d",
  "pinned_mma_sha256": "c7e0f3332da182e203b4b953f9fa8535ffca3767d2b7d4d7dbf7ce486262d1af"
}
```

### Preserved CUDA implementation notes

#### strata-poly: chunked GDN prefill

`STRATA_GDN_MMA=1` requests the shared CUDA tensor-core GDN kernel for eligible reads in the Qwen35 backend.
Unset or `0` keeps the stock recurrence. The request is captured at engine initialization; restart to change
it. The server's existing model `env` map accepts the same setting, and an explicit `"0"` overrides an
inherited `1`. There is no new API parameter or installer default.

The capability decision is logged once per engine, including fallback on unsupported shapes, devices or
backends. Eligible calls have 128 values per head, 16 key heads, 16/32/48/64 value heads and at least 64
contiguous rows from one sequence. Decode, short reads, separate sequence rows, recorded launches and MTP
intermediate snapshots keep the stock path. No extra persistent GPU buffer is added.

The shared `strata_gdn_mma` library exposes prepared inputs through `include/strata/kernels/gdn_mma.hpp`
in `strata::kernels`. Qwen35 (`qwen35moe`) is currently the only integrated caller; other compatible models
can add thin adapters using the same kernel and capability checks. The original `strata` engine is unchanged.

Supported CUDA targets are SM 86/89/120/121, subject to sufficient shared memory; SM100 is not enabled.
Runtime measurements used SM89. CUDA 13.3 compilation was checked for the SM120/121 kernel and SM120
adapter, but Blackwell runtime testing is still needed. HIP and SYCL were not built here; the CUDA library
is excluded on those backends. This experimental opt-in changes floating-point accumulation and can change
outputs. Prefill gains do not guarantee faster generation; some measured long-response TG runs regressed.


## Legacy CUDA GEMM retirement

The `STRATA_BF16_TC`, `STRATA_DENSE_F32` and `STRATA_XN_F16` selectors, CUDA conversion helpers and dedicated
BF16/FP32 parity executables are retired. They never selected those arithmetic paths in a HIP build. The
RDNA2 SGEMM conversion buffers, their sizing/freeing, `f16_io` writers, BF16 model weights and padded BF16
projections remain. No allocation saving is attributed to the retained buffers and no GPU speedup is claimed.

The original Pascal/Turing/Volta measurements and numerical limitations remain in the explicitly historical
[older-GPU report](../OLDER_GPUS.md) and [Volta report](../NVIDIA_V100.md). The measured Pascal equality belonged
to the tested cuBLAS 12.4.5.8 shapes and chunk sizes; it was not a universal identity. CUDA backend retirement
outside these three selectors remains separate scope.

## Pointer-table MMQ retirement

The CUDA-only pointer-table scheduler, direct-plan counters, scratch/guard APIs and dedicated instantiations were
removed. Uniform and sized slots keep their ordinary capacity and 256-byte alignment; retained layout tests check
both shapes and reopen. The shared `whole_tiles()`/`overread_bytes()` helpers, exact mapped GGUF roles, IQ1_M admission,
model-conditional identity and AMD `STRATA_MMQ_DIRECT_LOG` diagnostics remain. This is separate from the retained
mapped-role scheduler. No HIP allocation or performance gain is inferred from the historical CUDA numbers.

### Preserved CUDA implementation notes and measurements

- **`STRATA_MMQ_DIRECT=1`: the prompt's MMQ reads resident experts in their cache slots** (CUDA, native packs; needs an
  engine built with `-DSTRATA_MMQ_TAB=ON`, which is off by default). The prompt path multiplies its experts in groups of
  16 with llama.cpp's MMQ, which wants a group's weights in one buffer at a fixed stride, so every expert a chunk routes
  to is copied there first (2.3-3.1 MB each, per chunk and layer), resident ones too. With this on, a PolyStrata-side copy of
  MMQ's outer scheduler (`src/prefill/moe_mmq_tab.cuh`) takes one pointer per expert instead, and a resident expert is
  read where it is; streamed, peer-GPU and other experts are still copied. The launch (tile size, stream-k split,
  fixup) is the one MMQ makes for the copied group and the tile code is llama.cpp's own, so the answers are the same
  bits (`prefill_mmq_tab_test`: 874 products bitwise equal to the copied path, all nine types - Q2_0, IQ2_XXS, IQ2_XS,
  IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q8_0 - and every tile size; the optional Q5_0 and K-quant experts get no
  pointer table and keep the copy). Each sized cache slot keeps 256 bytes after its expert, because MMQ reads up to
  136 bytes past a 640-wide down matrix; they are zeroed before each group. That is about 2.3 MiB over 9,300 slots (one
  slot fewer out of 6,998 on one RTX 3090). `STRATA_MMQ_DIRECT=2` keeps that layout but copies as before (an A/B
  reference); 0 or unset is the default path, byte for byte. `STRATA_MMQ_DIRECT_LOG=1` adds each stage's count of experts
  read in place to the log after every prompt. Under HIP, on a build without `STRATA_MMQ_TAB`, or when CMake turned
  that option off (it does so, with a message, when the llama.cpp tree's `mmq.cuh` differs from the one the copy
  mirrors), the variable is ignored.
  **Why the build option is off:** the engine loads every kernel at start (`CUDA_MODULE_LOADING=EAGER`), and the nine
  pointer-table instances (+15 MB of binary) take 36-38 MiB of VRAM on every GPU (sm_86), with the variable unset too -
  expert slots every model would lose, as with `STRATA_MMQ_KQUANTS`. They also cost ~70% of the upstream MMQ instances'
  compile time per CUDA arch (175 s of CPU at sm_86). Without the option the device code is byte for byte that of a
  build without the feature.
  Measured on 4x RTX 3090, UD-IQ4_XS, split `12,24,36` with `--trim-stage-weights` and `--batch 16` (every expert
  resident), the engine driven directly, its "read in" time, medians of 8: a 170-token prompt 331 -> 251 ms (-24%) and
  369 -> 290 ms (-21%) in two series, a 1,217-token prompt 773 -> 634 ms (-18%) and 838 -> 675 ms (-19%). A hack that
  skipped the copies altogether ran 225 and 577 ms, but it is no bound for an exact implementation: it changes the
  routing (12,003 expert-layer entries fell to 777 on one prompt) and so does less work. On one RTX 3090 with most
  experts streamed from RAM the copies of streamed experts stay, and the prompt time did not move (within 1.5%).
  Exactness, with `STRATA_PREFILL_CPU_SHARE=0` and no adaptive swaps: the first decode window's logits after the prompt
  (`STRATA_DUMP_FIRST_LOGITS`, fp32) and 32 greedy tokens were byte-identical between 2 and 1 (and 0) for prompts of
  180-2,619 tokens - on the 4-GPU split with `--prefill 2048` (chunks of 1,024 tokens and more: the streamed walk),
  the same with 9 GB less expert cache per GPU (20-31% of the expert reads streamed, so groups mix in-place, copied and
  mid-group flushed experts), and on one GPU with `--expert-cache-per-layer`; the 150 greedy tokens of each of
  `tools/batch_test.py --n 16` prompts (solo and batch) were identical too, and to those of a build without the
  option. The uniform cache (no profile) holds no resident expert when a native pack's prompt is read (serve needs the
  profile, and a one-shot run fills the cache only while it decodes), so `expert_cache_slot_guard_test` covers it.

## NVFP4 Blackwell W4A4 retirement

The NVFP4-only FP4 activation path, its scale buffers, `strata_mmq_w4a4` build target and Poly NVFP4 template
instance were removed on 2026-12-08. W4A8 remains, with Q8_1 activations and the existing per-expert global
weight scales. The legacy pack-engine selector retains its separate `fp16` reference path and rejects `w4a4`.
Poly uses its existing W4A8 admission automatically and no longer reads `STRATA_PREFILL_NVFP4`. AMD W4A8, its
RDNA2 specializations and Phoenix admission remain. MXFP4's independent CUDA implementation is outside this
retirement. The following text is preserved from the pre-cleanup documentation as historical evidence only.

### Historical prompt precision and build notes

`STRATA_PREFILL_NVFP4` picks how the batched prompt path multiplies the experts:

| mode | kernel | activations | one product vs FP64 (`mmq_nvfp4_parity`) |
|---|---|---|---|
| `w4a8` (default) | llama.cpp MMQ, int8 tensor cores | q8_1, float block scales | 0.53% |
| `w4a4` | llama.cpp MMQ, Blackwell FP4 MMA (sm_120a only) | NVFP4 | 8.6% |
| `fp16` | dequantize + cuBLAS FP16 GEMM | FP16 | reference |

`src/prefill/mmq_nvfp4_w4a8.cu` compiles mmq.cuh's int8 NVFP4 path with Blackwell's FP4 MMA hidden from both the
device code and the host's tile config, so it is the same on every architecture; decode already multiplies at this
precision. The FP4 MMA exists only in the arch-specific target, so `src/prefill/mmq_nvfp4_w4a4.cu` (the FP4 x FP4
kernel and its FP4 activation quantizer) is the one unit CMake builds with `12x` -> `12xa` (`strata_mmq_w4a4`);
the rest of the engine keeps the architectures as given and runs on sm_121 too. A card without that unit's image
(another architecture, or sm_121 against a 120a build) falls back to `w4a8` with a note.

First-token KL divergence against `fp16`, 8 prompts (code and prose, 1K-8K tokens). The noise floor is the same
`fp16` path cut into 4096-token chunks instead of 8192: another summation order, same arithmetic.

| mode | KL mean | KL median | KL max | top-1 agreement | prefill, 4-8K prompts |
|---|---|---|---|---|---|
| noise floor | 0.00023 | 0.00003 | 0.0016 | 8/8 | - |
| `w4a8` | 0.0018 | 0.0010 | 0.0096 | 8/8 | 2,503 tok/s |
| `w4a4` | 0.0080 | 0.0027 | 0.040 | 7/8 | 2,904 tok/s |
| `fp16` | reference | | | | 1,905 tok/s |

`w4a8` is the default. It is 4.5x closer to the reference than `w4a4`, at 86% of its speed, and it is the precision
every generated token already runs at. `fp16` is the choice when the prompt must be read exactly.

`STRATA_DUMP_MOE_INPUT` + `mmq_nvfp4_parity --real` test one product on a real prompt's rows: layer 20, its 12
busiest experts, max|x|/rms 4 median and 9 at most. The errors:

| mode | gate/up | down (heavier SwiGLU tails) |
| --- | ---: | ---: |
| `w4a8` | 0.46% | 0.90% |
| `w4a4` | 7.2% | 8.4% |
| `fp16` | 0.017% | 0.021% |
