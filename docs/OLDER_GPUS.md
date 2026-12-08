# Older GPUs: retained build routes

The 2026-12-08 cleanup narrows HIP to RDNA2/RDNA3. The inherited older NVIDIA
CUDA paths remain in source; their historical performance numbers are not a
new qualification of the cleaned build. Use the actual compiler/architecture
combination and the applicable parity tests when building those paths.

## Support matrix

- AMD HIP: gfx1030–gfx1036 and gfx1100–gfx1103, wave32. See
  [the current build and setup guide](AMD_HIP.md#build).
- gfx906/wave64, gfx101x, gfx115x and gfx120x are retired. They are rejected by
  build/setup/runtime admission, including manual builds.
- NVIDIA: the CUDA 12 route and its existing experimental capability gates
  below remain. The dedicated `STRATA_BF16_TC`, `STRATA_DENSE_F32` and
  `STRATA_XN_F16` routes have been removed; old calibration recipes for them
  are preserved only in [the historical record](OLDER_GPUS_HISTORY.md).

## NVIDIA: the CUDA 12 engine

CUDA 13 dropped Pascal and Volta: it cannot compile for them. Setup therefore keeps a **second engine**, built with
CUDA 12.9 and `-DSTRATA_EXPERIMENTAL_SM60=ON`, in its own folder (`engine-cuda12\`, beside `engine\`). One engine runs
per model, so the choice is made per model, by the oldest card that model runs on:

- **Every card the model uses is RTX 20 or newer:** the ready-made CUDA 13 engine, as always.
- **A card is Pascal or Volta:** the CUDA 12 engine. Setup says so (`CUDA 12: sm_70 is older than CUDA 13 supports
  ...`). On Windows it downloads `strata-windows-x64-cuda12.zip` with NVIDIA's CUDA 12 libraries (from pip, like the
  CUDA 13 ones); on Linux, or with `--build`, it compiles the engine with a CUDA 12.x toolkit.

### Opting in

An older card is used only when you choose it; a PC with a newer card keeps recommending the newer one.

| You | Setup |
| --- | --- |
| have only Pascal / Volta NVIDIA cards (and no AMD card it can use) | uses them, with the CUDA 12 engine |
| name the card: `START-HERE.bat --setup --gpu 1`, or `--gpus 0,1` with a newer card | uses it; the model gets the CUDA 12 engine |
| `--cuda 12` (or `STRATA_CUDA=12`) | the CUDA 12 engine for this model, on any card |
| `--cuda 13` | the CUDA 13 engine even with an older card (a warning: it has no code for that card) |
| `STRATA_EXPERIMENTAL_SM60=1` | the older cards are listed as usable (the setting from #295 still works) |

The choice is kept in the model's config (`"cuda": 12`): its starts and `UPDATE.bat` keep it, and other models keep
their own engine. Setting the model up again chooses again (by its cards; add `--cuda 12` to keep a forced choice). A Pascal / Volta card added to a model at a start (`--gpus`) moves that model to the
CUDA 12 engine.

`--cuda 12` is also the way to run PolyStrata with an NVIDIA driver older than 580: CUDA 12 needs 528 or newer on Windows
(527.41, NVIDIA's minor-version compatibility) and 525 on Linux; setup's "driver too old" stop says so. Such old
drivers were not tested here.

### Mixed cards

A model that shares a V100 with an RTX 30 / 40 card runs both on the CUDA 12 engine (it has code for sm_60 to sm_89,
plus PTX). An RTX 50 card (sm_120) in a CUDA 12 engine is a warning, not a stop: CUDA 12.8 and newer compile for it,
but engines built with 12.8 crashed on long prompts there (#220, #224). Keep the RTX 50 card on its own model (`--gpu
N`), where it runs the CUDA 13 engine.

### GLM 5.3 Flash, Qwen3.6, Ornith 1.5, Gemma 4 and Tiel Coder

These run on strata-poly, whose ready-made engine (Windows) is built with CUDA 13. With `--cuda 12` setup compiles
strata-poly here instead, on Windows or Linux, with a CUDA 12.x toolkit (12.8 or newer for an RTX 50 card), and the
image encoder with it. It goes in `engine-poly\` in place of the ready-made one, for every model of that engine; a
later setup without `--cuda 12` takes the ready-made one back. #220 is the Qwen engine's prompt path and does not
apply here: on an RTX 5090 with driver 570, strata-poly built with CUDA 12.8 read Tiel Coder's 31,516-token prompts
at 6,200 to 6,700 tokens/s. On a Pascal or Volta card setup adds `-DSTRATA_EXPERIMENTAL_SM60=ON`; strata-poly
compiles for sm_61 and sm_70 with CUDA 12.4 and 12.8. On two Tesla V100-PCIE-32GB, built with CUDA 12.9.1, it ran
Qwen3.6 UD-Q3_K_M split over both cards at 157 tokens/s in a chat and read 4K and 16K prompts at 2,615 and 2,778
tokens/s ([issue 88](https://github.com/VecSzn/PolyStrata/issues/88)). Built as compute_61 PTX only and
run on an RTX 3080, which takes the Pascal code paths, Qwen3.6's greedy answer matched llama.cpp's for 60 of 64
tokens (the sm_86 build: 64) and differed after that by a near tie. On Windows, with CUDA 12.9 and Visual Studio's
14.44 compiler, it builds for sm_61 and for sm_89; the sm_89 build wrote the same 200 tokens of Qwen3.6 UD-Q2_K_XL as
the CUDA 13 one on an RTX 4070 Laptop GPU, at 95.6 tokens/s against 93.2.

### Building it yourself

```sh
# Linux (Windows: the same with the toolkit's nvcc.exe)
cmake -S . -B build-cuda12 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_EXPERIMENTAL_SM60=ON \
      -DCMAKE_CUDA_ARCHITECTURES="61;70" -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc
cmake --build build-cuda12 --target strata -j
```

Setup does the same when it compiles: it looks for the newest CUDA 12.x toolkit (`STRATA_NVCC=<path to nvcc>` picks
one, #601; on glibc 2.43 use 12.8, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md)).

On GCC 12.3 with nvcc (openEuler 24.03, CUDA 12.8, 2x V100) the build needed `-D_BITS_OPT_RANDOM_H` added to the host flags (#1074; one
report, not reproduced here). The `size_t` error in `vmm.hpp` that the same report hit is fixed in 0.1.40.2.

## Historical measurements

[P40/P100, V100/Turing and retired AMD measurements](OLDER_GPUS_HISTORY.md) retain
their original software versions, numerical limitations and raw evidence links.
Those measurements do not certify the current ordinary GEMM path or make a
retired control effective again. The rest of the CUDA/SM70/SM75 retirement is
outside this cleanup campaign.

For a new report, capture the executable/source identity, actual memory and
expert placement, toolkit and resolved profile. The
[comparison gate](COMMUNITY_BENCHMARKS.md)
rejects pooling different routes.
