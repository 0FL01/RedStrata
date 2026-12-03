#!/usr/bin/env bash
# hb.sh SRC OUT [-S]: compile a harness that includes engine .cu sources (gfx1103, engine flags)
set -e
D=$(cd "$(dirname "$0")/.." && pwd); S=$D/src
C=/home/stfu/ai/agent-frameworks/RedStrata/.venv-rocm713/lib/python3.13/site-packages/_rocm_sdk_devel/llvm/bin/clang++
F=(-DSTRATA_HIP_ARCHS=\"gfx1103\" -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERSION=\"0.1.45\" -DSTRATA_WMMA_GFX11=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -I$S/third_party/ggml -I$S/include -I$S/include/strata/hip_compat -I$S/src/kernels/cuda -I$S/src/poly -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1103 -include $S/include/strata/hip_compat/cuda_runtime.h)
if [[ ${3:-} == -S ]]; then "$C" "${F[@]}" -x hip --cuda-device-only -S -o "$2" "$1"; else "$C" "${F[@]}" -x hip "$1" -x none --hip-link -o "$2" "$D/build/libstrata_core.a" -lpthread; fi
