#!/bin/bash
# build102.sh: the same CMake flags as build.sh, ROCm 10.2 SDK root; BLD (default ../build-102), SRC
set -euo pipefail
here=$(realpath "$(dirname "$0")")
source "$here/env102.sh"
src=${SRC:-/home/stfu/ai/agent-frameworks/PolyStrata}
bld=${BLD:-$here/../build-102}
sdk=$SDK102
GGML=$(realpath "$HOME/.cache/opencode-tmp/opencode/polystrata-runs/qwen4-gfx1031/donors/ggml-build-pin")
export CCACHE_BASEDIR="$src" CCACHE_NOHASHDIR=1
[[ -f $bld/build.ninja ]] || cmake -S "$src" -B "$bld" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_SYCL=OFF -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_GGML_DIR="$GGML" -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=ON \
  -DCMAKE_PREFIX_PATH="$sdk;$sdk/lib/cmake" -DCMAKE_HIP_ARCHITECTURES=gfx1031 \
  -DCMAKE_HIP_COMPILER="$sdk/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$sdk" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$sdk --rocm-device-lib-path=$sdk/lib/llvm/amdgcn/bitcode" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_HIP_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
nice cmake --build "$bld" -j 8 --target strata
