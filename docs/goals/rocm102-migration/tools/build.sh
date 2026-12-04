#!/usr/bin/env bash
# Usage: build.sh SDK(713|102) SRC BUILD [targets...]. Same configure flags for both SDKs; only the SDK root differs.
set -euo pipefail
sdk=$1 src=$2 bld=$3; shift 3
venv=$HOME/ai/agent-frameworks/RedStrata/.venv-rocm$sdk
D=$("$venv/bin/python" -m rocm_sdk path --root)
cd "$(dirname "$0")"
env -u LD_LIBRARY_PATH -u ROCM_PATH -u HIP_PATH PATH="$D/bin:$D/llvm/bin:/usr/bin:/bin" \
cmake -S "$src" -B "$bld" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1103 -DGPU_TARGETS=gfx1103 -DCMAKE_HIP_COMPILER="$D/llvm/bin/clang++" \
  -DCMAKE_PREFIX_PATH="$D" -DSTRATA_GGML_DIR=$HOME/.cache/redstrata-deps/llama-engine-3cf03257 \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_BUILD_TESTS=ON > "$bld.configure.log" 2>&1
env -u LD_LIBRARY_PATH PATH="$D/bin:$D/llvm/bin:/usr/bin:/bin" cmake --build "$bld" -j 14 ${1:+--target "$@"} > "$bld.build.log" 2>&1
echo "build $bld ok"
