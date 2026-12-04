#!/usr/bin/env bash
# Compile src/poly/inkling_attend_h2.cu alone with 10.2 clang under scheduler knobs; count the far H2 kernel's VOPD
# pairs and instructions (7.13 baseline: 8631 instructions, 547 VOPD). h2_knobs.sh SDKROOT SRC OUT
set -uo pipefail
D=$1 S=$2 O=$3; mkdir -p "$O"
base=(-DSTRATA_HIP_ARCHS=\"gfx1103\" -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_WMMA_GFX11=1 -D__HIP_PLATFORM_AMD__=1
      -D__HIP_ROCclr__=1 -I"$S/include" -I"$S/include/strata/hip_compat" -I"$HOME/.cache/redstrata-deps/llama-engine-3cf03257/ggml/include"
      -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1103 -fPIE -include "$S/include/strata/hip_compat/cuda_runtime.h"
      --cuda-device-only -x hip -c "$S/src/poly/inkling_attend_h2.cu")
k='flash_h2_kernelILb1ELb0ELb0E'
for knob in "" "-mllvm -amdgpu-sched-strategy=max-ilp" "-mllvm -amdgpu-sched-strategy=max-memory-clause" \
            "-mllvm -amdgpu-sched-strategy=iterative-ilp" \
            "-mllvm -misched=ilpmax" "-mllvm -amdgpu-use-amdgpu-trackers=1"; do
  tag=$(echo "x$knob" | tr -c 'a-zA-Z0-9' _); obj=$O/$tag.o
  if env -u LD_LIBRARY_PATH "$D/llvm/bin/clang++" "${base[@]}" $knob -o "$obj" 2> "$O/$tag.err"; then
    "$D/llvm/bin/clang-offload-bundler" --unbundle --type=o --input="$obj" --output="$obj.co" \
        --targets=hip-amdgcn-amd-amdhsa--gfx1103 2>/dev/null
    "$D/llvm/bin/llvm-objdump" -d --no-show-raw-insn --mcpu=gfx1103 "$obj.co" > "$O/$tag.s" 2>/dev/null
    awk -v k="$k" '/^[0-9a-f]+ </{on = index($0, k) > 0; next} on && /^\t/ {n++; if ($1 ~ /^v_dual_/) d++} END {printf "%-62s total %d vopd %d\n", "'"${knob:-default}"'", n, d}' "$O/$tag.s"
  else echo "${knob:-default}: $(head -c 160 "$O/$tag.err" | tr '\n' ' ')"; fi
done
