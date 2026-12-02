#!/usr/bin/env bash
set -euo pipefail
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
old=$r/rdna3-prefill-next
out=$r/rdna3-native-prefill/${1:?unique output name required}
from=${2:-35}; through=${3:-39}
w=$r/zen4-cooperative
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$out"
cp --reflink=always "$here/iq4-leaf.hip" "$out/"
"$rocm/llvm/bin/clang++" -x hip -O3 -std=c++20 --offload-arch=gfx1103 -I"$w/source/src/poly" \
    -c "$out/iq4-leaf.hip" -o "$out/probe.o"
"$rocm/llvm/bin/clang++" --hip-link --offload-arch=gfx1103 "$out/probe.o" -Wl,--start-group \
    "$w/build/libstrata_poly_mmq.a" "$w/build/libstrata_kernels.a" "$w/build/libstrata_core.a" \
    "$w/build/ggml/src/libggml-cpu.a" "$w/build/ggml/src/libggml-base.a" -Wl,--end-group \
    -L"$rocm/lib" -lhipblas -lamdhip64 -latomic -lpthread -ldl -o "$out/probe"
sha256sum "$out/probe" "$out/iq4-leaf.hip" "$w/build/libstrata_poly_mmq.a" > "$out/input-sha256"
export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
exec 8>"$old/gpu.lock"; flock -x 8
systemctl --user is-active --quiet strata
trap 'status=$?; systemctl --user start strata && systemctl --user is-active strata > "$out/service-restored"; exit "$status"' EXIT
trap 'exit 143' HUP TERM INT
systemctl --user stop strata
hist=$old/hist4.guard/stderr
offset=$(awk '$1=="blk.2.ffn_down_exps.weight" && $2==20 {print $5}' "$old/dense/specs.txt")
sha256sum "$hist" >> "$out/input-sha256"
guard=$w/source/rdna2-rnd/scripts/run_guarded.py
if ! "$py" -B "$guard" --output "$out/leaf.guard" -- timeout --kill-after=15s 150s \
     "$out/probe" "$model" "$offset" "$hist" "$from" "$through"; then
    cat "$out/leaf.guard/command.log"; exit 1
fi
cat "$out/leaf.guard/command.log"
