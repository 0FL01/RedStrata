#!/usr/bin/env bash
set -euo pipefail
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
old=$r/rdna3-prefill-next
out=$r/rdna3-native-prefill/${1:?unique output name required}
w=$r/zen4-cooperative
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$out"
cp --reflink=always "$here/mmq-width-leaf.hip" "$out/"
"$rocm/llvm/bin/clang++" -x hip -O3 -std=c++20 --offload-arch=gfx1103 -I"$w/source/src/poly" -I"$w/source/include" \
    -c "$out/mmq-width-leaf.hip" -o "$out/probe.o"
"$rocm/llvm/bin/clang++" --hip-link --offload-arch=gfx1103 "$out/probe.o" -Wl,--start-group \
    "$w/build/libstrata_poly_mmq.a" "$w/build/libstrata_kernels.a" "$w/build/libstrata_core.a" \
    "$w/build/ggml/src/libggml-cpu.a" "$w/build/ggml/src/libggml-base.a" -Wl,--end-group \
    -L"$rocm/lib" -lhipblas -lamdhip64 -latomic -lpthread -ldl -o "$out/probe"
hist=$old/hist4.guard/stderr
sha256sum "$out/probe" "$out/mmq-width-leaf.hip" "$hist" "$w/build/libstrata_poly_mmq.a" > "$out/input-sha256"
export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
exec 8>"$old/gpu.lock"; flock -x 8
systemctl --user is-active --quiet strata
trap 'status=$?; systemctl --user start strata && systemctl --user is-active strata > "$out/service-restored"; exit "$status"' EXIT
trap 'exit 143' HUP TERM INT
systemctl --user stop strata
guard=$w/source/rdna2-rnd/scripts/run_guarded.py
leg() {
    if ! "$py" -B "$guard" --output "$out/$1.guard" -- timeout --kill-after=15s 180s \
        "$out/probe" "$model" "$hist" "$1"; then
        tail -40 "$out/$1.guard/command.log"; return 1
    fi
    printf '%s: ' "$1"
    grep -c 'parity=1' "$out/$1.guard/command.log"
}
leg train
leg holdout
