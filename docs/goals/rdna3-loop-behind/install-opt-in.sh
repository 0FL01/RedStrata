#!/usr/bin/env bash
# Install the validated private native-stdio profile alongside, never over, production.
set -euo pipefail
umask 077
work=${1:?private rdna3-loop-behind run directory}
src=$(cd -- "$(dirname -- "$0")" && pwd)
bin=$work/joint-warm/spec-fast-worker
vocab=$work/weak-vocab/ranked.ids
binhash=f5312f5fa2d37679d78f609944f062a830088bb0b70547dff62bc011d899b3d1
vhash=1637ae1e2d1bfc6890071f408ebc3b81383c3104b6c48c9d3547e8ca0069cef6
printf '%s  %s\n' "$binhash" "$bin" "$vhash" "$vocab" | sha256sum --check --status
root=$HOME/.local/libexec/strata/loop-behind-8k-${binhash:0:12}
mkdir -- "$root"
install -m 700 "$bin" "$root/worker"
install -m 600 "$vocab" "$root/ranked.ids"
install -m 700 "$src/opt-in-worker.py" "$root/run"
(cd "$root" && sha256sum worker ranked.ids run > SHA256SUMS && sha256sum --check SHA256SUMS)
printf 'Opt-in native stdio worker: %s/run\n' "$root"
