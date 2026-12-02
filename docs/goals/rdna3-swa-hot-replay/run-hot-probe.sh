#!/usr/bin/env bash
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$r/rdna3-swa-hot/${1:?unique output name required}
release=$r/rdna3-native-prefill/release-04
guard=$release/source/rdna2-rnd/scripts/run_guarded.py
prompt=$r/redstrata-recon/prompt-4096.ids
mkdir -- "$out"
cp -- "$0" "$here/hot-probe.cpp" "$here/relink-probe.py" "$out/"
while IFS= read -r setting; do export "$setting"; done < "$r/rdna3-prefill-next/live.env"
export STRATA_RDNA3_MMQ_IQ_SIGNS=1 STRATA_RDNA3_H2_PRESTAGE=1 POLYSTRATA_HIPCC="$rocm/bin/hipcc"
export STRATA_INKLING_COMPACT_SWA=1 STRATA_INKLING_STATE_PACK=1 STRATA_POLY_DIRECT_STAGE=1
exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8
cmp "$release/build/strata-poly" "$HOME/.local/libexec/strata/cf7071304157-gfx1103/strata-poly"
"$py" -B "$out/relink-probe.py" "$release/build" "$out/hot-probe.cpp" "$out/hot-probe"
sha256sum "$release/build/strata-poly" "$out/hot-probe" "$prompt" > "$out/input-sha256"
systemctl --user is-active --quiet strata
restore_service() {
    local status=$?
    systemctl --user start strata || return 1
    systemctl --user is-active strata > "$out/service-restored" || return 1
    return "$status"
}
trap restore_service EXIT
trap 'exit 143' HUP TERM INT
systemctl --user stop strata
"$py" -B "$guard" --output "$out/probe.guard" -- \
    timeout --kill-after=15s 150s "$out/hot-probe" "$model" "$prompt"
grep -q '^PASS tip=' "$out/probe.guard/command.log"
cat "$out/probe.guard/command.log"
