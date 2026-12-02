#!/usr/bin/env bash
# Verify the clean Phoenix build against the current ELF before any config changes.
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$r/rdna3-swa-hot/${1:?unique output name required}
release=$(realpath "${2:?clean build directory required}")
old=${PHOENIX_BASELINE_ENGINE:-$HOME/.local/libexec/strata/cf7071304157-gfx1103/strata-poly}
new=$release/build/strata-poly
guard=$release/source/rdna2-rnd/scripts/run_guarded.py
mkdir -- "$out"
cp -- "$0" "$here/native-probe.py" "$out/"
sha256sum "$old" "$new" > "$out/input-sha256"
sha256sum -c "$release/elf.sha256"
while IFS= read -r setting; do export "$setting"; done < "$r/rdna3-prefill-next/live.env"
export STRATA_RDNA3_MMQ_IQ_SIGNS=1 STRATA_RDNA3_H2_PRESTAGE=1 POLYSTRATA_HIPCC="$rocm/bin/hipcc"
export STRATA_INKLING_COMPACT_SWA=1 STRATA_INKLING_STATE_PACK=1 STRATA_POLY_DIRECT_STAGE=1
exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8
systemctl --user is-active --quiet strata
restore_service() {
    local status=$?
    if (( status == 0 )); then
        systemctl --user start strata || return 1
    else
        "$py" -B "$guard" --output "$out/service-recovery.guard" -- systemctl --user start strata || return 1
    fi
    systemctl --user is-active strata > "$out/service-restored" || return 1
    return "$status"
}
trap restore_service EXIT
trap 'exit 143' HUP TERM INT
systemctl --user stop strata
"$py" -B "$guard" --output "$out/attend.guard" -- \
    timeout --kill-after=15s 120s "$release/build/poly_inkling_attend_test"
for arm in old new; do
    "$py" -B "$guard" --output "$out/$arm.guard" -- \
        timeout --kill-after=15s 180s "$py" -B "$out/native-probe.py" \
        "${!arm}" "$model" "$r/rdna3-780m/prompt-65536.ids" "$out/$arm" \
        --context 67584 --restore "$r/rdna3-exact-engine/whole2/long/prefix.sve" --prefix 63488 \
        --outputs 64 --save --park-cycle --engine-extra --cpu-share 0 --hot-cache --conversation-cache-mib 4096 \
        --conversation-cache-l2-mib 2048 --conversation-cache-slots 4 --conversation-cache-min-free-mib 3584 \
        --prompt-cache 8 --swa-delta-every 256
done
files=(gen.ids short1.ids short2.ids return.ids save.sve return.sve)
for f in "${files[@]}"; do cmp "$out/old/$f" "$out/new/$f"; done
(cd "$out/new"; sha256sum "${files[@]}") | tee "$out/parity-sha256"
