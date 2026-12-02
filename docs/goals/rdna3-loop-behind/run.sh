#!/usr/bin/env bash
# On Phoenix, pass a fresh run name followed by the command. Absolute private artifacts only.
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
release=$r/rdna3-swa-hot/public-end-clean-01
guard=$release/source/rdna2-rnd/scripts/run_guarded.py
cd "$r/rdna3-loop-behind"
export PYTHONPATH="$release/source"
while IFS= read -r setting; do export "$setting"; done < "$r/rdna3-prefill-next/live.env"
export STRATA_RDNA3_MMQ_IQ_SIGNS=1 STRATA_RDNA3_H2_PRESTAGE=1 POLYSTRATA_HIPCC="$rocm/bin/hipcc"
export STRATA_INKLING_COMPACT_SWA=1 STRATA_INKLING_STATE_PACK=1 STRATA_POLY_DIRECT_STAGE=1
export model py
export STRATA_FREEZE_EXPERTS=1
out=$PWD/${1:?unique name}; shift; mkdir "$out"; export out
exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8
systemctl --user is-active --quiet strata
restore() {
    rc=$?; trap - EXIT
    "$py" -B "$guard" --output "$out/recovery.guard" -- bash -ec 'systemctl --user start strata; "$py" src/ready.py'
    systemctl --user is-active strata > "$out/service-restored"
    exit "$rc"
}
trap restore EXIT; trap 'exit 143' HUP TERM INT
systemctl --user stop strata
"$py" -B "$guard" --output "$out/guard" -- timeout --kill-after=15s 900s "$@"
