#!/usr/bin/env bash
# Usage: bash run-p3.sh UNIQUE_DIR SIZE[,SIZE...] [off|legacy|hot|d128|d512|auto|spill|ram-*|opencode ...]
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$r/rdna3-swa-hot/${1:?unique output name required}
size=${2:?context size required}; shift 2
IFS=, read -r -a sizes <<< "$size"
release=$r/rdna3-native-prefill/release-04
guard=$release/source/rdna2-rnd/scripts/run_guarded.py
server=${PHOENIX_SERVER:-$release/source/serve/server.py}
cfg=${PHOENIX_CONFIG:-$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json}
mkdir -- "$out"
cp -- "$0" "$here/"{serve-workload.py,native-probe.py,http-workload.py,opencode-probe.sh} "$out/"
export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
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
trap 'exit 143' HUP TERM INT PIPE
systemctl --user stop strata

(( $# )) || set -- off hot legacy
for arm in "$@"; do
    mode=$arm delta=256 l2=${PHOENIX_L2:-2048} budget=${PHOENIX_BUDGET:-4096}
    workload=("$py" -B "$out/http-workload.py" --sizes "${sizes[@]}" --label "$arm")
    if (( ${#sizes[@]} > 1 )); then workload+=(--chain-depth); fi
    if [[ ${PHOENIX_KEEP_THINKING:-0} == 1 ]]; then workload+=(--keep-thinking); fi
    case "$arm" in
        off|hot|legacy|auto) ;;
        anchor-off|anchor-on|public-end-off|public-end-on)
            mode=hot
            workload+=(--require-success) ;;
        d128) mode=hot delta=128 ;;
        d512) mode=hot delta=512 ;;
        spill) mode=hot l2=128 ;;
        ram-4g|ram-4g-l2-1.5g|ram-4g-l2-1g|ram-l2|ram-1.5g|ram-1.25g|ram-1g)
            mode=hot
            case "$arm" in
                ram-4g) budget=4096 l2=2048 ;;
                ram-4g-l2-1.5g) budget=4096 l2=1536 ;;
                ram-4g-l2-1g) budget=4096 l2=1024 ;;
                ram-l2) budget=4096 l2=768 ;;
                ram-1.5g) budget=1536 l2=1024 ;;
                ram-1.25g) budget=1280 l2=1024 ;;
                ram-1g) budget=1024 l2=768 ;;
            esac
            workload+=(--require-success) ;;
        opencode|opencode-off)
            mode=hot; [[ $arm != opencode-off ]] || mode=off
            workload=(bash "$out/opencode-probe.sh") ;;
        *) exit 2 ;;
    esac
    extra=(); if [[ -n ${PHOENIX_ENGINE:-} ]]; then extra+=(--engine "$PHOENIX_ENGINE"); fi
    if [[ ${PHOENIX_TOKEN_TRACE:-0} == 1 ]]; then extra+=(--token-trace); fi
    if [[ ${PHOENIX_INKLING_ANCHOR:-0} == 1 ]]; then extra+=(--inkling-user-anchor); fi
    if [[ ${PHOENIX_TAIL_PIN:-0} == 1 ]]; then extra+=(--pin-checklist-prompt); fi
    if [[ -n ${PHOENIX_CPU_SHARE:-} ]]; then extra+=(--cpu-share "$PHOENIX_CPU_SHARE"); fi
    if [[ $arm == anchor-on ]]; then extra+=(--native-user-anchor 1); fi
    if [[ $arm == anchor-off ]]; then extra+=(--native-user-anchor 0); fi
    if [[ $arm == public-end-off ]]; then extra+=(--public-end 0 --token-trace); fi
    if [[ $arm == public-end-on ]]; then extra+=(--public-end 1 --token-trace); fi
    printf '\n=== %s %s ===\n' "$size" "$arm"
    "$py" -B "$guard" --output "$out/$arm.guard" -- timeout --kill-after=20s "${PHOENIX_TIMEOUT:-900}s" \
        "$py" -B "$out/serve-workload.py" "$server" "$cfg" "$out/$arm" \
        --mode "$mode" --pack "${PHOENIX_PACK:-1}" --l2 "$l2" --delta "$delta" \
        --floor "${PHOENIX_FLOOR:-3584}" --budget "$budget" --slots "${PHOENIX_SLOTS:-4}" \
        --checkpoints "${PHOENIX_CHECKPOINTS:-8}" --background-mib "${PHOENIX_BACKGROUND_MIB:-0}" \
        "${extra[@]}" --command "${workload[@]}"
    tail -1 "$out/$arm/workload.jsonl"
done
