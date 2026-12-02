#!/usr/bin/env bash
# Usage: bash run-p2.sh UNIQUE_DIR SHORT_SAVE LONG_SAVE [timing|trace|infer]
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$r/rdna3-swa-hot/${1:?unique output name required}
short=${2:?short read-only SAVE}; long=${3:?long read-only SAVE}
mode=${4:-timing}
engine=${PHOENIX_ENGINE:-$HOME/.local/libexec/strata/cf7071304157-gfx1103/strata-poly}
guard=$r/rdna3-native-prefill/release-04/source/rdna2-rnd/scripts/run_guarded.py
prompt=$r/redstrata-recon/prompt-4096.ids
mkdir -- "$out"
cp -- "$0" "$here/native-probe.py" "$out/"
sha256sum "$engine" "$short" "$long" > "$out/input-sha256"
while IFS= read -r setting; do export "$setting"; done < "$r/rdna3-prefill-next/live.env"
export STRATA_RDNA3_MMQ_IQ_SIGNS=1 STRATA_RDNA3_H2_PRESTAGE=1 POLYSTRATA_HIPCC="$rocm/bin/hipcc"
export STRATA_INKLING_COMPACT_SWA=1

exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8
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

leg() {
    local name=$1 snapshot=$2 pos=$3 pack=$4 direct=$5; shift 5
    local context=200000 outputs=0 tape=$prompt
    [[ $pos != 63488 ]] || context=67584
    if [[ $mode == infer ]]; then
        tape=$r/rdna3-780m/prompt-65536.ids
        outputs=64
    fi
    printf '\n=== %s STATE_PACK=%s DIRECT_STAGE=%s ===\n' "$name" "$pack" "$direct"
    STRATA_INKLING_STATE_PACK=$pack STRATA_POLY_DIRECT_STAGE=$direct \
        "$py" -B "$guard" --output "$out/$name.guard" -- \
        timeout --kill-after=15s 150s "$py" -B "$out/native-probe.py" \
        "$engine" "$model" "$tape" "$out/$name" --context "$context" \
        --restore "$snapshot" --prefix "$pos" --outputs "$outputs" --resave "$@"
    cmp "$snapshot" "$out/$name/resave.sve"
    grep -E '^RESTORED|^SAVED' "$out/$name/wire"
    if [[ $pack == 1 && $direct == 1 ]]; then
        grep 'packed checkpoints in expert stage' "$out/$name/stderr"
    fi
}

if [[ $mode == timing ]]; then
    for spec in "4127:$short" "63488:$long"; do
        pos=${spec%%:*}; file=${spec#*:}
        leg "$pos-A1" "$file" "$pos" 0 0
        leg "$pos-D1" "$file" "$pos" 1 1
        leg "$pos-B" "$file" "$pos" 1 0
        leg "$pos-C" "$file" "$pos" 0 1
        leg "$pos-D2" "$file" "$pos" 1 1
        leg "$pos-A2" "$file" "$pos" 0 0
    done
elif [[ $mode == trace ]]; then
    for spec in A:0:0 B:1:0 D:1:1; do
        IFS=: read -r name pack direct <<< "$spec"
        leg "63488-$name-trace" "$long" 63488 "$pack" "$direct" --rocprof "$rocm/bin/rocprofv3" --sample-ms 100
    done
elif [[ $mode == infer ]]; then
    leg A "$long" 63488 0 0 --save --engine-extra --cpu-share 0
    leg D "$long" 63488 1 1 --save --engine-extra --cpu-share 0
    cmp "$out/A/gen.ids" "$out/D/gen.ids"
    cmp "$out/A/save.sve" "$out/D/save.sve"
    sha256sum "$out/"{A,D}/save.sve | tee "$out/state-sha256"
else
    exit 2
fi
