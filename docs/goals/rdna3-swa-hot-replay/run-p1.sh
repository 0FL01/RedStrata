#!/usr/bin/env bash
# Usage: bash run-p1.sh UNIQUE_DIR [short|repeat|long|trace]
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$r/rdna3-swa-hot/${1:?unique output name required}
mode=${2:-long}
engine=$HOME/.local/libexec/strata/cf7071304157-gfx1103/strata-poly
guard=${PHOENIX_GUARD:-$r/rdna3-native-prefill/release-04/source/rdna2-rnd/scripts/run_guarded.py}
mkdir -- "$out"
while IFS= read -r setting; do export "$setting"; done < "$r/rdna3-prefill-next/live.env"
export STRATA_RDNA3_MMQ_IQ_SIGNS=1 STRATA_RDNA3_H2_PRESTAGE=1 POLYSTRATA_HIPCC="$rocm/bin/hipcc"
export STRATA_INKLING_STATE_PACK=0

case "$mode" in
short|repeat) prompt=$r/redstrata-recon/prompt-4096.ids ;;
long|trace) prompt=$r/rdna3-780m/prompt-65536.ids ;;
*) printf 'Unknown mode: %s\n' "$mode" >&2; exit 2 ;;
esac
sha256sum "$engine" "$prompt" > "$out/input-sha256"
if [[ $mode == long || $mode == trace ]]; then
    snapshot=$r/rdna3-exact-engine/whole2/long/prefix.sve
    sha256sum "$snapshot" >> "$out/input-sha256"
fi
cp -- "$0" "$here/native-probe.py" "$here/trace-p1.py" "$out/"
{ cat "$r/rdna3-prefill-next/live.env"; printf '%s\n' STRATA_RDNA3_MMQ_IQ_SIGNS=1 STRATA_RDNA3_H2_PRESTAGE=1 STRATA_INKLING_STATE_PACK=0; } > "$out/base.env"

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
    local name=$1 compact=$2; shift 2
    printf '=== %s COMPACT_SWA=%s ===\n' "$name" "$compact"
    STRATA_INKLING_COMPACT_SWA=$compact "$py" -B "$guard" --output "$out/$name.guard" -- \
        timeout --kill-after=15s 210s "$py" -B "$out/native-probe.py" \
        "$engine" "$model" "$prompt" "$out/$name" "$@"
    grep -E '^strata serve: prompt |rows per target SWA visit|MiB global H2 workspace|routed experts in VRAM|mapped zero-copy' "$out/$name/stderr" || true
}

if [[ $mode == short ]]; then
    leg A 0 --outputs 32 --save --branch --engine-extra --prompt-cache 8 --cpu-share 0
    leg B 1 --outputs 32 --save --branch --engine-extra --prompt-cache 8 --cpu-share 0
    leg AtoB 1 --restore "$out/A/save.sve" --prefix 4127 --outputs 0 --resave
    leg BtoA 0 --restore "$out/B/save.sve" --prefix 4127 --outputs 0 --resave
    for file in gen.ids branch.ids save.sve branch.sve; do cmp "$out/A/$file" "$out/B/$file"; done
    cmp "$out/A/save.sve" "$out/AtoB/resave.sve"
    cmp "$out/B/save.sve" "$out/BtoA/resave.sve"
    sha256sum "$out/"{A,B}/{save,branch}.sve "$out/"{AtoB,BtoA}/resave.sve > "$out/state-sha256"
elif [[ $mode == repeat ]]; then
    leg A2 0 --outputs 32 --save --branch --engine-extra --prompt-cache 8
    sha256sum "$out/A2/"{save,branch}.sve > "$out/state-sha256"
elif [[ $mode == long ]]; then
    for name in A1 B1 B2 A2; do
        compact=0; [[ $name != B* ]] || compact=1
        leg "$name" "$compact" --context 67584 --restore "$snapshot" --prefix 63488 --outputs 128
    done
    for name in B1 B2 A2; do cmp "$out/A1/gen.ids" "$out/$name/gen.ids"; done
else
    for name in A B; do
        compact=0; [[ $name != B ]] || compact=1
        leg "$name" "$compact" --context 67584 --restore "$snapshot" --prefix 63488 --outputs 32 --save \
            --sample-ms 50 --rocprof "$rocm/bin/rocprofv3" --engine-extra --cpu-share 0
        grep -q 'MiB global H2 workspace' "$out/$name/stderr"
    done
    cmp "$out/A/gen.ids" "$out/B/gen.ids"
    cmp "$out/A/save.sve" "$out/B/save.sve"
    sha256sum "$out/"{A,B}/save.sve > "$out/state-sha256"
    "$py" -B "$out/trace-p1.py" "$out" | tee "$out/trace-summary.json"
fi
