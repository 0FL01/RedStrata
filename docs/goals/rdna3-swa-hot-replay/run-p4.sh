#!/usr/bin/env bash
# Usage: bash run-p4.sh UNIQUE_DIR [fixed|fund|batch|h2|headroom|headroom-h2|combined]
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$r/rdna3-swa-hot/${1:?unique output name required}
mode=${2:-fixed}
release=$r/rdna3-native-prefill/release-04
guard=$release/source/rdna2-rnd/scripts/run_guarded.py
engine=${PHOENIX_ENGINE:-$HOME/.local/libexec/strata/cf7071304157-gfx1103/strata-poly}
prompt=$r/redstrata-recon/prompt-4096.ids
if [[ $mode == h2 || $mode == headroom-h2 ]]; then prompt=$r/rdna3-780m/prompt-65536.ids; fi
mkdir -- "$out"
cp -- "$0" "$here/"{native-probe.py,trace-p1.py} "$out/"
while IFS= read -r setting; do export "$setting"; done < "$r/rdna3-prefill-next/live.env"
export STRATA_RDNA3_MMQ_IQ_SIGNS=1 STRATA_RDNA3_H2_PRESTAGE=1 POLYSTRATA_HIPCC="$rocm/bin/hipcc"
export STRATA_INKLING_COMPACT_SWA=1 STRATA_INKLING_STATE_PACK=1 STRATA_POLY_DIRECT_STAGE=1

exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8
sha256sum "$engine" "$prompt" > "$out/input-sha256"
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

leg() {
    local name=$1 alias=$2 fund=$3 num=64; shift 3
    [[ $mode != h2 && $mode != headroom-h2 ]] || num=32
    printf '\n=== %s SCRATCH_ALIAS=%s FUND_EXPERTS=%s ===\n' "$name" "$alias" "$fund"
    STRATA_INKLING_SCRATCH_ALIAS=$alias STRATA_INKLING_FUND_EXPERTS=$fund \
        "$py" -B "$guard" --output "$out/$name.guard" -- \
        timeout --kill-after=15s 150s "$py" -B "$out/native-probe.py" \
        "$engine" "$model" "$prompt" "$out/$name" --outputs "$num" "$@"
    grep -E '^strata serve: prompt |regained|scratch in place|routed experts in VRAM|mapped zero-copy' "$out/$name/stderr"
}
case "$mode" in
fixed|combined)
    export STRATA_INKLING_EXPERT_KV_MIB=7800
    [[ $mode != combined ]] || export STRATA_INKLING_COMPACT_SWA=0
    leg A 0 0 --save --engine-extra --cpu-share 0
    export STRATA_INKLING_COMPACT_SWA=1
    leg B 1 0 --save --engine-extra --cpu-share 0
    cmp "$out/A/gen.ids" "$out/B/gen.ids"
    cmp "$out/A/save.sve" "$out/B/save.sve" ;;
headroom)
    unset STRATA_INKLING_EXPERT_KV_MIB
    leg A 0 0 --save --engine-extra --cpu-share 0
    leg B 1 0 --save --engine-extra --cpu-share 0 --vram-reserve-mib "${PHOENIX_ALIAS_RESERVE_MIB:-3474}"
    cmp "$out/A/gen.ids" "$out/B/gen.ids"
    cmp "$out/A/save.sve" "$out/B/save.sve"
    printf 'headroom-v1\n' > "$out/qualified" ;;
fund)
    unset STRATA_INKLING_EXPERT_KV_MIB
    leg A1 0 0; leg B1 1 0; leg C1 1 1
    leg C2 1 1; leg B2 1 0; leg A2 0 0 ;;
batch)
    unset STRATA_INKLING_EXPERT_KV_MIB
    leg A 1 0
    leg B 1 0 --engine-extra --prompt-batch 3072
    leg C 1 0 --engine-extra --prompt-batch 4096 ;;
h2|headroom-h2)
    restore=$r/rdna3-exact-engine/whole2/long/prefix.sve
    sha256sum "$restore" >> "$out/input-sha256"
    opts=(--context 67584 --restore "$restore" --prefix 63488 --save --sample-ms 50 --rocprof "$rocm/bin/rocprofv3")
    extra=();
    if [[ $mode == h2 ]]; then
        export STRATA_INKLING_EXPERT_KV_MIB=7800
        opts+=(--engine-extra --cpu-share 0 --stage-ahead 0 --prompt-cache 0)
    else
        unset STRATA_INKLING_EXPERT_KV_MIB
        opts+=(--park-cycle --engine-extra --cpu-share 0 --hot-cache --conversation-cache-mib 4096
               --conversation-cache-l2-mib 2048 --conversation-cache-slots 4 --conversation-cache-min-free-mib 3584
               --prompt-cache 8 --swa-delta-every 256)
        # Alias reclaimed 378 MiB at 67,584 context, not 402 MiB as at the 200K context.
        extra+=(--vram-reserve-mib "${PHOENIX_ALIAS_RESERVE_MIB:-3450}")
    fi
    leg A 0 0 "${opts[@]}"
    leg B 1 0 "${opts[@]}" "${extra[@]}"
    cmp "$out/A/gen.ids" "$out/B/gen.ids"
    cmp "$out/A/save.sve" "$out/B/save.sve"
    sha256sum "$out/"{A,B}/save.sve > "$out/state-sha256"
    if [[ $mode == headroom-h2 ]]; then
        for f in short1.ids short2.ids return.ids; do cmp "$out/A/$f" "$out/B/$f"; done
        cmp "$out/A/return.sve" "$out/B/return.sve"
        sha256sum "$out/"{A,B}/return.sve >> "$out/state-sha256"
    fi
    "$py" -B "$out/trace-p1.py" "$out" --both-compact | tee "$out/trace-summary.json" ;;
*) exit 2 ;;
esac
