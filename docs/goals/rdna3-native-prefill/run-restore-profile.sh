#!/usr/bin/env bash
set -euo pipefail
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
old=$r/rdna3-prefill-next
out=$r/rdna3-native-prefill/${1:?unique output name required}
candidate=${2:-}
candidate_setting=${3:-}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$out"
cp --reflink=always "$r/rdna3-exact-engine/whole2/long/prefix.sve" "$out/prefix.sve"
while IFS= read -r live_setting; do export "$live_setting"; done < "$old/live.env"
export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
exec 8>"$old/gpu.lock"; flock -x 8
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
guard=$r/zen4-cooperative/source/rdna2-rnd/scripts/run_guarded.py
engine=${PREFILL_CONTROL_ENGINE:-$r/zen4-cooperative/release-final-poly}
prompt=$r/rdna3-780m/prompt-65536.ids
sha256sum "$engine" "$prompt" "$out/prefix.sve" > "$out/input-sha256"
leg() {
    local name=$1 eng=$2; shift 2
    local env_args=()
    if [[ -n "$candidate_setting" && "$name" == candidate* ]]; then env_args+=("$candidate_setting"); fi
    if ! "$py" -B "$guard" --output "$out/$name.guard" -- timeout --kill-after=15s 150s \
        env "${env_args[@]}" "$py" -B "$here/restore-profile.py" "$eng" "$model" "$prompt" "$out/prefix.sve" "$out/$name" \
        --outputs "${PREFILL_OUTPUTS:-32}" "$@"; then
        tail -40 "$out/$name.guard/command.log"; return 1
    fi
    cat "$out/$name/result.json"
}
leg control "$engine"
if [[ ${PREFILL_TRACE_CONTROL:-0} == 1 ]]; then
    leg control-trace "$engine" --rocprof "$rocm/bin/rocprofv3"
    cmp "$out/control/ids" "$out/control-trace/ids"
fi
if [[ -n "$candidate" ]]; then
    sha256sum "$candidate" >> "$out/input-sha256"
    printf '%s\n' "$candidate_setting" > "$out/candidate.env"
    leg candidate "$candidate"
    if [[ ${PREFILL_SCREEN_ONLY:-0} != 1 ]]; then
        leg candidate2 "$candidate"
        leg control2 "$engine"
    fi
    leg candidate-trace "$candidate" --rocprof "$rocm/bin/rocprofv3"
    if [[ -n ${PREFILL_EXPECT_KERNEL:-} ]]; then
        grep -qF "$PREFILL_EXPECT_KERNEL" "$out/candidate-trace/trace/run_kernel_trace.csv"
    fi
    cmp "$out/control/ids" "$out/candidate/ids"
    cmp "$out/control/ids" "$out/candidate-trace/ids"
    if [[ ${PREFILL_SCREEN_ONLY:-0} != 1 ]]; then
        cmp "$out/control/ids" "$out/candidate2/ids"
        cmp "$out/control/ids" "$out/control2/ids"
    fi
else
    leg trace "$engine" --rocprof "$rocm/bin/rocprofv3"
fi
