#!/usr/bin/env bash
# Run on Phoenix. Take the baseline from the live service, not a dirty build tree.
set -euo pipefail
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
old=$r/rdna3-prefill-next
out=$r/rdna3-native-prefill/${1:?unique output name required}
mkdir -- "$out"
exec 8>"$old/gpu.lock"; flock -x 8
systemctl --user is-active --quiet strata
cg=$(systemctl --user show strata -p ControlGroup --value)
pid=''
for p in $(pgrep -U "$UID" -x strata-poly); do
    if grep -Fq "$cg" "/proc/$p/cgroup"; then
        test -z "$pid"
        pid=$p
    fi
done
test -n "$pid"
readlink "/proc/$pid/exe" > "$out/live-exe"
sha256sum "/proc/$pid/exe" > "$out/live-sha256"
eng=$(cat "$out/live-exe")
[[ $(sha256sum "$eng" | cut -d' ' -f1) = $(cut -d' ' -f1 "$out/live-sha256") ]]
if [[ -n ${PREFILL_BENCH_ENGINE:-} ]]; then
    eng=$PREFILL_BENCH_ENGINE
fi
sha256sum "$eng" > "$out/bench-sha256"
cp --reflink=always "$old/live.env" "$out/live.env"
while IFS= read -r setting; do export "$setting"; done < "$out/live.env"
export STRATA_TOKEN_TIMING=1 POLYSTRATA_HIPCC="$rocm/bin/hipcc"
guard=${PREFILL_GUARD:-$r/zen4-cooperative/source/rdna2-rnd/scripts/run_guarded.py}
common=(--model "$model" --max-context 200000 --vram-reserve-mib 3072 --expert-swaps 0 --threads 8
        --kv q8_0 --temperature 0 --lookup 0 --tokens - --no-draft --max-new 32 --prompt-batch 2048)
p4=$r/redstrata-recon/prompt-4096.ids
p8=$r/rdna3-exact-engine/prompt-8192.ids
sha256sum "$p4" "$p8" > "$out/prompts-sha256"
restore_service() {
    local status=$?
    systemctl --user start strata || return 1
    systemctl --user is-active strata > "$out/service-restored"
    return "$status"
}
trap restore_service EXIT
trap 'exit 143' HUP TERM INT
systemctl --user stop strata
leg() {
    local name=$1 prompt=$2; shift 2
    echo "=== $name ==="
    "$py" -B "$guard" --output "$out/$name.guard" -- timeout --kill-after=15s 150s \
        "$@" "$eng" "${common[@]}" < "$prompt" > "$out/$name.log" 2>&1 || {
        tail -40 "$out/$name.log"; return 1;
    }
    grep -E '^prompt |^token timing|routed experts in VRAM|mapped zero-copy' "$out/$name.guard/command.log"
}
leg control4 "$p4"
leg control8 "$p8"
leg trace4 "$p4" "$rocm/bin/rocprofv3" --hip-runtime-trace --kernel-trace --memory-copy-trace \
    --output-format csv --output-directory "$out/trace4" --output-file run --
