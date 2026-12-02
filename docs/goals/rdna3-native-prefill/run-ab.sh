#!/usr/bin/env bash
# Usage: bash run-ab.sh <unique dir> <candidate ELF> <flag=value> [tokens ...]
set -euo pipefail
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
old=$r/rdna3-prefill-next
out=$r/rdna3-native-prefill/${1:?unique output name required}
bin=$2 setting=$3; shift 3
mkdir -- "$out"
while IFS= read -r setting0; do export "$setting0"; done < "$old/live.env"
export STRATA_TOKEN_TIMING=1 POLYSTRATA_HIPCC="$rocm/bin/hipcc"
baseline=${PREFILL_CONTROL_ENGINE:-$r/zen4-cooperative/release-final-poly}
sha256sum "$baseline" "$bin" > "$out/input-sha256"
printf '%s\n' "$setting" > "$out/candidate.env"
exec 8>"$old/gpu.lock"; flock -x 8
systemctl --user is-active --quiet strata
restore_service() {
    local status=$?
    systemctl --user start strata || return 1
    systemctl --user is-active strata > "$out/service-restored"
    return "$status"
}
trap restore_service EXIT
trap 'exit 143' HUP TERM INT
systemctl --user stop strata
guard=$r/zen4-cooperative/source/rdna2-rnd/scripts/run_guarded.py
base=(--model "$model" --max-context 200000 --expert-swaps 0 --threads 8
      --kv q8_0 --temperature 0 --lookup 0 --tokens - --no-draft --max-new "${PREFILL_OUTPUTS:-32}")
leg() {
    local name=$1 eng=$2; shift 2
    local reserve=3072 batch=2048
    if [[ $name == *-B* ]]; then
        reserve=${PREFILL_BENCH_RESERVE:-3072}
        batch=${PREFILL_BENCH_BATCH:-2048}
    fi
    echo "=== $name ==="
    printf 'reserve=%s batch=%s\n' "$reserve" "$batch" > "$out/$name.geometry"
    if ! "$py" -B "$guard" --output "$out/$name.guard" -- bash -c \
        'out=$1; shift; exec /usr/bin/time -v -o "$out.time" "$@" > "$out.ids" 2> "$out.stderr"' _ "$out/$name" \
        timeout --kill-after=15s 240s "$@" "$eng" "${base[@]}" --vram-reserve-mib "$reserve" --prompt-batch "$batch" < "$prompt"; then
        tail -40 "$out/$name.stderr"; return 1
    fi
    grep -E '^prompt |^token timing|routed experts in VRAM|mapped zero-copy' "$out/$name.stderr"
}
(( $# )) || set -- 4096
for tokens in "$@"; do
    case "$tokens" in
        4096) prompt=$r/redstrata-recon/prompt-4096.ids ;;
        8192) prompt=$r/rdna3-exact-engine/prompt-8192.ids ;;
        32768)
            prompt=$out/prompt-32768.ids
            "$py" -B - "$r/rdna3-780m/prompt-65536.ids" "$prompt" <<'PY'
from pathlib import Path
import re
import sys

tokens = re.findall(r'\d+', Path(sys.argv[1]).read_text())
assert len(tokens) == 65536
Path(sys.argv[2]).write_text(','.join(tokens[:32768]) + '\n')
PY
            ;;
        *) echo "Unsupported prompt length $tokens" >&2; exit 2 ;;
    esac
    sha256sum "$prompt" >> "$out/input-sha256"
    leg "$tokens-A1" "$baseline"
    leg "$tokens-B1" "$bin" env "$setting"
    if [[ ${PREFILL_SCREEN_ONLY:-0} != 1 ]]; then
        leg "$tokens-B2" "$bin" env "$setting"
        leg "$tokens-A2" "$baseline"
    fi
    if [[ ${PREFILL_OFF_WITNESS:-0} == 1 ]]; then
        leg "$tokens-off" "$bin" env -u "${setting%%=*}"
    fi
    if [[ $tokens == 4096 ]]; then
        if [[ ${PREFILL_TRACE_CONTROL:-0} == 1 ]]; then
            leg "$tokens-A-profile" "$baseline" "$rocm/bin/rocprofv3" --kernel-trace --memory-copy-trace \
                --hip-runtime-trace --output-format csv --output-directory "$out/$tokens-A-trace" --output-file run --
        fi
        leg "$tokens-B-profile" "$bin" env "$setting" "$rocm/bin/rocprofv3" --kernel-trace --memory-copy-trace \
            --hip-runtime-trace --output-format csv --output-directory "$out/$tokens-B-trace" --output-file run --
    fi
done
"$py" -B - "$out" "$@" <<'PY'
from itertools import zip_longest
from pathlib import Path
import sys

out = Path(sys.argv[1])
ok = True
for tokens in sys.argv[2:]:
    def ids(name):
        return (out / f'{tokens}-{name}.ids').read_text().strip().split(',')

    baseline = ids('A1')
    for label in ('A2', 'B1', 'B2', 'off', 'A-profile', 'B-profile'):
        if not (out / f'{tokens}-{label}.ids').exists():
            continue
        bad = next(((i, x, y) for i, (x, y) in enumerate(zip_longest(baseline, ids(label)), 1) if x != y), None)
        print(f'{tokens} {label}: {bad if bad else str(len(baseline)) + " identical IDs"}')
        ok &= bad is None
raise SystemExit(0 if ok else 1)
PY
