#!/usr/bin/env bash
# Usage (on phoenix): decode.sh NAME BIN PROMPT_LEN NEW [extra args...]; env passes through. Runs under guard-v2 (stops prod).
set -euo pipefail
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
D=$R/rdna3-decode-speed
name=$1 bin=$2 plen=$3 n=$4; shift 4
source "$R/rdna3-780m/paths.sh"
export STRATA_TOKEN_TIMING=1
mkdir -p "$D/runs"
out=$D/runs/$name
bash "$R/native-agent-continuation/guard-v2.sh" "$out" bash -c '
  o=$0; ${PREFIX:-} "$1" --model "$2" --kv q8_0 --max-context 200000 --prompt-batch 2048 --threads 8 --vram-reserve-mib 3474 --expert-swaps 0 \
    --temperature 0 --lookup 0 --no-draft --max-new "$3" --tokens - "${@:5}" < "$4" > "$o/ids.txt" 2> "$o/stderr.txt"' \
  "$out" "$bin" "$model" "$n" "$R/rdna3-780m/prompt-$plen.ids" "$@" > "$out.log" 2>&1 || { tail -30 "$out.log"; tail -30 "$out/stderr.txt"; exit 1; }
grep -hE '^prompt |^token timing' "$out/stderr.txt" | head -5
