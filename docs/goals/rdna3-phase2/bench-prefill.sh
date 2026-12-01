#!/usr/bin/env bash
# The caller supplies the same TheRock environment and stops other GPU inference first.
# Usage: bench-prefill.sh ENGINE MODEL PROMPT_IDS OUT [PROMPT_BATCH [MAX_NEW]]
# Set PROFILE=1 for a separate rocprofv3 run; do not compare traced timings to clean timings.
set -euo pipefail
if (( $# < 4 || $# > 6 )); then
    echo "usage: $0 ENGINE MODEL PROMPT_IDS OUT [PROMPT_BATCH [MAX_NEW]]" >&2
    exit 2
fi
engine=$1 model=$2 prompt=$3 out=$4 batch=${5:-2048} max_new=${6:-128}
mkdir -p "$(dirname -- "$out")"
export DEBUG_HIP_DYNAMIC_QUEUES=0 STRATA_TOKEN_TIMING=1
export STRATA_INKLING_FLASH=1 STRATA_INKLING_DECODE=1 STRATA_INKLING_NORM_Q8=1
export STRATA_INKLING_TAIL_MOE=1 STRATA_INKLING_ROUTE_DUAL=1 STRATA_RDNA3_UMA_EXPERTS=1
unset HSA_OVERRIDE_GFX_VERSION
cmd=("$engine" --model "$model" --tokens - --max-new "$max_new" --kv q8_0
     --max-context "${MAX_CONTEXT:-200000}" --prompt-batch "$batch" --threads 8
     --vram-reserve-mib 3072 --expert-swaps 0 --conversation-cache-mib 0 --temperature 0 --lookup 0 --no-draft)
if [[ -n ${TOP_PROBS:-} ]]; then cmd+=(--top-probs "$TOP_PROBS"); fi
if [[ -n ${FOLLOW_IDS:-} ]]; then cmd+=(--follow "$(<"$FOLLOW_IDS")"); fi
if [[ ${PROFILE:-0} == 1 ]]; then
    cmd=(rocprofv3 -d "$out.trace" -o run -f csv --kernel-trace --memory-copy-trace --hip-runtime-trace -- "${cmd[@]}")
fi
"${cmd[@]}" < "$prompt" > "$out.ids" 2> "$out.log"
grep -E 'loaded in|mapped zero-copy|^prompt |^token timing' "$out.log"
