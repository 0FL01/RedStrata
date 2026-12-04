#!/usr/bin/env bash
# run.sh NAME SDK(713|102) BIN PROMPT_LEN NEW [engine args...]; env passes through (the guard also exports the
# live production worker's STRATA_* env). Guarded; one SDK on the library path; records maps, power, energy.
set -euo pipefail
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
M=$R/rocm102-migration
name=$1 sdk=$2 bin=$3 plen=$4 n=$5; shift 5
source "$R/rdna3-780m/paths.sh"
export STRATA_TOKEN_TIMING=1
mkdir -p "$M/runs"; out=$M/runs/$name
pf=$R/rdna3-780m/prompt-$plen.ids; [ -f "$pf" ] || pf=$M/prompts/prompt-$plen.ids   # 8192 = prefix of prompt-65536
sha_before=$(sha256sum "$bin" | cut -d" " -f1)
bash "$R/native-agent-continuation/guard-v2.sh" "$out" "$M/sdkrun.sh" "$sdk" "$py" -I "$M/tools/engine.py" \
  "$out/e" "$bin" "$model" "$n" "$pf" "$@" > "$out.log" 2>&1 || { tail -20 "$out.log"; tail -20 "$out/e/stderr.txt" 2>/dev/null; exit 1; }
[[ $(sha256sum "$bin" | cut -d" " -f1) == "$sha_before" ]] || { echo "binary changed during the run" >&2; exit 1; }
echo "$sha_before  $bin" > "$out/bin.sha256"
grep -hE '^prompt |^token timing' "$out/e/stderr.txt" | head -3; cat "$out/e/energy.txt"
