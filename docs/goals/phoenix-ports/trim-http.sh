#!/usr/bin/env bash
# From within rdna3-loop-behind/src/run.sh; keep production unchanged.
set -euo pipefail
exe=$(realpath "$1"); label=$2
unset STRATA_FREEZE_EXPERTS
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
live_repo=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cwd"])' "$cfg")
"$py" -B src/serve-workload.py "$live_repo/serve/server.py" "$cfg" "$out/$label" \
  --mode hot --slots 6 --l2 1536 --floor 6144 --pack 1 --engine "$exe" --token-trace \
  --command "$py" -B "$(dirname "$0")/trim-http.py" "$PWD/src/http-workload.py"
grep 'attention caches gave back' "$out/$label/engine.log"
