#!/usr/bin/env bash
# Invoke INSIDE run.sh only. Copy serve-workload.py, native-probe.py and
# http-workload.py from ../rdna3-swa-hot-replay into the private src/.
set -euo pipefail
exe=$(realpath "${1:?worker}")
label=${2:?arm}; size=${3:-4K}
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
live_repo=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cwd"])' "$cfg")
if [[ ${PROFILE_QUAL_EXPLICIT:-0} == 1 ]]; then
    "$py" - "$cfg" "$out/$label-config.json" <<'PY'
import json,sys
with open(sys.argv[1]) as f: cfg=json.load(f)
cfg['args']+=['--no-draft','--lookup','0']
with open(sys.argv[2],'x') as f: json.dump(cfg,f)
PY
    cfg=$out/$label-config.json
fi
# Use the deployed server and config, including its nonzero adaptive prefill
# share and hot-cache settings. Do not inherit a lab-only layout freeze.
unset STRATA_FREEZE_EXPERTS
"$py" -B src/serve-workload.py "$live_repo/serve/server.py" "$cfg" "$out/$label" \
  --mode hot --slots 6 --l2 1536 --floor 6144 --pack 1 --engine "$exe" --token-trace \
  --command "$py" -B "$PWD/src/http-workload.py" --sizes "$size" --label "$label" --require-success
