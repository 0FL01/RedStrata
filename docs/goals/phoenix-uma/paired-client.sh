#!/usr/bin/env bash
# Actual client on isolated loopback servers. Each leg has its own DB and spill, same physical project path.
set -euo pipefail; umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs; g=$r/phoenix-uma-native
source "$r/rdna3-780m/paths.sh"; export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
out=$g/${1:?unique directory}; depth=${2:?}; candidate=$(realpath "${3:?}"); shift 3; mkdir "$out"
orig=$r/rdna3-swa-hot/p3-opencode-32k-01; before=$g/deploy-01/original.json
mkdir "$out/project"; export PHOENIX_STABLE_PROJECT=$out/project PHOENIX_OC_ARCHIVE_TOKENS=$depth PHOENIX_OC_TIMEOUT=${PHOENIX_OC_TIMEOUT:-900}
sed 's@^cd "\$work/project"$@cd "$PHOENIX_STABLE_PROJECT"@' "$orig/opencode-probe.sh" > "$out/client.sh"
grep -q '^cd "\$PHOENIX_STABLE_PROJECT"$' "$out/client.sh"
cp --reflink=always "$orig/http-workload.py" "$out/http-workload.py"
# Keep the fixture receipt with the leg's client artifacts, not shared between processes.
sed -i "s@Path('../archive-count.json')@(Path(os.environ['PHOENIX_DATA_PATH']) / 'archive-count.json')@" "$out/client.sh"
exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8; systemctl --user is-active --quiet strata
restore(){ rc=$?; trap - EXIT; systemctl --user start strata; "$py" -B "$r/rdna3-uma-recon/ready.py"; systemctl --user is-active strata > "$out/service-restored"; exit "$rc"; }; trap restore EXIT; trap 'exit 143' HUP TERM INT
systemctl --user stop strata
for leg do
    "$py" - "$before" "$out/$leg.cfg" "$leg" "$candidate" <<'PY'
import json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_bytes()); arm=sys.argv[3][0]
assert arm in ('A','D','P'); c['env']['STRATA_RDNA3_UMA_LIFECYCLE']='0' if arm=='A' else '1'
if arm!='A': c['exe']=sys.argv[4]
if arm=='P': c['env']['PHOENIX_UMA_PREFILL']='1'; c['args']+=['--window','1']
Path(sys.argv[2]).write_text(json.dumps(c))
PY
    "$py" -B "$g/source/rdna2-rnd/scripts/run_guarded.py" --output "$out/$leg.guard" -- \
        timeout --kill-after=20s "$((PHOENIX_OC_TIMEOUT * 3 + 120))s" "$py" -B "$orig/serve-workload.py" \
        "$repo/serve/server.py" "$out/$leg.cfg" "$out/$leg" --mode hot --pack 1 --l2 1536 --delta 256 --floor 6144 --budget 4096 \
        --slots 6 --checkpoints 8 --background-mib "${PHOENIX_BACKGROUND_MIB:-0}" --token-trace --command bash "$out/client.sh"
done
