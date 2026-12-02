#!/usr/bin/env bash
# Actual installed worker, not a second benchmark server. Use a fresh private OpenCode DB each leg.
set -euo pipefail; umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs; g=$r/phoenix-uma-native
source "$r/rdna3-780m/paths.sh"
out=$g/${1:?unique directory}; sha=${2:?expected SHA256}; depth=${3:-0}
mkdir "$out"; lock=$r/rdna3-prefill-next/gpu.lock
# deploy.sh can run this as its last rollback-protected check while holding the same open lock.
if [[ $(readlink /proc/$$/fd/8 || :) != "$lock" ]]; then exec 8>"$lock"; fi
flock -x 8
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
export PHOENIX_URL=http://127.0.0.1:8080 PHOENIX_DATA_PATH="$out" PHOENIX_OC_ARCHIVE_TOKENS="$depth" PHOENIX_OC_TIMEOUT=${PHOENIX_OC_TIMEOUT:-900}
export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
worker(){ "$py" - "$cfg" "$sha" <<'PY'
import hashlib,json,sys
from pathlib import Path
from urllib.request import urlopen
c=json.loads(Path(sys.argv[1]).read_bytes()); matches=[]
for p in Path('/proc').glob('[0-9]*/exe'):
    try:
        if str(p.readlink())==c['exe']: matches.append(p)
    except OSError: pass
p,=matches
with p.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==sys.argv[2]
env=(p.parent/'environ').read_bytes().split(b'\0'); assert all(f'{k}={v}'.encode() in env for k,v in c['env'].items())
with urlopen('http://127.0.0.1:8080/health',timeout=5) as f: h=json.load(f)
assert h['loaded'] and h['max_context']==200000
print(p.parent.name, c['exe'],sys.argv[2],c['env'].get('STRATA_RDNA3_UMA_LIFECYCLE','0'))
PY
}
worker > "$out/live-before"
probe=$r/rdna3-swa-hot/p3-opencode-32k-01/opencode-probe.sh
if [[ -n ${4:-} ]]; then
    plugin=$(realpath "$4"); [[ -f $plugin/index.js ]]
    sed '/^  "update": "disable",/a\  "plugins": ["'"$plugin"'"],' "$probe" > "$out/client.sh"
    cp --reflink=always "$(dirname "$probe")/http-workload.py" "$out/http-workload.py"
    probe=$out/client.sh
fi
"$py" "$g/source/rdna2-rnd/scripts/run_guarded.py" --output "$out/client.guard" -- bash "$probe"
worker > "$out/live-after"; cmp "$out/live-before" "$out/live-after"
