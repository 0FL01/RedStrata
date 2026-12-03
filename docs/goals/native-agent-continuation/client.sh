#!/usr/bin/env bash
# Inside guard.sh: bash client.sh DIR CANDIDATE 16k A B [B A]. Reuse the frozen OpenCode fixture unchanged.
set -euo pipefail
out=$(realpath -m "${1:?}"); exe=$(realpath "${2:?}"); depth=${3:?}; shift 3
source "$R/rdna3-780m/paths.sh"
fixture=$R/phoenix-uma-native/integrated-client-01
http=$R/rdna3-swa-hot/p3-opencode-32k-01/serve-workload.py
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
mkdir "$out" "$out/project"
export PHOENIX_STABLE_PROJECT="$out/project" PHOENIX_OC_ARCHIVE_TOKENS="$depth" PHOENIX_OC_TIMEOUT=900
for arm do
    "$py" - "$cfg" "$out/$arm.cfg" "$arm" "$exe" <<'PY'
import json,os,sys
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_bytes()); assert c['env']['STRATA_RDNA3_UMA_LIFECYCLE']=='1'
if os.getenv('PHX_CLIENT_TRIM_ONLY')=='1':
    release=os.getenv('PHX_CLIENT_RELEASE_TRIM')=='1'
    flag='STRATA_PHOENIX_TRIM_HEADROOM' if release else 'PHX_TRIM_HEADROOM'
    if not release or sys.argv[3].startswith('B'):
        c['exe']=sys.argv[4]
    c['env'].pop(flag,None)
    if sys.argv[3].startswith('B'):
        c['env'][flag]='1'
    elif release and os.getenv('PHX_CLIENT_ORIGINAL_D2')=='1':
        at=c['args'].index('--conversation-cache-min-tokens')
        assert c['args'][at+1]=='982'
        del c['args'][at:at+2]
elif sys.argv[3].startswith('B'):
    if os.getenv('PHX_CLIENT_CACHE_ONLY')=='1':
        c['args']+=['--conversation-cache-min-tokens','982']
    else:
        c['exe']=sys.argv[4]; c['env']['STRATA_PHOENIX_MICRO_Q8']='1'
        c['env']['STRATA_PHOENIX_MICRO_MOE']='1'
        c['args']+=['--conversation-cache-min-tokens','768']
Path(sys.argv[2]).write_text(json.dumps(c))
PY
    "$py" -B "$http" "$repo/serve/server.py" "$out/$arm.cfg" "$out/$arm" --mode hot --pack 1 \
        --l2 1536 --delta 256 --floor 6144 --budget 4096 --slots 6 --checkpoints 8 \
        --background-mib "${PHX_CLIENT_BACKGROUND_MIB:-2048}" \
        --token-trace --command bash "$fixture/client-title.sh"
done
