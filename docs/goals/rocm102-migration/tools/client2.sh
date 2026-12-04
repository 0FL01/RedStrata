#!/usr/bin/env bash
# Inside guard-v2.sh: bash client2.sh DIR DEPTH ARM... (A* = installed production config, B* = 10.2 candidate with
# PHX_CLIENT_B_EXE / PHX_CLIENT_B_ENV; PHX_CLIENT_A_SDK=102 once production is on 10.2;
# distinct names, e.g. A1 B1 B2 A2).
# Same frozen OpenCode fixture and HTTP workload as native-agent-continuation/client.sh; each arm's server runs
# under sdkrun.sh with its own SDK, and B's config points exe/lib_dirs at the 10.2 build and adds its flags.
set -euo pipefail
out=$(realpath -m "${1:?}"); depth=${2:?}; shift 2
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs; M=$R/rocm102-migration
source "$R/rdna3-780m/paths.sh"
fixture=$R/phoenix-uma-native/integrated-client-01
http=$R/rdna3-swa-hot/p3-opencode-32k-01/serve-workload.py
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
lib102=$HOME/ai/agent-frameworks/RedStrata/.venv-rocm102/lib/python3.13/site-packages/_rocm_sdk_devel/lib
mkdir "$out" "$out/project"
export PHOENIX_STABLE_PROJECT="$out/project" PHOENIX_OC_ARCHIVE_TOKENS="$depth" PHOENIX_OC_TIMEOUT=900
for arm do
    "$py" - "$cfg" "$out/$arm.cfg" "$arm" "${PHX_CLIENT_B_EXE:-$M/build-102/strata-poly}" "$lib102" <<'PY'
import json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_bytes()); assert c['env']['STRATA_RDNA3_UMA_LIFECYCLE']=='1'
import os
if sys.argv[3].startswith('B'):
    c['exe']=sys.argv[4]; c['lib_dirs']=[sys.argv[5]]
    c['env']['STRATA_PHOENIX_BF16_EXACT']='1'; c['env']['STRATA_PHOENIX_KQ_UNIFORM']='1'
    at=c['args'].index('--vram-reserve-mib'); c['args'][at+1]='3462'
    for kv in os.environ.get('PHX_CLIENT_B_ENV','').split():   # extra candidate flags, K=V
        k,v=kv.split('=',1); c['env'][k]=v
Path(sys.argv[2]).write_text(json.dumps(c))
PY
    sdk=${PHX_CLIENT_A_SDK:-713}; [[ $arm == B* ]] && sdk=102   # A = the installed config (10.2 after the rollout)
    for i in $(seq 1 36); do   # the previous arm's worker must have released its memory (workload needs ~19.5 GiB)
        (( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) >= 20 * 1024 * 1024 )) && break; sleep 5; done
    want=$("$py" -c 'import json,os,sys; print(os.path.realpath(json.load(open(sys.argv[1]))["exe"]))' "$out/$arm.cfg")
    ( for i in $(seq 1 900); do   # this arm's worker (by exe), once ROCr is loaded: its ROCm libraries
          for p in $(pgrep -x strata-poly); do
              [[ $(readlink -f /proc/$p/exe 2>/dev/null) == "$want" ]] || continue
              grep -q libhsa-runtime64 /proc/$p/maps 2>/dev/null || continue
              sleep 20; grep -oE '/[^ ]*\.so[^ ]*' /proc/$p/maps | grep -E 'rocm|hip|hsa' | sort -u > "$out/$arm.maps"; exit 0
          done; sleep 1; done ) &
    "$M/sdkrun.sh" "$sdk" "$py" -B "$http" "$repo/serve/server.py" "$out/$arm.cfg" "$out/$arm" --mode hot --pack 1 \
        --l2 1536 --delta 256 --floor 6144 --budget 4096 --slots 6 --checkpoints 8 \
        --background-mib "${PHX_CLIENT_BACKGROUND_MIB:-1024}" \
        --token-trace --command bash "$fixture/client-title.sh"
done
