#!/usr/bin/env bash
# Inside guard-v2.sh: restore_compare.sh OUT SLOTFILE ORIGINAL_JSON. For the 7.13 config (rollback copy) and the live
# 10.2 config, start a fresh temporary server on a spare port, RESTORE the same 7.13-made slot file, send turn 2,
# and record cache_n: separates slot-restore behaviour from the SDK switch.
set -euo pipefail
out=$(realpath -m "${1:?}"); slot=${2:?}; orig=$(realpath "${3:?}"); mkdir -p "$out"
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs; M=$R/rocm102-migration
py=$HOME/ai/agent-frameworks/RedStrata/.venv/bin/python; repo=$HOME/ai/agent-frameworks/RedStrata
live=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
for arm in 713 102; do
  src=$orig; [ $arm = 102 ] && src=$live
  "$py" - "$src" "$out/$arm.json" "$out/$arm.engine.log" <<'PY'
import json,sys
c=json.load(open(sys.argv[1])); c.update(port=8092, log=sys.argv[3]); c.pop('vision',None)
open(sys.argv[2],'w').write(json.dumps(c))
PY
  ( cd "$repo"; env -u LD_LIBRARY_PATH "$py" serve/server.py --engine strata --config "$out/$arm.json" --port 8092 > "$out/$arm.server.log" 2>&1 ) &
  srv=$!
  for i in $(seq 1 120); do curl -s http://127.0.0.1:8092/health | grep -q '"loaded": *true' && break; sleep 1; done
  STRATA_HTTP_BASE=http://127.0.0.1:8092 "$py" - "$out" "$arm" "$slot" "$M/deploy-03/session/pre-state.json" <<'PY'
import json,sys,time
from pathlib import Path
from urllib.request import Request, urlopen
out,arm,slot,pre=sys.argv[1:5]; pre=json.load(open(pre)); base='http://127.0.0.1:8092'
code=(Path.home()/'.cache/opencode-tmp/opencode/polystrata-runs/rocm102-migration/src/src/poly/inkling_attend_h2.cu').read_text()[:9000]
def post(p,b):
    t=time.monotonic(); r=json.load(urlopen(Request(base+p,data=json.dumps(b).encode(),headers={'Content-Type':'application/json'}),timeout=600)); return r,time.monotonic()-t
r,w=post('/slots/0?action=restore',dict(filename=slot))
u1=dict(role='user',content='Here is a CUDA/HIP source file:\n\n'+code+'\n\nIn one sentence, what does it compute?')
msgs=[u1,dict(role='assistant',content=pre['a1']),dict(role='user',content='Name the template parameters of flash_h2_kernel, comma-separated.')]
c,w2=post('/v1/chat/completions',dict(model='inkling-2-mini',messages=msgs,temperature=0,max_tokens=96,reasoning_effort='low',reasoning_budget_tokens=32))
a=c['choices'][0]['message']['content']; t=c.get('timings',{})
rec=dict(arm=arm,restored=r.get('n_restored'),restore_ms=r.get('timings'),cache_n=t.get('cache_n'),prompt_n=t.get('prompt_n'),prompt_ms=t.get('prompt_ms'),equal_to_713_pre=a==pre['a2'])
print(json.dumps(rec)); open(f'{out}/{arm}.json.result','w').write(json.dumps(rec)+'\n')
PY
  kill $srv; wait $srv 2>/dev/null || true
  for i in $(seq 1 30); do pgrep -f "port 8092" >/dev/null || break; sleep 1; done
done
