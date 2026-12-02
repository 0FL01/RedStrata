#!/usr/bin/env bash
# Actual OpenCode client, with its own DB/config and only the loopback benchmark provider.
set -euo pipefail
umask 077
work=${PHOENIX_DATA_PATH:?private run directory}/opencode
url=${PHOENIX_URL:?loopback server}/v1
[[ $url == http://127.0.0.1:*/* ]]
export OPENCODE_DISABLE_FREE_MODELS=1
export XDG_CONFIG_HOME=$work/config XDG_DATA_HOME=$work/data XDG_CACHE_HOME=$work/cache XDG_STATE_HOME=$work/state
export OPENCODE_DB=$work/opencode.db
mkdir -p "$XDG_CONFIG_HOME/opencode" "$work/project"
cat > "$XDG_CONFIG_HOME/opencode/opencode.json" <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "update": "disable",
  "compaction": {"auto": false},
  "snapshots": false,
  "model": "phoenix/inkling-2-mini",
  "policies": [
    {"action": "provider.use", "resource": "*", "effect": "deny"},
    {"action": "provider.use", "resource": "phoenix", "effect": "allow"}
  ],
  "permissions": [
    {"action": "*", "resource": "*", "effect": "deny"},
    {"action": "read", "resource": "*", "effect": "allow"}
  ],
  "providers": {
    "phoenix": {
      "name": "Private Phoenix benchmark",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {"baseURL": "$url", "apiKey": "{env:STRATA_API_KEY}", "headerTimeout": 900000},
      "models": {
        "inkling-2-mini": {
          "name": "Inkling 2 Mini", "limit": {"context": 200000, "output": 512},
          "capabilities": {"tools": true, "temperature": true},
          "compatibility": {"maxTokensField": "max_tokens", "reasoningField": "reasoning_content"},
          "body": {"temperature": 0, "reasoning_effort": "low", "reasoning_budget_tokens": 48}
        }
      }
    }
  }
}
EOF
cd "$work/project"
printf 'Build report A\nCHECK = cobalt-73\n' > a.txt
printf 'Build report B\nCHECK = violet-41\n' > b.txt
if [[ ${PHOENIX_OC_ROWS:-0} != 0 ]]; then
    python3 -B - "$PHOENIX_OC_ROWS" <<'PY'
from pathlib import Path
import random
import sys

for i, path in enumerate(map(Path, ('a.txt', 'b.txt'))):
    rng = random.Random(9273 + i)
    with path.open('a') as f:
        for line in range(int(sys.argv[1])):
            print(f'Build {line:05d}: scheduler verified source map, artifact {rng.randrange(10**8):08d}; '
                  f'checks={rng.randrange(10**4):04d}, status=accepted.', file=f)
PY
fi
oc=${PHOENIX_OPENCODE:-$HOME/.local/bin/opencode}
run() {
    local name=$1; shift
    /usr/bin/time -p -o "$work/$name.time" timeout --kill-after=10s 210s \
        "$oc" run --standalone -m phoenix/inkling-2-mini --format json "$@" \
        > "$work/$name.jsonl" 2> "$work/$name.stderr"
}
judge() {
    python3 -B - "$work/$1.jsonl" "$2" "$3" <<'PY'
import json
from pathlib import Path
import sys

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.startswith('{')]
sid = next((e.get('sessionID') for e in rows if e.get('sessionID')), '')
text = ''.join(e.get('part', {}).get('text', '') for e in rows if e.get('type') == 'text').strip()
tools = [e.get('part', {}).get('tool') for e in rows if e.get('type') == 'tool_use']
assert sid, [e.get('type') for e in rows]
assert sys.argv[2] == text and (sys.argv[3] != 'read' or 'read' in tools), (text, tools)
print(sid)
PY
}
run A 'Use the read tool to open a.txt in the project. Then answer with the exact CHECK value only.'
sid=$(judge A cobalt-73 read)
run B 'Use the read tool to open b.txt in the project. Then answer with the exact CHECK value only.'
judge B violet-41 read >/dev/null
run A-return --session "$sid" 'Return the CHECK value from earlier in this session again, without using any tool.'
test "$(judge A-return cobalt-73 no-need)" = "$sid"
python3 -B - "$work" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
results = {}
for label in ('A', 'B', 'A-return'):
    rows = (path / f'{label}.jsonl').read_text().splitlines()
    outputs = [json.loads(s) for s in rows if s.startswith('{')]
    results[label] = {'seconds': float((path / f'{label}.time').read_text().splitlines()[0].split()[1]),
                      'steps': [e['part']['tokens'] for e in outputs if e.get('type') == 'step_finish']}
print(json.dumps(dict(client='OpenCode', passed=True, sessions=2, returned=True, results=results)))
PY
