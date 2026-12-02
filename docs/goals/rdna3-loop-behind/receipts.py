"""Summarize completed guarded GEN suites, not partial jobs or benchmark predictions."""
import json
import hashlib
import re
import sys
from pathlib import Path

def load(p): return json.loads(p.read_bytes())
result = {}
for path in map(Path, sys.argv[1:]):
    assert load(path / 'guard/stop-reasons.json') == []
    assert (path / 'service-restored').read_text().strip() == 'active'
    arms = {}
    for wire in sorted(path.glob('*/wire.jsonl')):
        a = wire.parent
        tasks = [load(p) for p in sorted(a.glob('*.json')) if 'task_s' in load(p)]
        if not tasks: continue  # profiler controls are not task runs
        rows = [json.loads(s) for s in wire.read_text().splitlines()]
        tokens = sum(t['generated_tokens'] for t in tasks)
        assert tokens == sum(r['produced'] for r in rows)
        layout = re.findall(r'LB placement=([a-f0-9]+)', (a/'stderr').read_text())
        arms[a.name] = dict(layout=layout, elapsed_s=round(sum(t['task_s'] for t in tasks),3), outputs=tokens,
            decode_tps=round(1000*sum(r['produced']-1 for r in rows)/sum(r['decode_ms'] for r in rows),3),
            cases={t['id']: dict(solved=t['success'], output=t['generated_tokens'], thinking=t['reasoning_tokens'],
                seconds=round(t['task_s'],3), capped=t['exhausted'], calls=t['dispatched'],
                # Bind native prompt IDs, every emitted greedy ID, stop and turn order.
                trajectory_sha256=hashlib.sha256(json.dumps([[x['prompt_ids_sha256'], x['generated_ids'], x['finish']]
                    for x in t['turns']],separators=(',',':')).encode()).hexdigest()) for t in tasks})
    assert arms
    result[path.name] = arms
print(json.dumps(result, indent=1))
