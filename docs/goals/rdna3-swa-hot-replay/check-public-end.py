#!/usr/bin/env python3
"""Check equal native tapes and gated reuse of public ends in the Phoenix fixture."""

import json
from pathlib import Path
import sys


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


root = Path(sys.argv[1])
off, on = (root / f'public-end-{arm}' for arm in ('off', 'on'))
control, candidate = [rows(p / 'native-ids.jsonl') for p in (off, on)]
assert len(control) == len(candidate) > 11, 'missing native or continuation receipts'
for i, (left, right) in enumerate(zip(control, candidate)):
    for key in ('prompt', 'emitted'):
        a, b = left[key], right[key]
        if a != b:
            at = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise SystemExit(f'native segment {i}, {key} index {at}: {a[at:at+1]} vs {b[at:at+1]}')
assert not any('public_end=1' in x['marks'] for x in control)
assert sum('public_end=1' in x['marks'] for x in candidate) == 11, 'expected exactly the original HTTP prompts'

before, after = [{r['step']: r for r in rows(p / 'workload.jsonl') if r.get('step')} for p in (off, on)]
assert before.keys() == after.keys() and len(after) == 11
assert all(r['passed'] for pair in (before, after) for r in pair.values())
for k in ('A.return', 'A.revise-tail', 'A.rollback'):
    print(f'{k}: reuse {before[k]["reused_tokens"]} -> {after[k]["reused_tokens"]}')
    assert after[k]['reused_tokens'] >= before[k]['reused_tokens'], k
assert after['A.return']['reused_tokens'] > before['A.return']['reused_tokens']
assert after['A.revise-tail']['reused_tokens'] > before['A.revise-tail']['reused_tokens']
print(f'exact emitted IDs: {sum(len(r["emitted"]) for r in candidate)}')
