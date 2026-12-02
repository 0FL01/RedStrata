#!/usr/bin/env python3
"""Upper bound from real native IDs, not a simulator of cache admission or eviction."""

import json
from pathlib import Path
import sys


def common(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


history = []
for i, line in enumerate(Path(sys.argv[1]).read_text().splitlines()):
    row = json.loads(line)
    ids, emitted, done = row['prompt'], row['emitted'], row['done']
    if not done or done['finish'] in ('error', 'nonfinite'):
        continue
    reused = done['reused']
    # One row must still be fed for new logits. Use only witnessed committed rows as candidate history.
    overlap = [(min(len(ids) - 1, common(ids, tape)), j, prompt_end, len(tape))
               for j, prompt_end, tape in history]
    best, previous, prior_prompt, tip = max(overlap, default=(0, None, 0, 0))
    # A periodic checkpoint can only improve on the witnessed reuse if a previous decode prefix still matches
    # AND the request diverges before its tip (a complete tip already has its own checkpoint).
    interiors = [(n - max(reused, start), j) for n, j, start, end in overlap if max(reused, start) < n < end]
    delta_rows, delta_from = max(interiors, default=(0, None))
    print(json.dumps(dict(generation=i, input_rows=len(ids), reused=reused, best_witnessed_overlap=best,
                          previous=previous, previous_prompt=prior_prompt, previous_tip=tip,
                          potential_delta_rows=delta_rows, delta_from=delta_from, marks=row.get('marks'))))
    if len(ids) == done['prompt_tokens'] and len(emitted) == done['generated'] and emitted:
        history.append((i, len(ids), ids + emitted[:-1]))
