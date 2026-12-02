#!/usr/bin/env python3
"""Require both H2 dispatches and count SWA gather/commit in a traced 64K append."""

import csv
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
both_compact = sys.argv[2:] == ['--both-compact']
summary = {}
for name in 'AB':
    directory = root / name
    result = json.loads((directory / 'result.json').read_text())
    patterns = {'gather': 'swa_tail_copy<true>', 'commit': 'swa_tail_copy<false>',
                'h2_prep': 'prestage_h2_kv(', 'h2_attention': 'flash_h2_kernel<true, false, true>'}
    times = {key: [] for key in patterns}
    with (directory / 'trace/run_kernel_trace.csv').open() as f:
        for row in csv.DictReader(f):
            for key, pattern in patterns.items():
                if pattern in row['Kernel_Name']:
                    times[key].append((int(row['End_Timestamp']) - int(row['Start_Timestamp'])) / 1e6)
    # The optional return reads sixteen rows through the wrapped compact ring, plus its final row alone.
    wanted = 40 * (1 + ('return' in result)) if both_compact or name == 'B' else 0
    observed = {k: len(v) for k, v in times.items()}
    assert observed == dict(gather=wanted, commit=wanted, h2_prep=8, h2_attention=8), observed
    assert result['gen']['outputs'] == 32 and result['gen']['reused'] == 63488 and result['gen']['fresh'] == 2048
    if 'return' in result:
        assert result['return']['outputs'] == 32 and result['return']['reused'] == 65567 and result['return']['fresh'] == 17
    summary[name] = {k: {'count': len(v), 'sum_ms': sum(v)} for k, v in times.items()}
print(json.dumps(summary, indent=2))
