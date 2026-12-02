#!/usr/bin/env python3
"""Summarize GPU copies and blocking API time in the native disk-transfer windows."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys


for path in map(Path, sys.argv[1:]):
    result = json.loads((path / 'result.json').read_text())
    regions = {}
    for key, first, last in [('restore', 'transfer', None), ('resave', 'capture', 'flush')]:
        op = result[key]
        phases = {name: ms for ms, event, name, *_ in op['phases'] if event == 'SWAIT'}
        at = op['before']['t']
        regions[key] = (int((at + phases[first]/1000)*1e9),
                        int((at + phases.get(last, op['observed_ms'])/1000)*1e9))
    stats = {key: {} for key in regions}
    for file, field in [('run_memory_copy_trace.csv', 'Direction'), ('run_hip_api_trace.csv', 'Function')]:
        with (path / 'trace' / file).open() as f:
            for key, (lo, hi) in regions.items():
                f.seek(0)
                counts = defaultdict(int)
                times = defaultdict(float)
                for row in csv.DictReader(f):
                    a, b = int(row['Start_Timestamp']), int(row['End_Timestamp'])
                    if not lo <= a <= hi:
                        continue
                    name = row[field].removeprefix('MEMORY_COPY_')
                    if field == 'Function' and not name.startswith(('hipMemcpy', 'hipFree', 'hipMemMap',
                                                                     'hipStreamSynchronize', 'hipMemCreate')):
                        continue
                    counts[name] += 1
                    times[name] += (b-a)/1e6
                stats[key][field] = dict(sorted((n, [c, round(times[n], 3)]) for n, c in counts.items()))
    print(json.dumps({path.name: stats}))
