"""Summarize private Phoenix captures without publishing prompts or the service config."""
import json
import re
import sys
from itertools import zip_longest
from pathlib import Path

root = Path(sys.argv[1])  # rdna3-loop-behind run directory
def read(path): return json.loads(path.read_bytes())
def diff(x, y): return next(((i,a,b) for i,(a,b) in enumerate(zip_longest(x,y)) if a!=b),None)

report = {}
for path in map(Path, sys.argv[2:]):
    run = root/path
    assert read(run/'guard/stop-reasons.json') == read(run/'recovery.guard/stop-reasons.json') == []
    assert (run/'service-restored').read_text().strip()=='active'
    arms = {}; first = None
    for arm in sorted(run.iterdir()):
        native, http = arm/'result.json', arm/'shrink.json'
        if not native.exists() and not http.exists(): continue
        if native.exists():
            data = read(native); ids = [row['ids'] for row in data]; log = (arm/'stderr').read_text()
        else:
            data = read(http); traces = [json.loads(s) for s in (arm/'native-ids.jsonl').read_text().splitlines()]
            ids = []; parts = []
            for trace in traces:
                parts.append(trace)
                if trace['done']['finish'] != 'cancel':
                    assert len(parts[0]['prompt']) == data[len(ids)]['prompt_tokens']
                    ids.append([token for seg in parts for token in seg['emitted']]); parts=[]
            assert not parts and len(ids)==len(data)==3
            log = (arm/'engine.log').read_text()
        if first is None: first = ids
        refill = re.findall(r'attention caches gave back (\S+) GiB[^\n]*expert cache (\d+) -> (\d+) experts',log)
        assert refill, arm
        arms[arm.name] = dict(ttft_ms=[round(row['ttft_ms'],2) for row in data], ids=list(map(len,ids)),
                              first_diffs=[diff(a,b) for a,b in zip(first,ids,strict=True)], refill=refill)
        if http.exists(): arms[arm.name].update(prompt=[row['prompt_tokens'] for row in data],answers=[row['reply'] for row in data],elapsed_ms=[row['elapsed_ms'] for row in data])
    assert arms; report[path.name]=arms
print(json.dumps(report,indent=2))
