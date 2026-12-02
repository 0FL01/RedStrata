"""Summarize live-park198 worker lifetime I/O, conditional admission and generated IDs (no prompts)."""
import json
from pathlib import Path
import re
import sys

run = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else None  # optional grant or zero: fail closed on missing controls
assert mode in (None, 'grant', 'zero')
base = None; seen = set()
assert (run / 'service-restored').read_text().strip() == 'active'
for path in sorted(run.glob('*/result.json')):
    leg = path.parent
    seen.add(leg.name)
    assert json.loads((run / (leg.name + '.guard') / 'stop-reasons.json').read_bytes()) == []
    result = json.loads(path.read_bytes())
    log = (leg / 'stderr').read_text()
    assert '--cpu-share' not in json.loads((leg / 'argv.json').read_bytes())
    assert 'parked 198048 tokens' in log and 'restored 198048 tokens' in log and result['return']['reused'] == 198048
    budgets = re.findall(r'elastic L2 release (\d+) MiB \(available (-?\d+) MiB\)', log)
    assert bool(budgets) == ('elastic' in leg.name)
    # write_bytes measures storage attributed by Linux, not DDR traffic or SSD-internal writes.
    io = dict(line.split(': ') for line in result['final_io'].splitlines())
    after = result['gen']['end']; delta = int(io['write_bytes']) - after['write_bytes']
    sequences = {phase: (leg / (phase + '.ids')).read_text().strip().split(',')
                 for phase in ('gen', 'short1', 'short2', 'return')}
    if base is None:
        base = sequences
    if mode:
        assert sequences == base and sum(map(len, sequences.values())) == 66
        if mode == 'grant' and 'elastic' in leg.name:
            assert {b for b, _ in budgets} == {'4096'} and delta < (1 << 20)
        else:
            assert delta > (1 << 30)
            if budgets: assert any(b == '0' for b, _ in budgets)
    print(json.dumps(dict(leg=leg.name, release_mib_available_mib=budgets, worker_write_bytes_after_gen=delta,
                          return_ttft_ms=result['return']['ttft_ms'], reused=result['return']['reused'],
                          ids_equal={phase: ids == base[phase] for phase, ids in sequences.items()})))
assert base is not None
if mode:
    assert seen == ({'D1', 'D2', 'Delastic1', 'Delastic2'} if mode == 'grant' else {'D', 'Delastic'})
