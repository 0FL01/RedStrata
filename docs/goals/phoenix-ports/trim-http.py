"""Three independent streamed completions on the private Phoenix HTTP fixture."""
import itertools
import json
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

api = runpy.run_path(sys.argv[1])  # rdna3-swa-hot-replay/http-workload.py
client = api['Client'](SimpleNamespace(base_url=os.environ['PHOENIX_URL'], model='inkling-2-mini',
    api='openai', effort='low', reasoning_budget=16, keep_thinking=False, timeout=300))
out = []
for key, lines, answer in [('alpha', 320, 'Paris'), ('beta', 16, 'Rome'), ('gamma', 24, 'Lima')]:
    archive = ''.join(itertools.islice(api['archive'](key), lines))
    messages = [api['turn']('system', f'You are reviewing the {key} archive. Follow the instruction after the log.'),
                api['turn']('user', f'{archive}\nEnd of archive. Reply with this single word and nothing else: {answer}')]
    receipt = client.complete(messages, False, 128)
    assert receipt['reply'].strip() == answer and receipt['finish'] == 'stop', receipt
    out.append(receipt)
(Path(os.environ['PHOENIX_DATA_PATH'])/'shrink.json').write_text(json.dumps(out,indent=2)+'\n')
