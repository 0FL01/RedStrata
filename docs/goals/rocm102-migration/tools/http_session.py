"""Production session check across the ROCm 10.2 rollout (synthetic, non-private prompt; existing files untouched).

http_session.py pre  OUT NAME   on the running 7.13 production service: turn 1, SAVE the session as NAME in the
                                configured slot_save_path (a new file), then turn 2 from that state.
http_session.py post OUT NAME   on the running 10.2 service: RESTORE NAME, the same turn 2 (must equal the 7.13
                                answer), then turn 3 as warm continuation, and a fresh two-turn conversation (hot cache).
Greedy (temperature 0); records answers, cache_n/prompt_n/prompt_ms and wall times.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

phase, out, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
base = 'http://127.0.0.1:8080'
headers = {'Content-Type': 'application/json'}
if os.getenv('STRATA_API_KEY'): headers['Authorization'] = 'Bearer ' + os.environ['STRATA_API_KEY']
repo = Path(os.environ.get('PHX_SOURCE', Path.home()/'.cache/opencode-tmp/opencode/polystrata-runs/rocm102-migration/src'))
code = (repo/'src/poly/inkling_attend_h2.cu').read_text()[:9000]   # public source text, ~3K tokens

def post(path, body, timeout=600):
    t = time.monotonic()
    res = json.load(urlopen(Request(base + path, data=json.dumps(body).encode(), headers=headers), timeout=timeout))
    return res, time.monotonic() - t

def chat(messages, tag):
    body = dict(model='inkling-2-mini', messages=messages, temperature=0, max_tokens=96, reasoning_effort='low',
                reasoning_budget_tokens=32)
    res, wall = post('/v1/chat/completions', body)
    msg = res['choices'][0]['message']['content']
    rec = dict(tag=tag, answer=msg, answer_sha=hashlib.sha256(msg.encode()).hexdigest()[:16], wall_s=round(wall, 3),
               usage=res.get('usage'), timings={k: v for k, v in (res.get('timings') or {}).items()
                                                if k in ('cache_n', 'prompt_n', 'prompt_ms', 'predicted_n', 'predicted_ms')})
    print(json.dumps({k: rec[k] for k in ('tag', 'answer_sha', 'wall_s', 'timings')}), flush=True)
    return msg, rec

u1 = dict(role='user', content='Here is a CUDA/HIP source file:\n\n' + code + '\n\nIn one sentence, what does it compute?')
u2 = 'Name the template parameters of flash_h2_kernel, comma-separated.'
u3 = 'Which helper packs two floats into one 32-bit word?'
log = []
if phase == 'pre':
    a1, r = chat([u1], 'turn1'); log.append(r)
    res, wall = post('/slots/0?action=save', dict(filename=name))
    log.append(dict(tag='save', wall_s=round(wall, 3), result=res))
    print(json.dumps(dict(tag='save', result=res)), flush=True)
    a2, r = chat([u1, dict(role='assistant', content=a1), dict(role='user', content=u2)], 'turn2'); log.append(r)
    (out/'pre-state.json').write_text(json.dumps(dict(a1=a1, a2=a2, name=name)) + '\n')
elif phase == 'post':
    pre = json.loads((out/'pre-state.json').read_text())
    res, wall = post('/slots/0?action=restore', dict(filename=name))
    log.append(dict(tag='restore', wall_s=round(wall, 3), result=res))
    print(json.dumps(dict(tag='restore', result=res)), flush=True)
    msgs = [u1, dict(role='assistant', content=pre['a1']), dict(role='user', content=u2)]
    a2, r = chat(msgs, 'turn2-restored'); log.append(r)
    r['equal_to_713'] = a2 == pre['a2']
    a3, r = chat(msgs + [dict(role='assistant', content=a2), dict(role='user', content=u3)], 'turn3-warm'); log.append(r)
    f1, r = chat([dict(role='user', content='Here is another file:\n\n' + code[:6000] + '\n\nSummarize it in one line.')], 'fresh1'); log.append(r)
    f2, r = chat([dict(role='user', content='Here is another file:\n\n' + code[:6000] + '\n\nSummarize it in one line.'),
                  dict(role='assistant', content=f1), dict(role='user', content=u3)], 'fresh2-warm'); log.append(r)
    log.append(dict(tag='verdict', restored_turn2_equal=log[1]['equal_to_713']))
    print(json.dumps(log[-1]), flush=True)
else:
    raise SystemExit('phase must be pre or post')
(out/f'{phase}.json').write_text(json.dumps(log, indent=1) + '\n')
