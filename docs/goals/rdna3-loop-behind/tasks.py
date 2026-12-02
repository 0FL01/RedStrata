"""Phoenix pilot: shared rendered fixtures and existing safe graders, no model-generated code execution."""
import json
import os
import subprocess
import sys
from pathlib import Path
from tools.inkling_weights import tideglass_quality as q

mode, directory, *args = sys.argv[1:]
out = Path(directory)
out.mkdir()
cfg = json.loads(q.CONFIG.read_text())
tok = q.Tokenizer.from_dir(Path(cfg['tokenizer']))
assert tok.encode(q.INKLING_STOP, parse_special=True) == [200006]
template = q.ChatTemplate(Path(cfg['tokenizer']) / 'chat_template.jinja')
tasks = json.loads(q.MANIFEST.read_text())['tasks']
cases = [next(c for c in tasks if c['id'] == k) for k in ('2k-logic-04', '2k-py-05')] + [q.DEBUG[0]]
extended = os.getenv('LB_SUITE') == 'extended'
if extended:
    cases.extend(next(c for c in tasks if c['id'] == k) for k in ('2k-logic-02', '2k-rs-06', '2k-py-03'))
    cases.append(q.DEBUG[1])
holdout = os.getenv('LB_SUITE') == 'holdout'
if holdout:
    cases = [q.REPAIR, next(c for c in tasks if c['id'] == '2k-py-06'), next(c for c in tasks if c['id'] == '2k-logic-03')]
effort = os.getenv('LB_EFFORT','low')
if mode == 'render':
    for i, c in enumerate(cases):
        norm, tools, kw = q.openai_to_messages(dict(messages=[dict(role='user', content=c['prompt'])],
            tools=[q.TOOL] if c.get('files') else [], reasoning_effort=effort))
        ids = tok.encode(template.render(norm, tools=tools, **kw), parse_special=True)
        (out / f'{i}.ids').write_text(' '.join(map(str, ids)) + '\n')
elif mode in ('grade', 'profile', 'routes'):
    exe, model, depth = args
    # Do not import RDNA2 launch settings, or share prompt/disk cache between policies.
    w = q.Worker.__new__(q.Worker)
    w.home = out
    w.err = (out / 'stderr').open('w'); w.log = (out / 'wire.jsonl').open('w')
    cmd = [exe, '--model', model, '--kv', 'q8_0', '--serve', '--window', '1', '--lookup', '0', '--no-draft',
           '--temperature', '0', '--eos-ids', '200006', '--max-context', os.getenv('LB_CONTEXT','2048'), '--prompt-batch', '256',
           '--vram-reserve-mib', '3474', '--expert-swaps', '0', '--cpu-share', '0', '--threads', '8', '--kv-whole']
    if Path(exe).name == 'cold-worker': cmd += ['--prompt-cache', '0']
    if mode == 'profile':
        cmd = ['rocprofv3', '--output-directory', str(out), '--output-format', 'csv', '--output-file', 'trace',
               '--kernel-trace', '--'] + cmd
    w.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=w.err, text=True,
                           env={**os.environ, 'LB_PROBE_DEPTH': depth})
    try:
        while not w._line().startswith('READY'):
            pass
        q.SAMPLING = f'temperature={float(os.getenv("LB_TEMPERATURE","0"))} top_p=1 top_k=0 min_p=0'
        if mode == 'profile':
            prompt = list(map(int, Path('inputs/1.ids').read_text().split()))
            gen, meta = w.gen(prompt, 12, sampling=q.SAMPLING, seed=17)
            (out / 'trace.ids').write_text(' '.join(map(str,gen)))
        if mode == 'routes':
            for i in range(3):
                # Driver and child share the stderr file offset. Insert case
                # boundaries only between completed GEN commands.
                w.err.write(f'CASE {i}\n'); w.err.flush()
                prompt = list(map(int, Path(f'inputs/{i}.ids').read_text().split()))
                gen, _ = w.gen(prompt, 48, sampling=q.SAMPLING, seed=17)
                (out / f'case{i}.ids').write_text(' '.join(map(str,gen)))
        for c in cases if mode == 'grade' else []:
            result = q.task(w, c if extended or holdout else dict(c, max_new_tokens=192), tok, template,
                            int(os.getenv('LB_SEED','17')), effort)
            if c in q.DEBUG and result['success'] and result['dispatched'] != list(c['files']):
                result.update(success=False, time_to_correct_s=None)
            (out / (c['id'] + '.json')).write_text(json.dumps(result) + '\n')
            print(depth, result['id'], result['success'], result['generated_tokens'], result['task_s'], flush=True)
    finally:
        if w.close() != 0:
            raise RuntimeError('worker exited nonzero')
else:
    raise ValueError(mode)
