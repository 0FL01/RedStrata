"""Replay the three-way screen or grade a single structured request via run_guarded.py.

RUN contains the pinned donor under build/bin and the downloaded files under kit.
Each invocation uses one fresh worker and creates RUN/NAME; do not overlap legs.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path.home()/'.config/strata/inkling2-mini/strata-inkling-2-mini.json'
LOOPBACK = '127.0.0.1'
LAB_PROFILES = {'lab': (6000, 4), 'structured': (5900, 6)}  # cache MiB, draft K

CASES = [
    ('code', 'Write a Python function that merges sorted lists of timestamps, preserving duplicates. Show only the code.', 96),
    ('json', 'Return just a JSON object with keys red, green, blue and RGB arrays as values.', 64),
    ('tool', 'Call lookup with key 37.', 64),
    ('logic', 'A box has three red and two blue balls. If two are drawn without replacement, what is the probability of exactly one red? Explain.', 128),
    ('sample', 'Explain why a stable sort preserves equal keys. Give an example.', 96),
]
TOOL = dict(type='function', function=dict(name='lookup', description='look up one integer key',
             parameters=dict(type='object', properties={'key': {'type': 'integer'}}, required=['key'])))
CONVERT = [dict(id=i, color=c) for i, c in zip(
    [13, 27, 19, 64, 11, 45, 92, 3, 16, 85, 39, 42, 18, 57, 78, 33, 12, 76, 15, 37],
    ['green', 'blue', 'red', 'amber', 'gray'] * 4, strict=True)]
CONVERT_PROMPT = (
    'Return only a JSON array with objects that have exactly an integer id and a string color. '
    'Convert every pair in order: ' + '; '.join(f'{record["id"]} {record["color"]}' for record in CONVERT)
    + '. No prose, formatting or Markdown.')
CONVERT_EOG = re.compile(r'<\|end_message\|>|<\|content_model_end_sampling\|>')


def polaris_cmd(run, kit, model, port, cache=None, *, profile=None, draft_k=None, hot=None):
    files = run / 'kit'
    default_cache, default_k = LAB_PROFILES[profile] if profile else (4600, 4)
    cache = default_cache if cache is None else cache
    draft_k = default_k if draft_k is None else draft_k
    build = 'lab-build' if profile else 'build'
    cmd = [run/build/'bin/llama-server', '-m', model, '--host', LOOPBACK, '--port', str(port),
           '--device', 'Vulkan0', '-ngl', '99', '-ot', '_exps=CPU', '-t', '6', '-c', '4096', '-np', '1',
           '-b', '512', '-ub', '32' if hot else '512', '--no-warmup', '--moe-cache-mode', 'hot-spare',
           '--moe-cache-mib', str(cache)]
    cmd += ['--moe-cache-hot', hot] if hot else ['--moe-cache-resize', '--moe-cache-batch', '512']
    if profile != 'structured':
        cmd += ['--moe-cache-predictor', files/'inkling2-pred-v5.moepred', '--moe-cache-predictor-start',
                files/'inkling2-start-v5.moepred', '--moe-cache-predictor-device', 'Vulkan0']
    cmd += ['--moe-cache-refill', '0', '--moe-cache-predictor-answer-gain', '8', '-bs', '--reasoning', 'off',
            '--reasoning-effort', 'none', '--no-op-offload', '-lv', '4']
    if kit:
        cmd += ['-md', files/'draft.gguf', '--spec-type', 'draft-dspark', '--spec-draft-n-max', str(draft_k),
                '-devd', 'Vulkan0', '-ngld', '99', '--spec-draft-dict', files/'inkling2-dict-24k.txt',
                '--spec-draft-dict-families', files/'inkling2-families-1024.txt', '--spec-draft-exit-model',
                files/'inkling2-exit-v1.txt', '--spec-draft-exit-model-sampled', files/'inkling2-exit-sampled-v1.txt']
    if profile:
        cmd += ['-ctk', 'q8_0', '-ctv', 'q8_0']
    return list(map(str, cmd))


def clean_env():
    return {key: os.environ[key] for key in ('PATH', 'HOME', 'LANG', 'TMPDIR', 'XDG_RUNTIME_DIR',
            'XDG_CACHE_HOME', 'XDG_DATA_HOME', 'XDG_CONFIG_HOME') if key in os.environ}


def polaris_settings(profile=None):
    settings = dict(GOMP_SPINCOUNT='30000000', GGML_CPU_MMID_FLAT='128', LLAMA_GRAPH_CACHE='8',
                    LLAMA_OFFLOAD_FAST='1', LLAMA_LOOP_EXPS_COPY='1', LLAMA_LOOP_EXPS_COPY_MIN='513',
                    LLAMA_OFFLOAD_PREFETCH='1', LLAMA_WINDOW_TIMING='1',
                    VK_DRIVER_FILES='/usr/share/vulkan/icd.d/radeon_icd.x86_64.json')
    if profile:
        settings.update(GGML_VK_ALLOW_GRAPHICS_QUEUE='1', RADV_PERFTEST='transfer_queue',
                        GGML_VK_SPIN_WAIT='2000', GGML_VK_FLOPS_PER_SUBMIT='100000000',
                        GGML_VK_JOIN_UPDATE='1', POLARIS_DRAW_INDEPENDENT_EXIT='1', POLARIS_SCALE_MIRROR='1')
    return settings


def add_polaris_options(ap):
    ap.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    ap.add_argument('--port', type=int, default=17867)
    ap.add_argument('--cache-mib', type=int)
    ap.add_argument('--draft-k', type=int, choices=range(1, 8), help='override the profile\'s draft cap')
    ap.add_argument('--seed-profile', action='store_true', help='structured kit only: seed fixed banks from the installed Inkling expert counts')


def ranked_hot(cfg, out):
    """Translate the native physical layer/expert/count list; never open the original for writing."""
    args = cfg['args']
    if '--expert-profile' not in args:
        raise ValueError('--seed-profile needs a configured native --expert-profile')
    path = Path(cfg['cwd']) / args[args.index('--expert-profile') + 1]
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        layer, expert, count = map(int, line.split())
        if not (0 <= layer < 24 and 0 <= expert < 128 and count >= 0) or (layer, expert) in rows:
            raise ValueError(f'not an Inkling-2-Mini physical expert profile: {path}')
        rows[layer, expert] = count
    if not any(rows.values()):
        raise ValueError(f'no measured expert counts in {path}')
    hot = out / 'ranked-hot.txt'
    with hot.open('x') as f:
        for layer, expert in sorted(rows, key=rows.get, reverse=True):
            f.write(f'{layer} {expert}\n')
    return hot


def check_polaris_options(ap, a):
    if not 1 <= a.port <= 65535:
        ap.error('--port must be in 1..65535')
    if a.cache_mib is not None and a.cache_mib <= 0:
        ap.error('--cache-mib must be positive')


def write_receipt(out, cmd, settings):
    (out/'argv.json').write_text(json.dumps(cmd))
    (out/'engine-env.json').write_text(json.dumps(settings, sort_keys=True))


def convert_correct(text):
    def unique_fields(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError('duplicate JSON key')
        return result

    body, *suffix = CONVERT_EOG.split(text)
    if any(part.strip() for part in suffix):
        return False
    try:
        result = json.loads(body, object_pairs_hook=unique_fields)
    except ValueError:
        return False
    return result == CONVERT and all(type(record['id']) is int for record in result)


def pipe_line(proc):
    s = proc.stdout.readline().strip()
    if not s or s.startswith(('ERR', 'FATAL')):
        raise RuntimeError(s or 'engine pipe closed')
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    ap.add_argument('arm', choices=['prod', 'plain', 'kit'])
    ap.add_argument('name')
    add_polaris_options(ap)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--lab', action='store_true', help='kit arm only: test the separate patched build, Q8 KV and tuned queues')
    modes.add_argument('--structured', action='store_true', help='prod/kit only: run and grade the exact 20-record conversion')
    ap.add_argument('--verify-tape', action='store_true', help='collect exact input IDs with the private verifier diagnostic build')
    a = ap.parse_args()
    check_polaris_options(ap, a)
    if a.lab and a.arm != 'kit':
        ap.error('--lab needs the kit arm')
    if a.structured and a.arm == 'plain':
        ap.error('--structured needs the prod or kit arm')
    if a.seed_profile and not (a.structured and a.arm == 'kit'):
        ap.error('--seed-profile needs the structured kit arm')
    if a.verify_tape and (a.arm != 'kit' or not (a.lab or a.structured) or
                          not (a.run / 'build-receipt.json').is_file()):
        ap.error('--verify-tape requires the diagnostic overlay in lab or structured kit mode')

    sys.path.insert(0, str(ROOT))
    from serve.frontend import ChatTemplate
    from tools.strata_tokenizer import Tokenizer

    os.umask(0o077)
    run = a.run.resolve()
    out = run / a.name
    out.mkdir()
    cfg = json.loads(a.config.read_text())
    args = cfg['args'].copy()
    tok = Tokenizer.from_dir(cfg['tokenizer'])
    template = ChatTemplate(Path(cfg['tokenizer'])/'chat_template.jinja')
    prod = a.arm == 'prod'
    env = clean_env()
    if prod:
        i = args.index('--expert-profile') + 1
        shutil.copyfile(args[i], out/'profile')
        args[i] = str(out/'profile')
        settings = dict(HOME=str(out), LD_LIBRARY_PATH=':'.join(cfg['lib_dirs']))
        # Reproduce the installed engine's environment without recording that config's values.
        env.update(cfg['env'])
        cmd = [cfg['exe'], *args, '--serve']
    else:
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind((LOOPBACK, a.port))
        profile = 'structured' if a.structured else 'lab' if a.lab else None
        settings = polaris_settings(profile)
        cmd = polaris_cmd(run, a.arm == 'kit', args[args.index('--model')+1], a.port, a.cache_mib,
                          profile=profile, draft_k=a.draft_k, hot=ranked_hot(cfg, out) if a.seed_profile else None)
        if a.verify_tape:
            settings.update(POLARIS_VERIFY_TAPE='1', LD_LIBRARY_PATH=str(run/'lab-build/bin'))
    env.update(settings)
    url = f'http://{LOOPBACK}:{a.port}'
    open_local = build_opener(ProxyHandler({})).open
    write_receipt(out, cmd, settings)
    with (out/'engine.log').open('w') as log:
        proc = subprocess.Popen(cmd, cwd=out, env=env, stdin=subprocess.PIPE, stderr=log,
                                stdout=subprocess.PIPE if prod else log, text=True, bufsize=1)
        try:
            if prod:
                while not pipe_line(proc).startswith('READY '):
                    pass
            else:
                for _ in range(600):
                    if proc.poll() is not None:
                        raise RuntimeError('server exited before ready; see engine.log')
                    try:
                        with open_local(url+'/health', timeout=1) as resp:
                            resp.read()
                        break
                    except OSError:
                        time.sleep(.5)
                else:
                    raise TimeoutError('server startup')
            cases = [('convert', CONVERT_PROMPT, 500)] if a.structured else CASES
            for key, text, n in cases:
                rendered = template.render([dict(role='user', content=text)], tools=[TOOL] if key=='tool' else None,
                                           reasoning_effort='high' if key=='logic' else 'none')
                if a.structured:
                    rendered += '<|message_model|><|content_text|>'
                prompt = tok.encode(rendered, parse_special=True)
                temp = int(key=='sample')
                ids, ts, done = [], [], None
                wire_rows = []
                stop_type = None
                start = time.monotonic()
                if prod:
                    proc.stdin.write(f'GEN {n} temperature={temp} top_k=0 top_p=1 min_p=0 seed=42 '+','.join(map(str,prompt))+'\n')
                    proc.stdin.flush()
                    while True:
                        s = pipe_line(proc)
                        if s.startswith('T '):
                            ids.append(int(s.split()[1])); ts.append(time.monotonic())
                        if s.startswith('DONE '):
                            done = s; break
                else:
                    payload = dict(prompt=prompt, n_predict=n, temperature=temp, top_k=0, top_p=1., min_p=0.,
                                   seed=42, return_tokens=True, stream=True, cache_prompt=False)
                    req = Request(url+'/completion', json.dumps(payload).encode(), {'Content-Type':'application/json'})
                    with open_local(req, timeout=180) as resp:
                        for raw in resp:
                            if raw.startswith(b'data: '):
                                row = json.loads(raw[6:]); now = time.monotonic()
                                tokens = row.get('tokens', [])
                                ids.extend(tokens); ts.extend([now]*len(tokens))
                                if a.verify_tape and tokens:
                                    wire_rows.append([row['tokens_predicted'], tokens])
                                if row['stop']:
                                    done = row['timings']
                                    stop_type = row.get('stop_type')
                                    break
                elapsed = time.monotonic() - start
                if done is None or (not a.structured and (len(ids)<3 or ts[-1]<=ts[0])):
                    raise RuntimeError(f'incomplete stream: {key}')
                gaps = [1000*(b-a) for a,b in zip(ts,ts[1:])]
                result = dict(prompt=prompt, ids=ids, text=tok.decode(ids), ttft=ts[0]-start if ts else None,
                              tps=len(gaps)/(ts[-1]-ts[0]) if gaps and ts[-1]>ts[0] else None,
                              p90=statistics.quantiles(gaps,n=10,method='inclusive')[8] if len(gaps)>1 else None, done=done)
                if a.verify_tape:
                    result.update(wire_rows=wire_rows, stop_type=stop_type, temperature=temp)
                if a.structured:
                    correct = convert_correct(result['text'])
                    result.update(correct=correct, elapsed=elapsed, time_to_correct_s=elapsed if correct else None)
                (out/(key+'.json')).write_text(json.dumps(result)+'\n')
                if a.structured:
                    print(f'{key}: {len(ids)} IDs, {elapsed:.3f}s, correct={correct}', flush=True)
                    if not correct:
                        raise SystemExit('convert: expected the exact 20 JSON records; see convert.json')
                else:
                    print(key, len(ids), round(result['tps'],2), flush=True)
        finally:
            proc.stdin.close()
            if not prod:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()


if __name__ == '__main__':
    main()
