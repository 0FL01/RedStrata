#!/usr/bin/env python3
"""Run one private Phoenix HTTP worker and a workload command, with residency receipts."""

import argparse
from functools import wraps
import importlib.util
import json
import mmap
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.request import urlopen


def trace_server(server, trace, inkling_anchor, argv):
    # This launcher is only for the private fixture. Production does not capture prompts or generated IDs.
    sys.argv = [str(server), *argv]
    spec = importlib.util.spec_from_file_location('phoenix_fixture_server', server)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    original = module.StrataEngine.generate

    tail_pin = os.environ.get('PHOENIX_TRACE_TAIL_PIN') == '1'
    if tail_pin:
        run = module.Service._run
        original_turn_key = module.StrataEngine.turn_key
        context = threading.local()

        @wraps(run)
        def find_edit_boundary(self, ids, *args, **kwargs):
            user = self.tok.encode('<|message_user|>', parse_special=True)
            last_user = next((p for p in range(len(ids) - 1, -1, -1)
                              if len(user) == 1 and ids[p] == user[0]), len(ids))
            text = self.tok.decode(ids[last_user:last_user + 128])
            context.query = ids if 'Write a numbered release-log review checklist' in text else None
            try:
                yield from run(self, ids, *args, **kwargs)
            finally:
                context.query = None

        @wraps(original_turn_key)
        def pin_checklist_end(self, ids):
            keys = original_turn_key(self, ids)
            query = getattr(context, 'query', None)
            if len(ids) > 1 and ids == query:
                return keys + f' pin={len(ids) - 1}'
            return keys

        module.Service._run = find_edit_boundary
        module.StrataEngine.turn_key = pin_checklist_end

    if inkling_anchor:
        read_tokenizer = module.Service._read_tokenizer
        turn_key = module.StrataEngine.turn_key

        @wraps(read_tokenizer)
        def set_prefix_end(self, tokenizer):
            read_tokenizer(self, tokenizer)
            ids = tokenizer.encode('<|message_user|>', parse_special=True) if self.call_format == 'inkling' else []
            self.engine.fixture_prefix_end_id = ids[0] if len(ids) == 1 else None

        @wraps(turn_key)
        def pin_first_user(self, ids):
            keys = turn_key(self, ids)
            opener = getattr(self, 'fixture_prefix_end_id', None)
            if opener is None:
                return keys
            # The first few Inkling turns are tool declaration, optional system messages and effort.
            # Pin the start of the first actual user segment, not the second system opener.
            position = next((p for p, token in enumerate(ids) if token == opener), 0)
            keys = ''.join(' ' + key for key in keys.split() if not key.startswith('sys_at='))
            return keys + (f' sys_at={position}' if position >= module.WARM_MIN_TOKENS else '')

        module.Service._read_tokenizer = set_prefix_end
        module.StrataEngine.turn_key = pin_first_user

    with trace.open('x') as out:
        @wraps(original)
        def generate(self, ids, *args, **kwargs):
            assert not self.batch, 'token trace expects one native sequence'
            emitted = []
            before = self.last
            native = original(self, ids, *args, **kwargs)
            try:
                for token in native:
                    if token is not None:
                        emitted.append(token)
                    yield token
            finally:
                native.close()  # including STOP and drain to this generation's DONE
                done = self.last if self.last is not before else None
                marks = self.turn_key(ids) + (' public_end=1' if kwargs.get('public_end') else '')
                print(json.dumps({'prompt': ids, 'emitted': emitted, 'marks': marks, 'done': done}),
                      file=out, flush=True)

        module.StrataEngine.generate = generate
        return module.main()


def worker_pid(server, engine):
    parents = list((Path('/proc') / str(server) / 'task').glob('*/children'))
    for path in parents:
        try:
            for pid in path.read_text().split():
                if (Path('/proc') / pid / 'exe').resolve() == engine:
                    return int(pid)
        except FileNotFoundError:
            continue
    raise RuntimeError('server did not start the expected ELF')


def touch_pages(buf):
    for offset in range(0, len(buf), mmap.PAGESIZE):
        buf[offset] = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('server', 'config', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--mode', choices=('off', 'legacy', 'hot', 'auto'), required=True)
    parser.add_argument('--budget', type=int, default=4096)
    parser.add_argument('--slots', type=int, default=4)
    parser.add_argument('--l2', type=int, default=2048)
    parser.add_argument('--floor', type=int, default=3584)
    parser.add_argument('--delta', type=int, default=256)
    parser.add_argument('--checkpoints', type=int, default=8)
    parser.add_argument('--cpu-share', type=float, help='fix the prefill CPU share for ID comparisons')
    parser.add_argument('--background-mib', type=int, default=0, help='bounded resident host-memory proxy, no browser')
    parser.add_argument('--pack', type=int, choices=(0, 1), default=0)
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--token-trace', action='store_true')
    parser.add_argument('--inkling-user-anchor', action='store_true', help='private first-user anchor experiment')
    parser.add_argument('--native-user-anchor', type=int, choices=(0, 1), help='set the candidate server config key')
    parser.add_argument('--pin-checklist-prompt', action='store_true', help='private diagnostic: pin A.extend input end')
    parser.add_argument('--public-end', type=int, choices=(0, 1), help='set keep_public_prompt_end in the private config')
    parser.add_argument('--command', nargs=argparse.REMAINDER, required=True)
    a = parser.parse_args()
    if not 0 <= a.background_mib <= 3072:
        parser.error('--background-mib must be between 0 and 3072')
    if a.pin_checklist_prompt and (a.inkling_user_anchor or a.native_user_anchor or a.public_end):
        parser.error('test the checklist pin separately from the first-user anchor')
    if not a.port:
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            a.port = listener.getsockname()[1]
    os.umask(0o077)
    a.out = a.out.resolve()
    a.out.mkdir()
    cfg = json.loads(a.config.read_bytes())
    if a.engine:
        cfg['exe'] = str(a.engine.resolve())
    engine = Path(cfg['exe']).resolve()
    # Keep model, tokenizer, GPU and reserve settings. Override only cache/transfer settings and test-server paths.
    opt = {'--conversation-cache-mib': 'auto' if a.mode == 'auto' else 0 if a.mode == 'off' else a.budget,
           '--conversation-cache-slots': a.slots, '--conversation-cache-l2-mib': a.l2,
           '--conversation-cache-min-free-mib': a.floor, '--swa-delta-every': a.delta,
           '--prompt-cache': a.checkpoints}
    if a.cpu_share is not None:
        opt['--cpu-share'] = a.cpu_share
    args = iter(cfg['args'])
    keep = []
    for x in args:
        if x in opt:
            next(args)
        elif x not in ('--hot-cache', '--no-hot-cache'):
            keep.append(x)
    for key, value in opt.items():
        if value is not None:
            keep.extend((key, str(value)))
    if a.mode in ('hot', 'legacy', 'off'):
        keep.append('--hot-cache' if a.mode == 'hot' else '--no-hot-cache')
    cfg['args'] = keep
    if a.native_user_anchor is not None:
        cfg['inkling_first_user_anchor'] = bool(a.native_user_anchor)
    if a.public_end is not None:
        cfg['keep_public_prompt_end'] = bool(a.public_end)
    cfg['env'].update(STRATA_INKLING_COMPACT_SWA='1', STRATA_INKLING_STATE_PACK=str(a.pack),
                      STRATA_POLY_DIRECT_STAGE=str(a.pack))
    cfg.update(host='127.0.0.1', port=a.port, open_browser=False, log=str(a.out / 'engine.log'))
    cfg.pop('slot_save_path', None)
    cfg.pop('vision', None)  # text workload; don't start a second model
    path = a.out / 'worker.json'
    path.write_text(json.dumps(cfg, indent=2) + '\n')
    tmp = a.out / 'spill'
    tmp.mkdir()
    root = f'http://127.0.0.1:{a.port}'
    env = {**os.environ, 'STRATA_API_KEY': secrets.token_urlsafe(24), 'STRATA_REQUEST_LINES': '1',
           'TMPDIR': str(tmp), 'PHOENIX_URL': root, 'PHOENIX_DATA_PATH': str(a.out),
           'PHOENIX_TRACE_TAIL_PIN': str(int(a.pin_checklist_prompt))}

    spec = importlib.util.spec_from_file_location('native_probe', Path(__file__).with_name('native-probe.py'))
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    background = None
    if a.background_mib:
        before = probe.metrics(os.getpid())['MemAvailable']
        # Refuse a new pressure run if even the stopped-service host has too little room to reload the model.
        if before < (a.background_mib + a.floor + 12 * 1024) * 1024:
            raise RuntimeError('not enough host headroom for the requested background proxy')
        background = mmap.mmap(-1, a.background_mib << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        touch_pages(background)
        preload = probe.metrics(os.getpid())
        (a.out / 'background.json').write_text(json.dumps({'requested_mib': a.background_mib,
                                                          'available_before_kib': before,
                                                          'available_after_kib': preload['MemAvailable'],
                                                          'proxy_anon_rss_kib': preload['RssAnon']}) + '\n')
    boot = ([__file__, '--trace-server', str(a.server), str(a.out / 'native-ids.jsonl'), str(int(a.inkling_user_anchor))]
            if a.token_trace or a.inkling_user_anchor or a.pin_checklist_prompt else [str(a.server)])
    cmd = [sys.executable, '-B', *boot, '--engine', 'strata', '--config', str(path),
           '--host', '127.0.0.1', '--port', str(a.port)]
    with (a.out / 'server.log').open('w') as log, (a.out / 'samples.jsonl').open('w') as samples:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        stop = threading.Event()
        sampler = None
        if background is not None:
            def maintain_background():
                while not stop.wait(10):
                    touch_pages(background)

            touch = threading.Thread(target=maintain_background, daemon=True)
            touch.start()
        try:
            until = time.monotonic() + 60
            while time.monotonic() < until and proc.poll() is None:
                try:
                    with urlopen(root + '/health', timeout=2) as res:
                        health = json.load(res)
                    if health.get('loaded'):
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError('HTTP worker did not load')
            assert health.get('api_key') and health['max_context'] == 200000, health
            (a.out / 'health.json').write_text(json.dumps(health) + '\n')
            pid = worker_pid(proc.pid, engine)
            if a.mode == 'auto':
                lines = (a.out / 'engine.log').read_text().splitlines()
                sizing = [line for line in lines if line.startswith(('strata-poly: conversation cache sized from',
                                                                       'strata-poly: conversation cache off:'))]
                assert sizing, 'auto-budget startup decision was not observed'
                (a.out / 'cache-sizing').write_text('\n'.join(sizing) + '\n')

            def sample():
                while not stop.is_set():
                    try:
                        print(json.dumps(probe.metrics(pid)), file=samples, flush=True)
                    except FileNotFoundError:
                        break
                    stop.wait(0.1)

            sampler = threading.Thread(target=sample, daemon=True)
            sampler.start()
            with (a.out / 'workload.jsonl').open('w') as output:
                subprocess.run(a.command, stdout=output, env=env, check=True)
            assert worker_pid(proc.pid, engine) == pid, 'worker restarted during benchmark'
        finally:
            stop.set()
            if sampler is not None:
                sampler.join()
            if background is not None:
                touch.join()
                background.close()
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--trace-server']:
        sys.exit(trace_server(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == '1', sys.argv[5:]))
    main()
