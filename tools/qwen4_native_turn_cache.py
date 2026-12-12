#!/usr/bin/env python3
"""Guarded Qwen4 native cache witness; run from the repo, not beside production.

Launch JSON: [baseline executable, worker cwd, exact worker argv (without
executable), non-secret runtime tuning env]. Override executable with the next
argument. Use --freeze for bit parity, --chat for an OpenCode-shaped tool tape.
--replay64 takes a compatible 65,536-token SAVE and a JSON array containing
that prefix and 4,096 more token IDs. Run it under the GPU guard with a timeout.
The output directory must be new. No real prompts or API credentials are used.
"""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import sys
import struct
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument('launch', type=Path)
ap.add_argument('engine', type=Path)
ap.add_argument('output', type=Path)
ap.add_argument('--on', action='store_true')
ap.add_argument('--freeze', action='store_true')
ap.add_argument('--long', type=int, default=0)
ap.add_argument('--steps', type=int, default=0)
ap.add_argument('--chat', action='store_true', help='render fake OpenCode tool messages with the worker template')
ap.add_argument('--replay64', nargs=2, type=Path, metavar=('SAVE', 'TAPE'),
                help='only replay two restored 64K + 4096 greedy W2 visits on Phoenix')
a = ap.parse_args()
if a.replay64:
    if a.chat or a.long or a.steps or a.on or a.freeze:
        ap.error('--replay64 uses the exact launch settings, without cache-test overrides')
    snapshot, tape = a.replay64
    snapshot = snapshot.resolve(strict=True)
    prompt64 = json.loads(tape.read_bytes())
    if (not snapshot.is_file() or any(c in str(snapshot) for c in '\r\n\0') or
            not isinstance(prompt64, list) or len(prompt64) != 65536 + 4096 or
            any(type(t) is not int or not 0 <= t < 248320 for t in prompt64)):
        ap.error('expected a Qwen4 session and 69,632 valid prompt IDs')
    # Reject the wrong tape before launching an expensive cold GEN. The worker
    # still validates the full SAVE including the model and policy on RESTORE.
    with snapshot.open('rb') as f:
        f.seek(8)
        if f.read(8) != struct.pack('<II', 2, 64):
            ap.error('expected a V2 native SAVE')
        f.seek(64 + 21 * 8)  # see live_digest: geometry, layer range, cvec
        if (f.read(8) != struct.pack('<Q', 65536) or
                f.read(65536 * 4) != struct.pack('<65536i', *prompt64[:65536])):
            ap.error('the tape does not extend the saved 64K prefix')
a.output.mkdir(mode=0o700)
_, cwd, args, env = json.loads(a.launch.read_text())
args = [*args, '--native-turn-cache'] if a.on else args
if a.freeze:
    args += ['--adapt-swaps', '0']
rows = {}

def live_digest(path):
    """Hash V2 native SAVE over the committed cells, not the stale end of a K/V page."""
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data, memoryview(data) as view:
        h = hashlib.sha256()
        off = 64 + 21 * 8  # session header + geometry, layer range, cvec
        assert struct.unpack_from('<I', view, 8)[0] == 2
        h.update(view[:off])

        def u64():
            nonlocal off
            n, = struct.unpack_from('<Q', view, off)
            h.update(view[off:off+8]); off += 8
            return n

        def vec(width=1):
            nonlocal off
            n = u64()
            h.update(view[off:off+n*width]); off += n*width
            return n

        keep = vec(4)
        vec(16)
        for _ in range(5):
            vec()
        u64()  # last use stamp
        assert u64() == 0  # native disk images do not contain runtime marks
        for _ in range(u64()):
            _, cells, heads, _, page, _, _ = (u64() for _ in range(7))
            assert cells >= keep and 0 <= cells - keep < page
            for _ in range(4):
                n = u64()
                if n:
                    per = n // (cells * heads)
                    assert n == cells * heads * per
                    stable, tail = divmod(keep, page)
                    end = off + stable * page * heads * per
                    h.update(view[off:end])
                    for head in range(heads):
                        start = end + head * page * per
                        h.update(view[start:start+tail*per])
                off += n
            vec()  # index includes the open pool, which must also match
        vec()  # NextN running state
        assert off + 16 <= len(view)  # payload checksum/trailer covers the stale bytes too
        return h.hexdigest()

worker_env = {**os.environ, **env}
if not a.replay64:
    worker_env['STRATA_NATIVE_CACHE_TRACE'] = '1'
with (a.output/'engine.log').open('w') as err, (a.output/'wire.log').open('w', buffering=1) as wire:
    p = subprocess.Popen([a.engine, *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, text=True, bufsize=1,
                         env=worker_env)
    def send(s):
        p.stdin.write(s+'\n'); p.stdin.flush()

    def until(prefix):
        for line in p.stdout:
            wire.write(line)
            if line.startswith(('ERR ', 'FATAL ', 'SERR ')):
                raise RuntimeError(line.strip())
            yield line.split()
            if line.startswith(prefix):
                return
        raise RuntimeError('worker EOF')

    def gen(name, prompt, cap=8, stop_at=None, options='', stop_now=False):
        start = time.monotonic()
        seed = 42 if a.replay64 else 1
        send(f'GEN {cap} temperature=0 seed={seed} {options} ' + ' '.join(map(str,prompt)) + ('\nSTOP' if stop_now else ''))
        ttft = None
        tokens = []
        for f in until('DONE '):
            if f[0] == 'PP' and stop_at is not None and int(f[1]) >= stop_at:
                send('STOP'); stop_at = None
            if f[0] == 'T':
                if ttft is None:
                    ttft = round(1000 * (time.monotonic() - start), 2)
                tokens.append(int(f[1]))
            if f[0] == 'DONE':
                rows[name] = dict(prompt=len(prompt), reuse=int(f[8]), read=int(f[14]),
                                  ms=float(f[3]), finish=f[5], ids=tokens, ttft=ttft)
                if a.replay64:
                    if (f[1:3] != ['16', '69632'] or f[5] != 'length' or f[8] != '65536' or
                            f[14] != '4096' or 'chunk=4095' not in f or len(tokens) != 16 or
                            not 0 <= int(f[6]) <= int(f[7]) or int(f[7]) == 0 or
                            not 0 < float(f[3]) < float('inf')):
                        raise RuntimeError(f'{name}: unexpected 64K admission or completion: {f}')
                    rows[name].update(accepted=int(f[6]), offered=int(f[7]), pp=4096000 / float(f[3]))
                print(name, rows[name], flush=True)
                return rows[name]

    def control(action, name):
        path = (a.output/f'{name}.ses').resolve()
        send(f'{action} {path}')
        result = list(until('SAVED ' if action=='SAVE' else 'RESTORED '))[-1]
        print(name, ' '.join(result), flush=True)
        return path

    def ids(n, salt=0):
        return [1000+((i*17+salt)%173) for i in range(n)]

    try:
        list(until('READY '))
        if a.replay64:
            startup = (a.output/'engine.log').read_text()
            if ('all experts on all 40 verifier layers' not in startup or
                    'direct GGUF W2 owner8 gate/up enabled on gfx1103' not in startup):
                raise RuntimeError('expected Phoenix direct GGUF placement')
            for name in ('first', 'repeat'):
                start = time.monotonic()
                send(f'RESTORE {snapshot}')
                restored = list(until('RESTORED '))[-1]
                if int(restored[1]) != 65536 or int(restored[2]) != snapshot.stat().st_size:
                    raise RuntimeError('wrong restored prefix')
                restore_ms = (time.monotonic() - start) * 1000
                gen(name, prompt64, cap=16)['restore_ms'] = restore_ms
            if any(rows['first'][k] != rows['repeat'][k] for k in ('ids', 'accepted', 'offered')):
                raise RuntimeError('restored greedy IDs or W2 counts changed')
            with a.engine.open('rb') as f:
                rows['engine_sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
            rows['prompt_sha256'] = hashlib.sha256(struct.pack('<69632i', *prompt64)).hexdigest()
        elif a.on:
            # Same prefill and reference at n-1, just before a sparse pool completes.
            # STOP upon PP (before the first window); disk includes draft K/V and exact running state.
            prev = ids(2051) + [423]
            cut = gen('before_decode_stop', prev, cap=256, stop_at=2051)
            assert cut['finish']=='cancel' and not cut['ids'], cut
            oracle = control('SAVE', 'same-frontier')
            tip = gen('seed_reply', prev, cap=17)
            assert tip['reuse']==2051, tip
            just_restore = gen('rewind_before_any_new_cell', prev[:-1]+[552], cap=256, stop_now=True)
            assert just_restore['finish']=='cancel' and not just_restore['ids'] and just_restore['reuse']==2051, just_restore
            exact = control('SAVE', 'same-frontier-after-rewind')
            assert live_digest(oracle)==live_digest(exact), (live_digest(oracle), live_digest(exact))
            # Grow again so the next branch really must restore the retained mark.
            assert gen('grow_after_rewind_witness', prev, cap=17)['reuse']==2051
            edit = prev[:-1] + [552] * 38
            branch = gen('rewind', edit)
            assert branch['reuse']==2051, branch
            f = control('SAVE', 'rewound')
            control('RESTORE','same-frontier')
            ref = gen('same_frontier_control', edit)
            assert ref['reuse']==2051 and ref['ids']==branch['ids'], (ref,branch)
            g = control('SAVE','direct')
            if a.freeze:
                assert live_digest(f)==live_digest(g), (live_digest(f), live_digest(g))
            assert gen('changed_before_mark', [454]+prev[1:])['reuse']==0
            # Use two prompts with marks of the same length but different inputs, to expose stale marks.
        if not a.replay64:
            z = ids(12288, 42)
            stopped = gen('partial_stop', z, stop_at=4096)
            assert stopped['finish']=='cancel' and 0 < stopped['read'] < len(z), stopped
            retry = gen('partial_retry', z)
            assert retry['reuse']==(stopped['read'] if a.on else 0), (stopped,retry)
        if a.chat:
            sys.path.insert(0, str(Path.cwd()))
            from serve.frontend import openai_to_messages, ChatTemplate
            from serve.server import load_tokenizer
            pack = Path(cwd) / args[args.index('--pack')+1] / 'tokenizer'
            tokenizer = load_tokenizer(pack)
            template = ChatTemplate(pack/'chat_template.jinja')
            assert template.qwen4
            tools = [{'type':'function', 'function':{'name':'inspect_record','parameters':{
                'type':'object','properties':{'index':{'type':'integer'}},'required':['index']}}}]
            entry = 'The sample log has an open ticket. Review the interval and record the next numbered check.\n'
            count = (a.long or 32768) // len(tokenizer.encode(entry))
            messages = [dict(role='system', content='Review one synthetic record at a time.'),
                        dict(role='user', content=entry * count)]
            previous = 0
            for i in range(a.steps or 100):
                request = dict(messages=messages, tools=tools, reasoning_effort='high')
                m, t, kw = openai_to_messages(request, qwen4=True)
                prompt = tokenizer.encode(template.render(m, t, **kw), parse_special=True)
                row = gen(f'chat_{i:03d}', prompt, cap=8)
                if previous and a.on:
                    assert row['reuse'] >= previous-1, (i, previous, row)
                previous = len(prompt)
                call_id = f'call_{i}'
                messages += [dict(role='assistant', content='', reasoning_content=f'I should inspect record {i}.',
                                  tool_calls=[dict(id=call_id, type='function', function=dict(name='inspect_record',
                                                   arguments=json.dumps(dict(index=i))))]),
                             dict(role='tool', tool_call_id=call_id, content=f'Record {i}: checked; next is {i+1}.'),
                             dict(role='user', content=f'[OCM meter: previous input={previous} tokens, cached=0]')]
        elif a.long:
            base = ids(a.long, 3) + [423]
            for i in range(a.steps or 3):
                label = f'long_{i:03d}'
                seed = gen(label+'_seed', base, cap=8)
                edit = base[:-1] + [552 + i] + [423]*40
                edited = gen(label+'_edit', edit, cap=8)
                if a.on:
                    assert edited['reuse']==len(base)-1, edited
                    if i:
                        assert seed['reuse']>=len(base)-120, seed
                else:
                    assert edited['reuse']==0, edited
                # The last emitted token has not been consumed. Include the whole stream plus a suffix.
                base = edit + edited['ids'] + [423]*13
        send('QUIT')
        if p.wait(timeout=45) != 0:
            raise RuntimeError('worker did not exit cleanly')
    finally:
        if p.poll() is None:
            p.terminate(); p.wait(timeout=15)
        (a.output/'results.json').write_text(json.dumps(rows, indent=2)+'\n')
