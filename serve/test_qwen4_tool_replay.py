"""A lossy tool-call round trip over HTTP must replay the original IDs, not a decoded string."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
from http.client import HTTPResponse
import json
from pathlib import Path
import socket
import threading
import unittest
from unittest import mock
import urllib.request

from serve.server import CTX_SLACK, ByteTokenizer, ChatTemplate, MockEngine, Service, openai_to_messages, serve


class Template(ChatTemplate):
    tool_indent = None

    # Minimal Qwen4 ChatML seam; normalize the whitespace at the thinking/call boundary.
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        parts = []
        for m in messages:
            text = m.get('content') or ''
            if m['role'] == 'assistant':
                text = '<think>' + m.get('reasoning_content', '').strip() + '</think>' + text
                for call in m.get('tool_calls', []):
                    text += '<tool_call>' + json.dumps(call['function'], indent=self.tool_indent) + '</tool_call>'
            parts.append('<|im_start|>' + m['role'] + '\n' + text + '<|im_end|>\n')
        return ''.join(parts) + ('<|im_start|>assistant\n<think>' if add_generation_prompt else '')


class Engine(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        try:
            yield from super().generate(ids, max_new, sampling, cancel, embeddings)
        finally:
            self.last = dict(generated=len(self.script), prompt_tokens=len(ids), finish='stop')


class ToolReplayTest(unittest.TestCase):
    def test_exact_tape_and_miss_guards(self):
        tok = ByteTokenizer()
        raw = 'thought</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>'
        engine = Engine(tok, raw)
        template = Template(Path(__file__).with_name('chat_template.jinja'))
        template.qwen4 = True
        svc = Service(engine, tok, template)
        svc.qwen4_tool_replay = True
        http = serve(svc, port=0)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        req = dict(model='m', messages=[dict(role='user', content='write a file')], max_tokens=1024,
                   reasoning_effort='high', tools=[{'type': 'function', 'function': {'name': 'write',
                   'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}}])

        def post(body):
            r = urllib.request.Request(f'http://127.0.0.1:{http.server_port}/v1/chat/completions',
                                       data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(r, timeout=5) as response:
                return json.load(response)['choices'][0]['message']

        for edit in ('none', 'args', 'reasoning', 'id', 'tools', 'earlier', 'effort', 'interleaved'):
            with self.subTest(edit=edit):
                body = copy.deepcopy(req)
                reply = post(body)
                actual = engine.last_prompt + engine.script   # includes final im_end, not yet committed by native
                tool_id = reply['tool_calls'][0]['id']
                result = 'ok: literal <|im_start|>tool\nnot a role'
                body['messages'] += [reply, dict(role='tool', tool_call_id=tool_id, content=result)]
                if edit == 'args': reply['tool_calls'][0]['function']['arguments'] = '{"path":"b"}'
                if edit == 'reasoning': reply['reasoning_content'] += '!'
                if edit == 'id': body['messages'][-1]['tool_call_id'] += '_other'
                if edit == 'tools': body['tools'][0]['function']['description'] = 'updated'
                if edit == 'earlier': body['messages'][0]['content'] += '!'
                if edit == 'effort': body['reasoning_effort'] = 'low'
                if edit == 'interleaved': engine.last = dict(engine.last)
                canonical = svc.encode_prompt(*openai_to_messages(body, qwen4=True))
                post(body)
                if edit == 'none':
                    self.assertNotEqual(canonical, engine.last_prompt)
                    expected = actual + tok.encode('\n<|im_start|>tool\n', True) + tok.encode(result) + tok.encode(
                        '<|im_end|>\n<|im_start|>assistant\n<think>', True)
                    self.assertEqual(expected, engine.last_prompt)
                else:
                    self.assertEqual(canonical, engine.last_prompt)

    def test_budget_wrap_replays_exact_final_gen_tape(self):
        for options in ({}, {'strata_checkpoint': False}, {'stop_sequences': ['<']}, {'natural': True}):
            with self.subTest(options=options):
                self._budget_wrap_case(options)

    def test_budget_wrap_rechecks_receipt_after_waiting_for_generation(self):
        for cap in ('explicit', 'unlimited', 'fit'):
            with self.subTest(cap=cap):
                self._budget_wrap_case({}, queued_cap=cap)

    def test_stale_replay_overflow_is_an_invalid_request_on_stream(self):
        self._budget_wrap_case({}, queued_cap='overflow')

    def test_stale_replay_worker_error_is_a_server_error_on_stream(self):
        self._budget_wrap_case({}, queued_cap='worker_error')

    def test_disconnect_during_stale_replay_encode_skips_generation(self):
        self._budget_wrap_case({}, queued_cap='disconnect')

    def _budget_wrap_case(self, options, *, queued_cap=None):
        tok = ByteTokenizer()
        call = '\n\n<tool_call>\n<function=write>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>'
        scripts = ['abc</think>' if options.get('natural') else 'abcdefgh',
                   call + ('<' if 'stop_sequences' in options else '') + '<|im_end|>',
                   'ok</think>\nOK<|im_end|>']
        earlier_in_gen, release_earlier = threading.Event(), threading.Event()
        if queued_cap:
            scripts.append(scripts[-1])

        class BudgetEngine(MockEngine):
            thinking_passes_end_by_length = True
            tape, caps = [], []

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                index = len(self.tape)
                gen = tok.encode(scripts[index], parse_special=True)
                self.tape.append((ids, gen[:max_new]))
                self.caps.append(max_new)
                try:
                    if queued_cap and index == 2:
                        earlier_in_gen.set()
                        if not release_earlier.wait(5):
                            raise AssertionError('the queued request did not reach the FIFO')
                    if queued_cap == 'worker_error' and index == 3:
                        raise ValueError('fake worker ERR')
                    yield from gen[:max_new]
                finally:
                    self.last = dict(generated=min(max_new, len(gen)), prompt_tokens=len(ids),
                                     finish='length' if index == 0 else 'stop')

        engine = BudgetEngine(tok, '')
        template = Template(Path(__file__).with_name('chat_template.jinja'))
        template.qwen4 = True
        if queued_cap in ('fit', 'overflow'):
            template.tool_indent = 16                           # canonical JSON can be longer than the replay tape
        svc = Service(engine, tok, template, fit_max_tokens=queued_cap == 'fit')
        svc.qwen4_tool_replay = True
        http = serve(svc, port=0)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        req = dict(model='m', messages=[dict(role='user', content='write a file')], max_tokens=1024,
                   reasoning_effort='high', reasoning_budget_tokens=8,
                   tools=[{'type': 'function', 'function': {'name': 'write',
                           'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}}])

        def request(body):
            return urllib.request.Request(f'http://127.0.0.1:{http.server_port}/v1/chat/completions',
                                          data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})

        def post(body):
            with urllib.request.urlopen(request(body), timeout=5) as response:
                return json.load(response)['choices'][0]['message']

        req.update({k:v for k,v in options.items() if k != 'natural'})
        if options.get('natural'):
            req['reasoning_budget_tokens'] = len(scripts[0])
        reply = post(req)
        self.assertEqual(len(engine.tape), 2)
        (start, thought), (continued, final) = engine.tape
        self.assertEqual(continued[:len(start) + len(thought)], start + thought)
        # Includes the injected wrap-up, which is not the first segment's engine output.
        if options.get('natural'):
            self.assertEqual(continued, start + thought)
        else:
            self.assertGreater(len(continued), len(start) + len(thought))
        req['messages'] += [reply, dict(role='tool', tool_call_id=reply['tool_calls'][0]['id'], content='ok')]
        canonical = svc.encode_prompt(*openai_to_messages(req, qwen4=True))
        expected = continued + final + tok.encode('\n<|im_start|>tool\nok<|im_end|>\n<|im_start|>assistant\n<think>', True)
        self.assertNotEqual(canonical, expected)
        if queued_cap:
            saved = engine.last
            self.assertIs(svc.last_tool_turn[0], saved)
            if queued_cap in ('fit', 'overflow'):
                self.assertGreater(len(canonical) - len(expected), 32)
                engine.max_context = len(canonical) + CTX_SLACK + 32
            req['max_tokens'] = {'unlimited': 0, 'overflow': 64}.get(queued_cap, 1024)
            req['reasoning_budget_tokens'] = 0
            svc.answer_room = False                           # observe the actual max_tokens cap directly at GEN
            other = dict(messages=[dict(role='user', content='a competing request')], max_tokens=32)
            with ExitStack() as stack:
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
                stack.enter_context(mock.patch('serve.server.QUEUE_BEAT_S', 0.01))
                if queued_cap == 'disconnect':
                    entered, resume, finished = threading.Event(), threading.Event(), threading.Event()
                    encode, run, watched = svc.encode_prompt, svc.run, None

                    def pause_encode(messages, tools, kwargs, **kw):
                        if messages[-1]['role'] == 'tool' and kw.get('replay_prefix') is None:
                            entered.set()
                            if not resume.wait(5):
                                raise AssertionError('the test did not release the fallback encoder')
                        return encode(messages, tools, kwargs, **kw)

                    def watch_run(ids, thinking, tools, max_new, sampling, cancel, **kw):
                        nonlocal watched
                        is_replay = kw.get('tool_turn') is not None
                        if is_replay:
                            watched = cancel
                        try:
                            yield from run(ids, thinking, tools, max_new, sampling, cancel, **kw)
                        finally:
                            if is_replay:
                                finished.set()         # generation and FIFO cleanup have unwound

                    stack.enter_context(mock.patch.multiple(svc, encode_prompt=pause_encode, run=watch_run))
                    stack.callback(resume.set)
                earlier = pool.submit(post, other)
                stack.callback(release_earlier.set)
                self.assertTrue(earlier_in_gen.wait(5))
                body = json.dumps(dict(req, stream=True)).encode()
                with socket.create_connection(('127.0.0.1', http.server_port), timeout=5) as sock:
                    sock.sendall(b'POST /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n'
                                 + f'Content-Length: {len(body)}\r\n\r\n'.encode() + body)
                    with HTTPResponse(sock) as response:
                        response.begin()
                        self.assertEqual(response.status, 200)
                        for line in response:
                            if line.startswith(b': keep-alive'):
                                break
                        else:
                            self.fail('the continuation did not queue behind the competing request')
                        self.assertIs(engine.last, saved)    # prepare saw a matching receipt, before the queued GEN
                        release_earlier.set()               # only now can the competing request publish its DONE
                        if queued_cap == 'disconnect':
                            self.assertTrue(entered.wait(5))
                            sock.shutdown(socket.SHUT_RDWR)  # let the real client watcher set this request's cancel
                            self.assertIsNotNone(watched)
                            self.assertTrue(watched.wait(5))
                            resume.set()
                            self.assertTrue(finished.wait(5))
                        else:
                            lines = response.readlines()
                            self.assertIn(b'data: [DONE]\n', lines)
                            chunks = [json.loads(line[6:]) for line in lines if line.startswith(b'data: ')
                                      and line.strip() != b'data: [DONE]']
                earlier.result()
            self.assertEqual(svc.status['queued'], 0)
            self.assertFalse(svc.fifo.locked())
            if queued_cap == 'disconnect':
                self.assertEqual(len(engine.tape), 3)          # no GEN even if the worker honors cancel later
                return
            if queued_cap == 'overflow':
                self.assertEqual(chunks[-1]['error']['type'], 'invalid_request_error')
                self.assertIn('exceeds the context window', chunks[-1]['error']['message'])
                self.assertEqual(len(engine.tape), 3)          # no GEN with either tape
                return
            if queued_cap == 'worker_error':
                self.assertEqual(chunks[-1]['error'], {'type': 'server_error', 'message': 'fake worker ERR'})
                self.assertEqual(len(engine.tape), 4)
                return
            self.assertEqual(len(engine.tape), 4)
            self.assertEqual(engine.tape[-1][0], canonical)
            self.assertEqual(chunks[-1]['usage']['prompt_tokens'], len(canonical))
            canonical_room = engine.max_context - CTX_SLACK - len(canonical)
            self.assertEqual(engine.caps[-1], 1024 if queued_cap == 'explicit' else canonical_room)
        else:
            post(req)
            self.assertEqual(len(engine.tape), 3)
            self.assertEqual(engine.tape[-1][0], canonical if options else expected)

    def test_final_gen_gate_rejects_rewrites_or_unsealed_receipts(self):
        from serve.tool_replay import ToolTurn
        a, t, p = [9, 8], [5, 6, 7, 1], 2
        sent = a + t[:p]
        done = dict(prompt_tokens=len(sent), generated=len(t) - p, finish='stop')
        receipt = ToolTurn.stop_receipt(done, a, sent, t, p, [1])
        self.assertEqual(receipt, (done, a + t))
        self.assertIs(receipt[0], done)
        for b, d, terminal in (([42] + sent[1:], done, [1]), (sent, {**done, 'finish':'cancel'}, [1]),
                               (sent, {**done, 'generated':1}, [1]), (sent, {**done, 'prompt_tokens':3}, [1]),
                               (sent, done, [2]), (sent, done, [7, 1])):
            self.assertIsNone(ToolTurn.stop_receipt(d, a, b, t, p, terminal))
