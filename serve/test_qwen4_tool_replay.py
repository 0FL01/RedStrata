"""A lossy tool-call round trip over HTTP must replay the original IDs, not a decoded string."""
import copy
import json
from pathlib import Path
import unittest
import urllib.request

from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, openai_to_messages, serve


class Template(ChatTemplate):
    # Minimal Qwen4 ChatML seam; normalize the whitespace at the thinking/call boundary.
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        parts = []
        for m in messages:
            text = m.get('content') or ''
            if m['role'] == 'assistant':
                text = '<think>' + m.get('reasoning_content', '').strip() + '</think>' + text
                for call in m.get('tool_calls', []):
                    text += '<tool_call>' + json.dumps(call['function']) + '</tool_call>'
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

    def _budget_wrap_case(self, options):
        tok = ByteTokenizer()
        call = '\n\n<tool_call>\n<function=write>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>'
        scripts = ['abc</think>' if options.get('natural') else 'abcdefgh',
                   call + ('<' if 'stop_sequences' in options else '') + '<|im_end|>',
                   'ok</think>\nOK<|im_end|>']

        class BudgetEngine(MockEngine):
            thinking_passes_end_by_length = True
            tape = []

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                index = len(self.tape)
                gen = tok.encode(scripts[index], parse_special=True)
                self.tape.append((ids, gen[:max_new]))
                try:
                    yield from gen[:max_new]
                finally:
                    self.last = dict(generated=min(max_new, len(gen)), prompt_tokens=len(ids),
                                     finish='length' if index == 0 else 'stop')

        engine = BudgetEngine(tok, '')
        template = Template(Path(__file__).with_name('chat_template.jinja'))
        template.qwen4 = True
        svc = Service(engine, tok, template)
        svc.qwen4_tool_replay = True
        http = serve(svc, port=0)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        req = dict(model='m', messages=[dict(role='user', content='write a file')], max_tokens=1024,
                   reasoning_effort='high', reasoning_budget_tokens=8,
                   tools=[{'type': 'function', 'function': {'name': 'write',
                           'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}}])

        def post(body):
            r = urllib.request.Request(f'http://127.0.0.1:{http.server_port}/v1/chat/completions',
                                       data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(r, timeout=5) as response:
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
        post(req)
        self.assertEqual(len(engine.tape), 3)
        expected = continued + final + tok.encode('\n<|im_start|>tool\nok<|im_end|>\n<|im_start|>assistant\n<think>', True)
        self.assertNotEqual(canonical, expected)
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
