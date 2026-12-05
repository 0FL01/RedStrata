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
