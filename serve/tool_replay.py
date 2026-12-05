"""One text-only Qwen4 tool continuation. Never derive native state from a semantic match:
send the actual token tape back to GEN, whose exact-prefix check stays authoritative."""
import hashlib
import json


def signature(*fields):
    # Keep dict order: changing the order of tool definitions/arguments can change the prompt.
    return hashlib.sha256(json.dumps(fields, ensure_ascii=True, separators=(',', ':')).encode()).digest()


class ToolTurn:
    def __init__(self, messages, tools, kwargs):
        self.request = signature(messages, tools, kwargs)
        self.receipt = None
        self.reasoning, self.content, self.calls = [], [], []
        self.argument_chunks = []

    @staticmethod
    def prefix(saved, engine, messages, tools, kwargs):
        if not saved or len(messages) < 2:
            return None
        done, key, reply, call_id, tokens = saved
        assistant, result = messages[-2:]
        if (getattr(engine, 'last', None) is done and assistant['role'] == 'assistant'
                and result['role'] == 'tool' and result.get('tool_call_id') == call_id
                and signature(assistant) == reply and signature(messages[:-2], tools, kwargs) == key):
            return tokens
        return None

    def observe(self, event):
        if event.kind == 'reasoning':
            self.reasoning.append(event.text or '')
        elif event.kind == 'content':
            self.content.append(event.text or '')
        elif event.kind == 'tool_call':
            self.calls.append(event.call)
        elif event.kind == 'tool_args':
            self.argument_chunks.append(event.text)

    def record(self):
        if self.receipt is None or len(self.calls) != 1:
            return None
        call, = self.calls
        # Match openai_to_messages' normalized form (including the server-issued call ID).
        assistant = {'role': 'assistant', 'content': ''.join(self.content)}
        if self.reasoning and (reasoning := ''.join(self.reasoning)):
            assistant['reasoning_content'] = reasoning
        try:
            arguments = json.loads(''.join(self.argument_chunks)) if self.argument_chunks else call.arguments
        except ValueError:
            return None
        assistant['tool_calls'] = [{'function': {'name': call.name, 'arguments': arguments}, 'id': call.id}]
        done, tokens = self.receipt
        return done, self.request, signature(assistant), call.id, tokens
