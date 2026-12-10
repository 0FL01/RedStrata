"""Bounded OpenAI SSE, with a CPU-only parser usable against fixture tapes."""

import http.client
import ipaddress
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .strict import dumps, loads


class ProtocolError(ValueError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def endpoint(url):
    parsed = urlsplit(url)
    try:
        local = ipaddress.ip_address(parsed.hostname or '').is_loopback
    except ValueError:
        local = parsed.hostname == 'localhost'
    if (parsed.scheme not in ('http','https') or not local or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment or parsed.path.rstrip('/') not in ('','/v1')):
        raise ValueError('expected a loopback Strata URL, optionally ending in /v1')
    _ = parsed.port
    return f'{parsed.scheme}://{parsed.netloc}/v1/chat/completions'


def chunks(raw):
    data = []
    maximum = 0
    for line in raw:
        maximum += len(line)
        if maximum > 4 << 20 or len(line) > 262144:
            raise ProtocolError('SSE size limit')
        if line in (b'\n',b'\r\n'):
            if data:
                yield b'\n'.join(data).decode('utf-8')
                data.clear()
        elif line.startswith(b'data:'):
            data.append(line[5:].removeprefix(b' ').rstrip(b'\r\n'))
    if data:
        raise ProtocolError('unterminated SSE event')


def consume(raw, started, deadline, trace=lambda *_:None):
    by_index = {}
    fields = {'content':[], 'reasoning_content':[]}
    usage, timings, ids = {}, {}, []
    first = visible = finish = response_id = None
    for payload in chunks(raw):
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError('case deadline')
        trace('sse',payload)
        if payload == '[DONE]':
            if finish is None or response_id is None:
                raise ProtocolError('missing completion terminator')
            message = {'role':'assistant','content':''.join(fields['content'])}
            if fields['reasoning_content']:
                message['reasoning_content'] = ''.join(fields['reasoning_content'])
            if by_index:
                if sorted(by_index) != list(range(len(by_index))):
                    raise ProtocolError('noncontiguous tool-call indices')
                message['tool_calls'] = [by_index[i] for i in sorted(by_index)]
            return {'message':message,'ttft_ms':first,'first_visible_ms':visible,'finish_reason':finish,
                    'timings':timings,'usage':usage,'token_ids':ids}
        try:
            item = loads(payload,262144)
            if type(item) is not dict or 'error' in item:
                raise ProtocolError('SSE error payload')
            if item.get('id'):
                if type(item['id']) is not str or response_id not in (None,item['id']):
                    raise ProtocolError('inconsistent response ID')
                response_id = item['id']
            for name in ('usage','timings'):
                if item.get(name) is not None:
                    if type(item[name]) is not dict:
                        raise ProtocolError('malformed telemetry')
                    (usage if name == 'usage' else timings).update(item[name])
            if 'token_ids' in item:
                if type(item['token_ids']) is not list or any(type(i) is not int or i<0 for i in item['token_ids']):
                    raise ProtocolError('invalid token IDs')
                ids.extend(item['token_ids'])
            choices = item.get('choices',[])
            if type(choices) is not list or len(choices)>1:
                raise ProtocolError('expected choice zero')
            for choice in choices:
                if choice.get('index') != 0 or finish is not None:
                    raise ProtocolError('unexpected completion choice')
                delta = choice.get('delta',{})
                generated = False
                for name,line in fields.items():
                    value = delta.get(name)
                    if value is not None:
                        if type(value) is not str:
                            raise ProtocolError('non-text delta')
                        line.append(value)
                        generated |= bool(value)
                        if name == 'content' and value and visible is None:
                            visible = (now-started)*1000
                calls = delta.get('tool_calls',[])
                if type(calls) is not list:
                    raise ProtocolError('malformed tool call delta')
                for fragment in calls:
                    i = fragment['index']
                    if type(i) is not int or not 0 <= i < 32 or fragment.keys() - {'index','id','type','function'}:
                        raise ProtocolError('invalid tool-call index or fields')
                    call = by_index.setdefault(i,{'function':{}})
                    for k in ('id','type'):
                        if k in fragment:
                            v = fragment[k]
                            if type(v) is not str:
                                raise ProtocolError('invalid tool metadata')
                            if k == 'id':
                                call[k] = call.get(k,'') + v
                            elif k in call and call[k] != v:
                                raise ProtocolError('inconsistent tool type')
                            else:
                                call[k] = v
                    fn = fragment.get('function',{})
                    if type(fn) is not dict or fn.keys() - {'name','arguments'}:
                        raise ProtocolError('invalid tool function delta')
                    for k,v in fn.items():
                        if type(v) is not str:
                            raise ProtocolError('invalid tool fragment')
                        call['function'][k] = call['function'].get(k,'') + v
                        generated |= bool(v)
                if first is None and generated:
                    first = (now-started)*1000
                finish = choice.get('finish_reason')
                if finish is not None and type(finish) is not str:
                    raise ProtocolError('invalid finish reason')
        except ProtocolError:
            raise
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ProtocolError('malformed SSE chunk') from exc
    raise ProtocolError('truncated stream')


def chat(url, payload, deadline, trace):
    request = urllib.request.Request(url, data=dumps(payload).encode(), headers={
        'Content-Type':'application/json','Accept':'text/event-stream'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    started = time.monotonic()
    if started >= deadline:
        raise TimeoutError('case deadline')
    try:
        response = opener.open(request,timeout=deadline-started)
    except urllib.error.URLError as exc:
        # urllib wraps connect/response-header socket deadlines, unlike readline.
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError('case deadline') from exc
        raise
    with response:
        if response.headers.get_content_type() != 'text/event-stream':
            raise ProtocolError('expected SSE content type')

        def raw():
            # Bound keep-alives too, and cap socket wait by remaining wall time.
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError('case deadline')
                try:
                    sock = response.fp.raw._sock if response.fp is not None else None
                    if sock is not None:
                        sock.settimeout(left)
                    line = response.readline(262145)
                except http.client.HTTPException as exc:
                    raise ProtocolError('broken HTTP stream') from exc
                if not line:
                    return
                yield line
        return consume(raw(),started,deadline,trace)
