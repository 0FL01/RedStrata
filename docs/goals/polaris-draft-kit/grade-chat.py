#!/usr/bin/env python3
"""Grade two natural record conversions on a running loopback Chat Completions API."""

import argparse
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from compare import CONVERT, CONVERT_PROMPT


HOST = '127.0.0.1'
ENDPOINT = '/v1/chat/completions'
SETTINGS = dict(temperature=0, top_k=0, top_p=1.0, min_p=0.0, seed=42, reasoning_effort='none',
                max_tokens=1024, stream=True, stream_options={'include_usage': True})
HELDOUT = [
    (204, 'violet'), (8, 'teal'), (113, 'coral'), (62, 'navy'),
    (901, 'ivory'), (71, 'olive'), (0, 'coral'), (154, 'gold'),
    (38, 'teal'), (243, 'plum'), (101, 'navy'), (76, 'lime'),
    (504, 'gold'), (28, 'ivory'), (119, 'indigo'), (61, 'olive'),
]
HELDOUT_PROMPT = (
    'Convert the inventory below to one JSON array in input order. Each object must have exactly '
    'two fields: id (an integer) and color (a string). Return the array alone, with no prose or '
    'Markdown. Each input line is id,color.\n\n' + '\n'.join(f'{i},{c}' for i, c in HELDOUT))
CASES = {
    'convert': (CONVERT_PROMPT, CONVERT),
    'heldout': (HELDOUT_PROMPT, [dict(id=i, color=c) for i, c in HELDOUT]),
}


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON field')
    return result


def check_content(content, expected):
    try:
        records = json.loads(content, object_pairs_hook=unique_fields)
    except ValueError as exc:
        return str(exc)
    if not isinstance(records, list) or len(records) != len(expected):
        return f'expected an array of {len(expected)} records'
    for i, (record, wanted) in enumerate(zip(records, expected, strict=True), 1):
        if record != wanted or type(record['id']) is not int:
            return f'record {i}: expected {wanted!r}, got {record!r}'
    return None


def sse_data(response):
    fields = []
    for raw in response:
        line = raw.decode('utf-8').rstrip('\r\n')
        if line.startswith('data:'):
            fields.append(line[5:].removeprefix(' '))
        elif not line and fields:
            yield '\n'.join(fields)
            fields.clear()


def grade(port, prompt, expected, settings):
    payload = json.dumps(dict(settings, messages=[dict(role='user', content=prompt)])).encode()
    result = dict(http_status=None, ttft_s=None, first_content_s=None, finish_reason=None,
                  usage=None, done=False, errors=[])
    content = []
    # A direct socket to the numeric loopback address: no proxies, credentials, or redirects.
    conn = HTTPConnection(HOST, port, timeout=240)
    start = time.monotonic()
    try:
        conn.request('POST', ENDPOINT, body=payload, headers={'Content-Type': 'application/json'})
        with conn.getresponse() as response:
            result['http_status'] = response.status
            if response.status != 200 or response.headers.get_content_type() != 'text/event-stream':
                raise ValueError(f'expected HTTP 200 SSE, got HTTP {response.status}: '
                                 + response.read(4096).decode(errors='replace'))
            for data in sse_data(response):
                elapsed = time.monotonic() - start
                if data == '[DONE]':
                    result['done'] = True
                    break
                event = json.loads(data)
                if event.get('error') is not None:
                    result['errors'].append(event['error'])
                if event.get('usage') is not None:
                    result['usage'] = event['usage']
                for choice in event.get('choices') or []:
                    delta = choice.get('delta') or {}
                    text = delta.get('content') or ''
                    if not isinstance(text, str):
                        raise ValueError('expected a text content delta')
                    if result['ttft_s'] is None and (text or delta.get('reasoning_content')):
                        result['ttft_s'] = elapsed
                    if text:
                        if result['first_content_s'] is None:
                            result['first_content_s'] = elapsed
                        content.append(text)
                    if delta.get('tool_calls'):
                        result['errors'].append('unexpected tool call')
                    if choice.get('finish_reason') is not None:
                        result['finish_reason'] = choice['finish_reason']
    except (HTTPException, OSError, ValueError, TypeError, AttributeError) as exc:
        result['errors'].append(str(exc))
    finally:
        result['wall_s'] = time.monotonic() - start
        conn.close()
    result['content'] = ''.join(content)
    result['validation_error'] = check_content(result['content'], expected)
    result['truncated'] = result['finish_reason'] == 'length'
    result['pass'] = (result['done'] and result['finish_reason'] == 'stop' and not result['errors'] and
                      result['validation_error'] is None)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=17867)
    ap.add_argument('--reverse', action='store_true', help='send heldout before convert')
    ap.add_argument('--temperature', type=int, choices=(0, 1), default=0, help='0 = greedy; 1 = sampled (seed 42)')
    ap.add_argument('--output', type=Path, help='also write the JSON receipt to this new file')
    args = ap.parse_args()
    if not 1 <= args.port <= 65535:
        ap.error('--port must be in 1..65535')
    order = list(reversed(CASES)) if args.reverse else list(CASES)
    settings = dict(SETTINGS, temperature=args.temperature)
    results = {name: grade(args.port, *CASES[name], settings) for name in order}
    receipt = json.dumps(dict(endpoint=f'http://{HOST}:{args.port}{ENDPOINT}', settings=settings,
                              order=order, results=results), indent=2, ensure_ascii=False) + '\n'
    sys.stdout.write(receipt)
    if args.output is not None:
        with args.output.open('x', encoding='utf-8') as file:
            file.write(receipt)
    return int(not all(result['pass'] for result in results.values()))


if __name__ == '__main__':
    raise SystemExit(main())
