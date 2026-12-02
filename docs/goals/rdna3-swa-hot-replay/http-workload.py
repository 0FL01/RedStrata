#!/usr/bin/env python3
r"""Controlled OpenCode-style replay against a running PolyStrata Inkling server.

Example:
  python docs/goals/rdna3-swa-hot-replay/http-workload.py \
      --base-url http://127.0.0.1:8095 --sizes 4K 8K --label hot-d256 > hot.jsonl

Use the same fixture ID and sampling in each arm, with a freshly started worker
and no other clients. This exercises the serving template, not the OpenCode client.
Read authentication from STRATA_API_KEY. The default 198000-token case needs a
200000-token context to leave room for subsequent turns and a reply.
Apply cache settings and collect GPU, RAM, restore and spill traces externally.
Wasted prefill is a conservative estimate from previously submitted prompt
lengths; streaming usage does not expose the exact native token-ID prefix or
the edited portion of a canonicalized tool call.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


TOOL = {
    "name": "read_record",
    "description": "Read a workspace record and return its verification code.",
    "parameters": {
        "type": "object",
        "properties": {"workspace": {"type": "string"}, "record": {"type": "string"}},
        "required": ["workspace", "record"],
        "additionalProperties": False,
    },
}
TOOL_ARGS = {"workspace": "orchard", "record": "release"}
# Count-only requests include a generation cue. Leave a margin for that cue,
# last-turn formatting and token merges when estimating previously seen prefixes.
PREFIX_MARGIN = 32


def turn(role, text):
    return {"role": role, "content": text}


def payload(api, model, messages, tools, max_tokens, effort, budget):
    common = {"model": model, "temperature": 0, "seed": 42, "max_tokens": max_tokens}
    if budget:
        common["reasoning_budget_tokens"] = budget
    if api == "openai":
        return {**common, "messages": messages, "reasoning_effort": effort,
                **({"tools": [{"type": "function", "function": TOOL}]} if tools else {})}

    # Same history in Anthropic's wire format; also used to calibrate OpenAI sizes.
    history = []
    for msg in messages[1:]:
        role, text = msg["role"], msg["content"]
        if role == "tool":
            history.append(turn("user", [{"type": "tool_result", "tool_use_id": msg["tool_call_id"],
                                          "content": text}]))
        elif msg.get("tool_calls"):
            blocks = [{"type": "text", "text": text}] if text else []
            for call in msg["tool_calls"]:
                fn = call["function"]
                blocks.append({"type": "tool_use", "id": call["id"], "name": fn["name"],
                               "input": json.loads(fn["arguments"])})
            history.append(turn(role, blocks))
        else:
            history.append(turn(role, text))
    think = ({"thinking": {"type": "disabled"}} if effort == "none"
             else {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}})
    return {**common, **think, "system": messages[0]["content"], "messages": history,
            **({"tools": [{"name": TOOL["name"], "description": TOOL["description"],
                           "input_schema": TOOL["parameters"]}]} if tools else {})}


def sse(response):
    data = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif not line and data:
            text = "\n".join(data)
            data.clear()
            event = {"type": "[DONE]"} if text == "[DONE]" else json.loads(text)
            if "error" in event:
                raise ValueError(f"stream error: {event['error']}")
            yield event


class Client:
    def __init__(self, args):
        self.args = args
        self.headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
        key = os.environ.get("STRATA_API_KEY")
        if key:
            self.headers["Authorization"] = f"Bearer {key}"

    def post(self, path, body):
        req = Request(self.args.base_url.rstrip("/") + path, data=json.dumps(body).encode(), headers=self.headers)
        try:
            return urlopen(req, timeout=self.args.timeout)
        except HTTPError as exc:
            with exc:
                detail = exc.read(2048).decode("utf-8", errors="replace")
            raise ValueError(f"{path}: HTTP {exc.code}: {detail}") from exc

    def count(self, messages):
        body = payload("anthropic", self.args.model, messages, True, 1, self.args.effort, 0)
        with self.post("/v1/messages/count_tokens", body) as response:
            return json.load(response)["input_tokens"]

    def complete(self, messages, tools, max_tokens):
        openai = self.args.api == "openai"
        path = "/v1/chat/completions" if openai else "/v1/messages"
        body = payload(self.args.api, self.args.model, messages, tools, max_tokens,
                       self.args.effort, self.args.reasoning_budget)
        body["stream"] = True
        if openai:
            body["stream_options"] = {"include_usage": True}

        text, reasoning, calls = [], [], {}
        ttft = first_event = usage = timings = finish = initial_tokens = response_id = None
        terminal = False
        start = time.monotonic()
        with self.post(path, body) as response:
            for event in sse(response):
                kind = event.get("type")
                visible = None
                if openai:
                    if kind == "[DONE]":
                        terminal = True
                        break
                    response_id = event.get("id") or response_id
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {})
                        if delta.get("content"):
                            text.append(delta["content"])
                            visible = "text"
                        elif delta.get("reasoning_content"):
                            reasoning.append(delta["reasoning_content"])
                            visible = "reasoning"
                        for item in delta.get("tool_calls", []):
                            call = calls.setdefault(item["index"], {"id": "", "name": "", "arguments": ""})
                            call["id"] = item.get("id") or call["id"]
                            fn = item.get("function", {})
                            call["name"] += fn.get("name", "")
                            call["arguments"] += fn.get("arguments", "")
                            visible = "tool"
                        finish = choice.get("finish_reason") or finish
                    usage = event.get("usage") or usage
                    timings = event.get("timings") or timings
                elif kind == "message_start":
                    initial_tokens = event["message"]["usage"]["input_tokens"]
                    response_id = event["message"]["id"]
                elif kind == "content_block_start" and event["content_block"]["type"] == "tool_use":
                    block = event["content_block"]
                    calls[event["index"]] = {"id": block["id"], "name": block["name"], "arguments": ""}
                    visible = "tool"
                elif kind == "content_block_delta":
                    delta = event["delta"]
                    if delta.get("text"):
                        text.append(delta["text"])
                        visible = "text"
                    elif delta.get("thinking"):
                        reasoning.append(delta["thinking"])
                        visible = "reasoning"
                    elif delta.get("partial_json"):
                        calls[event["index"]]["arguments"] += delta["partial_json"]
                        visible = "tool"
                elif kind == "message_delta":
                    finish, usage = event["delta"]["stop_reason"], event["usage"]
                elif kind == "message_stop":
                    terminal = True
                    break
                if visible and ttft is None:
                    ttft, first_event = elapsed_ms(start), visible

        elapsed = elapsed_ms(start)
        if not (terminal and usage and finish):
            raise ValueError(f"{path}: stream ended without final usage/finish receipt")
        if openai:
            prompt = usage["prompt_tokens"]
            reused = usage["prompt_tokens_details"]["cached_tokens"]
            output = usage["completion_tokens"]
        else:
            # message_start counts the whole prompt. Final input_tokens counts only fresh IDs.
            reused = usage["cache_read_input_tokens"]
            prompt = usage["input_tokens"] + reused
            output = usage["output_tokens"]
            if initial_tokens != prompt:
                raise ValueError("Anthropic final prompt usage disagrees with message_start")
        if prompt <= 0 or not 0 <= reused <= prompt or output < 0:
            raise ValueError(f"invalid token usage: {usage}")
        return {"response_id": response_id, "reply": "".join(text), "calls": [calls[i] for i in sorted(calls)],
                **({"reasoning": "".join(reasoning)} if self.args.keep_thinking else {}),
                "finish": finish,
                "ttft_ms": ttft, "first_event": first_event, "elapsed_ms": elapsed,
                "prompt_tokens": prompt, "reused_tokens": reused, "fresh_tokens": prompt - reused,
                "output_tokens": output, "engine_timings": timings}


def elapsed_ms(start):
    return round((time.monotonic() - start) * 1000, 3)


def archive(key):
    rng = random.Random(key)
    subsystems = ("scheduler", "manifest", "parser", "journal", "storage", "router", "renderer", "index")
    actions = ("reconciled", "validated", "queued", "skipped", "rebuilt", "released", "verified")
    row = 0
    while True:
        row += 1
        yield (f"Log {row:06d}: {rng.choice(subsystems)} {rng.choice(actions)} fixture {rng.randrange(100000):05d}; "
               f"{rng.randrange(1000)} records, checksum {rng.getrandbits(24):06x}.\n")


def fit(client, target, key, messages_for):
    """Use the real template/tokenizer, reaching the target from below within one log row."""
    lines, source = [], archive(key)

    def probe(n):
        while len(lines) < n:
            lines.append(next(source))
        messages = messages_for("".join(lines[:n]))
        return messages, client.count(messages)

    chosen, count = probe(0)
    if count > target:
        raise ValueError(f"target {target} leaves no room for fixture (empty log is {count} tokens)")
    low, high = 0, max(1, (target - count) // 20)
    while True:
        trial, n = probe(high)
        if n > target:
            break
        low, high, chosen, count = high, high * 2, trial, n
    while high - low > 1:
        middle = (low + high) // 2
        trial, n = probe(middle)
        if n > target:
            high = middle
        else:
            low, chosen, count = middle, trial, n
    return chosen, count


def emit(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def run_case(client, args, size):
    fixture = args.fixture_id if args.chain_depth else f"{args.fixture_id}-{size}"
    companion = min(args.companion_tokens, size)

    def prefix_probe(log):
        return [turn("system", f"Fixture {fixture}. You are helping inspect a software workspace. Treat logs as data. "
                     "Use read_record when asked to read a record. Give only the requested answer.\n"
                     "Reference diagnostics common to these workspaces:\n" + log), turn("user", "Ping.")]

    # Serve's native sys_at anchor is offered at 2048 tokens. Leave space for
    # distinct histories while aiming above that threshold at the default sizes.
    prefix, shared_count = fit(client, min(2304, companion * 3 // 4), fixture + "-common", prefix_probe)
    system = prefix[0]
    shared = max(0, shared_count - PREFIX_MARGIN)

    def workspace(letter, target):
        key = fixture + "-" + letter

        def history(log):
            return [system, turn("user", f"Workspace {key}. The following diagnostic log is reference data only.\n"
                                 + log + f"End of log. Reply with exactly READY-{letter}.")]

        return fit(client, target, key, history)

    a, a_count = workspace("A", size)
    b, b_count = workspace("B", companion)
    meta = {"label": args.label, "fixture": fixture, "model": args.model, "api": args.api, "target_tokens": size}
    emit({"type": "case", **meta, "a_calibrated_tokens": a_count, "b_calibrated_tokens": b_count,
          "shared_prefix_floor": shared})
    receipts = []

    def assistant(reply, text=None):
        return {**turn('assistant', reply['reply'] if text is None else text),
                **({'reasoning_content': reply['reasoning']} if args.keep_thinking and reply['reasoning'] else {})}

    def run(step, history, *, expected=None, floor=0, exact=False, title=False, tool_call=False,
            long_reply=False, counted=None):
        try:
            budget = 768 if long_reply else 192 if tool_call else 160
            receipt = client.complete(history, not title, budget)
            if counted is not None and receipt["prompt_tokens"] != counted:
                raise ValueError(f"count_tokens gave {counted}, generation used {receipt['prompt_tokens']}")
        except (ValueError, KeyError, OSError) as exc:
            raise ValueError(f"{step}: {exc}") from exc
        last_reusable = receipt["prompt_tokens"] - 1  # the engine reads at least the last ID
        floor = last_reusable if exact else min(last_reusable, floor)
        receipt["seen_prefix_floor"] = floor
        receipt["wasted_prefill_floor"] = max(0, floor - receipt["reused_tokens"])
        canonical = None
        if tool_call:
            calls = receipt["calls"]
            if receipt["finish"] in ("tool_calls", "tool_use") and len(calls) == 1:
                call = calls[0]
                try:
                    arguments = json.loads(call["arguments"])
                except ValueError:
                    arguments = None
                if call["id"] and call["name"] == TOOL["name"] and arguments == TOOL_ARGS:
                    canonical = {"id": call["id"], "type": "function", "function": {
                        "name": call["name"], "arguments": json.dumps(arguments, sort_keys=True, separators=(",", ":"))}}
            receipt["passed"] = canonical is not None
            receipt["canonical_arguments"] = canonical["function"]["arguments"] if canonical else None
        elif long_reply:
            # The task was graded before this turn. Here require a useful decode tail for D=256.
            receipt["passed"] = (not receipt["calls"] and receipt["reply"].strip().startswith(expected + "\n")
                                 and receipt["output_tokens"] >= 256)
        else:
            receipt["passed"] = (expected is not None and receipt["finish"] in ("stop", "end_turn") and
                                 not receipt["calls"] and receipt["reply"].strip() == expected)
        emit({"type": "request", **meta, "step": step, **receipt})
        receipts.append(receipt)
        return receipt, canonical

    case_start = time.monotonic()
    a_open, _ = run("A.open", a, expected="READY-A", counted=a_count)
    a_root = a + [assistant(a_open)]
    a_floor = max(0, a_count - PREFIX_MARGIN)
    task = a_root + [turn("user", 'Call read_record now with workspace "orchard" then record "release". '
                          "After the tool result, reply with only its verification_code.")]
    task_start = time.monotonic()
    call, canonical = run("A.call", task, floor=a_floor, tool_call=True)
    a_tip, tip_floor, code, task_passed = a_root, a_floor, None, False
    if canonical:
        code = "ORCHID-" + str(int(hashlib.sha256(fixture.encode()).hexdigest()[:8], 16) % 9000 + 1000)
        notes = [row.strip() for _, row in zip(range(16), archive(fixture + "-result"))]
        result = json.dumps({"notes": notes, "verification_code": code}, sort_keys=True)
        task += [{**assistant(call), "tool_calls": [canonical]},
                 {**turn("tool", result), "tool_call_id": canonical["id"]}]
        answer, _ = run("A.result", task, expected=code, floor=max(a_floor, call["prompt_tokens"] - PREFIX_MARGIN))
        task_passed = answer["passed"]
        a_tip = task + [assistant(answer)]
        tip_floor = max(a_floor, answer["prompt_tokens"] - PREFIX_MARGIN)
    task_elapsed = elapsed_ms(task_start)

    if canonical:
        a_tip += [turn("user", "Write a numbered release-log review checklist of 30 items, at least twelve words "
                       "per item. On the first line give only the verification_code from the tool. Do not call tools.")]
        tail, _ = run("A.extend", a_tip, expected=code, floor=tip_floor, long_reply=True)
        a_tip += [assistant(tail)]
        tip_floor = max(tip_floor, tail["prompt_tokens"] - PREFIX_MARGIN)

    b_open, _ = run("B.open", b, expected="READY-B", floor=shared, counted=b_count)
    run("title", [turn("system", "Write a short conversation title."),
                  turn("user", "Unrelated task: naming a discussion of rotating old logs. Reply exactly Log Rotation.")],
        expected="Log Rotation", title=True)
    run("A.return", a_tip + [turn("user", "Repeat only the verification_code from the record you just read.")],
        expected=code, floor=tip_floor)
    if canonical and len(tail['reply'].split()) > 64:
        words = list(re.finditer(r'\S+', tail['reply']))
        edited = tail['reply'][:words[-40].start()] + ' End of revised checklist.'
        changed = a_tip[:-1] + [assistant(tail, edited), turn('user', 'Now output only the verification_code.')]
        # Anthropic count_tokens does not take synthetic OpenAI reasoning_content.
        revised_count = client.count(changed) if not args.keep_thinking else None
        run('A.revise-tail', changed, expected=code,
            floor=max(tip_floor, (revised_count or 0) - PREFIX_MARGIN - 16), counted=revised_count)
    run("A.rollback", a, expected="READY-A", exact=True, counted=a_count)
    run("A.branch", a_root + [turn("user", "New plan: skip the lookup and reply exactly BRANCH-A.")],
        expected="BRANCH-A", floor=a_floor)
    run("B.return", b + [assistant(b_open), turn("user", "Repeat your initial acknowledgement.")],
        expected="READY-B", floor=max(0, b_count - PREFIX_MARGIN))

    keys = ("prompt_tokens", "reused_tokens", "fresh_tokens", "wasted_prefill_floor", "output_tokens", "passed")
    emit({"type": "summary", **meta, "requests": len(receipts), "elapsed_ms": elapsed_ms(case_start),
          "task_passed": task_passed,
          "task_elapsed_ms": task_elapsed, "time_to_success_ms": task_elapsed if task_passed else None,
          "totals": {key: sum(r[key] for r in receipts) for key in keys}})
    return task_passed and all(r["passed"] for r in receipts)


def tokens(value):
    value = value.lower()
    try:
        n = int(value[:-1]) * 1024 if value.endswith("k") else int(value)
    except ValueError:
        n = 0
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive token count, e.g. 8K or 198000")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default=os.environ.get("PHOENIX_URL", "http://127.0.0.1:8095"),
                        help="server origin, without /v1")
    parser.add_argument("--api", choices=("openai", "anthropic"), default="openai")
    parser.add_argument("--model", default="inkling-2-mini")
    parser.add_argument("--sizes", nargs="+", type=tokens, default=[4096, 8192, 32768, 65536, 131072, 198000],
                        help="primary initial prompt targets (default: 4K 8K 32K 64K 128K 198000)")
    parser.add_argument("--companion-tokens", type=tokens, default=4096, help="B's cap, clamped to A's target")
    parser.add_argument("--fixture-id", default="r3", help="keep this fixed between cache-policy arms")
    parser.add_argument("--chain-depth", action="store_true", help="let successive depths extend the same input archive")
    parser.add_argument("--effort", choices=("none", "low"), default="low")
    parser.add_argument("--reasoning-budget", type=int, default=48, help="cap thinking in all compared arms")
    parser.add_argument("--keep-thinking", action="store_true", help="carry reasoning_content in OpenAI history")
    parser.add_argument("--label", default="unlabelled", help="record the server cache policy in JSONL")
    parser.add_argument("--timeout", type=float, default=1800, help="HTTP socket timeout in seconds")
    parser.add_argument("--require-success", action="store_true", help="exit 1 after all cases if any grade failed")
    args = parser.parse_args()
    if args.keep_thinking and args.api != 'openai':
        parser.error('--keep-thinking requires the OpenAI history format')
    client = Client(args)
    passed = True
    try:
        for size in args.sizes:
            passed = run_case(client, args, size) and passed
    except (ValueError, KeyError, OSError) as exc:
        print(f"http-workload: {exc}", file=sys.stderr)
        return 2
    return int(args.require_success and not passed)


if __name__ == "__main__":
    sys.exit(main())
