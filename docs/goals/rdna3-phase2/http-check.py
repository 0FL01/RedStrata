#!/usr/bin/env python3
"""Loopback production smoke and fresh, counted long-context inference."""

import argparse
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("document", type=Path, help="public technical text for the prompt")
    ap.add_argument("length", type=int, nargs="+", help="desired input token counts")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    root = f"http://127.0.0.1:{args.port}"
    headers = {"Content-Type": "application/json"}
    key = os.getenv("STRATA_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"

    def http(path, body=None):
        req = Request(root + path, data=json.dumps(body).encode() if body is not None else None, headers=headers)
        with urlopen(req, timeout=1200) as response:
            return json.load(response)

    health = http("/health")
    assert health["loaded"] and health["model"] == "inkling-2-mini", health
    print(json.dumps(health), flush=True)
    model = health["model"]
    smoke = http("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content":
                 "What is two plus two? Answer with the number only."}], "temperature": 0,
                 "max_tokens": 32, "reasoning_effort": "none"})
    text = smoke["choices"][0]["message"]["content"]
    assert text and ("4" in text or "four" in text.lower()), smoke
    print(json.dumps({"smoke": text}), flush=True)

    doc = args.document.read_text()
    for wanted in args.length:
        def body(chars):
            return {
                "model": model,
                "messages": [{"role": "user", "content": f"Reference for report {wanted}:\n\n" + doc[:chars] +
                              "\n\nList the most important constraints and specific measured results in this reference. "
                              "Write at least 8 detailed bullet points. Do not invent results."}],
                "temperature": 0,
            }

        def count(chars):
            return http("/v1/messages/count_tokens", {**body(chars), "thinking": {"type": "disabled"}})["input_tokens"]

        while count(len(doc)) < wanted:
            doc += "\n\n" + doc
        low, high = 0, len(doc)
        while high - low > 1:
            mid = (low + high) // 2
            measured = count(mid)
            if wanted <= measured <= wanted + 32:
                high = mid
                break
            if measured < wanted:
                low = mid
            else:
                high = mid
        began = time.monotonic()
        response = http("/v1/chat/completions", {**body(high), "max_tokens": 128, "reasoning_effort": "none"})
        elapsed = time.monotonic() - began
        choice = response["choices"][0]
        text = choice["message"].get("content") or ""
        reasoning = choice["message"].get("reasoning_content") or ""
        assert (text + reasoning).strip() and abs(response["usage"]["prompt_tokens"] - wanted) <= 64, response["usage"]
        assert response["usage"]["completion_tokens"] > 1, response["usage"]
        print(json.dumps({"requested_input": wanted, "elapsed_s": round(elapsed, 3), "usage": response["usage"],
                          "stop_reason": choice["finish_reason"], "text_chars": len(text),
                          "reasoning_chars": len(reasoning)}), flush=True)


if __name__ == "__main__":
    main()
