#!/usr/bin/env python3
"""Compare a pair of completed B4 captures and native transcripts (first GEN)."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path


KEYS = ("call", "format", "dispatch", "tiles", "counts", "eligible", "resident", "routes")


def trace(path):
    header = None
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("B4-prefill-v1\t"):
            if header is not None:
                raise ValueError(f"{path}: multiple B4 captures")
            header = line
        elif header is not None and line.startswith("D\t"):
            rows.append(dict(field.split("=", 1) for field in line.split("\t")[1:]))
        elif header is not None and line == f"END\t{len(rows)}" and rows:
            return header, rows
    raise ValueError(f"{path}: no complete B4 capture")


def wire(path):
    if path.suffix == '.jsonl':
        # agent-chat.py records the measured first turn, before any tool result or subsequent RESTORE.
        with path.open() as f:
            turn = json.loads(next(f))
        done = turn['done'].split(); ids = turn['ids']
        if done[0] != 'DONE' or len(ids) != int(done[1]) or done[5] == 'cancel':
            raise ValueError(f'{path}: incomplete first GEN')
        return int(turn['resume']), int(turn['read']), ids
    tokens = []
    resumed = None
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] in {"ERR", "FATAL", "SERR"}:
            raise ValueError(f"{path}: {line}")
        if fields[0] == "RESUME":
            resumed = int(fields[1])
        if fields[0] == "T":
            tokens.append(int(fields[1]))
        if fields[0] == "DONE":
            if resumed is None or not tokens or len(tokens) != int(fields[1]) or fields[5] == "cancel":
                raise ValueError(f"{path}: incomplete first GEN")
            return resumed, int(fields[-2]), tokens
    raise ValueError(f"{path}: no DONE for first GEN")


def summary(rows):
    cpu, cached, staged = map(sum, zip(*(map(int, row["rows"].split(":")) for row in rows)))
    splits = sum(0 < int(row["apply"]) < row["eligible"].count(",") for row in rows)
    overrides = sum(row["apply"] != row["proposed"] for row in rows)
    return f"{len(rows)} decisions, {splits} splits, rows CPU/cached/staged={cpu}/{cached}/{staged}, overrides={overrides}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a_trace", type=Path)
    ap.add_argument("b_trace", type=Path)
    ap.add_argument("a_wire", type=Path)
    ap.add_argument("b_wire", type=Path)
    ap.add_argument("--expect-replay", action="store_true", help="require identical complete shape and assignment")
    args = ap.parse_args()
    try:
        ah, ar = trace(args.a_trace)
        bh, br = trace(args.b_trace)
        if ah != bh:
            raise ValueError("different GEN or restored length")
        ra, fa, at = wire(args.a_wire)
        rb, fb, bt = wire(args.b_wire)
        if (ra, fa) != (rb, fb) or f"\trestored={ra}\t" not in ah:
            raise ValueError("different resume/fresh counts or wrong wire transcripts")
        print(f"Prompt: {ra} reused, {fa} fresh; output lengths A/B: {len(at)}/{len(bt)}")
        for i, (a, b) in enumerate(zip_longest(at, bt), 1):
            if a != b:
                print(f"First output difference: token {i} (1-based), A={a}, B={b}")
                break
        else:
            print("Output IDs equal")
        print("A:", summary(ar))
        print("B:", summary(br))
        assignment = weight = shape = None
        for i, (a, b) in enumerate(zip_longest(ar, br)):
            if a is None or b is None:
                shape = f"decision {i}: different number of visits"
                break
            coords = f"decision {i}, call={a['call']}"
            mismatched = next((key for key in KEYS if a[key] != b[key]), None)
            if mismatched:
                shape = f"{coords}: {mismatched}"
                break
            if assignment is None and a["apply"] != b["apply"]:
                lo, hi = sorted((int(a["apply"]), int(b["apply"])))
                changed = a["eligible"].split(",")[lo:hi]
                assignment = f"{coords}: {a['apply']}→{b['apply']} CPU experts, changed {','.join(changed)}"
            if weight is None and a["weight_fnv64"] != b["weight_fnv64"]:
                weight = coords
        print("First assignment change on matching work:", assignment or "none")
        print("First routing-weight change on matching work:", weight or "none")
        print("First shape/work mismatch:", shape or "none")
        if args.expect_replay and (assignment or shape):
            raise ValueError("did not reproduce the reference assignment for all visits")
    except (OSError, ValueError, KeyError) as err:
        ap.exit(1, f"B4 comparison: {err}\n")


if __name__ == "__main__":
    main()
