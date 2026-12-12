"""Compare high-effort lab workers by request key, not arrival order or API ID totals."""

import argparse
import json
from pathlib import Path
import re


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def load(root):
    observations = iter(records(root / "obs.jsonl"))
    cases = {}
    for row in records(root / "grade.jsonl"):
        key = row["key"]
        if key in cases or row["segments"] < 1:
            raise ValueError(f"{root}: duplicate or empty {key}")
        calls = [next(observations, None) for _ in range(row["segments"])]
        if None in calls:
            raise ValueError(f"{root}: missing observations for {key}")
        cases[key] = row, calls
    if not cases or next(observations, None) is not None:
        raise ValueError(f"{root}: empty grades or trailing observations")
    return cases


def compare(control, candidate):
    if control.keys() != candidate.keys():
        raise ValueError("different request sets")
    for key, (baseline, left) in control.items():
        trial, right = candidate[key]
        if len(left) != len(right):
            raise ValueError(f"{key}: different segment count")
        for i, (x, y) in enumerate(zip(left, right)):
            for field in ("ids", "n", "cap", "sampling"):
                if x[field] != y[field]:
                    raise ValueError(f"{key} segment {i}: different {field}")
            a, b = x["output"], y["output"]
            if a != b:
                first = next((j for j, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
                raise ValueError(f"{key} segment {i}: first different ID at {first}")
        if any(baseline[k] != trial[k] for k in ("finish", "correct", "fields")):
            raise ValueError(f"{key}: different finish or grade")


def summary(root, cases):
    rows = [row for row, _ in cases.values()]
    count = sum(len(call["output"]) for _, calls in cases.values() for call in calls)
    decode_ms = sum(row["metrics"]["decode_ms"] for row in rows)
    log = (root / "worker.log").read_text(encoding="utf-8")
    rounds = [int(n) for n in re.findall(r"decode timing: (\d+) windows", log)]
    if len(rounds) != sum(row["segments"] for row in rows) or not sum(rounds):
        raise ValueError(f"{root}: inconsistent window accounting")
    return dict(arm=root.name, correct=sum(row["correct"] for row in rows), requests=len(rows),
                ids=count, api_ids=sum(row["metrics"]["emitted_ids"] for row in rows),
                tg_s=round(1000 * count / decode_ms, 3), windows=sum(rounds),
                ids_per_window=round(count / sum(rounds), 3), ms_per_window=round(decode_ms / sum(rounds), 3),
                accepted=sum(row["metrics"]["draft_accepted"] for row in rows),
                offered=sum(row["metrics"]["draft_offered"] for row in rows),
                decode_s=round(decode_ms / 1000, 3), prefill_s=round(sum(row["metrics"]["pp_ms"] for row in rows) / 1000, 3),
                requests_s=round(sum(row["request_s"] for row in rows), 3),
                with_restore_s=round(sum(row["request_s"] + row["restore_s"] for row in rows), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="control first, then matched arms")
    reference = None
    for directory in parser.parse_args().directories:
        current = load(directory)
        if reference is None:
            reference = current
        else:
            compare(reference, current)
        print(json.dumps(summary(directory, current)))
