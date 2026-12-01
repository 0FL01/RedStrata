#!/usr/bin/env python3
"""Screen paid-window policies on separate, forced-serial proposal tapes (not live throughput)."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re


def ids(path):
    return [int(x) for x in re.findall(r"\d+", Path(path).read_text())]


def load(guard, prompt_path):
    prompt = ids(prompt_path)
    truth = ids(Path(guard) / "stdout")
    rows = {}
    for line in (Path(guard) / "stderr").read_text().splitlines():
        if not line.startswith("DFCONF "):
            continue
        _, pos, anchor, *offers = line.split()
        i = int(pos.split("=")[1]) - len(prompt)
        assert 0 <= i < len(truth) and i not in rows and truth[i] == int(anchor.split("=")[1])
        rows[i] = [(int(t), float(c)) for t, c in (pair.split(":") for pair in offers)]
    assert sorted(rows) == list(range(len(truth) - 1)), "missing serial anchors"
    return prompt, truth, rows


def prefix(candidates, actual):
    n = 0
    for x, y in zip(candidates, actual):
        if x != y:
            break
        n += 1
    return n


def bucket(p):
    return sum(p >= x for x in (.30, .50, .75, .90, .98))


def train(truth, rows):
    bins = defaultdict(Counter)
    for i, offers in rows.items():
        for j, (token, p) in enumerate(offers):
            hit = token == truth[i + j + 1]
            bins[j, bucket(p)][hit] += 1
            if not hit:
                break
    return bins


def lookups(prompt, truth):
    # SuffixDrafter's last four trigram endings, latest wins ties, up to 32 backward IDs.
    hist = prompt + truth
    seen = defaultdict(list)
    for i in range(2, len(hist)):
        key = tuple(hist[i - 2:i + 1])
        ending, length = 0, 0
        for j in reversed(seen[key][-3:]):  # the 4th table entry is the current suffix itself
            n = 0
            while n < 32 and j >= n and hist[i - n] == hist[j - n]:
                n += 1
            if n > length:
                ending, length = j, n
        seen[key].append(i)
        if i >= len(prompt):
            yield length, hist[ending + 1:min(ending + 4, i + 1)] if length >= 6 else []


def pre_features(match, previous, i):
    # Only the last *paid* draft outcome, not the shadow offer at this anchor.
    hot = previous is not None and i - previous[0] <= 4 and previous[1] >= 2
    return match >= 6, hot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train_guard")
    p.add_argument("train_prompt")
    p.add_argument("test_guard")
    p.add_argument("test_prompt")
    p.add_argument("--target-ms", nargs=4, type=float, required=True, metavar=("W1", "W2", "W3", "W4"))
    p.add_argument("--propose-ms", type=float, required=True)
    a = p.parse_args()
    gp, gt, tr = load(a.train_guard, a.train_prompt)
    prompt, truth, rows = load(a.test_guard, a.test_prompt)
    learned = train(gt, tr)
    look = list(lookups(prompt, truth))
    n = len(truth)
    hit = {i: prefix([x for x, _ in offers], truth[i + 1:]) for i, offers in rows.items()}
    pay = a.target_ms
    draft = a.propose_ms
    # Fit on the anchors encountered by fixed K3 with Laplace shrinkage toward two kept rows.
    pre = defaultdict(list)
    training_lookup = list(lookups(gp, gt))
    anchor, previous = 0, None
    while anchor < len(gt) - 3:
        good = prefix([t for t, _ in tr[anchor]], gt[anchor + 1:])
        pre[pre_features(training_lookup[anchor][0], previous, anchor)].append(1 + good)
        previous = anchor, good
        anchor += 1 + good
    print("full K3 eligible-anchor kept rows:", sorted(Counter(1 + hit[i] for i in range(n - 3)).items()))
    test = train(truth, rows)
    for j in range(3):
        print("position", j + 1, "conditional test good/all by bucket:",
              [(test[j, b][True], test[j, b].total()) for b in range(6)])

    def replay(arm):
        paid = Counter()
        i, ms = 0, 0.
        previous = None
        while i < n - 1:
            cap = min(3, n - 1 - i)
            match, reps = look[i]
            use = cap if arm not in ("serial", "lookup") else 0
            key = "draft"
            if arm in ("lookup", "hybrid") and reps:
                use, key = min(cap, len(reps)), "lookup"
            if arm == "pre-gate" and cap == 3:
                hist = pre[pre_features(match, previous, i)]
                expected = (sum(hist) + 4) / (len(hist) + 2)
                if expected * pay[0] <= pay[cap] + draft:
                    use = 0
            spent = draft if key == "draft" and use else 0.
            if arm == "post-cut":
                rate, chosen = 1 / (pay[0] + spent), 0
                expected, survival = 1., 1.
                for j, (_, conf) in enumerate(rows[i][:cap]):
                    c = learned[j, bucket(conf)]
                    survival *= (c[True] + 1.5) / (c.total() + 2)
                    expected += survival
                    score = expected / (pay[j + 1] + spent)
                    if score > rate:
                        rate, chosen = score, j + 1
                use = chosen
            good = min(use, hit[i]) if key == "draft" else prefix(reps[:use], truth[i + 1:])
            if spent:
                previous = i, good
            ms += pay[use] + spent
            paid[key if use else "W1"] += 1
            i += 1 + good
        return ms, dict(paid)

    @lru_cache(None)
    def oracle(i):
        if i >= n - 1:
            return 0.
        k = min(3, n - 1 - i)
        return min(pay[0] + oracle(i + 1), draft + pay[k] + oracle(i + 1 + hit[i]))

    for arm in ("serial", "K3", "lookup", "hybrid", "pre-gate", "post-cut", "oracle"):
        ms, counts = (oracle(0), {}) if arm == "oracle" else replay(arm)
        print(f"{arm}: {(n - 1) * 1000 / ms:.2f} modeled tok/s, {ms:.2f} ms, {counts}")


if __name__ == "__main__":
    main()
