#!/usr/bin/env python3
"""Fit nonnegative B4 admission costs from independent 64K documentation tapes."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from pathlib import Path
from statistics import median


WIDTHS = (32, 64, 128, 256)
RESTORED = (63488, 65536)
MAX_CLASSES = 8
MIN_SAMPLES = 32
MIN_TAPES = 3


@dataclass(frozen=True)
class Sample:
    tape: str
    key: str
    work: tuple
    elapsed: tuple


def fields(line):
    return dict(word.split("=", 1) for word in line.split("\t")[1:])


def ints(text):
    return tuple(map(int, text.rstrip(":").split(":")))


def load(path):
    lines = path.read_text().splitlines()
    if len(lines) < 3 or not lines[0].startswith("B4-prefill-v1\t") or lines[-1] != f"END\t{len(lines) - 2}":
        raise ValueError(f"{path}: incomplete B4 tape")
    header = fields(lines[0])
    start = int(header["restored"])
    if start not in RESTORED:
        raise ValueError(f"{path}: not a 64K calibration restore (held-out grade depths are refused)")
    group = header["wire_fnv64"]  # identical requests, even restarted, never split across train/validation
    samples = []
    seen = set()
    for line in lines[1:-1]:
        if not line.startswith("D\t"):
            raise ValueError(f"{path}: bad record")
        rec = fields(line)
        if rec.get("cost_policy") != "observe":
            raise ValueError(f"{path}: need enriched natural-adaptive tapes, without replay or cost policy")
        pos, visit, _, n, rr, *dimensions = ints(rec["call"])
        if pos != start or n not in WIDTHS or visit in seen or rr != 8 * n or dimensions[-4:] != [128, 8, 2304, 1152]:
            raise ValueError(f"{path}: expected one actual 32/64/128/256-row MMQ batch after the restore")
        seen.add(visit)
        selected = int(rec["apply"])
        if selected != int(rec["proposed"]):
            raise ValueError(f"{path}: found a forced CPU assignment")
        if "cost_key" not in rec or not 0 < selected < rec["eligible"].count(","):
            continue  # no comparable mixed dispatch (or not in pilot scope)
        x = ints(rec["cost_work"])
        cpu, cached, staged = ints(rec["rows"])
        cpu_groups, _, staged_experts, _ = ints(rec["groups"])
        key = ints(rec["cost_key"])
        elapsed = tuple(map(float, rec["ms"].split(":")))
        if len(x) != 9 or not all(0 <= v <= 1 << 24 for v in x) or x[:5] != (n, cpu, selected, cached, staged) or \
                not (cpu > 0 and staged > 0 and x[6] > 0) or cpu + cached + staged != rr or cpu_groups != selected or \
                len(key) < 10 or key[:3] != ints(rec["format"]) or x[7] + x[8] != staged_experts * key[9] or \
                len(elapsed) != 2 or not all(isfinite(t) and t > 0 for t in elapsed):
            raise ValueError(f"{path}: inconsistent work or mixed elapsed times at visit {visit}")
        samples.append(Sample(group, rec["cost_key"], x, elapsed))
    hist = Counter(s.work[0] for s in samples)
    print(f"{path}: {len(samples)}/{len(seen)} eligible timed visits; widths {dict(sorted(hist.items()))}")
    return samples


def solve(gram, rhs, columns, tolerance):
    """Small deterministic Gaussian elimination; return None for an unsupported direction."""
    a = [[gram[i][j] for j in columns] + [rhs[i]] for i in columns]
    for j in range(len(a)):
        pivot = max(range(j, len(a)), key=lambda i: abs(a[i][j]))
        if abs(a[pivot][j]) < tolerance:
            return None
        a[j], a[pivot] = a[pivot], a[j]
        scale = a[j][j]
        a[j] = [v / scale for v in a[j]]
        for i, row in enumerate(a):
            if i != j:
                scale = row[j]
                a[i] = [v - scale * p for v, p in zip(row, a[j])]
    return [row[-1] for row in a]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def normal(x, y, weights):
    cols = list(zip(*x))
    weighted = [[v * w for v, w in zip(row, weights)] for row in cols]
    return [[dot(a, b) for b in cols] for a in weighted], [dot(a, y) for a in weighted]


def nnls(g, rhs):
    # At most five terms. Try all nonnegative faces of this tiny convex quadratic.
    best_loss, best = 0., [0.] * len(rhs)
    tolerance = 1e-10 * max(g[i][i] for i in range(len(rhs)))
    for mask in range(1, 1 << len(rhs)):
        cols = [i for i in range(len(rhs)) if mask & (1 << i)]
        values = solve(g, rhs, cols, tolerance)
        if values is None or any(v < 0 for v in values):
            continue
        candidate = [0.] * len(rhs)
        for i, v in zip(cols, values):
            candidate[i] = v
        loss = dot(candidate, [dot(row, candidate) - 2 * r for row, r in zip(g, rhs)])
        if loss < best_loss:
            best_loss, best = loss, candidate
    return best


def features(s, backend):
    _, cr, cg, cached, staged, cached_groups, staged_groups, bounce, pack = s.work
    if backend == 0:
        return cr, cg
    # One common GPU group cost; no separate intercept or per-staged-expert term collinear with bytes.
    return cached, staged, cached_groups + staged_groups, bounce, pack


def robust(train, backend, active):
    x, y = [features(s, backend) for s in train], [s.elapsed[backend] for s in train]
    norm = [sqrt(sum(row[j] ** 2 for row in x) / len(x)) for j in active]
    if any(v == 0 for v in norm):
        raise ValueError("a timing fold has no support for a work column")
    scaled = [[row[j] / v for j, v in zip(active, norm)] for row in x]
    g, rhs = normal(scaled, y, [1.] * len(y))
    if solve(g, rhs, list(range(len(active))), 0.001 * len(y)) is None:
        raise ValueError("timings cannot separate the work columns (rank/conditioning check)")
    # Relative Huber weighting prevents slow visits/longer batches dominating the fit.
    floor = max(0.02, median(y) / 10)
    denom = [max(floor, v) for v in y]
    weights = [1 / d**2 for d in denom]
    for _ in range(8):
        g, rhs = normal(scaled, y, weights)
        beta = nnls(g, rhs)
        errors = [abs(dot(row, beta) - target) / d for row, target, d in zip(scaled, y, denom)]
        cutoff = max(0.08, 2 * median(errors))
        weights = [min(1., cutoff / max(e, 1e-12)) / d**2 for e, d in zip(errors, denom)]
    coeff = [0] * len(x[0])
    for j, v, scale in zip(active, beta, norm):
        coeff[j] = round(v * 1_000_000 / scale)  # integer ns per unit, same as worker
    if not any(coeff) or max(coeff) > 1_000_000_000:
        raise ValueError("unnormalizable or zero timing fit")
    return coeff


def fit_class(samples):
    groups = sorted({s.tape for s in samples})
    if len(samples) < MIN_SAMPLES or len(groups) < MIN_TAPES or len({s.work[0] for s in samples}) < 3:
        raise ValueError("need >=32 timed visits, >=3 distinct wire requests and >=3 widths")
    coeffs = []
    gates = []
    for backend in range(2):
        active = [j for j, col in enumerate(zip(*(features(s, backend) for s in samples))) if any(col)]
        if len(active) < 2:
            raise ValueError("fewer than two observed work features")
        errors = []
        for group in groups:
            other = [s for s in samples if s.tape != group]
            beta = robust(other, backend, active)
            errors.extend(abs(dot(features(s, backend), beta) / 1e6 / s.elapsed[backend] - 1)
                          for s in samples if s.tape == group)
        errors.sort()
        med, p90 = median(errors), errors[ceil(len(errors) * 0.9) - 1]
        gates.append((med, p90))
        if med > 0.25 or p90 > 0.50:
            raise ValueError(f"{'CPU' if backend == 0 else 'GPU'} leave-request-out relative errors med={med:.1%} p90={p90:.1%}")
        coeffs.extend(robust(samples, backend, active))
    support = [v for col in zip(*(s.work for s in samples)) for v in (min(col), max(col))]
    mask = sum(1 << WIDTHS.index(n) for n in {s.work[0] for s in samples})
    return [mask, len(samples), len(groups), *support, *coeffs], gates


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("tapes", type=Path, nargs="+")
    args = ap.parse_args()
    try:
        by_key = defaultdict(list)
        seen_tapes = set()
        widths = set()
        for path in sorted(args.tapes):
            payload = path.read_bytes()
            if payload in seen_tapes:
                raise ValueError(f"duplicate calibration tape: {path}")
            seen_tapes.add(payload)
            for sample in load(path):
                by_key[sample.key].append(sample)
                widths.add(sample.work[0])
        if widths != set(WIDTHS):
            raise ValueError(f"missing eligible timed calibration widths: {sorted(set(WIDTHS) - widths)}")
        rows = []
        for key, samples in sorted(by_key.items()):
            try:
                row, errors = fit_class(samples)
            except ValueError as err:
                print(f"reject {key}, {len(samples)} samples: {err}")
                continue
            rows.append(key + " " + " ".join(map(str, row)))
            detail = " ".join(f"{backend} {m:.1%}/{p:.1%}" for backend, (m, p) in zip(("CPU", "GPU"), errors))
            print(f"fit {key}, {row[1]} samples/{row[2]} requests: held-out med/p90 {detail}")
        if not 0 < len(rows) <= MAX_CLASSES:
            raise ValueError(f"need 1–{MAX_CLASSES} supported classes, got {len(rows)}; no table written")
        if not any(int(row.split()[1]) & 1 for row in rows):
            raise ValueError("no fitted class covers the 32–63-row tool turns; no table written")
        with args.output.open("x") as out:
            out.write("\n".join(["B4-cost-v1", *rows, "END", ""]))
    except (OSError, KeyError, ValueError) as err:
        ap.exit(1, f"B4 fit: {err}\n")


if __name__ == "__main__":
    main()
