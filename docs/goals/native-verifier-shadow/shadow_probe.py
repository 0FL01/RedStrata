#!/usr/bin/env python3
"""Read only GGUF headers and make a small real-activation expert replay plan."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from gguf_reader import GGUFFile


GU = "ffn_gate_up_exps.weight"
DOWN = "ffn_down_exps.weight"
EXPERTS = 128
N = 2304
F = 1152
MIB = 2**20


def tensors(model):
    return {t.name: t for t in model.tensors}


def tensor_slice(model, name, dtype):
    t = tensors(model)[name]
    return np.memmap(model.path, mode="r", offset=model.data_start + t.offset,
                     dtype=dtype, shape=tuple(reversed(t.shape)))


def bytes_by_type(model):
    table = Counter()
    for t in model.tensors:
        suffix = t.name.removeprefix("blk.").partition(".")[2]
        if suffix in (GU, DOWN):
            table[(suffix, t.type_name)] += t.expected_bytes()
    return {f"{name}:{kind}": size / MIB for (name, kind), size in sorted(table.items())}


def budget_trade(past, holdout, weights, cold, original_bytes, shadow_bytes):
    freq = np.bincount(past.ravel(), minlength=EXPERTS)
    exact_low_first = np.argsort(freq, kind="stable")
    exact_low_first = exact_low_first[~cold[exact_low_first]]

    def miss_counts(gpu, shadow=()):
        missed = ~gpu[holdout]
        multi = missed.sum(axis=1) >= 2
        weak = weights < 8 * 0.12
        cost = np.where(missed & weak & multi[:, None], weights, np.inf)
        stop = np.argmin(cost, axis=1)
        rows = np.flatnonzero(np.isfinite(cost.min(axis=1)))
        missed[rows, stop[rows]] = False
        eligible = missed & weak & multi[:, None] & np.isin(holdout, shadow)
        shadow_rows = eligible.any(axis=1)
        count = missed.sum(axis=1) - shadow_rows
        return {"remaining_picks": int(count.sum()), "multi_miss_rows": int(np.sum(count >= 2)),
                "shadow_executions": int(shadow_rows.sum())}

    result = {"observed_map": miss_counts(~cold), "same_byte_trades": []}
    for sold in (1, 2, 4, 8, 16):
        kept = ~cold.copy()
        kept[exact_low_first[:sold]] = False
        rank = np.argsort(-freq, kind="stable")
        rank = rank[~kept[rank]]
        exact = kept.copy()
        exact[rank[:sold]] = True
        bought = sold * original_bytes // shadow_bytes
        result["same_byte_trades"].append({"exact_slots_sold": sold, "shadow_slots_bought": bought,
                                           "exact_rebalance": miss_counts(exact),
                                           "weak_shadow_after_cold_skip": miss_counts(kept, rank[:bought])})
    return result


def reuse(ids, weights, log_path, original_bytes, shadow_bytes):
    info = {"duplicate_pick_fraction": {
        w: sum(window.size - len(np.unique(window))
               for window in ids.reshape(-1, w, 8)) / ids.size for w in (2, 4, 8)
    }}
    histogram = np.bincount(ids.ravel(), minlength=EXPERTS)
    pattern = re.compile(r"^rows pos=0 phys=0 n=2048 [^:]+: ([0-9rsc ]+)$")
    for line in log_path.read_text().splitlines():
        match = pattern.match(line)
        if not match:
            continue
        counts = match[1].split()
        if not np.array_equal(histogram, [int(s[:-1]) for s in counts]):
            continue
        # A nonpermanent prefill pick can be staged or on the CPU. This is placement coverage only.
        cold = np.array([s[-1] != "r" for s in counts])
        past, holdout = np.split(ids, 2)
        rank = np.argsort(-np.bincount(past.ravel(), minlength=EXPERTS), kind="stable")
        rank = rank[cold[rank]]
        missed = cold[holdout]
        multi = int(np.sum(missed.sum(axis=1) >= 2))
        shadow = []
        for slots in (1, 2, 4, 8, 16):
            hit = np.isin(holdout, rank[:slots])
            shadow.append({"slots": slots, "hits": int(hit.sum()),
                           "multi_miss_rows_removed": multi - int(np.sum((missed & ~hit).sum(axis=1) >= 2))})
        return info | {"permanent_slots": int(EXPERTS - cold.sum()), "holdout_nonpermanent_picks": int(missed.sum()),
                       "holdout_multi_miss_rows": multi, "past_frequency_shadow": shadow,
                       "same_budget_serial_proxy": budget_trade(past, holdout, weights[1024:], cold,
                                                                  original_bytes, shadow_bytes)}
    raise ValueError(f"cannot find a route-histogram match in {log_path}")


def plans(models, capture, out):
    target, donor, parent = models
    maps = [tensors(model) for model in models]
    header = {model.path.name: {"file_mib": model.path.stat().st_size / MIB,
                               "experts_mib": bytes_by_type(model)} for model in models}
    header["payload_mib"] = {
        "target": sum(bytes_by_type(target).values()),
        "donor": sum(bytes_by_type(donor).values()),
        "full_native_q2": 24 * EXPERTS * 3 * N * F * 18 / 64 / MIB,
        "q3k_gu_q2_down": 24 * EXPERTS * N * F * (2 * 110 / 256 + 18 / 64) / MIB,
        "q3k_gu_exact_down": (24 * EXPERTS * 2 * N * F * 110 / 256 / MIB
                              + sum(v for k, v in bytes_by_type(target).items() if k.startswith(DOWN))),
        "donor_gu_q2_down": (sum(v for k, v in bytes_by_type(donor).items() if k.startswith(GU))
                             + 24 * EXPERTS * N * F * 18 / 64 / MIB),
    }
    manifests = [json.loads(model.path.with_suffix(".manifest.json").read_text()) for model in (target, donor)]
    header["equal_payload_hashes"] = {
        "down_layers": [i for i in range(24) if all(
            m["payload_sha256"][f"blk.{i}.{DOWN}"] == manifests[0]["payload_sha256"][f"blk.{i}.{DOWN}"]
            for m in manifests[1:])],
        "other_identical_tensor_count": sum(not k.endswith((GU, DOWN))
                                            and v == manifests[1]["payload_sha256"].get(k)
                                            for k, v in manifests[0]["payload_sha256"].items()),
    }
    act = np.memmap(capture / "activation.bin", mode="r", dtype="<f4").reshape(-1, N)
    ids = np.memmap(capture / "routes.bin", mode="r", dtype="<i4").reshape(-1, 8)
    assert len(act) == len(ids) == 2048 and np.all((0 <= ids) & (ids < EXPERTS))
    assert np.all(np.sort(ids, axis=1)[:, 1:] != np.sort(ids, axis=1)[:, :-1])
    router = tensor_slice(target, "blk.0.ffn_gate_inp.weight", "<f4")
    bias = tensor_slice(target, "blk.0.exp_probs_b.bias", "<f4")
    scores = 1 / (1 + np.exp(-(act @ router.T)))
    predicted = np.argsort(-(scores + bias), axis=1, kind="stable")[:, :8]
    if not np.array_equal(predicted, ids):
        raise ValueError("capture inputs do not reproduce the ordered target route IDs")
    weights = np.take_along_axis(scores, ids, axis=1)
    weights = 8 * weights / weights.sum(axis=1, keepdims=True)
    header["verified_route_rows"] = len(act)
    gu0 = maps[0][f"blk.0.{GU}"].expected_bytes() // EXPERTS
    dn0 = maps[0][f"blk.0.{DOWN}"].expected_bytes() // EXPERTS
    q3_gu = 2 * F * N * 110 // 256
    header["first_layer_prefill_route_reuse"] = reuse(ids, weights, capture / "engine.log", gu0 + dn0, q3_gu + dn0)
    canonical_rows = (127, 1537)
    sampled = sorted({int(e) for row in canonical_rows for e in ids[row]})
    header["complete_real_route_rows"] = list(canonical_rows)
    header["sampled_layer0_experts"] = sampled
    header["target_router_weights"] = weights[list(canonical_rows)].tolist()
    print(json.dumps(header, indent=2))

    def fields(model, table, layer, name, expert):
        t = table[f"blk.{layer}.{name}"]
        stride = t.expected_bytes() // EXPERTS
        return t.type_id, model.data_start + t.offset + expert * stride

    def scale(layer, table, model, name, e):
        t = table.get(f"blk.{layer}.{name}.scale")
        if t is None:
            return 1
        return float(tensor_slice(model, t.name, "<f4")[e])

    with (out / "plan.tsv").open("x") as plan:
        later = [(i, 64) for i in (3, 8, 11, 12, 16, 23)]
        for layer, expert in [(0, e) for e in sampled] + later:
            row = [layer, expert]
            for model, table in zip(models[:2], maps[:2], strict=True):
                row.extend(fields(model, table, layer, GU, expert))
                row.extend(fields(model, table, layer, DOWN, expert))
                row.append(scale(layer, table, model, GU.removesuffix(".weight"), expert))
            row.extend(fields(parent, maps[2], layer, DOWN, expert))
            if layer == 0:
                positions, slots = np.where(ids == expert)
                choices = sorted({*np.linspace(0, len(positions) - 1, num=min(8, len(positions)), dtype=int),
                                  *(i for i, p in enumerate(positions) if p in canonical_rows)})
                samples = [(positions[i], weights[positions[i], slots[i]]) for i in choices]
            else:
                # This is an input-shape sensitivity control, not a recorded activation for this layer.
                samples = [(p, 1.0) for p in (127, 511, 1023, 1537)]
            row.append(len(samples))
            for p, w in samples:
                row.extend((p, w))
            print(*row, sep="\t", file=plan)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path)
    cli.add_argument("donor", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("capture", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    plans([GGUFFile(m) for m in (args.target, args.donor, args.parent)], args.capture, args.out)


if __name__ == "__main__":
    main()
