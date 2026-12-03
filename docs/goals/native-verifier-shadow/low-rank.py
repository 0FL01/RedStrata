#!/usr/bin/env python3
"""CPU screen of shared output bases and expert-private residuals on the Ablit49 capture."""

import argparse
import ctypes as ct
from dataclasses import dataclass
from itertools import combinations
import json
import os
from pathlib import Path

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np

from shadow_probe import DOWN, EXPERTS, F, GU, N, tensor_slice, tensors, GGUFFile


class TypeTraits(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("block", ct.c_int64), ("interleave", ct.c_int64),
                ("size", ct.c_size_t), ("is_quantized", ct.c_bool), ("to_float", ct.c_void_p)]


class Reader:
    def __init__(self, path, cpu_lib):
        self.gguf = GGUFFile(path)
        self.tensors = tensors(self.gguf)
        self.mapping = np.memmap(path, mode="r", dtype=np.uint8)
        self.lib = ct.CDLL(str(cpu_lib.resolve()))
        self.lib.ggml_get_type_traits.argtypes = [ct.c_int]
        self.lib.ggml_get_type_traits.restype = ct.POINTER(TypeTraits)
        self.scales = tensor_slice(self.gguf, "blk.0.ffn_gate_up_exps.scale", "<f4")

    def matrix(self, expert, name):
        t = self.tensors[f"blk.0.{name}"]
        assert t.shape[-1] == EXPERTS
        ni, no = t.shape[:2]
        stride = t.expected_bytes() // EXPERTS
        pos = self.gguf.data_start + t.offset + expert * stride
        out = np.empty((no, ni), dtype=np.float32)
        src = self.mapping[pos:pos + stride]
        traits = self.lib.ggml_get_type_traits(t.type_id).contents
        assert traits.to_float and (ni * no) // traits.block * traits.size == stride
        decode = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p, ct.c_int64)(traits.to_float)
        decode(src.ctypes.data, out.ctypes.data, out.size)
        return out


@dataclass
class Tape:
    h: np.ndarray
    y: np.ndarray
    shares: np.ndarray


def select(rows, max_rows):
    return rows[np.linspace(0, len(rows) - 1, num=min(max_rows, len(rows)), dtype=int)]


def capture(model, root):
    x = np.memmap(root / "activation.bin", mode="r", dtype="<f4").reshape(-1, N)
    ids = np.memmap(root / "routes.bin", mode="r", dtype="<i4").reshape(-1, 8)
    assert len(x) == len(ids) == 2048
    router = tensor_slice(model.gguf, "blk.0.ffn_gate_inp.weight", "<f4")
    bias = tensor_slice(model.gguf, "blk.0.exp_probs_b.bias", "<f4")
    logits = x @ router.T
    scores = (1 + np.exp(-logits)) ** -1
    ordered = np.argsort(-(scores + bias), axis=1, kind="stable")[:, :8]
    assert np.array_equal(ordered, ids)
    shares = np.take_along_axis(scores, ids, axis=1)
    shares /= shares.sum(axis=1, keepdims=True)
    prior = np.bincount(ids[:1024].ravel(), minlength=EXPERTS)
    experts = np.argsort(-prior, kind="stable")[:8]

    train, test = {}, {}
    for expert in map(int, experts):
        positions, slots = np.where(ids == expert)
        a = select(np.flatnonzero(positions < 1024), 128)
        b = select(np.flatnonzero(positions >= 1024), 96)
        gu = x[positions[np.r_[a, b]]] @ model.matrix(expert, GU).T
        gu *= model.scales[expert]
        g, u = np.split(gu, 2, axis=1)
        h = 4 * np.tanh(g / 4) / (1 + np.exp(-g)) * (25 * np.tanh(u / 25))
        y = h @ model.matrix(expert, DOWN).T
        for selected, tape, row_slice in ((a, train, slice(None, len(a))), (b, test, slice(len(a), None))):
            tape[expert] = Tape(h[row_slice].copy(), y[row_slice].copy(), shares[positions[selected], slots[selected]])
    return train, test


def basis(rows, rank):
    # Left singular vectors in the fixed output coordinates, via the smaller row Gram matrix.
    eigenvalues, vectors = np.linalg.eigh(rows @ rows.T)
    keep = np.flatnonzero(eigenvalues > eigenvalues[-1] * 1e-7)[-rank:]
    return np.ascontiguousarray((rows.T @ vectors[:, keep] / np.sqrt(eigenvalues[keep])).T[::-1])


def weight_basis(model, experts, rank, exclude=None):
    # The covariance W @ W.T lives in common output coordinates. Apply it implicitly.
    rng = np.random.default_rng(952)
    test = rng.standard_normal((N, rank + 16), dtype=np.float32)
    test = test if exclude is None else test - exclude.T @ (exclude @ test)
    image = np.zeros_like(test)
    for e in experts:
        weight = model.matrix(e, DOWN)
        image += weight @ (weight.T @ test)
    if exclude is not None:
        image -= exclude.T @ (exclude @ image)

    q, _ = np.linalg.qr(image, mode="reduced")
    covariance = np.zeros((q.shape[1], q.shape[1]), dtype=np.float32)
    for e in experts:
        projected = q.T @ model.matrix(e, DOWN)
        covariance += projected @ projected.T
    _, vectors = np.linalg.eigh(covariance)
    return np.ascontiguousarray((q @ vectors[:, -rank:]).T[::-1])


def cluster(train):
    keys = list(train)
    y = [t.y * t.shares[:, None] for t in train.values()]
    names = [(a, b) for a, b in combinations(keys, 2)]
    norm = [np.linalg.norm(rows @ rows.T) for rows in y]
    affinity = {(keys[i], keys[j]): float(np.linalg.norm(y[i] @ y[j].T) ** 2 / (norm[i] * norm[j]))
                for i, j in combinations(range(len(keys)), 2)}

    def score(groups):
        return sum(affinity[a, b] for group in groups for a, b in combinations(group, 2))

    partitions = []
    for trio in combinations(keys[1:], 3):
        a = [keys[0], *trio]
        partitions.append([a, [e for e in keys if e not in a]])
    best = max(partitions, key=score)
    return best, {f"{a}:{b}": affinity[a, b] for a, b in names}


def new_arm(groups, rank, residual, train, shared, weight_fit=None):
    shared = [u[:rank] for u in shared]
    private = {}
    for u, group in zip(shared, groups, strict=True):
        for e in group:
            if residual and weight_fit:
                private[e] = np.concatenate((u, weight_basis(weight_fit, [e], residual, exclude=u)))
            elif residual:
                rows = train[e].y * train[e].shares[:, None]
                v = basis(rows - (rows @ u.T) @ u, residual)
                private[e] = np.concatenate((u, v))
            else:
                private[e] = u
    stored_elements = sum(u.size for u in shared) + sum(u.size // N * F for u in private.values())
    stored_elements += sum((len(private[e]) - len(u)) * N
                           for u, group in zip(shared, groups, strict=True) for e in group)
    # A prototype payload includes bases and coefficients, both FP16; no row tags or allocator rounding.
    return private, 2 * stored_elements


def error_blocks(true, approx):
    diff = np.sum((true.y - approx) ** 2, axis=1, dtype=np.float64)
    norm = np.sum(true.y ** 2, axis=1, dtype=np.float64)
    return np.sqrt(diff / norm), np.dot(diff, true.shares ** 2), np.dot(norm, true.shares ** 2)


def metrics(parts):
    err = np.concatenate([r[0] for r in parts])
    return {"rows": len(err), "p50_p90_p99": np.quantile(err, [0.50, 0.90, 0.99]).tolist(),
            "weighted_rel_l2": float(np.sqrt(sum(p[1] for p in parts) / sum(p[2] for p in parts)))}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path)
    cli.add_argument("capture", type=Path)
    cli.add_argument("ggml_lib", type=Path, help="CPU-only shared ggml-base linked as in low-rank.md")
    args = cli.parse_args()
    model = Reader(args.target, args.ggml_lib)
    train, test = capture(model, args.capture)
    experts = list(train)
    all_groups = [experts]
    groups, affinity = cluster(train)
    individual = [[e] for e in experts]
    all_basis = [basis(np.concatenate([train[e].y * train[e].shares[:, None] for e in experts]), 256)]
    cluster_basis = [basis(np.concatenate([train[e].y * train[e].shares[:, None] for e in group]), 128)
                     for group in groups]
    expert_basis = [basis(train[e].y * train[e].shares[:, None], 106) for e in experts]
    specs = [
        ("shared64", all_groups, 64, 0, all_basis),
        ("shared128", all_groups, 128, 0, all_basis),
        ("shared128+res32", all_groups, 128, 32, all_basis),
        ("cluster128+res16", groups, 128, 16, cluster_basis),
        ("shared256", all_groups, 256, 0, all_basis),
        ("individual85", individual, 85, 0, expert_basis),
        ("individual106", individual, 106, 0, expert_basis),
    ]
    arms = {name: new_arm(partition, rank, residual, train, bases)
            for name, partition, rank, residual, bases in specs}
    from_weights = [weight_basis(model, experts, 256)]
    arms["weight-shared128+res32"] = new_arm(all_groups, 128, 32, train, from_weights, weight_fit=model)
    arms["weight-shared256"] = new_arm(all_groups, 256, 0, train, from_weights)
    evidence = {name: {"train": [], "heldout": []} for name in arms}
    e = experts[0]
    perm = np.random.default_rng(61).permutation(F)
    w = model.matrix(e, DOWN)
    reordered = test[e].h[:, perm] @ w[:, perm].T
    perm_error = float(np.linalg.norm(reordered - test[e].y) / np.linalg.norm(test[e].y))
    assert perm_error < 2e-6
    for e in experts:
        w = model.matrix(e, DOWN)
        for name, (banks, _) in arms.items():
            u = banks[e]
            # Project physical weights, then round both shipped factors. Hidden channels stay expert-local.
            coeff = (u @ w).astype(np.float16).astype(np.float32)
            matrix = u.astype(np.float16).astype(np.float32)
            for split, data in (("train", train[e]), ("heldout", test[e])):
                approx = (data.h @ coeff.T) @ matrix
                evidence[name][split].append(error_blocks(data, approx))
    payload = model.tensors[f"blk.0.{DOWN}"].expected_bytes() // EXPERTS
    results = {name: {"down_bytes_per_expert_avg": size / len(experts),
                      "down_fraction": size / (payload * len(experts)),
                      **{split: metrics(parts) for split, parts in evidence[name].items()}}
               for name, (_, size) in arms.items()}
    print(json.dumps({"experts": experts, "train_rows": [len(x.h) for x in train.values()],
                      "heldout_rows": [len(x.h) for x in test.values()], "clusters": groups,
                      "hidden_permutation_relative_l2": perm_error,
                      "affinity": affinity, "original_down_bytes": payload,
                      "original_gu_bytes": model.tensors[f"blk.0.{GU}"].expected_bytes() // EXPERTS,
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
