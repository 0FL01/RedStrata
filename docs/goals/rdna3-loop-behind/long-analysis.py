"""Prepare two matched long prompts, or score captured long-probe outputs on CPU."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


LENGTHS = (4096, 8192)
LAYER_TYPES = {10: 'SWA', 11: 'global', 16: 'SWA', 17: 'global'}
SIDES = ('K', 'V', 'KV')
CONTROL = ('stock-before', 'stock-after', 'early-before', 'early-after')
LAYOUT = (48, 24, 128)  # logical visit, query head, head channel
VOCAB = 200_058


def ids(path):
    raw = path.read_text().strip()
    if not raw or not re.fullmatch(r'[0-9]+(?:[\s,]+[0-9]+)*', raw):
        raise ValueError(f'{path}: expected comma- or whitespace-separated IDs')
    parsed = [int(field) for field in re.split(r'[\s,]+', raw)]
    if max(parsed) >= VOCAB:
        raise ValueError(f'{path}: token ID out of vocabulary')
    return parsed


def prepare(corpus_path, suffix_path, out):
    corpus, suffix = ids(corpus_path), ids(suffix_path)
    if len(corpus) != 65536 or len(suffix) >= min(LENGTHS):
        raise ValueError('expected a 65536-ID corpus and a shorter rendered task suffix')
    out.mkdir()
    for length in LENGTHS:
        prompt = corpus[: length - len(suffix)] + suffix
        (out / f'{length}.ids').write_text(' '.join(map(str, prompt)) + '\n')


def read_f32(path, shape):
    expected = int(np.prod(shape)) * 4
    got = path.stat().st_size
    if got != expected:
        raise ValueError(f'{path}: expected {expected} bytes for {shape}, got {got}')
    return np.fromfile(path, dtype='<f4').reshape(shape)


def equal(a, b):
    return np.array_equal(a.view('<u4'), b.view('<u4'))


def log_probs(logits):
    x = logits.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())


def readout(logits, stock, early):
    lp = log_probs(logits)
    return {
        'top1': int(logits.argmax()),
        'changed_vs_stock': bool(logits.argmax() != stock.argmax()),
        'changed_vs_early': bool(logits.argmax() != early.argmax()),
        'kl_stock_to_arm_nats': kl(log_probs(stock), lp),
        'kl_early_to_arm_nats': kl(log_probs(early), lp),
    }


def kl(reference, arm):
    return max(0.0, float(np.sum(np.exp(reference) * (reference - arm))))


def distance(base, arm):
    x, y = base.astype(np.float64).ravel(), arm.astype(np.float64).ravel()
    delta = x - y
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    return {
        'bitwise_equal': equal(base, arm),
        'max_abs': float(np.abs(delta).max()),
        'relative_l2': float(np.linalg.norm(delta) / nx) if nx else None,
        'cosine': float(np.dot(x, y) / (nx * ny)) if nx and ny else None,
    }


def score_one(path, length):
    with (path / 'complete.tsv').open() as meta:
        receipts = list(csv.DictReader(meta, delimiter='\t'))
    if len(receipts) != 1:
        raise ValueError(f'{path}: expected one completion receipt')
    receipt = {key: int(value) for key, value in receipts[0].items()}
    if receipt != dict(position=length, input_id=receipt.get('input_id'), vocab=VOCAB,
                       swa_first=length - 1023, swa_rows=1023) or not 0 <= receipt['input_id'] < VOCAB:
        raise ValueError(f'{path}: invalid completion receipt')

    probes = [f'l{layer}-{side}' for layer in LAYER_TYPES for side in SIDES]
    labels = [*CONTROL, *probes]
    expected = {f'{label}-{kind}.f32' for label in labels for kind in ('logits', 'attention')}
    if {tape.name for tape in path.glob('*.f32')} != expected:
        raise ValueError(f'{path}: incomplete or unexpected attention/logit tapes')
    logits, att = {}, {}
    for label in labels:
        logits[label] = read_f32(path / f'{label}-logits.f32', (VOCAB,))
        att[label] = read_f32(path / f'{label}-attention.f32', LAYOUT)
        stock = label.startswith('stock-')
        present = att[label] if stock else att[label][list(range(18)) + list(range(42, 48))]
        if not np.isfinite(logits[label]).all() or not np.isfinite(present).all():
            raise ValueError(f'{path}/{label}: nonfinite logits or visited attention')
        if not stock and not np.isnan(att[label][18:42]).all():
            raise ValueError(f'{path}/{label}: expected NaN sentinels in skipped visits 18–41')
    for name in ('stock', 'early'):
        before, after = f'{name}-before', f'{name}-after'
        if not equal(logits[before], logits[after]) or not equal(att[before], att[after]):
            raise ValueError(f'{path}/{name}: before/after mismatch')
    if not equal(att['stock-before'][:18], att['early-before'][:18]):
        raise ValueError(f'{path}: early control changed prelude/pass-1 attention')

    stock, early = logits['stock-before'], logits['early-before']
    early_att = att['early-before']
    arms = []
    for layer, kind in LAYER_TYPES.items():
        for side in SIDES:
            label = f'l{layer}-{side}'
            tape = att[label]
            if not equal(early_att[:layer], tape[:layer]):
                raise ValueError(f'{path}/{label}: changed pre-target attention')
            arms.append({
                'layer': layer, 'class': kind, 'replaced': side, 'donor_visit': layer + 24,
                'direct_attention': distance(early_att[layer], tape[layer]),
                'direct_query_heads': [distance(x, y) for x, y in zip(early_att[layer], tape[layer])],
                'downstream_core_visit': {
                    visit: distance(early_att[visit], tape[visit]) for visit in range(layer + 1, 18)
                },
                'downstream_coda_visit': {
                    visit: distance(early_att[visit], tape[visit]) for visit in range(42, 48)
                },
                'readout': readout(logits[label], stock, early),
            })
    return {
        **receipt, 'stock_and_early_before_after_bitwise': True,
        'early_readout': readout(early, stock, early), 'probes': arms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    inputs = commands.add_parser('prepare')
    inputs.add_argument('corpus', type=Path)
    inputs.add_argument('suffix', type=Path)
    inputs.add_argument('output', type=Path)
    score = commands.add_parser('score')
    score.add_argument('output', type=Path, help='driver output parent with 4096/ and 8192/')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            prepare(args.corpus, args.suffix, args.output)
        else:
            reports = [score_one(args.output / str(length), length) for length in LENGTHS]
            print(json.dumps(reports, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
