"""Validate crossover.cpp against history-02 and score full-vocab KL in nats."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


CASES = range(3)
ROWS = (3, 12, 24, 36)  # row 0 is the prompt-final predictor
VOCAB = 200_058
F32 = np.dtype('<f4')
CODA = ('early', *(f'coda{mask}' for mask in range(1, 8)))
FACTORS = ('K', 'V', 'conv')
CONTROLLERS = ('LB_ZERO_BANKS', 'LB_NO_CONTROLLER')
CORE_PARTS = {-2: 'global', -1: 'SWA'}
CORE_LABELS = {
    side: {part: f'core{index}h{part}' for part in range(-2, 8)}
    for index, side in enumerate(('K', 'V'))
}
LABELS = (
    'stock', 'own', *CODA,
    *(label for parts in CORE_LABELS.values() for label in parts.values()),
    *(f'{knob}{depth}' for knob in CONTROLLERS for depth in (2, 3)),
)


def open_logits(path, shape):
    expected = int(np.prod(shape)) * F32.itemsize
    got = path.stat().st_size
    if got != expected:
        raise ValueError(f'{path}: expected shape {shape} ({expected} bytes), got {got} bytes')
    return np.memmap(path, mode='r', dtype=F32, shape=shape)


def require_bits(got, expected, context):
    diff = np.flatnonzero(got.view('<u4') != expected.view('<u4'))
    if diff.size:
        raise ValueError(f'{context}: {diff.size} FP32 words differ (first token {diff[0]})')


def log_probs(logits, context):
    if not np.isfinite(logits).all():
        raise ValueError(f'{context}: nonfinite logits')
    lp = logits.astype(np.float64)
    lp -= lp.max()
    return lp - np.log(np.exp(lp).sum())


def case_references(history, case):
    stock, paired = (history / arm / f'case{case}' for arm in ('stock', 'paired'))
    ids = np.loadtxt(stock.with_suffix('.ids'), dtype=np.int64, ndmin=1)
    paired_ids = np.loadtxt(paired.with_suffix('.ids'), dtype=np.int64, ndmin=1)
    if (ids.ndim != 1 or ids.size <= max(ROWS) or np.any((ids < 0) | (ids >= VOCAB))
            or not np.array_equal(ids, paired_ids)):
        raise ValueError(f'case {case}: invalid or different history-02 stock/paired ID trajectories')
    return (ids, open_logits(stock.with_suffix('.f32'), (ids.size, VOCAB)),
            open_logits(paired.with_suffix('.f32'), (ids.size, 3, VOCAB)))


def factorial(cells):
    effects = {}
    for order in range(1, 4):
        for factors in combinations(range(3), order):
            name = ':'.join(FACTORS[i] for i in factors)
            signs = [np.prod([1 if mask & (1 << i) else -1 for i in factors]) for mask in range(8)]
            effects[name] = {
                metric: float(sum(sign * cell[metric] for sign, cell in zip(signs, cells)) / 4)
                for metric in cells[0]
            }
    return effects


def analyze(cross, history):
    expected = {f'c{case}-r{row}-{label}.f32' for case in CASES for row in ROWS for label in LABELS}
    found = {path.name for path in cross.glob('*.f32')}
    if expected != found:
        missing, extra = sorted(expected - found), sorted(found - expected)
        raise ValueError(f'{cross}: expected {len(expected)} probe files; '
                         f'{len(missing)} missing {missing[:5]}, {len(extra)} unexpected {extra[:5]}')

    totals = {label: [0.0, 0.0, 0, 0] for label in LABELS}
    positions = []
    for case in CASES:
        ids, stock_ref, paired_ref = case_references(history, case)
        for row in ROWS:
            prefix = f'c{case}-r{row}'
            vectors = {label: open_logits(cross / f'{prefix}-{label}.f32', (VOCAB,)) for label in LABELS}
            require_bits(vectors['coda7'], vectors['own'], f'{prefix} coda7 vs own')
            require_bits(vectors['stock'], stock_ref[row], f'{prefix} stock vs history-02/stock')
            require_bits(vectors['stock'], paired_ref[row, 2], f'{prefix} stock vs history-02/paired pass 3')
            require_bits(vectors['early'], paired_ref[row, 0], f'{prefix} early vs history-02/paired pass 1')

            stock, early = (int(vectors[label].argmax()) for label in ('stock', 'early'))
            if stock != ids[row]:
                raise ValueError(f'{prefix}: stock top-1 {stock} != continuation ID {ids[row]}')
            positions.append(dict(case=case, row=row, input_id=int(ids[row - 1]), stock_top1=stock, early_top1=early))
            lp_stock, lp_early = (log_probs(vectors[label], f'{prefix}-{label}') for label in ('stock', 'early'))
            p_stock, p_early = np.exp(lp_stock), np.exp(lp_early)
            for label, vector in vectors.items():
                pred = int(vector.argmax())
                lp = log_probs(vector, f'{prefix}-{label}')
                total = totals[label]
                total[0] += max(0.0, float(np.sum(p_stock * (lp_stock - lp))))
                total[1] += max(0.0, float(np.sum(p_early * (lp_early - lp))))
                total[2] += int(pred != stock)
                total[3] += int(pred != early)

    count = len(positions)
    score = {
        label: dict(mean_kl_stock_nats=s[0] / count, mean_kl_early_nats=s[1] / count,
                    top1_changes_vs_stock=s[2], top1_changes_vs_early=s[3])
        for label, s in totals.items()
    }
    cells = [score[label] for label in CODA]
    return {
        'vocab': VOCAB,
        'positions': positions,
        'kl_direction': 'KL(reference || probe), arithmetic mean over positions',
        'bitwise_controls': {name: count for name in (
            'coda7_vs_own', 'stock_vs_history_stock', 'stock_vs_history_paired_pass3', 'early_vs_history_paired_pass1'
        )},
        'readouts': {label: score[label] for label in ('stock', 'early', 'own')},
        'coda_k_v_conv': {
            'cells': [dict(mask=mask, label=label, replaced=[f for i, f in enumerate(FACTORS) if mask & (1 << i)],
                           **cells[mask]) for mask, label in enumerate(CODA)],
            'effects_high_minus_low': factorial(cells),
        },
        'controllers_on_full_stock_readout': {
            knob: {depth: score[f'{knob}{depth}'] for depth in (2, 3)} for knob in CONTROLLERS
        },
        'core_kv_on_early_readout': {
            side: {
                'layer_class': {kind: score[parts[part]] for part, kind in CORE_PARTS.items()},
                'per_head_all_core_layers': {head: score[parts[head]] for head in range(8)},
            }
            for side, parts in CORE_LABELS.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cross', type=Path, help='directory of c*-r*-*.f32 probe outputs')
    parser.add_argument('history', type=Path, help='history-02 directory containing stock/ and paired/')
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.cross, args.history), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
