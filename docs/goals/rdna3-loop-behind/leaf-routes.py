"""Extract real W2/W3 diagonal routed slots from paired.cpp stderr (CPU only)."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


CORE_LAYERS = range(6, 18)
TOP_K = 8
WIDTHS = (2, 3)


def read_routes(lines):
    cases = {}
    case = None
    for line_no, line in enumerate(lines, 1):
        fields = line.split()
        if not fields or fields[0] not in ('CASE', 'ROUTE'):
            continue
        try:
            values = tuple(map(int, fields[1:]))
            if fields[0] == 'CASE':
                case, = values
                if case < 0 or case in cases:
                    raise ValueError('negative or duplicate CASE')
                cases[case] = {}
                continue
            if case is None:
                raise ValueError('ROUTE before CASE')
            pos, visit, *ids = values
            if pos < 0 or not 0 <= visit < 48:
                raise ValueError('invalid position or visit')
            if len(ids) != TOP_K or len(set(ids)) != TOP_K or min(ids) < 0:
                raise ValueError(f'expected {TOP_K} distinct nonnegative expert IDs')
            if (pos, visit) in cases[case]:
                raise ValueError(f'duplicate route for CASE {case}, pos {pos}, visit {visit}')
            cases[case][pos, visit] = tuple(ids)
        except ValueError as exc:
            raise ValueError(f'line {line_no}: {exc}') from exc
    if not cases:
        raise ValueError('no CASE markers')
    return cases


def spread(rows, limit):
    if not limit or len(rows) <= limit:
        return rows
    if limit == 1:
        return [rows[len(rows) // 2]]
    return [rows[i * (len(rows) - 1) // (limit - 1)] for i in range(limit)]


def extract(cases, limit):
    tape = []
    coverage = []
    for case, routes in cases.items():
        positions = sorted({pos for pos, _ in routes})
        start, stop = (positions[0], positions[-1] + 1) if positions else (0, 0)
        report = {
            'case': case,
            'observed_span': [start, stop] if positions else None,
            'positions_with_routes': len(positions),
            'observed_core_routes_by_pass': [
                sum(6 + 12 * depth <= visit < 18 + 12 * depth for _, visit in routes)
                for depth in range(3)
            ],
            'widths': {},
        }
        for width in WIDTHS:
            available_multiplicity = Counter()
            written_multiplicity = Counter()
            per_layer = []
            for layer in CORE_LAYERS:
                complete = []
                for anchor in positions[width - 1:]:
                    # The engine's diagonal runs older positions before the new row.
                    rows = [routes.get((anchor - age, layer + 12 * age)) for age in reversed(range(width))]
                    if all(row is not None for row in rows):
                        ids = tuple(expert for row in rows for expert in row)
                        complete.append((anchor, ids))
                        available_multiplicity[max(Counter(ids).values())] += 1
                selected = spread(complete, limit)
                for anchor, ids in selected:
                    tape.append((case, anchor, layer, width, *ids))
                    written_multiplicity[max(Counter(ids).values())] += 1
                per_layer.append({'layer': layer, 'complete': len(complete), 'written': len(selected)})
            opportunities = max(0, stop - start - width + 1) * len(CORE_LAYERS)
            report['widths'][width] = {
                'windows_in_observed_span': opportunities,
                'missing_windows': opportunities - sum(available_multiplicity.values()),
                'complete_by_max_multiplicity': dict(sorted(available_multiplicity.items())),
                'written_by_max_multiplicity': dict(sorted(written_multiplicity.items())),
                'layers': per_layer,
            }
        coverage.append(report)
    return tape, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path, help='paired.cpp stderr, including CASE markers')
    parser.add_argument('output', type=Path, help='new replay tape')
    parser.add_argument('--max-per-layer', type=int, default=8,
                        help='evenly spaced complete windows per case/layer/width; 0 writes all')
    args = parser.parse_args()
    if args.max_per_layer < 0:
        parser.error('--max-per-layer cannot be negative')
    try:
        with args.trace.open() as trace:
            tape, coverage = extract(read_routes(trace), args.max_per_layer)
        print(json.dumps(coverage, indent=2), file=sys.stderr)
        if not tape:
            raise ValueError('no complete W2 or W3 diagonal windows')
        with args.output.open('x') as out:
            print('# case anchor physical_layer width expert_ids_by_row_oldest_first', file=out)
            for row in tape:
                print(*row, file=out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
