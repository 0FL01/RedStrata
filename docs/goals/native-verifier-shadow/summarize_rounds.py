"""Join guarded native round receipts to exact Polaris schedules and observed draft spans."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


RELEASE = re.compile(r'\btask (\d+) \| stop processing:')
DRAFT = re.compile(r'window timing, answer: (\d+) passes, batch ([\d.]+), got ([\d.]+); ms pre [\d.]+ draft ([\d.]+)')


def load(path):
    return json.loads(path.read_text())


def read_donor(schedules):
    cases = {}
    for path in schedules:
        tape = load(path)
        if tape['schema_version'] != 2:
            raise ValueError(f'{path}: need an exact schema-2 tape')
        timings = {}
        task = None
        for line in (path.parent / 'engine.log').read_text().splitlines():
            if match := RELEASE.search(line):
                task = int(match[1])
            if match := DRAFT.search(line):
                if task is None or task in timings:
                    raise ValueError(f'{path}: ambiguous answer timing')
                timings[task] = (int(match[1]), *map(float, match.groups()[1:]))
        for name, case in tape['cases'].items():
            if name in cases or not case['native_commit_schedule'] or case['unknown_suffix_rows']:
                raise ValueError(f'{path}: duplicate or incomplete native case {name}')
            spec = [row for row in case['windows'] if row['width'] > 1]
            passes, width, kept, draft_ms = timings[case['task_id']]
            if (passes != len(spec) or abs(width - sum(w['width'] for w in spec) / passes) > .0051 or
                    abs(kept - sum(w['kept'] for w in spec) / passes) > .0051):
                raise ValueError(f'{path}: answer timing counts disagree for {name}')
            grading = load(path.parent / f'{name}.json').get('correct')
            cases[name] = case | dict(donor_draft_ms=passes * draft_ms, donor_graded_correct=grading)
    return cases


def read_native(path, cases):
    request = load(path / 'request.json')
    name = request['case']
    tape = cases[name]
    result = load(path / 'result.json')
    wanted = [(row['width'], row['kept'], *row['verifier_input_ids']) for row in tape['windows']]
    actual = [tuple(map(int, line.split())) for line in (path / 'windows.txt').read_text().splitlines()]
    if wanted != actual or list(map(int, request['wire'].rsplit(' ', 1)[1].split(','))) != tape['prompt_ids']:
        raise ValueError(f'{path}: native input differs from actual donor prompt or verifier IDs')
    wire = (path / 'wire.log').read_text().splitlines()
    emitted = [int(line.split()[1]) for line in wire if line.startswith('T ')]
    if emitted != tape['output_ids']:
        raise ValueError(f'{path}: forced emissions do not reproduce the tape')

    log = (path / 'engine.log').read_text()
    costs = [line.split()[1:] for line in log.splitlines() if line.startswith('LAB_COST ')]
    picks = [(int(pos), int(token)) for pos, token in
             re.findall(r'^LAB_PICK (\d+) (\d+)$', log, re.M)]
    n = len(emitted) - 1
    if [pos for pos, _ in picks] != list(range(1, n + 1)) or [token for _, token in picks] != result['picks']:
        raise ValueError(f'{path}: missing or disagreeing native argmax rows')
    serial = request['mode'] == 'serial'
    paid = n if serial else sum(row['width'] for row in tape['windows'])
    if result['steps'] != n or result['paid_rows'] != paid or len(costs) != len(wanted):
        raise ValueError(f'{path}: native round count or paid-row total differs')
    widths = defaultdict(lambda: dict(rounds=0, paid_rows=0, kept_rows=0, target_ms=0., commit_ms=0.))
    round_ms = []
    for fields, row in zip(costs, tape['windows'], strict=True):
        width, kept = row['width'], row['kept']
        if list(map(int, fields[:3])) != [row['anchor_output_index'], width, kept]:
            raise ValueError(f'{path}: LAB_COST widths, positions or keeps differ from tape')
        target, commit = map(float, fields[3:5])
        round_ms.append(target + commit)
        group = widths[width]
        group['rounds'] += 1
        group['paid_rows'] += kept if serial else width
        group['kept_rows'] += kept
        group['target_ms'] += target
        group['commit_ms'] += commit

    scored = 'mean_nll' in result
    native_ms = result['decode_ms']
    draft = tape['donor_draft_ms']
    slots = re.search(r'loaded in [\d.]+ s; (\d+) of \d+ routed experts in VRAM', log)
    swa = re.search(r'COMPACT_SWA=1: \d+ -> (\d+) rows', log)
    summary = dict(receipt=path.name, binary=Path(request['cmd'][0]).name, mode=request['mode'], cap_mib=request['cap'],
                   initial_slots=int(slots[1]) if slots else None, swa_ring_rows=int(swa[1]) if swa else None,
                   cold_skip_disabled='COLD_SKIP is off:' in log, tier_enabled='LAB_TIER ' in log,
                   skips_all_paid_rows=result.get('skips'), published_swaps=result.get('swaps'),
                   kept_rows=n, paid_rows=paid, widths=dict(sorted(widths.items())),
                   native_decode_ms=None if scored else native_ms,
                   native_ids_per_s=None if scored else 1000 * n / native_ms,
                   native_plus_donor_draft_ms=None if scored or serial else native_ms + draft,
                   native_plus_donor_draft_ids_per_s=None if scored or serial else 1000 * n / (native_ms + draft))
    return name, (summary, result['picks'], None if scored else round_ms)


def parity(left, right):
    different = [pos for pos, (a, b) in enumerate(zip(left, right, strict=True), 2) if a != b]
    return dict(scored_rows=len(left), different=len(different), first_output_id_1based=next(iter(different), None))


def greedy_window_check(windows, picks):
    counts = dict(speculative_rounds=0, would_reject_before_donor_keep=0,
                  first_donor_rejection_matches_native_pick=0, different_extra_pick_after_same_keep=0)
    for row in windows:
        if row['width'] == 1:
            continue
        counts['speculative_rounds'] += 1
        start, kept = row['anchor_output_index'], row['kept']
        rows = picks[start:start + kept]
        if rows[:-1] != row['accepted_draft_ids']:
            counts['would_reject_before_donor_keep'] += 1
        elif row['speculative_suffix_ids'] and rows[-1] == row['speculative_suffix_ids'][0]:
            counts['first_donor_rejection_matches_native_pick'] += 1
        elif rows[-1] != row['next_anchor_id']:
            counts['different_extra_pick_after_same_keep'] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('native_root', type=Path)
    ap.add_argument('schedules', type=Path, nargs='+')
    ap.add_argument('--arm', action='append', metavar='LABEL=GLOB', required=True)
    ap.add_argument('--baseline', required=True, help='label of the primary native serial arm')
    args = ap.parse_args()
    cases = read_donor(args.schedules)
    arms = {}
    for spec in args.arm:
        arm, glob = spec.split('=', 1)
        if arm in arms:
            raise ValueError(f'duplicate arm {arm}')
        rows = arms[arm] = {}
        for path in sorted(args.native_root.glob(glob)):
            stopped = args.native_root / ('g-' + path.name) / 'stop-reasons.json'
            if not (path / 'result.json').is_file() or not stopped.is_file() or load(stopped):
                continue  # in flight, incomplete or stopped by the hardware guard
            case, row = read_native(path, cases)
            if case in rows:
                raise ValueError(f'{arm}: multiple receipts for {case}; give repeats distinct arm labels')
            rows[case] = row

    base = arms[args.baseline]
    report = {}
    for arm, rows in arms.items():
        per_case = {}
        for case, (row, picks, timing) in rows.items():
            if cases[case]['temperature'] == 0:
                row['argmax_vs_greedy_donor'] = parity(picks, cases[case]['output_ids'][1:])
                row['forced_history_greedy_window_check'] = greedy_window_check(cases[case]['windows'], picks)
            if case in base:
                ref, ref_picks, ref_timing = base[case]
                if ref['mode'] != 'serial':
                    raise ValueError('baseline must be a serial arm')
                row['argmax_vs_native_serial'] = parity(picks, ref_picks)
                if timing is not None and ref_timing is not None and row['mode'] != 'serial':
                    # Hindsight selects on the measured costs of both arms; serial fallback
                    # and speculation did not run under a single evolving placement.
                    draft = cases[case]['donor_draft_ms']
                    row['hindsight_after_draft_round_ms'] = draft + sum(map(min, zip(timing, ref_timing, strict=True)))
            per_case[case] = row
        comparisons = [row['argmax_vs_native_serial'] for row in per_case.values() if 'argmax_vs_native_serial' in row]
        report[arm] = dict(cases=len(rows), argmax_pairs=len(comparisons),
                           paired_cases_with_all_picks_equal=sum(x['different'] == 0 for x in comparisons),
                           native_task_grades=0, per_case=per_case)

    donors = {name: {key: case[key] for key in ('temperature', 'kept_rows', 'verifier_rows', 'rejected_suffix_rows',
                                                'width_counts', 'donor_draft_ms', 'donor_graded_correct')}
              for name, case in cases.items()}
    print(json.dumps(dict(baseline=args.baseline, donor_cases=donors, arms=report), indent=2))


if __name__ == '__main__':
    main()
