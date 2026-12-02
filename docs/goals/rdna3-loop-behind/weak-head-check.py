"""Check closed native spec-fast suites and summarize weak-head receipts."""

import argparse
import json
from pathlib import Path
import re


def load(directory):
    report = json.loads((directory / 'parity.json').read_text())
    return report['inputs'], report['max_new'], report['arms']


def signature(arm):
    return arm['placement'], [(t['tokens'], t['finish']) for t in arm['turns']]


def totals(directory, arm, *, packed, audit):
    turns = arm['turns']
    result = {key: sum(t['work'][key] for t in turns) for key in ('paid', 'w2', 'resume', 'accepted')}
    result.update(prompt_ms=sum(t['prompt_ms'] for t in turns), decode_ms=sum(t['decode_ms'] for t in turns))
    entries = re.findall(r'^WEAK_HEAD (.*)$', (directory / 'all.stderr').read_text(), re.M)
    if not packed:
        if entries:
            raise ValueError(f'unexpected packed work in {directory}')
        return result
    if len(entries) != len(turns):
        raise ValueError(f'missing weak-head turns in {directory}')
    receipts = []
    for text, turn in zip(entries, turns):
        fields = dict(item.split('=', 1) for item in text.split())
        r = {key: (float(value) if key.endswith('_ms') else int(value)) for key, value in fields.items()}
        if (r['audit'] != int(audit) or r['heads'] != turn['work']['paid'] or r['nonfinite'] or
                r['rejects'] != turn['offered'] - turn['accepted'] or r['top2_in'] > r['winner_in'] or
                max(r['winner_in'], r['canonical_in'], r['margin_flip']) > r['heads'] or
                (r['heads'] > 0) != (r['bytes'] > 0)):
            raise ValueError(f'inconsistent weak-head receipt in {directory}: {text}')
        receipts.append(r)
    if result['paid'] == 0:
        raise ValueError(f'no paid packed head ran in {directory}')
    if audit and sum(r['winner_in'] for r in receipts) == 0:
        raise ValueError('audit never included the full weak-head winner')
    result['packed_rows'] = [r['rows'] for r in receipts]
    result['peak_buffer_bytes'] = max(r['bytes'] for r in receipts)
    keys = ('winner_in', 'top2_in', 'margin_flip') if audit else ()
    for key in (*keys, 'canonical_in', 'rejects', 'select_ms', 'pack_ms', 'head_ms', 'free_ms'):
        result[key] = sum(r[key] for r in receipts)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('full', type=Path)
    p.add_argument('packed', type=Path)
    p.add_argument('audit', type=Path)
    a = p.parse_args()
    inputs, cap, first = load(a.full)
    target = signature(first['stock'])
    result = {}
    for label, directory in [('full', a.full), ('packed', a.packed), ('audit', a.audit)]:
        selected, requested, arms = load(directory)
        if (selected, requested) != (inputs, cap):
            raise ValueError('suites used different prompts or caps')
        if (arms['all']['mode'], arms['all']['margin']) != (first['all']['mode'], first['all']['margin']):
            raise ValueError('suites used different proposal policy or margin')
        if any(signature(arms[arm]) != target for arm in ('stock', 'all')):
            raise ValueError(f'canonical greedy IDs, finish or placement differ in {directory}')
        result[label] = totals(directory, arms['all'], packed=label != 'full', audit=label == 'audit')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
