"""Validate one guarded Polaris diagnostic capture and write a native-oracle schedule."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys


MARKER = 'POLARIS_VERIFY_TAPE '


def load_tasks(log):
    tasks = {}
    task = None
    with log.open() as f:
        for line_no, line in enumerate(f, 1):
            if not line.startswith(MARKER):
                continue
            row = json.loads(line[len(MARKER):])
            if row['schema'] != 1 or row['slot_id'] != 0:
                raise ValueError(f'line {line_no}: expected a schema-1, single-slot tape')
            if row['kind'] == 'prompt':
                task = row['task_id']
                if task in tasks:
                    raise ValueError(f'line {line_no}: duplicate prompt event')
                tasks[task] = []
            if task is None or row['task_id'] != task:
                raise ValueError(f'line {line_no}: missing prompt event or interleaved tasks')
            if row['outcome'] != 'commit':
                raise ValueError(f'line {line_no}: {row["outcome"]} cannot be flattened into a commit schedule; see raw tape')
            tasks[task].append((line_no, row))
    return tasks


def ids(values):
    if not isinstance(values, list) or not values or any(type(token) is not int or token < 0 for token in values):
        raise ValueError(f'expected non-negative token IDs, got {values}')
    return values


def make_case(receipt, events):
    prompt = ids(receipt['prompt'])
    timings = receipt['done']
    if timings['prompt_n'] != len(prompt) or timings['cache_n'] != 0:
        raise ValueError('prompt count differs or prompt was reused')
    if receipt['stop_type'] not in ('eos', 'limit', 'word'):
        raise ValueError('missing a terminal stop type')
    start_line, prefill = events[0]
    if (prefill['positions'] != [len(prompt) - 1] or prefill['input_ids'] != prompt[-1:] or
            prefill['kept'] != 1 or prefill['processed'] != 1 or len(ids(prefill['sampled_ids'])) != 1):
        raise ValueError(f'line {start_line}: prompt tail or first sampled token absent')

    output = prefill['sampled_ids'].copy()
    windows = []
    for window_index, (line_no, event) in enumerate(events[1:]):
        input_ids = ids(event['input_ids'])
        sampled = ids(event['sampled_ids'])
        width, kept, processed = len(input_ids), event['kept'], event['processed']
        if event['kind'] != ('serial' if width == 1 else 'verify'):
            raise ValueError(f'line {line_no}: kind disagrees with width')
        if not 1 <= processed <= kept == len(sampled) <= width or sampled[:-1] != input_ids[1:kept]:
            raise ValueError(f'line {line_no}: inconsistent accepted prefix or processed count')
        if processed != kept and window_index + 2 != len(events):
            raise ValueError(f'line {line_no}: early stop may only truncate the terminal window')
        offset = len(output) - 1
        pos = len(prompt) + offset
        if event['positions'] != list(range(pos, pos + width)) or input_ids[0] != output[-1]:
            raise ValueError(f'line {line_no}: noncontiguous input or wrong anchor')

        kept_inputs, suffix = input_ids[:kept], input_ids[kept:]
        emitted = sampled[:processed]
        windows.append(dict(
            round_index=window_index, log_line=line_no, position=pos, anchor_output_index=offset,
            width=width, kept=kept, anchor_id=input_ids[0], accepted_draft_ids=kept_inputs[1:],
            kept_input_ids=kept_inputs, speculative_suffix_ids=suffix, verifier_input_ids=input_ids,
            sampled_ids=sampled, emitted_ids=emitted,
            next_anchor_id=sampled[-1] if processed == kept else None,
            extra_kind='serial' if width == 1 else 'correction' if suffix else 'bonus',
        ))
        output.extend(emitted)

    offered = sum(w['width'] - 1 for w in windows)
    accepted = sum(w['kept'] - 1 for w in windows)
    if (offered != timings.get('draft_n', 0) or accepted != timings.get('draft_n_accepted', 0) or
            len(output) != timings['predicted_n']):
        raise ValueError('proposal, acceptance, or output totals disagree with the terminal receipt')

    # The donor omits chunks for incomplete UTF-8. Compare every SSE token at
    # the server-reported output index, rather than filling gaps from text.
    last_wire_end = 0
    wire_ids = []
    for end, wire in receipt['wire_rows']:
        start = end - len(ids(wire))
        if not last_wire_end <= start < end <= len(output) or output[start:end] != wire:
            raise ValueError('SSE token positions differ from the target tape')
        last_wire_end = end
        wire_ids.extend(wire)
    if not wire_ids or wire_ids != receipt['ids']:
        raise ValueError('SSE IDs differ from the runner receipt')

    kept_rows = sum(w['kept'] for w in windows)
    return dict(task_id=prefill['task_id'], prompt_ids=prompt, output_ids=output,
                stop_type=receipt['stop_type'], temperature=receipt['temperature'],
                width_counts=dict(sorted(Counter(w['width'] for w in windows).items())),
                verifier_rows=sum(w['width'] for w in windows), kept_rows=kept_rows,
                native_commit_schedule=kept_rows == len(output) - 1,
                rejected_suffix_rows=offered - accepted, unknown_suffix_rows=0,
                complete_windows=len(windows), sse_hidden_output_rows=len(output) - len(wire_ids),
                windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('cases', nargs='+', help='case names in the runner’s original request order')
    parser.add_argument('--output', type=Path, help='new schedule path; default stdout')
    args = parser.parse_args()
    tasks = load_tasks(args.run / 'engine.log')
    if len(tasks) != len(args.cases) or len(set(args.cases)) != len(args.cases):
        parser.error('specify each completed case in original task order; check engine.log for partial runs')
    cases = {}
    for key, events in zip(args.cases, tasks.values(), strict=True):
        try:
            cases[key] = make_case(json.loads((args.run / f'{key}.json').read_text()), events)
        except (KeyError, ValueError) as err:
            parser.error(f'{key}: {err}')
    schedule = dict(schema_version=2, receipt_dir=str(args.run.resolve()), cases=cases)
    if args.output is None:
        json.dump(schedule, sys.stdout, indent=2)
        print()
    else:
        with args.output.open('x') as out:
            json.dump(schedule, out, indent=2)
            out.write('\n')


if __name__ == '__main__':
    main()
