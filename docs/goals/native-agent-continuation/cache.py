#!/usr/bin/env python3
"""Replay the Phoenix D2 short switch tape inside the caller's GPU guard.

PHX_ARGV is the live native worker argv as JSON (including the executable).
Set PHX_FORCE_TAPE=1 in every arm to select exact-input replay even when an
arm's autonomous replay happens to reproduce the archived committed rows.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time


WINDOW = {4: (923, 60, 896), 5: (510, 49, 457), 6: (576, 10, 510), 7: (1012, 38, 983)}
SAMPLING = 'temperature=0 top_k=0 top_p=1 min_p=0 seed=17'
MIN_FLAG = '--conversation-cache-min-tokens'
PARK = re.compile(r'conversation cache: (parked|restored|skipped) (\d+) tokens in ([\d.]+) ms; '
                  r'parked=(\d+) bytes=(\d+) evictions=(\d+)')


def csv(ids):
    return ','.join(map(str, ids))


def digest(ids):
    return hashlib.sha256(csv(ids).encode('ascii')).hexdigest()


def common(left, right):
    for pos, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return pos
    return min(len(left), len(right))


def first_difference(expected, actual):
    pos = common(expected, actual)
    if pos == len(expected) == len(actual):
        return None
    return {'at_1based': pos + 1, 'capture': expected[pos] if pos < len(expected) else None,
            'replay': actual[pos] if pos < len(actual) else None}


def read_capture(path):
    lines = path.read_text().splitlines()
    tape = {}
    for index, (n, visible, turn) in WINDOW.items():
        row = json.loads(lines[index])
        prompt, emitted = row['prompt'], row['emitted']
        marks = row['marks'].split()
        if ((len(prompt), len(emitted)) != (n, visible) or f'turn_at={turn}' not in marks
                or not all(type(token) is int and token >= 0 for token in prompt + emitted)
                or not all(re.fullmatch(r'(?:turn_at|sys_at|pin|public_end)=\d+', mark) for mark in marks)):
            raise ValueError(f'capture row {index} is not the expected short-switch fixture')
        done = row['done']
        produced = done['generated']
        if done['prompt_tokens'] != n or produced < visible or (index != 7 and produced > visible + 1):
            raise ValueError(f'capture row {index}: DONE does not account for the visible tokens and committed rows')
        # A STOP drain may hide the final T from the capture. In W1 the final T is never fed,
        # so DONE.generated - 1 is the exact number of captured output IDs to commit.
        committed = prompt + emitted[:produced - 1] if produced <= visible + 1 else None
        tape[index] = dict(prompt=prompt, emitted=emitted, marks=marks, done=done, committed=committed)
    a_tip, returned = tape[4]['committed'], tape[7]['prompt']
    if len(a_tip) != 982 or returned[:982] != a_tip:
        raise ValueError('capture does not contain the expected 982 committed A rows in the return prompt')
    return tape


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def private_argv(argv, out, minimum):
    args = iter(argv[1:])
    cmd = [argv[0]]
    for arg in args:
        if arg == MIN_FLAG:
            next(args)
        elif arg == '--expert-profile':
            # The native worker writes to this path after startup, during serving and at exit.
            source = Path(next(args))
            profile = out / 'expert-profile'
            if source.exists():
                shutil.copyfile(source, profile)
            cmd.extend((arg, str(profile)))
        else:
            cmd.append(arg)
    return cmd + [MIN_FLAG, str(minimum)]


def selected_values(path, names):
    result = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(':')
        if key in names:
            result[key] = int(value.split()[0])
    return result


def memory(pid):
    root = Path('/proc') / str(pid)
    data = dict(t=time.monotonic(),
                host_kib=selected_values(Path('/proc/meminfo'), {'MemAvailable', 'SwapFree', 'Dirty', 'Writeback'}),
                worker_kib=selected_values(root / 'status', {'VmRSS', 'RssAnon', 'RssFile', 'VmSwap'}),
                io_bytes=selected_values(root / 'io', {'read_bytes', 'write_bytes'}))
    drm = {}
    for fd in (root / 'fdinfo').iterdir():
        try:
            fields = dict(line.split(':', 1) for line in fd.read_text().splitlines() if ':' in line)
        except FileNotFoundError:
            continue
        if fields.get('drm-driver', '').strip() == 'amdgpu' and 'drm-client-id' in fields:
            key = (fields.get('drm-pdev', '').strip(), fields['drm-client-id'].strip())
            drm[key] = {k: v.strip() for k, v in fields.items() if k.startswith(('drm-resident-', 'drm-memory-'))}
    data['amdgpu_fdinfo'] = list(drm.values())
    return data


class Wire:
    def __init__(self, process, log, stderr):
        self.process, self.log, self.stderr = process, log, stderr

    def send(self, command):
        self.log.write(f'> {command}\n')
        self.process.stdin.write(command + '\n')
        self.process.stdin.flush()

    def until(self, stop, start):
        records = []
        for line in self.process.stdout:
            ms = (time.monotonic() - start) * 1000
            self.log.write(f'< {line}')
            fields = line.split()
            if not fields:
                continue
            tag = fields[0]
            if tag in {'ERR', 'SERR', 'FATAL'}:
                raise RuntimeError(f'worker returned {tag}; see wire.log and stderr.log')
            if tag == stop:
                return fields, ms, records
            records.append((ms, fields))
        raise RuntimeError(f'worker exited before {stop}; see wire.log and stderr.log')

    def generate(self, prompt, marks, limit):
        offset = self.stderr.stat().st_size
        start = time.monotonic()
        self.send(f'GEN {limit} {SAMPLING} ' + ' '.join([*marks, csv(prompt)]))
        done, wall, records = self.until('DONE', start)
        tokens = [(ms, int(fields[1])) for ms, fields in records if fields[0] == 'T']
        emitted = [token for _, token in tokens]
        resume, = [int(fields[1]) for _, fields in records if fields[0] == 'RESUME']
        if (len(done) < 15 or len(emitted) != int(done[1]) or len(prompt) != int(done[2])
                or done[5] not in {'stop', 'length'} or not emitted
                or resume != int(done[8]) or resume + int(done[14]) != len(prompt)):
            raise RuntimeError(f'incomplete native text request: {done}')
        with self.stderr.open('rb') as stream:
            stream.seek(offset)
            stderr = stream.read().decode(errors='replace')
        parking = [dict(action=action, tokens=int(n), ms=float(ms), parked=int(count), bytes=int(size),
                        evictions=int(evictions)) for action, n, ms, count, size, evictions in PARK.findall(stderr)]
        return dict(prompt_rows=len(prompt), prompt_sha256=digest(prompt), marks=marks, greedy_ids=emitted,
                    greedy_sha256=digest(emitted), committed_sha256=digest(prompt + emitted[:-1]),
                    committed_rows=len(prompt) + len(emitted) - 1, done=' '.join(done), finish=done[5],
                    reused=resume, fresh=int(done[14]), prefill_ms=float(done[3]), decode_ms=float(done[4]),
                    ttft_ms=tokens[0][0], wall_ms=wall, parking=parking, memory_after=memory(self.process.pid))

    def save(self, path, committed):
        start = time.monotonic()
        self.send(f'SAVE {path}')
        saved, wall, records = self.until('SAVED', start)
        pos, size = int(saved[1]), int(saved[2])
        if pos != committed or size != path.stat().st_size:
            raise RuntimeError(f'SAVE accounting mismatch: {saved}')
        return dict(rows=pos, bytes=size, engine_ms=float(saved[3]), wall_ms=wall,
                    wire=[{'ms': ms, 'record': ' '.join(fields)} for ms, fields in records],
                    saved=' '.join(saved))


def replay(wire, tape, order, force, result):
    requests = result['requests']
    start = time.monotonic()
    wall = {}
    for index in order:
        row = tape[index]
        prior = index != 7
        if force and prior:
            # Install the original marks at their original prompt, then feed exactly the
            # archived committed extension as a prompt. GEN 1 never commits its own pick.
            # This adds one synthetic prompt-end mark and uses prefill, not native W1 decode.
            seed = wire.generate(row['prompt'], row['marks'], 1)
            committed = wire.generate(row['committed'], [], 1)
            if committed['reused'] != len(row['prompt']):
                raise RuntimeError(f'row {index}: teacher-forced append did not resume its original prompt')
            if committed['committed_sha256'] != digest(row['committed']):
                raise RuntimeError(f'row {index}: teacher-forced tip does not match the capture')
            requests[str(index)] = dict(seed=seed, forced_tip=committed, committed_input_matches_capture=True)
            wall[index] = seed['wall_ms'] + committed['wall_ms']
            continue
        actual = wire.generate(row['prompt'], row['marks'], row['done']['generated'])
        visible = row['emitted']
        hidden = row['done']['generated'] - len(visible)
        actual.update(capture_hidden_outputs=hidden,
                      output_first_difference_from_capture=first_difference(
                          visible, actual['greedy_ids'][:len(visible)] if hidden else actual['greedy_ids']))
        if row['committed'] is not None:
            actual['committed_input_matches_capture'] = actual['committed_sha256'] == digest(row['committed'])
        wall[index] = actual['wall_ms']
        requests[str(index)] = actual
    result['cycle_ms'] = (time.monotonic() - start) * 1000
    result['switch_and_return_wire_ms'] = sum(wall[i] for i in order[1:])
    result['antecedent_commits_match_capture'] = all(requests[str(i)]['committed_input_matches_capture']
                                                    for i in order[:-1])


def run(argv, out, minimum, tape, order, force, select_if_exact):
    out.mkdir()
    spill = out / 'spill'
    spill.mkdir()
    cmd = private_argv(argv, out, minimum)
    env = dict(os.environ, TMPDIR=str(spill))
    env.pop('STRATA_API_KEY', None)
    if env.get('STRATA_DRAFT_LOG'):
        env['STRATA_DRAFT_LOG'] = str(out / 'draft.log')
    write_json(out / 'argv.json', cmd)
    result = dict(mode='teacher-forced' if force else 'native-greedy', requests={})
    stderr = out / 'stderr.log'
    with stderr.open('w') as err, (out / 'wire.log').open('w', buffering=1) as log, \
            (out / 'memory.jsonl').open('w') as samples:
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                   env=env, text=True, bufsize=1)
        wire = Wire(process, log, stderr)
        stop = threading.Event()

        def sample():
            while not stop.wait(0.1):
                try:
                    sample_row = memory(process.pid)
                except FileNotFoundError:
                    return
                print(json.dumps(sample_row), file=samples)

        poller = threading.Thread(target=sample)
        try:
            _, _, records = wire.until('READY', time.monotonic())
            result['startup'] = [' '.join(fields) for _, fields in records]
            with Path(f'/proc/{process.pid}/exe').open('rb') as binary:
                result['binary_sha256'] = hashlib.file_digest(binary, 'sha256').hexdigest()
            result['memory_before'] = memory(process.pid)
            poller.start()
            replay(wire, tape, order, force, result)
            stop.set()
            poller.join()
            result['memory_after'] = memory(process.pid)
            result['cycle_write_bytes'] = (result['memory_after']['io_bytes']['write_bytes']
                                           - result['memory_before']['io_bytes']['write_bytes'])
            selected = force or (select_if_exact and result['antecedent_commits_match_capture'])
            if selected and 'INFO disk_sessions=1' in result['startup']:
                # SAVE is a separate wire/publication check. Its I/O is outside the replay.
                result['disk_save'] = wire.save(out / 'return.sve', result['requests']['7']['committed_rows'])
            wire.send('QUIT')
            process.stdin.close()
            if process.wait(timeout=45) != 0:
                raise RuntimeError('worker failed to exit cleanly')
        finally:
            stop.set()
            if poller.ident is not None:
                poller.join()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdin.close()
            process.stdout.close()
            write_json(out / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('minimum', type=int, metavar='MIN')
    parser.add_argument('--no-switch', action='store_true', help='use just capture rows 4 and 7')
    args = parser.parse_args()
    try:
        argv = json.loads(os.environ.get('PHX_ARGV', 'null'))
    except json.JSONDecodeError:
        parser.error('PHX_ARGV must be a JSON string array for the native worker')
    if (not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv)
            or '--serve' not in argv[1:] or any(arg.split('=', 1)[0] == '--api-key' for arg in argv[1:])):
        parser.error('PHX_ARGV must contain the native worker executable and --serve, without HTTP credentials')
    if args.minimum < 0:
        parser.error('MIN must be nonnegative')

    tape = read_capture(args.capture)
    order = [4, 7] if args.no_switch else list(WINDOW)
    os.umask(0o077)
    out = args.out.resolve()
    out.mkdir()
    force = os.environ.get('PHX_FORCE_TAPE') == '1'
    natural = run(argv, out / 'native', args.minimum, tape, order, force=False, select_if_exact=not force)
    selected = 'native'
    if force or not natural['antecedent_commits_match_capture']:
        run(argv, out / 'forced', args.minimum, tape, order, force=True, select_if_exact=False)
        selected = 'forced'
    capture = {}
    for i in order:
        row = tape[i]
        receipt = dict(prompt_sha256=digest(row['prompt']), emitted_sha256=digest(row['emitted']),
                       marks=row['marks'], done=row['done'])
        if row['committed'] is not None:
            receipt.update(committed_sha256=digest(row['committed']), committed_rows=len(row['committed']))
        capture[i] = receipt
    write_json(out / 'result.json', dict(minimum=args.minimum, order=order, selected=selected, capture=capture))
    print(f'{out / "result.json"}: selected {selected}/result.json')


if __name__ == '__main__':
    main()
