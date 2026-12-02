"""Capture installed worker arguments and replay the warm tool fixture privately."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
LABELS = {'bare': 'off', 'matched': 'matched', 'all': 'all', 'tool': 'tool'}


def capture(pid, output):
    proc = Path(f'/proc/{pid}')
    raw = (proc / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    argv = [os.fsdecode(value) for value in raw]
    if len(argv) < 2 or '--serve' not in argv or '--model' not in argv:
        raise ValueError('PID must identify the installed native worker')
    receipt = dict(exe=os.readlink(proc / 'exe'), cwd=os.readlink(proc / 'cwd'), args=argv[1:])
    with output.open('x') as file:
        json.dump(receipt, file, indent=2)
        file.write('\n')


def launch(config, captured, candidate, label, private_profile):
    args = list(captured['args'])
    if os.getenv('PROFILE_QUAL_EXPLICIT') == '1':
        # Stock Inkling resolves its implicit window to W1 without a drafter.
        # Override the CLI's *requested* draft=true/lookup=3 only in this distinct arm.
        args += ['--no-draft', '--lookup', '0']
    if '--kv-whole' in args or '--check-batch' in args:
        raise ValueError('capture lacks the production growing-KV profile')
    if '--expert-profile-save' in args:
        raise ValueError('use a private config without a live expert-profile output path')
    if '--expert-profile' in args:
        if args.count('--expert-profile') != 1 or private_profile is None:
            raise ValueError('an installed expert profile requires one private copy path')
        at = args.index('--expert-profile') + 1
        source = Path(captured['cwd']) / args[at]
        target = private_profile.resolve()
        if target.exists() or target == source.resolve():
            raise ValueError('the private expert profile must be a new file')
        if source.exists():
            with source.open('rb') as original, target.open('xb') as copy:
                shutil.copyfileobj(original, copy)
        args[at] = str(target)
    elf = Path(captured['exe']) if label == 'bare' else candidate.resolve()
    env = {key: value for key, value in os.environ.items() if not key.startswith('STRATA_')}
    env.update(config.get('env', {}))
    if 'STRATA_FREEZE_EXPERTS' in env:
        raise ValueError('worker configuration explicitly freezes expert placement')
    env['PROFILE_QUAL_MODE'] = LABELS[label]
    return [str(elf), *args], env, captured['cwd']


def grade(config, captured, candidate, label, output):
    cmd, env, cwd = launch(config, captured, candidate, label, output.with_suffix('.expert-profile'))
    # Keep the existing fixture, safe tool adapter, and token timing reader.
    # Supply the installed argv and explicit worker environment in place of its
    # fixed-8K frozen diagnostic launch.
    path = HERE / 'warm-qual.py'
    source = path.read_text()
    first = source.index('env={**os.environ,')
    last = source.index("(out/'argv.json')", first)
    source = source[:first] + source[last:]
    old = 'subprocess.Popen(cmd,stdin='
    if source.count(old) != 1:
        raise ValueError('warm qualifier launch source changed')
    source = source.replace(old, 'subprocess.Popen(cmd,cwd=worker_cwd,stdin=')
    sys.argv = [str(path), cmd[0], label, str(output)]
    exec(compile(source, str(path), 'exec'), dict(cmd=cmd, env=env, worker_cwd=cwd, __name__='__main__'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='operation', required=True)
    record = sub.add_parser('capture', help='read installed argv and cwd before stopping the service')
    record.add_argument('pid', type=int)
    record.add_argument('output', type=Path)
    for operation in ('grade', 'worker'):
        runner = sub.add_parser(operation, help='run the warm fixture' if operation == 'grade' else 'native stdio')
        runner.add_argument('config', type=Path, help='deployed worker config with its env map')
        runner.add_argument('capture', type=Path)
        runner.add_argument('candidate', type=Path)
        runner.add_argument('label', choices=LABELS)
        if operation == 'grade':
            runner.add_argument('output', type=Path)
        else:
            runner.add_argument('--private-profile', type=Path)
    args = ap.parse_args()
    os.umask(0o077)
    if args.operation == 'capture':
        capture(args.pid, args.output)
        return
    config = json.loads(args.config.read_text())
    captured = json.loads(args.capture.read_text())
    if args.operation == 'grade':
        grade(config, captured, args.candidate, args.label, args.output)
    else:
        cmd, env, cwd = launch(config, captured, args.candidate, args.label, args.private_profile)
        os.chdir(cwd)
        os.execve(cmd[0], cmd, env)


if __name__ == '__main__':
    main()
