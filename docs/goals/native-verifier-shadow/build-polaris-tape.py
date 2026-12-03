"""Build a private Polaris verifier trace overlay from the pinned lab build."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess


REVISION = '943f1de7d73fa5b165ed24d6e2c6f3d9591ea406'
CONTEXT = 'tools/server/server-context.cpp'
ARCHIVE = 'tools/server/libserver-context.a'
EXECUTABLES = ('bin/libllama-server-impl.so', 'bin/llama-server')


def run(args, cwd):
    subprocess.run(args, cwd=cwd, check=True)


def stdout(args, cwd):
    return subprocess.check_output(args, cwd=cwd, text=True)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def target_command(commands, flag, value):
    return next(cmd for cmd in commands if flag in cmd and cmd[cmd.index(flag) + 1] == value)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('retained_run', type=Path)
    ap.add_argument('overlay', type=Path, help='new directory on the same Btrfs filesystem')
    args = ap.parse_args()
    retained = args.retained_run.resolve()
    overlay = args.overlay.resolve()
    source, build = retained / 'polaris-lab', retained / 'lab-build'
    original = source / CONTEXT
    if stdout(['git', 'rev-parse', 'HEAD'], source).strip() != REVISION:
        ap.error('expected the pinned Polaris lab source revision')
    if overlay.is_relative_to(retained):
        ap.error('place the overlay outside the retained run')
    if not (retained / 'kit').is_dir():
        ap.error('missing retained draft-kit inputs')

    os.umask(0o077)
    overlay.mkdir()
    local_source = overlay / 'source'
    local_build = overlay / 'lab-build'
    cpp = local_source / CONTEXT
    cpp.parent.mkdir(parents=True)
    local_build.mkdir()
    (overlay / 'kit').symlink_to(retained / 'kit', target_is_directory=True)
    run(['cp', '-a', '--reflink=always', build / 'bin', local_build], overlay)
    run(['cp', '--reflink=always', original, cpp], overlay)
    patch = Path(__file__).with_name('polaris-verify-tape.patch').resolve()
    run(['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', patch], local_source)

    # Reuse the exact lab compile/link arguments and unchanged component objects.
    # Every output path is redirected to the overlay before running a command.
    ninja = stdout(['ninja', '-t', 'commands', 'llama-server'], build)
    commands = [shlex.split(part) for line in ninja.splitlines() for part in line.split(' && ')
                if f' -c {original}' in part or any(f' -o {path} ' in part for path in EXECUTABLES)]
    compile_cmd = target_command(commands, '-c', str(original))
    obj = local_build / 'server-context.cpp.o'
    compile_cmd[compile_cmd.index('-c') + 1] = str(cpp)
    compile_cmd[compile_cmd.index('-o') + 1] = str(obj)
    compile_cmd[compile_cmd.index('-MF') + 1] = str(obj) + '.d'
    run(compile_cmd, build)

    archive = local_build / 'libserver-context.a'
    run(['cp', '--reflink=always', build / ARCHIVE, archive], overlay)
    if stdout(['ar', 't', archive], overlay).splitlines().count(obj.name) != 1:
        raise ValueError(f'expected one {obj.name} member in {archive}')
    run(['ar', 'rs', archive, obj], overlay)

    # Write fresh files, leaving the copied originals available until link success.
    for path in EXECUTABLES:
        cmd = target_command(commands, '-o', path)
        output = local_build / path
        temporary = output.with_suffix(output.suffix + '.new')
        cmd[cmd.index('-o') + 1] = str(temporary)
        cmd[cmd.index(ARCHIVE)] = str(archive)
        cmd = [f'-Wl,-rpath,$ORIGIN' if arg.startswith('-Wl,-rpath,')
               else str(local_build / arg) if arg == EXECUTABLES[0]
               else arg for arg in cmd if not arg.startswith('-Wl,--dependency-file=')]
        run(cmd, build)
        temporary.replace(output)

    binary = local_build / EXECUTABLES[1]
    manifest = dict(upstream_revision=REVISION, patch_sha256=sha(patch), original_source_sha256=sha(original),
                    retained={path: sha(build / path) for path in EXECUTABLES},
                    diagnostic={path: sha(local_build / path) for path in EXECUTABLES})
    (overlay / 'build-receipt.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(binary)


if __name__ == '__main__':
    main()
