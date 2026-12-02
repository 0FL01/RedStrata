"""Compile/link the leaf using an existing gfx11 Ninja build; do not run it."""

import argparse
import shlex
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path, help='already built HIP strata-poly Ninja directory')
    parser.add_argument('output', type=Path, help='new private build directory')
    args = parser.parse_args()
    build, output = args.build.resolve(), args.output.resolve()
    original = 'CMakeFiles/strata-poly.dir/src/poly/main.cpp.o'
    commands = subprocess.check_output(
        ['ninja', '-t', 'commands', 'strata-poly'], cwd=build, text=True
    ).splitlines()
    link, = (line for line in commands if ' -o strata-poly ' in line)
    compile_cmd, = (shlex.split(line) for line in commands if ' -c ' in line and f'-o {original} ' in line)
    if not any(flag.startswith('-DSTRATA_USE_HIP') for flag in compile_cmd):
        parser.error('expected a HIP build of strata-poly')
    if link.count(f' {original} ') != 1:
        parser.error('could not identify the main object in the strata-poly link command')

    output.mkdir()
    obj = output / 'leaf.o'
    source = Path(__file__).resolve().with_name('leaf.cpp')
    for flag, value in (('-c', source), ('-o', obj), ('-MT', obj), ('-MF', output / 'leaf.d')):
        compile_cmd[compile_cmd.index(flag) + 1] = str(value)
    subprocess.run(compile_cmd, cwd=build, check=True)
    link = link.replace(f' {original} ', f' {shlex.quote(str(obj))} ')
    link = link.replace(' -o strata-poly ', f' -o {shlex.quote(str(output / "leaf"))} ')
    link = link.replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d',
                        f'--dependency-file={shlex.quote(str(output / "leaf-link.d"))}')
    subprocess.run(link, cwd=build, shell=True, check=True)


if __name__ == '__main__':
    main()
