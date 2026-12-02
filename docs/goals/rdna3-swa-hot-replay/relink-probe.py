#!/usr/bin/env python3
"""Build a private C++ driver with the flags/objects of an existing strata-poly Release."""

import shlex
import subprocess
import sys
from pathlib import Path

build, source, output = (Path(s).resolve() for s in sys.argv[1:])
commands = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=build, text=True).splitlines()
obj = 'CMakeFiles/strata-poly.dir/src/poly/main.cpp.o'
compile_cmd, = [shlex.split(line) for line in commands if ' -c ' in line and f'-o {obj} ' in line]
link, = [line for line in commands if ' -o strata-poly ' in line]
main = Path(compile_cmd[compile_cmd.index('-c') + 1])
target = output.with_suffix('.o')
compile_cmd[compile_cmd.index('-c') + 1] = str(source)
compile_cmd[compile_cmd.index('-o') + 1] = str(target)
compile_cmd[compile_cmd.index('-MT') + 1] = str(target)
compile_cmd[compile_cmd.index('-MF') + 1] = f'{target}.d'
compile_cmd += ['-I', str(main.parent)]
subprocess.run(compile_cmd, cwd=build, check=True)
link = link.replace(f' {obj} ', f' {shlex.quote(str(target))} ', 1)
link = link.replace(' -o strata-poly ', f' -o {shlex.quote(str(output))} ', 1)
link = link.replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d', f'--dependency-file={shlex.quote(str(output))}.d')
subprocess.run(link, cwd=build, shell=True, check=True)
