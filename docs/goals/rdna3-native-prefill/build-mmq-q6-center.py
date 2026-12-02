#!/usr/bin/env python3
"""Replace saturating byte subtraction in the pinned Q6_K WMMA instance only."""

from pathlib import Path
import shlex
import subprocess
import sys


def main():
    out, build, dep = (Path(p).resolve() for p in sys.argv[1:])
    dep = dep / 'ggml/src/ggml-cuda'
    name = 'mmq-instance-q6_k.cu'
    for header in ('mmq.cuh', 'mmq-vec-dot.cuh'):
        (out / header).write_bytes((dep / header).read_bytes())
    kernel = (dep / 'mmq-load-tiles.cuh').read_text()
    start = kernel.index('void ggml_cuda_mmq_load_tiles_q6_K(')
    stop = kernel.index('// ----', start)
    loader = kernel[start:stop]
    for i in range(2):
        original = f'__vsubss4(ql{i} | qh{i}, 0x20202020)'
        assert loader.count(original) == 2, original
        # Each OR-ed byte is in [0,63]. Adding 96 gives [96,159] with no carry.
        # Flipping bit 7 then represents signed q-32, without byte saturation.
        loader = loader.replace(original, f'((uint32_t(ql{i} | qh{i}) + 0x60606060u) ^ 0x80808080u)', 1)
    (out / 'mmq-load-tiles.cuh').write_text(kernel[:start] + loader + kernel[stop:])

    f = out / name
    f.write_text((dep / 'template-instances' / name).read_text().replace('"../mmq.cuh"', '"mmq.cuh"'))
    obj = out / (name + '.o')
    commands = subprocess.check_output(['ninja', '-C', str(build), '-t', 'commands', 'strata-poly'],
                                       text=True).splitlines()
    c = shlex.split(next(x for x in commands if ' -c ' in x and x.endswith('/' + name)))
    c = c[:c.index('-MD')] + ['-o', str(obj), '-x', 'hip', '-c', str(f)]
    print(shlex.join(c), flush=True)
    subprocess.run(c, cwd=build, check=True)
    link = next(x for x in commands if ' -o strata-poly ' in x)
    stock = ' libstrata_poly_mmq.a '
    assert link.count(stock) == 1
    link = link.replace(stock, ' ' + shlex.quote(str(obj)) + stock)
    link = link.replace(' -o strata-poly ', ' -o ' + shlex.quote(str(out/'poly')) + ' ')
    print(link, flush=True)
    subprocess.run(link, cwd=build, shell=True, check=True)


if __name__ == '__main__':
    main()
