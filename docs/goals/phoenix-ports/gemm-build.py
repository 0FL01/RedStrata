#!/usr/bin/env python3
"""Relink one private Phoenix worker from the qualified build's kernels.cu."""

import argparse
import shlex
import subprocess
from pathlib import Path


SHAPES = '''bool eligible(int n_in, int n_out, int rows) {
    return rows >= 512 && ((n_in == 2304 && (n_out == 24 || n_out == 32 || n_out == 64)) ||
                           (n_in == 4608 && n_out == 64));
}

bool phoenix() {
    // The pilot runs on the single GPU of the Phoenix worker.
    static const bool result = [] {
        int device = 0;
        cudaDeviceProp prop{};
        auto error = cudaGetDevice(&device);
        if (error == cudaSuccess) error = cudaGetDeviceProperties(&prop, device);
        if (error != cudaSuccess)
            throw std::runtime_error(std::string("Phoenix GEMM device: ") + cudaGetErrorString(error));
        return kernels::gfx_arch_is(prop.gcnArchName, "gfx1103");
    }();
    return result;
}

'''


AB = '''        static const std::string mode = [] {
            const char* value = std::getenv("PHOENIX_GEMM_2X2");
            return std::string(value ? value : "off");
        }();
        const bool selected = mode == "all" || (mode == "sink" && n_in == 2304 && n_out == 24) ||
                              (mode == "kv" && n_in == 2304 && n_out == 32) ||
                              (mode == "control" && n_in == 4608 && n_out == 64);
        if (selected && small_gemm_2x2::eligible(n_in, n_out, rows) && small_gemm_2x2::phoenix()) {
            small_gemm_2x2::launch(w, x, y, n_in, n_out, rows, stream);
            return;
        }
'''


VERIFY = '''#if defined(STRATA_USE_HIP)
        if (small_gemm_2x2::eligible(n_in, n_out, rows) && small_gemm_2x2::phoenix()) {
            // Read the actual stock result, then run on the same weights and
            // activations on the same stream. The next reader sees equal bits.
            const size_t count = size_t(n_out) * rows;
            std::vector<uint32_t> stock(count), candidate(count);
            const auto read = [&](std::vector<uint32_t>& dst) {
                auto error = cudaMemcpyAsync(dst.data(), y, count * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
                if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
                if (error != cudaSuccess)
                    throw std::runtime_error(std::string("Phoenix GEMM bit comparison: ") + cudaGetErrorString(error));
            };
            read(stock);
            small_gemm_2x2::launch(w, x, y, n_in, n_out, rows, stream);
            read(candidate);
            const auto first = std::mismatch(stock.begin(), stock.end(), candidate.begin());
            if (first.first != stock.end()) {
                std::fprintf(stderr, "GEMM_FAIL %d %d %d index=%zu stock=%08x candidate=%08x\\n", n_in, n_out,
                             rows, size_t(first.first - stock.begin()), *first.first, *first.second);
                throw std::runtime_error("Phoenix GEMM differs from the current kernel");
            }
            std::fprintf(stderr, "GEMM_BITS %d %d %d %zu\\n", n_in, n_out, rows, count);
        }
#endif
'''


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'expected exactly one source marker: {old!r}')
    return source.replace(old, new, 1)


def overlay(source, mode):
    anchor = '    if (groups == 1 && n_out <= 8 * SMALL_OUT) {'
    if mode == 'trace':
        return change(source, anchor, '''    if (rows >= 512)
        std::fprintf(stderr, "GEMM_TRACE %d %d %d %d\\n", n_in, n_out, rows, groups);
''' + anchor)

    anchor = 'namespace small_gemm_2x2 {\n'
    source = change(source, anchor, anchor + SHAPES)
    if mode == 'ab':
        anchor = '        if (small_gemm_2x2::use(n_in, n_out, rows)) {'
        return change(source, anchor, AB + anchor)

    source = change(source, '#include <string>\n', '#include <string>\n#include <vector>\n')
    anchor = 'SMALL_TOK * WARP, 0, stream>>>(w, x, y, n_in, n_out, rows);\n'
    return change(source, anchor, anchor + VERIFY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path, help='pristine current Phoenix Release build')
    parser.add_argument('out', type=Path, help='new private subdirectory for this executable')
    parser.add_argument('mode', choices=('trace', 'verify', 'ab', 'integrated'))
    parser.add_argument('--source', type=Path, help='integrated kernels.cu (release mode)')
    parser.add_argument('--trim-object', type=Path, help='previously qualified engine.cpp.o (release mode)')
    args = parser.parse_args()
    build = args.build.resolve()
    out = args.out.resolve()
    commands = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=build, text=True).splitlines()
    obj = 'CMakeFiles/strata-poly.dir/src/poly/kernels.cu.o'
    compile_line, = (line for line in commands if ' -c ' in line and f'-o {obj} ' in line)
    link, = (line for line in commands if ' -o strata-poly ' in line)
    cmd = shlex.split(compile_line)
    src = Path(cmd[cmd.index('-c') + 1]).resolve()
    out.mkdir()
    if args.mode == 'integrated':
        assert args.source and args.trim_object
        (out / 'kernels.cu').write_bytes(args.source.read_bytes())
        link = change(link, ' CMakeFiles/strata-poly.dir/src/poly/engine.cpp.o ',
                      f' {shlex.quote(str(args.trim_object.resolve()))} ')
    else:
        (out / 'kernels.cu').write_text(overlay(src.read_text(), args.mode))
    target = out / 'kernels.cu.o'
    cmd += ['-I', str(src.parent)]
    for flag, path in [('-c', out / 'kernels.cu'), ('-o', target), ('-MT', target), ('-MF', out / 'kernels.cu.o.d')]:
        cmd[cmd.index(flag) + 1] = str(path)
    subprocess.run(cmd, cwd=build, check=True)
    link = change(link, f' {obj} ', f' {shlex.quote(str(target))} ')
    link = change(link, ' -o strata-poly ', f' -o {shlex.quote(str(out / "strata-poly"))} ')
    subprocess.run(['bash', '-ec', link], cwd=build, check=True)
    (out / 'reference').write_text(str(build / 'strata-poly') + '\n')


if __name__ == '__main__':
    main()
