"""Build the private long-context crossover against an existing HIP Ninja tree."""

import argparse
import shlex
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent


def substitute(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f'expected exactly one engine source anchor: {anchor!r}')
    return text.replace(anchor, replacement)


def overlay(source, output):
    text = '#include "long-probe.hpp"\n' + source.read_text()
    anchor = '    for (visit_ = 0; visit_ < kVisits; ++visit_) {'
    text = substitute(text, anchor, '''    auto* const probe = long_probe::active;
    if (probe && (n != 1 || pos_ != probe->pos || !serial_decode_ || !has_swa_delta() ||
                  !fused(n) || !decode_ || exact_window_ || v4_ || k256_ || swa_plan_.ring_rows < kWindow))
        throw std::logic_error("long probe needs serial dense Q8 Inkling decode, full SWA ring and no draft");
''' + anchor + '''
        if (probe && probe->depth == 1 && visit_ == kStart + kCore) visit_ = kCoda;''')
    anchor = '        layer(physical(visit_), n);'
    text = substitute(text, anchor, '''        if (!probe || visit_ != probe->layer) {
            layer(physical(visit_), n);
        } else {
            // Install both descriptors of each selected Q8 side before the fused heads store.
            // Protect the host view during exceptions; queued kernels carry their own pointer arguments.
            if (visit_ < kStart || visit_ >= kStart + kCore || probe->depth != 1 ||
                probe->mask < 1 || probe->mask > 3 || local(visit_) != local(visit_ + 2 * kCore))
                throw std::logic_error("invalid long probe redirect");
            auto& cache = caches_[visit_];
            const auto& donor = caches_[visit_ + 2 * kCore];
            struct RestorePlanes {
                Cache& cache;
                std::array<Plane, 4> saved;
                ~RestorePlanes() { cache.planes = saved; }
            } restore{cache, cache.planes};
            for (int plane = 0; plane < 4; ++plane) if (probe->mask & (1 << (plane / 2))) {
                if (!donor.planes[plane].data || donor.planes[plane].data == cache.planes[plane].data ||
                    donor.planes[plane].stride != cache.planes[plane].stride)
                    throw std::logic_error("long probe redirect requires distinct matching KV planes");
                cache.planes[plane] = donor.planes[plane];
            }
            ++probe->redirects;
            layer(physical(visit_), n);
        }''')
    anchor = '    attention(b, n);'
    text = substitute(text, anchor, anchor + '''
    if (auto* probe = long_probe::active) {
        static_assert(kVisits == long_probe::visits && kQuery == long_probe::query &&
                      kRelative * kHeads == long_probe::relative && kHeads == long_probe::heads &&
                      2 * (kKey + kKey / 32 * 2) == long_probe::kv_bytes);
        auto& dst = probe->tape[visit_];
        if (dst.seen || pos_ < 1) throw std::logic_error("duplicate or unanchored long attention capture");
        const auto copy = [&](void* to, const void* from, size_t bytes) {
            ck(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, cs(st_)), "long attention capture");
        };
        copy(dst.attention.data(), att_, dst.attention.size() * sizeof(float));
        copy(dst.q.data(), q_, dst.q.size() * sizeof(float));
        copy(dst.gate.data(), gate_, dst.gate.size() * sizeof(float));
        copy(dst.rel.data(), rel_, dst.rel.size() * sizeof(float));
        copy(dst.sink.data(), sink_, dst.sink.size() * sizeof(float));
        const auto slot = [&](int64_t pos) { return swa ? pos % swa_plan_.ring_rows : pos; };
        size_t at = 0;
        for (const auto& plane : caches_[visit_].planes) {
            if (at + plane.stride > dst.current.size()) throw std::logic_error("long probe KV width");
            copy(dst.current.data() + at, plane.data + slot(pos_) * plane.stride, plane.stride);
            copy(dst.previous.data() + at, plane.data + slot(pos_ - 1) * plane.stride, plane.stride);
            at += plane.stride;
        }
        if (at != dst.current.size()) throw std::logic_error("incomplete long probe KV capture");
        dst.seen = true;
    }''')
    output.write_text(text)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path, help='existing built gfx11 strata-poly Ninja tree')
    parser.add_argument('output', type=Path, help='new private directory for compilation and executable')
    args = parser.parse_args()
    build, out = args.build.resolve(), args.output.resolve()
    commands = subprocess.check_output(['ninja', '-t', 'commands', 'strata-poly'], cwd=build, text=True).splitlines()
    link, = (line for line in commands if ' -o strata-poly ' in line)
    out.mkdir()
    for name in ('inkling2.cu', 'main.cpp'):
        original = f'CMakeFiles/strata-poly.dir/src/poly/{name}.o'
        cmd, = (shlex.split(line) for line in commands if ' -c ' in line and f'-o {original} ' in line)
        if '-DSTRATA_USE_HIP=1' not in cmd:
            parser.error('expected a HIP build of strata-poly')
        source = Path(cmd[cmd.index('-c') + 1])
        replacement = overlay(source, out / name) if name == 'inkling2.cu' else HERE / 'long.cpp'
        obj = out / (name + '.o')
        for flag, value in (('-c', replacement), ('-o', obj), ('-MT', obj), ('-MF', out / (name + '.d'))):
            cmd[cmd.index(flag) + 1] = str(value)
        subprocess.run(cmd + ['-I', str(source.parent), '-I', str(HERE)], cwd=build, check=True)
        link = substitute(link, f' {original} ', f' {shlex.quote(str(obj))} ')
    link = substitute(link, ' -o strata-poly ', f' -o {shlex.quote(str(out / "long-probe"))} ')
    link = link.replace('--dependency-file=CMakeFiles/strata-poly.dir/link.d',
                        f'--dependency-file={shlex.quote(str(out / "long-link.d"))}')
    subprocess.run(link, cwd=build, shell=True, check=True)


if __name__ == '__main__':
    main()
