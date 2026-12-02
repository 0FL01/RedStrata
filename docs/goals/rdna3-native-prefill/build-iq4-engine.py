#!/usr/bin/env python3
"""Relink two objects against the existing Phoenix harness for an isolated A/B."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shlex
import subprocess
import sys


def change(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new, 1)


def main():
    root = Path.home() / '.cache/opencode-tmp/opencode/polystrata-runs'
    prev = root / 'zen4-cooperative'
    out = root / 'rdna3-native-prefill' / sys.argv[1]
    # Use copies of the tracked sources supplied by the controller, not the dirty service checkout.
    pristine = out / 'input'
    b = prev / 'build'
    cmd = subprocess.check_output(['ninja', '-C', str(b), '-t', 'commands', 'strata-poly'], text=True).splitlines()
    leaf = (pristine / 'iq4-leaf.hip').read_text()
    code = leaf[leaf.index('using i4 ='):leaf.index('__global__ void prepack')]
    code += leaf[leaf.index('__device__ i8 dot32'):leaf.index('// One CTA')]
    code += leaf[leaf.index('// Reuse a decoded weight fragment'):leaf.index('template<class T> T* alloc')]
    code = code.replace('int total, int N, int KB)', 'int total, int N, int KB, size_t expert_stride)')
    code = code.replace('weights + size_t(tile.x) * N * KB', 'reinterpret_cast<const Iq*>(reinterpret_cast<const char*>(weights) + size_t(tile.x) * expert_stride)')
    code = code.replace('const Q8* xq', 'const block_q8_1_mmq* xq')
    code = code.replace('struct alignas(16) Q8 { float d[4]; i4 q[8]; };\n', '')
    code = code.replace('sizeof(Q8) == 144', 'sizeof(block_q8_1_mmq) == 144')
    code = code.replace('const Q8& q', 'const block_q8_1_mmq& q')
    code = code.replace('activation[sk][row] = {q.q[2 * (bk % 4)], q.q[2 * (bk % 4) + 1], q.d[bk % 4]};',
                        'const auto* v = reinterpret_cast<const i4*>(q.qs);\n'
                        '                    activation[sk][row] = {v[2 * (bk % 4)], v[2 * (bk % 4) + 1], q.d4[bk % 4]};')
    code += r'''
__global__ void iq4_tilemap(int2* tiles, const int32_t* bounds, int n, int j) {
    int item = 0;
    for (int e = 0; e < n; ++e) {
        int end = bounds[e+1];
        for (int row = bounds[e]; row < end; row += j) tiles[item++] = make_int2(e, row);
    }
}
'''
    m = (pristine / 'mmq.cu').read_text()
    m = change(m, '#include "mmq.hpp"', '#include "mmq.hpp"\n#include <hip/hip_fp16.h>\n#include <cstring>')
    m = change(m, 'namespace {\n', 'namespace {\n' + code)
    m += r'''

namespace strata::poly {
bool Mmq::pilot_iq4_down(const void* w, int type, int N, int K, size_t stride, int n, const void* xq,
                         const int32_t* bounds, const int32_t* ids, int total, int most, float* dst,
                         void* stream, const int32_t* host, bool staged) {
    static const char* mode = std::getenv("PILOT_IQ4");
    if (!mode || type != GGML_TYPE_IQ4_NL || N != 2304 || K != 1152 || !bounds || !host) return false;
    const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (dev.cc != GGML_CUDA_CC_RDNA3 + 3 || dev.warp_size != 32) return false;
    if (std::strcmp(mode, "all") != 0 && !(staged ? std::strcmp(mode, "narrow") != 0 : most <= 32)) return false;
    const int j = most <= 32 ? 32 : 64;
    int count = 0;
    for (int e = 0; e < n; ++e) count += (host[e+1] - host[e] + j - 1) / j;
    if (count < 1 || count > 65535) return false;
    auto& ctx = *(ggml_backend_cuda_context*) ctx_;
    // Both kernels launch serially on the same MMQ stream before this buffer can be reused.
    ggml_cuda_pool_alloc<int2> storage(ctx.pool(ggml_cuda_get_device()), count);
    auto s = (cudaStream_t) stream;
    iq4_tilemap<<<1, 1, 0, s>>>(storage.ptr, bounds, n, j);
    const dim3 grid(36, count);
    const auto* x = static_cast<const Iq*>(w);
    const auto* y = static_cast<const block_q8_1_mmq*>(xq);
    if (j == 32) lds_iq4<1, 2, 2><<<grid, 128, 0, s>>>(x, y, storage.ptr, bounds, ids, dst, total, N, K/32, stride);
    else lds_iq4<2, 2, 2><<<grid, 128, 0, s>>>(x, y, storage.ptr, bounds, ids, dst, total, N, K/32, stride);
    ck("pilot IQ4 down");
    return true;
}
} // namespace strata::poly
'''
    h = (pristine / 'mmq.hpp').read_text()
    h = change(h, 'private:', '''    bool pilot_iq4_down(const void* w, int type, int N, int K, size_t stride, int n, const void* xq,
                         const int32_t* bounds, const int32_t* ids, int total, int most, float* dst,
                         void* stream, const int32_t* host, bool staged);

private:''')
    e = (pristine / 'engine.cpp').read_text()
    e = change(e, '''        for (const Run& r : runs_)
            mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_, d_cb + (size_t) r.c * cb_row + r.j,
                      d_place, rc, r.most, dx_, n_embd_, st_, cached_j(r));''', '''        for (const Run& r : runs_) {
            const auto idx = (size_t) r.c * cb_row + r.j;
            if (looped_ && mmq_->pilot_iq4_down(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_,
                                               d_cb + idx, d_place, rc, r.most, dx_, st_, cb + idx, false)) continue;
            mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_, d_cb + idx,
                      d_place, rc, r.most, dx_, n_embd_, st_, cached_j(r));
        }''')
    e = change(e, '''                mmq_->mul(stage_ + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_, n_embd_,''', '''                const int32_t* hb = n_tile == 1 ? rel + (g0 - n_cached + r)
                                              : tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r);
                if (looped_ && mmq_->pilot_iq4_down(stage_ + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b,
                                                   d_place + r0, rows, top, dx_, st_, hb, true)) return;
                mmq_->mul(stage_ + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_, n_embd_,''')
    for f, data in (('engine.cpp', e), ('mmq.cu', m), ('mmq.hpp', h)):
        (out / f).write_text(data)

    def build(f):
        c = shlex.split(next(x for x in cmd if ' -c ' in x and x.endswith('/' + f)))
        c = c[:c.index('-MD')] + ['-I' + str(prev / 'source/src/poly'), '-o', str(out / (f + '.o'))]
        if f.endswith('.cu'):
            c += ['-x', 'hip']
        c += ['-c', str(out / f)]
        print(shlex.join(c), flush=True)
        subprocess.run(c, cwd=b, check=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(build, ['engine.cpp', 'mmq.cu']))
    c = next(x for x in cmd if ' -o strata-poly ' in x)
    c = c.replace('CMakeFiles/strata-poly.dir/src/poly/engine.cpp.o', shlex.quote(str(out / 'engine.cpp.o')))
    c = c.replace(' libstrata_poly_mmq.a ', ' ' + shlex.quote(str(out / 'mmq.cu.o')) + ' libstrata_poly_mmq.a ')
    c = c.replace(' -o strata-poly ', ' -o ' + shlex.quote(str(out / 'poly')) + ' ')
    print(c, flush=True)
    env = dict(os.environ)
    subprocess.run(c, cwd=b, shell=True, check=True, env=env)


if __name__ == '__main__':
    main()
