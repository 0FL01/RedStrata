#!/usr/bin/env python3
"""Relink the qualified Phoenix build with an exact far-KV prestaging pilot."""

from pathlib import Path
import shlex
import subprocess
import sys


def change(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new, 1)


PREPARE = r'''// One block fills 16 keys of one KV head. Half-rounded K stays key-major inside each tile;
// V pairs (p, p+8) are already packed in their LDS order.
template <bool SaveK>
__global__ void prestage_h2_kv(KvView k, KvView v, int tiles, uint2* hk, uint4* hv) {
    const int c = threadIdx.x / (kHead / 4), w = threadIdx.x % (kHead / 4);
    const size_t tile = size_t(blockIdx.y) * tiles + blockIdx.x;
    const size_t kbase = tile * kKeys * (kHead / 4), vbase = kbase / 2;
    const size_t first = ((size_t(blockIdx.x) * kKeys + c) * kKv + blockIdx.y) * kHead + 4*w;
    auto decode = [](KvView p, size_t at) {
        const char4 q = *reinterpret_cast<const char4*>(p.data + at);
        const float s = __half2float(reinterpret_cast<const __half*>(p.scales)[at/32]);
        return make_float4(float(q.x)*s, float(q.y)*s, float(q.z)*s, float(q.w)*s);
    };
#pragma unroll
    for (int p = 0; p < kKeys/2; p += kFlashThreads / (kHead/4)) {
        const size_t lo = first + size_t(p) * kKv * kHead, hi = lo + size_t(kKeys/2) * kKv * kHead;
        const int j = (p+c) * (kHead/4) + w;
        if constexpr (SaveK) {
            const auto x = decode(k, lo), y = decode(k, hi);
            hk[kbase + j] = make_uint2(pack_h2(x.x,x.y), pack_h2(x.z,x.w));
            hk[kbase + j + kKeys/2*(kHead/4)] = make_uint2(pack_h2(y.x,y.y), pack_h2(y.z,y.w));
        }
        const auto x = decode(v, lo), y = decode(v, hi);
        hv[vbase + j] = make_uint4(pack_h2(x.x,y.x), pack_h2(x.y,y.y), pack_h2(x.z,y.z), pack_h2(x.w,y.w));
    }
}
'''

WMMA_SCORE = r'''using ScoreHalf = _Float16 __attribute__((ext_vector_type(16)));
using ScoreFloat = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ ScoreFloat h2_wmma_score(ScoreHalf q, ScoreHalf k, ScoreFloat s) {
#if defined(__gfx1103__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q, k, s);
#else
    __builtin_trap();
#endif
}
'''


def main():
    out, build = (Path(p).resolve() for p in sys.argv[1:])
    name = 'inkling_attend_h2.cu'
    s = (out / 'input' / name).read_text()
    s = change(s, '#include <algorithm>', '#include <algorithm>\n#include <cstdlib>')
    s = change(s, 'template <bool Q8, bool Compact = false>', PREPARE + WMMA_SCORE +
               '\ntemplate <bool Q8, bool Compact = false, int Prestage = 0, int WmmaScore = 0>')
    s = change(s, 'int chunks, int chunk) {\n    __shared__', '''int chunks, int chunk,
                const uint2* hk, const uint4* hv, int tiles) {
    __shared__''')
    s = change(s, '__shared__ uint2 ksh[kKeys][kHead / 4];', '''alignas(16) __shared__ uint2 ksh[kKeys][kHead / 4 + (WmmaScore ? 2 : 0)];
    alignas(16) __shared__ _Float16 qlds[WmmaScore == 2 ? kTokens*kGroup : 1][WmmaScore == 2 ? kHead+8 : 8];''')
    s = change(s, '    std::conditional_t<Compact, CompactRaw, Raw<Q8>> raw;', '''    ScoreHalf qmma[WmmaScore == 1 ? kHead/16 : 1];
    if constexpr (WmmaScore == 1) {
        // A Wave32 owns four tokens and their three grouped Q heads: 12 Q rows in one 16x16 dot.
        const int row = (tid % 16) % (4*kGroup);
        const int qt = min(t0 + 4*(tid/32) + row%4, last);
        const float* q0 = q + ((size_t(qt)*kHeads + g*kGroup + row/4)*kHead);
#pragma unroll
        for (int d = 0; d < kHead/16; ++d)
#pragma unroll
            for (int j = 0; j < 16; ++j) qmma[d][j] = (_Float16)q0[d*16+j];
    } else if constexpr (WmmaScore == 2) {
        for (int i = tid; i < kTokens*kGroup*kHead; i += kFlashThreads) {
            const int row = i/kHead, qt = min(t0 + row/kGroup, last);
            qlds[row][i%kHead] = (_Float16)q[((size_t(qt)*kHeads + g*kGroup + row%kGroup)*kHead) + i%kHead];
        }
    }
    std::conditional_t<Compact, CompactRaw, Raw<Q8>> raw;''')
    s = change(s, '    fetch_tile(kmin / kKeys * kKeys);', '''    uint2 packed_k[kLoads];
    uint4 packed_v[kLoads/2];
    const auto fetch_packed = [&](int64_t kb) __attribute__((always_inline)) {
        const size_t tile = size_t(g) * tiles + kb/kKeys;
        const size_t base = tile * kKeys * (kHead/4);
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            if constexpr (Prestage == 1) {
                packed_k[i] = hk[base + tid + i*kFlashThreads];
            } else if constexpr (Prestage == 2) {
                const int idx = tid + i*kFlashThreads;
                const size_t at = ((kb + idx/(kHead/4)) * kKv + g)*kHead + 4*(idx%(kHead/4));
                raw.k[i] = *reinterpret_cast<const char4*>(k.data + at);
                raw.ks[i] = reinterpret_cast<const __half*>(k.scales)[at/32];
            }
        }
#pragma unroll
        for (int i = 0; i < kLoads/2; ++i) packed_v[i] = hv[base/2 + tid + i*kFlashThreads];
    };
    if constexpr (!Prestage) fetch_tile(kmin / kKeys * kKeys);''')
    s = change(s, 'const auto tile = [&]<bool Near, bool Mask>(int64_t kb)',
               'const auto tile = [&]<bool Near, bool Mask, bool Packed = false>(int64_t kb, int64_t stop = 0)')
    s = change(s, '''        __syncthreads();
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {''', '''        __syncthreads();
        if constexpr (Packed) {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) {
                const int idx = tid + i*kFlashThreads;
                if constexpr (Prestage == 1) {
                    ksh[idx/(kHead/4)][idx%(kHead/4)] = packed_k[i];
                } else if constexpr (!Compact) {
                    const auto x = unpack<Q8>(raw, i, false);
                    ksh[idx/(kHead/4)][idx%(kHead/4)] = make_uint2(pack_h2(x.x,x.y), pack_h2(x.z,x.w));
                }
            }
#pragma unroll
            for (int i = 0; i < kLoads/2; ++i) {
                const int idx = tid + i*kFlashThreads;
                *reinterpret_cast<uint4*>(&vsh[idx/(kHead/4)][idx%(kHead/4)][0][0]) = packed_v[i];
            }
            if (kb + kKeys < stop) fetch_packed(kb + kKeys);
        } else {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {''')
    s = change(s, '        if (kb + kKeys <= kmax) fetch_tile(kb + kKeys);',
               '        if (kb + kKeys <= kmax) fetch_tile(kb + kKeys);\n        }')
    s = change(s, '        float s[kGroup][2];', '''        float s[kGroup][2];
        if constexpr (WmmaScore && !Near && !Mask) {
            ScoreFloat score{};
#pragma unroll
            for (int d = 0; d < kHead/16; ++d) {
                ScoreHalf keys;
                __builtin_memcpy(&keys, &ksh[tid%16][4*d], sizeof(keys));
                ScoreHalf queries;
                if constexpr (WmmaScore == 2) {
                    const int row = (tid%16) % (4*kGroup);
                    const int qrow = (4*(tid/32) + row%4)*kGroup + row/4;
                    __builtin_memcpy(&queries, &qlds[qrow][16*d], sizeof(queries));
                } else {
                    queries = qmma[d];
                }
                score = h2_wmma_score(queries, keys, score);
            }
            // score element i belongs to (Q row = 2*i+hi, key = lane%16).
            // Transform to stock's 8-lane token subgroups with keys (part, part+8).
            const int subt = tl % 4, c0 = 16*(subt%2) + part;
#pragma unroll
            for (int r = 0; r < kGroup; ++r) {
                const float a0 = __shfl(score[2*r], c0, 32), b0 = __shfl(score[2*r+1], c0, 32);
                const float a1 = __shfl(score[2*r], c0+8, 32), b1 = __shfl(score[2*r+1], c0+8, 32);
                s[r][0] = (subt < 2 ? a0 : b0) * (0.08838834764831845f * kLog2e);
                s[r][1] = (subt < 2 ? a1 : b1) * (0.08838834764831845f * kLog2e);
            }
        } else {''')
    s = change(s, '        uint32_t ph[kGroup];', '        }\n        uint32_t ph[kGroup];')
    s = change(s, '    for (; kb < far_end; kb += kKeys) tile.template operator()<false, false>(kb);', '''    if constexpr (Prestage) {
        if (kb < far_end) fetch_packed(kb);
        for (; kb < far_end; kb += kKeys) tile.template operator()<false, false, true>(kb, far_end);
        if (kb <= kmax) fetch_tile(kb);
    } else {
        for (; kb < far_end; kb += kKeys) tile.template operator()<false, false>(kb);
    }''')
    s = change(s, '    flash_h2_kernel<true><<<grid, kFlashThreads, 0, st>>>', '''    const char* mode = std::getenv("PILOT_H2_PRESTAGE");
    const int kind = mode ? std::atoi(mode) : 0;
    if ((kind == 3 || kind == 4) && !a.window && !a.ring && a.n >= 512 && a.pos >= 16384) {
        const auto launch = [&]<int Mode>() {
            flash_h2_kernel<true, false, 0, Mode><<<grid, kFlashThreads, 0, st>>>(a.q, a.rel, a.table, a.sink,
                a.gate, a.k, a.v, a.pos, a.n, a.window, a.ring, a.out, V4View{}, 0, 0, nullptr, nullptr, 0);
        };
        if (kind == 3) launch.template operator()<1>();
        else launch.template operator()<2>();
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("pilot H2 score WMMA launch");
        return;
    }
    if ((kind == 1 || kind == 2) && !a.window && !a.ring && a.n >= 512 &&
        a.pos >= 16384 && a.pos + a.n <= 67584 && a.v.scales) {
        // Pilot only: one engine, one device and one stream in the restore driver.
        // Keep one bounded workspace for its lifetime; no SAVE or resident KV format changes.
        static thread_local uint2* scratch = nullptr;
        constexpr size_t cap = size_t(67584) * kKv * (kHead/4);
        if (!scratch && hipMalloc(&scratch, (kind == 1 ? 2 : 1) * cap * sizeof(uint2)) != hipSuccess)
            throw std::runtime_error("pilot H2 workspace");
        const int tiles = (a.pos + a.n) / kKeys;
        auto* v = reinterpret_cast<uint4*>(scratch + (kind == 1 ? cap : 0));
        const auto launch = [&]<int Mode>() {
            prestage_h2_kv<Mode == 1><<<dim3(tiles, kKv), kFlashThreads, 0, st>>>(a.k, a.v, tiles, scratch, v);
            if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("pilot H2 prestage launch");
            flash_h2_kernel<true, false, Mode><<<grid, kFlashThreads, 0, st>>>(a.q, a.rel, a.table, a.sink,
                a.gate, a.k, a.v, a.pos, a.n, a.window, a.ring, a.out, V4View{}, 0, 0, scratch, v, tiles);
        };
        if (kind == 1) launch.template operator()<1>();
        else launch.template operator()<2>();
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("pilot H2 prepacked launch");
        return;
    }
    flash_h2_kernel<true><<<grid, kFlashThreads, 0, st>>>''')
    s = change(s, 'a.out, V4View{}, 0, 0);', 'a.out, V4View{}, 0, 0, nullptr, nullptr, 0);')
    s = change(s, 'v4, chunks, chunk);', 'v4, chunks, chunk, nullptr, nullptr, 0);')
    src, obj = out / name, out / (name + '.o')
    src.write_text(s)
    cmds = subprocess.check_output(['ninja', '-C', str(build), '-t', 'commands', 'strata-poly'], text=True).splitlines()
    c = shlex.split(next(x for x in cmds if ' -c ' in x and x.endswith('/' + name)))
    inc = '-I' + str(Path(c[-1]).parent)
    c = c[:c.index('-MD')] + [inc, '-o', str(obj), '-x', 'hip', '-c', str(src)]
    print(shlex.join(c), flush=True)
    subprocess.run(c, cwd=build, check=True)
    link = next(x for x in cmds if ' -o strata-poly ' in x)
    link = change(link, f'CMakeFiles/strata-poly.dir/src/poly/{name}.o', shlex.quote(str(obj)))
    link = change(link, ' -o strata-poly ', ' -o ' + shlex.quote(str(out/'poly')) + ' ')
    print(link, flush=True)
    subprocess.run(link, cwd=build, shell=True, check=True)


if __name__ == '__main__':
    main()
