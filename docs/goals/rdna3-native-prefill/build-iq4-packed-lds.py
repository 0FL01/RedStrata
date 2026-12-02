#!/usr/bin/env python3
"""Generate a pinned IQ4_NL diagnostic with packed weights left in LDS."""

from pathlib import Path
import shlex
import subprocess
import sys


def change(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new, 1)


def main():
    out = Path(sys.argv[1]).resolve()
    root = Path.home() / '.cache/opencode-tmp/opencode/polystrata-runs'
    b = root / 'rdna3-native-prefill/release-01/build'
    dep = Path.home() / '.cache/redstrata-deps/llama-engine-3cf03257/ggml/src/ggml-cuda'
    m = (dep / 'mmq.cuh').read_text()
    m = change(m, '#include <climits>', '#include <climits>\n#include <cstdlib>')
    m = change(m, '''static constexpr __device__ int ggml_cuda_mmq_get_sram_stride(ggml_type type, int J, bool fallback) {
    return''', '''static constexpr __device__ int ggml_cuda_mmq_get_sram_stride(ggml_type type, int J, bool fallback) {
    if (type == GGML_TYPE_IQ4_NL) return 44;
    return''')
    m = change(m, '''        return config.I * ggml_cuda_mmq_get_sram_stride(config.sram_layout) * 4;''', '''        if (config.type == GGML_TYPE_IQ4_NL && !std::getenv("PACKED_IQ4_LDS_PAD")) return config.I * 44 * 4;
        return config.I * ggml_cuda_mmq_get_sram_stride(config.sram_layout) * 4;''')
    # Rename all global MMQ entry points; the stock instance is also linked.
    (out / 'mmq.cuh').write_text(m.replace('mul_mat_q', 'iq4_packed_lds_mul_mat_q'))
    m = (dep / 'mmq-load-tiles.cuh').read_text()
    lo = m.index('void ggml_cuda_mmq_load_tiles_iq4_nl(')
    hi = m.index('\ntemplate <ggml_type', lo)
    f = m[lo:hi]
    f = change(f, 'float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);', 'float * x_df = (float *) (x_qs + MMQ_TILE_NE_K);')
    f = change(f, '''        x_qs[i*sram_stride + k0 + 0]      = v.x;
        x_qs[i*sram_stride + k0 + QI4_NL] = v.y;''', '''        x_qs[i*sram_stride + kbx*QI4_NL + kqsx] = aux_q4;''')
    (out / 'mmq-load-tiles.cuh').write_text(m[:lo]+f+m[hi:])
    m = (dep / 'mmq-vec-dot.cuh').read_text()
    lo = m.index('void ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma(')
    hi = m.index('\ntemplate <ggml_type', lo)
    f = m[lo:hi]
    split = f.index('#else')  # the non-WMMA body also defines x_df, unchanged
    f = change(f[:split], 'const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;',
               'const float * x_df = (const float *) x_qs + (type == GGML_TYPE_IQ4_NL ? 1 : 2)*MMQ_TILE_NE_K;') + f[split:]
    f = change(f, '            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);', '''            if constexpr (type == GGML_TYPE_IQ4_NL) {
                tile<16, 4, int, input_layout> raw;
                load_ldmatrix(raw, x_qs + (i0 + n*tile_A::I)*sram_stride + k0/2, sram_stride);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    int2 v = get_int_from_table_16(raw.x[w], kvalues_iq4nl);
                    A[n].x[w] = v.x;
                    A[n].x[w+4] = v.y;
                }
            } else load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);''')
    (out / 'mmq-vec-dot.cuh').write_text(m[:lo]+f+m[hi:])

    # Reuse the real-weight route reader, allocation, event timer and full
    # memcmp from the earlier IQ4 replay. Test only the packed tile vs stock.
    h = (out / 'input/iq4-leaf.hip').read_text()
    h = change(h, '#include "mmq.hpp"', '#include "mmq.hpp"\n#include "common.cuh"\n#include "mmq.cuh"\nDECL_MMQ_CASE(GGML_TYPE_IQ4_NL);')
    lo = h.index('using i4 =')
    hi = h.index('template<class T> T* alloc')
    h = h[:lo]+'''struct Iq { uint16_t scale, q[8]; };\n'''+h[hi:]
    lo = h.index('        // Keep decode-time memory')
    hi = h.index('        size_t elements',lo)
    h = h[:lo]+h[hi:]
    h = change(h, '''        float ref = measure([&] { stock.mul(w, type, N, K, expert_bytes, s.experts, q, db, di, s.total, s.most,
                                           y, N, stream, s.hint); });''', '''        const auto stock_launch = [&] { stock.mul(w,type,N,K,expert_bytes,s.experts,q,db,di,s.total,s.most,
                                                  y,N,stream,s.hint); };
        float ref = measure(stock_launch);''')
    lo = h.index('        auto test = [&]<int MT')
    hi = h.index('        H(hipFree(y));',lo)
    h = h[:lo]+'''        mmq_args args{};
        args.x = reinterpret_cast<const char*>(w);
        args.type_x = GGML_TYPE_IQ4_NL;
        args.y = reinterpret_cast<const int*>(q);
        args.ids_dst=di; args.expert_bounds=db; args.dst=z;
        args.ncols_x = K; args.nrows_x = N; args.stride_row_x = KB;
        args.ncols_y=s.total; args.ncols_dst=s.total; args.nrows_dst=N;
        args.nchannels_x=s.experts; args.nchannels_y=s.experts;
        args.stride_channel_x=expert_bytes/sizeof(Iq);
        args.nsamples_x=args.nsamples_y=1;
        args.ncols_max=s.most; args.ncols_opt=s.hint;
        ggml_backend_cuda_context ctx(ggml_cuda_get_device());
        H(hipMemset(z, 0, elements*4));
        for (int pad = 0; pad <= 1; ++pad) {
            if (pad) setenv("PACKED_IQ4_LDS_PAD", "1", 1); else unsetenv("PACKED_IQ4_LDS_PAD");
            float ms = measure([&] { iq4_packed_lds_mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx,args,stream); H(hipGetLastError()); });
            auto [mismatch, error] = check();
            std::printf("capture=%d experts=%d rows=%d/%d most=%d hint=%d padded=%d stock=%.4f kernel=%.4f speedup=%.3f mismatched=%zu relrms=%g\\n",
                s.capture,s.experts,bounds.back(),s.total,s.most,s.hint,pad,ref,ms,ref/ms,mismatch,error);
            std::fflush(stdout);
            if (mismatch) return 5;
        }
        std::printf("capture=%d stock-repeat=%.4f\\n", s.capture, measure(stock_launch));
'''+h[hi:]
    h = change(h,'        if (wp) H(hipFree(wp));\n','')
    f = out / 'iq4-packed-lds.hip'
    f.write_text(h)
    cmds = subprocess.check_output(['ninja','-C',str(b),'-t','commands','strata_poly_mmq'], text=True).splitlines()
    c = shlex.split(next(x for x in cmds if ' -c ' in x and x.endswith('/src/poly/mmq.cu')))
    obj = out / 'probe.o'
    c = c[:c.index('-MD')] + ['-I' + str(b.parent/'source/src/poly'), '-o', str(obj), '-x','hip','-c',str(f)]
    print(shlex.join(c), flush=True)
    subprocess.run(c, cwd=b, check=True)
    compiler = sys.argv[2]
    c = [compiler,'--hip-link','--offload-arch=gfx1103',str(obj),'-Wl,--start-group','libstrata_poly_mmq.a',
         'libstrata_kernels.a','libstrata_core.a','ggml/src/libggml-cpu.a','ggml/src/libggml-base.a','-Wl,--end-group',
         '-L'+sys.argv[3],'-lhipblas','-lamdhip64','-latomic','-lpthread','-ldl','-o',str(out/'probe')]
    print(shlex.join(c), flush=True)
    subprocess.run(c, cwd=b, check=True)


if __name__ == '__main__':
    main()
