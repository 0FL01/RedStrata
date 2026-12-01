#!/usr/bin/env python3
"""Adapt the maintained DVT1 captures to the *actual* RDNA3 W1/K1 sampler loop.

Generates private overlays; run against a clean Phase 2 tree, never production sources.
Only the scratch build admits gfx110x with a raw Q5_K target head.
"""

import importlib.util
import sys
from pathlib import Path

tree, out = map(Path, sys.argv[1:])
existing = tree / "rdna2-rnd/dflash2/divergence"
spec = importlib.util.spec_from_file_location("base", existing / "build.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def load(name):
    return (tree / "src/poly" / name).read_text()


def store(name, code):
    target = out / "src/poly" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code)


trace = (existing / "trace.hpp").read_text()
trace = base.after(trace, 'inline int64_t base = -1;\n', 'inline constexpr int capture_rows = 2;\n')
trace = base.after(trace, '        const int64_t at = pos + r;\n', '''        if (at != base) continue;
''')
trace = trace.replace('if (at != base) continue;', 'if (at < base || at >= base + capture_rows) continue;')
trace = base.replace(trace, '    if (!tape) return;\n',
                     '    if (!tape || pos >= base + capture_rows || base >= pos + rows) return;\n')
store("trace.hpp", trace)

main = '#include "trace.hpp"\n' + load("main.cpp")
main = base.insert(main, '        if (max_new > 0) {', '''        std::unique_ptr<strata::poly::divtrace::Scope> probe;
        if (const char* path = std::getenv("DIV_TAPE")) {
            const char* at = std::getenv("DIV_AT");
            if (!at) throw std::runtime_error("DIV_TAPE needs DIV_AT");
            probe = std::make_unique<strata::poly::divtrace::Scope>(path, std::strtoll(at, nullptr, 10));
        }
''')
store("main.cpp", main)

ink = base.inkling2(load("inkling2.cu"))
ink = base.replace(ink, '!rdna2 || device != 0)', '(!rdna2 && !kernels::gfx_arch_is_rdna3(p.gcnArchName)) || device != 0)')
ink = base.replace(ink, 'if (output_.type != GGML_TYPE_Q6_K) throw std::runtime_error("DFlash2 requires the target Q6_K head");',
                   'if (output_.type != GGML_TYPE_Q6_K && output_.type != GGML_TYPE_Q5_K)\n'
                   '                throw std::runtime_error("DFlash2 probe needs Q6_K or Q5_K");')
ink = base.replace(ink, '''        lin(b.q, xq, q_, n, shared);
        lin(b.k, xk, k_, n, streams == 1 ? shared : kq);
        lin(b.v, xv, v_, n, streams == 1 ? shared : vq);
        lin(b.rel, xq, rel_, n, shared);
        lin(b.gate, xq, gate_, n, shared);
''', '''        const auto proj = [&](const Dev& w, const float* x, float* y, const void* quant) {
            if (exact_window_ && n > 1 && divtrace::enabled("DIV_KEEP_Q80_SEGMENTS") &&
                w.type == GGML_TYPE_Q8_0 && w.n_in == kWidth && w.scale == 1.f) {
                // Accuracy discriminator: same Wave32 body as W1, one launch per row. Not a speed candidate.
                if (!quant) {
                    kernels::native_quantize_q8_1(x, q8_, kWidth * n, 1, st_);
                    quant = q8_;
                }
                kernels::MmvqSegments seg;
                seg.count = 1;
                seg.w[0] = w.p;
                seg.rows[0] = w.n_out;
                const auto* src = static_cast<const uint8_t*>(quant);
                for (int r = 0; r < n; ++r) {
                    seg.x[0] = src + r * kernels::native_q8_1_bytes(kWidth);
                    seg.y[0] = y + r * w.n_out;
                    if (!kernels::native_mmvq_segments(GGML_TYPE_Q8_0, seg, kWidth, st_))
                        throw std::runtime_error("Q8_0 segmented control not admitted");
                }
            } else lin(w, x, y, n, quant);
        };
        proj(b.q, xq, q_, shared);
        proj(b.k, xk, k_, streams == 1 ? shared : kq);
        proj(b.v, xv, v_, streams == 1 ? shared : vq);
        proj(b.rel, xq, rel_, shared);
        proj(b.gate, xq, gate_, shared);
''')
store("inkling2.cu", ink)

runtime = load("dflash2/runtime.hip")
runtime = base.replace(runtime, '!strata::kernels::gfx_arch_is_rdna2(props.gcnArchName) || props.warpSize != 32',
                       '(!sk::gfx_arch_is_rdna2(props.gcnArchName) && !sk::gfx_arch_is_rdna3(props.gcnArchName)) || props.warpSize != 32')
runtime = base.replace(runtime, 'shared_head && head_tensor.type != GGML_TYPE_Q6_K',
                       'shared_head && head_tensor.type != GGML_TYPE_Q6_K && head_tensor.type != GGML_TYPE_Q5_K')
store("dflash2/runtime.hip", runtime)

engine = base.engine(load("engine.cpp"))
engine = base.after(engine, '            finish_logits(logits_, 1);\n',
                    '            divtrace::device("softcapped_logits", pos_ + n - 1, 49, logits_, n_vocab_ * sizeof(float), 1, st_);\n')
engine = base.after(engine, '    finish_logits(wlogits_, t);\n',
                    '    divtrace::device("softcapped_logits", pos_, 49, wlogits_, n_vocab_ * sizeof(float), t, st_);\n')
engine = base.replace(engine, '(w.type == GGML_TYPE_Q6_K && kernels::native_q6_k_mmvq_warps_cols',
                      '(w.type == GGML_TYPE_Q6_K && !(exact_window_ && divtrace::enabled("DIV_KEEP_RDNA3_Q6")) &&\n'
                      '          kernels::native_q6_k_mmvq_warps_cols')
store("engine.cpp", engine)
store("kernels.cu", base.kernels(load("kernels.cu")))
