#!/usr/bin/env python3
"""Private gfx11 Q8_0 verifier columns and original Phase 2 grouped IQ slots."""

import sys
from pathlib import Path

base, overlay, old_group, out = map(Path, sys.argv[1:])


def insert(s, before, extra):
    assert s.count(before) == 1, before
    return s.replace(before, extra + before)


def write(s, name):
    path = out / "src" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(s)


name = "kernels/cuda/native_mmvq.cu"
s = (base / "src" / name).read_text()
s = insert(s, 'bool enabled() {\n    static const bool off = [] {\n        const char* v = std::getenv("STRATA_RDNA3_MMVQ");', '''// Match the Q8_0 arm of segments_kernel for each column. Fetch each packed weight fragment once.
template <int NC>
__global__ void __launch_bounds__(256) q80_columns_pilot(const Q80Block* w, const Q81Block* x, float* y,
                                                         int n_in, int n_out) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= n_out) return;
    const int nb = n_in / 32, iqs = (lane & 3) * 2;
    const Q80Block* wr = w + size_t(row) * nb;
    float acc[NC]{};
    for (int kbx = lane >> 2; kbx < nb; kbx += 8) {
        const Q80Block& wb = wr[kbx];
        const float d = __half2float(wb.d);
        const int a = load_int_b2(wb.qs, iqs), b = load_int_b2(wb.qs, iqs + 1);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xb = x + size_t(c) * nb + kbx;
            const int* q8 = reinterpret_cast<const int*>(xb->qs) + iqs;
            const int dot = STRATA_DP4A(b, q8[1], STRATA_DP4A(a, q8[0], 0));
            acc[c] = fmaf(d * __low2float(xb->ds), float(dot), acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float z = wsum32(acc[c]);
        if (lane == 0) y[size_t(c) * n_out + row] = z;
    }
}

''')
s = insert(s, 'bool native_mmvq_segments(int ggml_type,', '''bool q80_verifier_columns_pilot(const void* w, const void* x, float* y, int ni, int no, int n, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!rdna3_mmvq::enabled() || ni != 2304 || no < 1 || n < 2 || n > 8 || q8_packed_registry().count(w))
        return false;
    const auto* qw = static_cast<const Q80Block*>(w);
    const auto* qx = static_cast<const Q81Block*>(x);
    const auto st = static_cast<cudaStream_t>(stream);
    const int blocks = (no + 7) / 8;
    switch (n) {
#define COL(N) case N: rdna3_mmvq::q80_columns_pilot<N><<<blocks, 256, 0, st>>>(qw, qx, y, ni, no); break;
        COL(2) COL(3) COL(4) COL(5) COL(6) COL(7) COL(8)
#undef COL
    }
    launch_check();
    return true;
#else
    return false;
#endif
}

''')
write(s, name)

name = "poly/inkling2.cu"
s = (overlay / "src" / name).read_text()
s = insert(s, 'namespace strata::poly {\n', '''namespace strata::kernels {
bool q80_verifier_columns_pilot(const void*, const void*, float*, int, int, int, void*);
}

''')
s = insert(s, '                kernels::MmvqSegments seg;\n', '''                if (divtrace::enabled("DIV_Q80_BATCH") &&
                    kernels::q80_verifier_columns_pilot(w.p, quant, y, kWidth, w.n_out, n, st_)) return;
''')
write(s, name)

name = "kernels/cuda/iq_kernels.cu"
s = (base / "src" / name).read_text()
old = old_group.read_text()
start = old.index("struct PilotGroups {")
end = old.index("    if (g_slot_lanes && t == 40)", start)
old_group_body = old[start:end]
head = "template<typename S>\nvoid slots_of(int t, const S& slots, int count, int n_in, int n_out, void* stream) {\n    const size_t rb = iq_row_bytes(t, n_in);\n"
assert s.count(head) == 1
s = s.replace(head, old_group_body)
write(s, name)
