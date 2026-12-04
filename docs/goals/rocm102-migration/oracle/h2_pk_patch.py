#!/usr/bin/env python3
"""Private experiment: Q8 K/V -> halves in flash_h2_kernel's in-loop staging as packed f16 multiplies.

h2_pk_patch.py SRC_DIR (patches SRC_DIR/src/poly/inkling_attend_h2.cu in place; use on a copy).
int8 -> half is exact and one f16 multiply rounds the exact product once, as (_Float16)((float) q * (float) s)
does, so the staged halves are bit-identical; only the instructions differ (v_pk_mul_f16 instead of
v_fma_mix* / scalar v_mul_f16).
"""
import sys
p = f"{sys.argv[1]}/src/poly/inkling_attend_h2.cu"
s = open(p).read()
helper = '''
// Q8 values to halves: packed f16 multiplies of the exact int8 halves by the half scale (bit-identical to rounding
// the FP32 product once).
__device__ __forceinline__ void dequant_h2(char4 x, __half scale, h2v& lo, h2v& hi) {
    const _Float16 sc = __builtin_bit_cast(_Float16, scale);
    const h2v s2 = {sc, sc};
    lo = h2v{(_Float16) x.x, (_Float16) x.y} * s2;
    hi = h2v{(_Float16) x.z, (_Float16) x.w} * s2;
}
'''
anchor = "// K is absolute Q8."
assert anchor in s
s = s.replace(anchor, helper + "\n" + anchor, 1)
old = '''                } else {
                    kx = unpack<Q8>(raw, i, false);
                    vx = unpack<Q8>(raw, i, true);
                }
                ksh[c][w] = make_uint2(pack_h2(kx.x, kx.y), pack_h2(kx.z, kx.w));
                vsh[c % 8][w][0][c / 8] = (_Float16) vx.x;
                vsh[c % 8][w][1][c / 8] = (_Float16) vx.y;
                vsh[c % 8][w][2][c / 8] = (_Float16) vx.z;
                vsh[c % 8][w][3][c / 8] = (_Float16) vx.w;'''
new = '''                } else if constexpr (Q8) {
                    h2v klo, khi, vlo, vhi;
                    dequant_h2(raw.k[i], raw.ks[i], klo, khi);
                    dequant_h2(raw.v[i], raw.vs[i], vlo, vhi);
                    ksh[c][w] = make_uint2(__builtin_bit_cast(uint32_t, klo), __builtin_bit_cast(uint32_t, khi));
                    vsh[c % 8][w][0][c / 8] = vlo.x;
                    vsh[c % 8][w][1][c / 8] = vlo.y;
                    vsh[c % 8][w][2][c / 8] = vhi.x;
                    vsh[c % 8][w][3][c / 8] = vhi.y;
                    continue;
                } else {
                    kx = unpack<Q8>(raw, i, false);
                    vx = unpack<Q8>(raw, i, true);
                }
                ksh[c][w] = make_uint2(pack_h2(kx.x, kx.y), pack_h2(kx.z, kx.w));
                vsh[c % 8][w][0][c / 8] = (_Float16) vx.x;
                vsh[c % 8][w][1][c / 8] = (_Float16) vx.y;
                vsh[c % 8][w][2][c / 8] = (_Float16) vx.z;
                vsh[c % 8][w][3][c / 8] = (_Float16) vx.w;'''
assert old in s
s = s.replace(old, new, 1)
open(p, "w").write(s)
print("patched", p)
