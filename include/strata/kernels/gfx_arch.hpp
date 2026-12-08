// Supported AMD architecture predicates. Exact names may carry HIP feature suffixes.
#pragma once

#include <cstddef>
#include <cstring>
#include <initializer_list>

namespace strata::kernels {

/// `gcn` is hipDeviceProp_t::gcnArchName ("gfx1103", or "gfx1103:sramecc-:xnack-"): true when it is exactly `name`.
inline bool gfx_arch_is(const char* gcn, const char* name) {
    if (gcn == nullptr) return false;
    const std::size_t n = std::strlen(name);
    return std::strncmp(gcn, name, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}

/// The gfx11 targets the matrix-core kernels (prompt GEMM / attention / scorer / fused experts) are compiled for.
inline bool gfx_arch_is_gfx11_wmma(const char* gcn) {
    return gfx_arch_is(gcn, "gfx1100") || gfx_arch_is(gcn, "gfx1101") || gfx_arch_is(gcn, "gfx1102") || gfx_arch_is(gcn, "gfx1103");
}

/// RDNA2 (gfx1030 RX 6800 / 6900, gfx1031 RX 6700 XT, gfx1032 RX 6600, gfx1033 Van Gogh, gfx1034 RX 6500 / 6400,
/// gfx1035 / gfx1036 Ryzen 6000 / 7000 iGPUs): one wave32 ISA with 64 KiB LDS, v_dot4_i32_i8 and DPP8. Device code
/// names the same targets (hip_compat/intrinsics.hpp; ggml's RDNA2 macro).
inline bool gfx_arch_is_rdna2(const char* gcn) {
    for (const char* name : {"gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036"})
        if (gfx_arch_is(gcn, name)) return true;
    return false;
}

/// RDNA3: Navi 31/32/33 and Phoenix/Hawk Point. RDNA3.5 (gfx115x) is a separate family.
inline bool gfx_arch_is_rdna3(const char* gcn) {
    return gfx_arch_is(gcn, "gfx1100") || gfx_arch_is(gcn, "gfx1101") || gfx_arch_is(gcn, "gfx1102") ||
           gfx_arch_is(gcn, "gfx1103");
}

}  // namespace strata::kernels
