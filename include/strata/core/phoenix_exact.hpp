#pragma once
#include <cstdlib>

namespace strata::core {
// This is the existing qualified gfx1103/compiler/geometry policy, not an architecture-wide ban.
// Return the incompatible override so startup can fail before allocating model state.
inline const char* phoenix_exact_override(bool qualified) {
    if (!qualified) return nullptr;
    const char* uma = std::getenv("STRATA_UMA_MOE_WMMA");
    if (uma && uma[0] == '1') return "STRATA_UMA_MOE_WMMA";
    const char* q4 = std::getenv("STRATA_ATTN_Q4_WMMA");
    if (q4 && q4[0] == '1') return "STRATA_ATTN_Q4_WMMA";
    return nullptr;
}
} // namespace strata::core
