#pragma once

#include <cstdlib>

namespace strata::prefill::rdna2_exact {

inline bool is_one(const char* setting) {
    return setting && setting[0] == '1' && setting[1] == '\0';
}

inline bool enabled() {
    static const bool on = is_one(std::getenv("STRATA_HIP_RDNA2_EXACT_PREFILL"));
    return on;
}

} // namespace strata::prefill::rdna2_exact
