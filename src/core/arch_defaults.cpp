// src/core/arch_defaults.cpp - see include/strata/core/arch_defaults.hpp.
#include "strata/core/arch_defaults.hpp"

#include "strata/kernels/gfx_arch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch) {
    std::vector<std::pair<std::string, std::string>> t;
    if (strata::kernels::gfx_arch_is_rdna2(gcn_arch)) {
        // gfx1030-gfx1036 (RDNA2): decode switches measured on an RX 6700 XT (gfx1031), Qwen4-35B-A3B UD-IQ3_S, native
        // MTP W2, 32K: the same window hashes and the same 512 token IDs with and without them; together -0.37 / -0.39 ms
        // of a ~19 ms verify window in two ABAB series (docs/goals/H-qwen4-decode-roofline).
        const char* off2 = std::getenv("STRATA_RDNA2_DEFAULTS");
        if (off2 != nullptr && off2[0] == '0') return t;
        t = {
            {"STRATA_TSUM", "1"},                  // several warp sums as one transposed butterfly (S26)
            {"STRATA_RDNA3_IQ_W2_OWNER8", "1"},    // the W2 IQ gate/up rows, one owner per 8 rows (2048 x 512 experts only)
        };
        return t;
    }
    return t;
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch) {
    std::vector<std::string> set;
    for (const auto& kv : arch_default_env(gcn_arch)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        std::fprintf(stderr, "strata: RDNA2: %zu exact speed switches on by default "
                             "(STRATA_RDNA2_DEFAULTS=0 turns them off; a switch you set is kept): ", set.size());
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    return set;
}

}  // namespace strata::core
