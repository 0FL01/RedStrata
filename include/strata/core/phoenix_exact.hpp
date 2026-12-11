#pragma once
#include <cstdlib>
#include <cstring>

namespace strata::core {
inline bool phoenix_env_one(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] == '1';
}

// A frozen recipe for the experimental Phoenix worker. Keep the profile version and
// individual modes in the session key; thresholds and request-specific fallbacks
// (including the image expert path) are part of the recipe, not interchangeable math.
struct PhoenixPrefillPolicy {
    static constexpr int revision = 4;   // revision 3 was reserved for the isolated projection experiment
    bool frontier;
    bool mixed;
    bool dense_wmma;
    bool q4_wmma;
    bool routed_wmma;
    bool gdn_proj_l2;
    bool q5_resident_wmma;
    bool q6_k128_wmma;
};

inline const PhoenixPrefillPolicy& phoenix_prefill_policy() {
    static const PhoenixPrefillPolicy policy = [] {
        const bool mixed = phoenix_env_one("STRATA_PHOENIX_APPROX_PREFILL");
        const char* dense = std::getenv("STRATA_DENSE_QUANT_WMMA");
        const char* q4 = std::getenv("STRATA_ATTN_Q4_WMMA");
        const bool dense_wmma = mixed && (!dense || std::strcmp(dense, "0") != 0);
        const char* projection = std::getenv("STRATA_PHOENIX_GDN_PROJ_L2");
        const char* convl2 = std::getenv("STRATA_GDN_CONVL2");
        const bool gdn_proj_l2 = dense_wmma && projection && std::strcmp(projection, "1") == 0 &&
                                 !std::getenv("STRATA_GDN_CONV_SERIAL") && (!convl2 || std::atoi(convl2) == 0);
        const char* q5 = std::getenv("STRATA_PHOENIX_Q5_RESIDENT");
        const bool q5_resident_wmma = dense_wmma && q5 && std::strcmp(q5, "1") == 0;
#if defined(STRATA_PHOENIX_FRONTIER)
        const bool frontier = phoenix_env_one("STRATA_PHOENIX_FRONTIER");
#else
        constexpr bool frontier = false;
#endif
        return PhoenixPrefillPolicy{frontier, mixed, dense_wmma, q4 ? q4[0] == '1' : mixed,
                                     phoenix_env_one("STRATA_UMA_MOE_WMMA"), gdn_proj_l2, q5_resident_wmma,
                                     dense_wmma && phoenix_env_one("STRATA_PHOENIX_K1_Q6K_K128")};
    }();
    return policy;
}

inline bool phoenix_hc_bridge_requested() { return phoenix_prefill_policy().frontier; }

// Only the mapped mixed K3 path can round its Down output to BF16. Keep this
// threshold fixed for the "phoenix_k3_bf16_dm_large" snapshot mode (version 1).
inline constexpr int kPhoenixK3Bf16DmMinRows = 1792;
inline bool phoenix_k3_bf16_dm_requested() {
    const auto& policy = phoenix_prefill_policy();
    static const bool enabled = phoenix_env_one("STRATA_PHOENIX_K3_BF16_DM");
    return policy.mixed && policy.routed_wmma && enabled;
}

// The exact qualification is for gfx1103 with the pinned compiler/geometry, not all gfx11.
// Chunked GDN is not part of the mixed recipe. U4 is rejected because the union of a group
// can make a query's arithmetic depend on future queries, even with correct ID masking.
inline const char* phoenix_exact_override(bool qualified) {
    if (!qualified) return nullptr;
    const auto& policy = phoenix_prefill_policy();
    const char* gdn = std::getenv("STRATA_GDN_CHUNKED");
    if (gdn && std::atoi(gdn) != 0) return "STRATA_GDN_CHUNKED";
    if (policy.frontier) {
        const char* batch = std::getenv("STRATA_PLE_BATCH");
        if (batch && std::atoi(batch) == 0) return "STRATA_PLE_BATCH";
    }
    if (policy.mixed) {
        const char* u4 = std::getenv("STRATA_ATTN_Q4_WMMA_U4");
        if (u4 && std::strcmp(u4, "0") != 0) return "STRATA_ATTN_Q4_WMMA_U4";
        // Presence, even =0, activates these overrides. They bypass U1 or the
        // fused HC consumer without changing the requested WMMA mode.
        if (std::getenv("STRATA_PROMPT_ATTN_OLD")) return "STRATA_PROMPT_ATTN_OLD";
        if (std::getenv("STRATA_F16_RANGE")) return "STRATA_F16_RANGE";
        // A prefill CPU future bypasses the admitted routed kernel. In auto mode
        // that choice depends on timing, so it cannot be made compatible by keying
        // an environment value. Unset is off on HIP; accept the explicit off too.
        const char* share = std::getenv("STRATA_PREFILL_CPU_SHARE");
        if (share && std::strcmp(share, "0") != 0) return "STRATA_PREFILL_CPU_SHARE";
        // Both are diagnostic overrides; presence can override the recipe even at
        // =0. NOY also changes the signed-zero behavior of the output pack.
        if (std::getenv("STRATA_GDN_CONV_SERIAL")) return "STRATA_GDN_CONV_SERIAL";
        if (std::getenv("STRATA_GDN_NOY")) return "STRATA_GDN_NOY";
        if (std::getenv("STRATA_GDN_HEAD")) return "STRATA_GDN_HEAD";
        if (std::getenv("STRATA_GDN_PP")) return "STRATA_GDN_PP";
        if (std::getenv("STRATA_GDN_REC_HEADS")) return "STRATA_GDN_REC_HEADS";
        const char* pipe = std::getenv("STRATA_GDN_PIPELINE");
        if (pipe && std::atoi(pipe) == 0) return "STRATA_GDN_PIPELINE";
    } else {
        if (policy.routed_wmma) return "STRATA_UMA_MOE_WMMA";
        if (policy.q4_wmma) return "STRATA_ATTN_Q4_WMMA";
    }
    return nullptr;
}
} // namespace strata::core
