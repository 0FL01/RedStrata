#pragma once
#include <cstdlib>
#include <cstring>

namespace strata::core {
inline bool phoenix_env_one(const char* name, bool fallback = false) {
    const char* v = std::getenv(name);
    return v ? v[0] == '1' : fallback;
}

// Some older options accept any value starting with 1; newer recipe entries
// require the literal string. Do not silently widen admission for those entries.
inline bool phoenix_literal_one(const char* name) {
    const char* v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
}

// Resolve the same modes for admission, execution and SAVE. In particular,
// HEAD=0, PP=0 and NOY=0 still opt out of the qualified quad2c default.
struct GdnPrefillPolicy {
    bool conv_serial = std::getenv("STRATA_GDN_CONV_SERIAL") != nullptr;
    bool conv_l2 = mode("STRATA_GDN_CONVL2") != 0;
    bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    bool pipeline = mode("STRATA_GDN_PIPELINE", 1) != 0;
    int chunked = mode("STRATA_GDN_CHUNKED");
    bool head;
    int pp;
    bool no_y;
    const char* override_name;

    GdnPrefillPolicy() {
        const char* h = std::getenv("STRATA_GDN_HEAD");
        const char* columns = std::getenv("STRATA_GDN_PP");
        const char* skip_y = std::getenv("STRATA_GDN_NOY");
        head = !serial && h && std::atoi(h) != 0;
        pp = columns ? std::atoi(columns) : 0;
        no_y = skip_y && std::atoi(skip_y) != 0;
        override_name = skip_y ? "STRATA_GDN_NOY" : h ? "STRATA_GDN_HEAD" : columns ? "STRATA_GDN_PP" :
                        serial ? "STRATA_GDN_REC_HEADS" : !pipeline ? "STRATA_GDN_PIPELINE" : nullptr;
    }

    int columns() const { return !head || !pp ? 0 : pp == 2 ? 2 : 1; }
    bool quad2c() const { return !override_name; }

private:
    static int mode(const char* key, int fallback = 0) {
        const char* value = std::getenv(key);
        return value ? std::atoi(value) : fallback;
    }
};

inline const GdnPrefillPolicy& gdn_prefill_policy() {
    static const GdnPrefillPolicy policy;
    return policy;
}

// Process-wide choices only. Geometry, placement, image and chunk fallbacks
// stay at the call sites; they must never change the worker's snapshot key.
struct PhoenixPrefillPolicy {
    static constexpr int revision = 4;
#if defined(STRATA_PHOENIX_FRONTIER)
    bool frontier = phoenix_env_one("STRATA_PHOENIX_FRONTIER");
#else
    bool frontier = false;
#endif
    bool mixed = phoenix_env_one("STRATA_PHOENIX_APPROX_PREFILL");
    bool dense_wmma = mixed && !dense_disabled();
    bool q4_wmma = phoenix_env_one("STRATA_ATTN_Q4_WMMA", mixed);
    bool routed_wmma = phoenix_env_one("STRATA_UMA_MOE_WMMA");
    bool gdn_proj_l2 = dense_wmma && phoenix_literal_one("STRATA_PHOENIX_GDN_PROJ_L2") &&
                       !gdn_prefill_policy().conv_serial && !gdn_prefill_policy().conv_l2;
    bool q5_resident_wmma = dense_wmma && phoenix_literal_one("STRATA_PHOENIX_Q5_RESIDENT");
    bool q6_k128_wmma = dense_wmma && phoenix_env_one("STRATA_PHOENIX_K1_Q6K_K128");
    bool wave_norm = frontier && phoenix_literal_one("STRATA_GDN_WAVE_NORM");
    bool vopd = frontier && phoenix_literal_one("STRATA_GDN_QUAD2C_VOPD");
    bool qprep = dense_wmma && phoenix_literal_one("STRATA_PHOENIX_QSA_QPREP");
    bool interval_rescore = dense_wmma && phoenix_literal_one("STRATA_PHOENIX_QSA_INTERVAL_RESCORE");
    bool k3_bf16_dm = mixed && routed_wmma && phoenix_env_one("STRATA_PHOENIX_K3_BF16_DM");
    bool hc_f16 = phoenix_env_one("STRATA_HC_FUSE_F16");
    bool hc_write_q8 = phoenix_env_one("STRATA_PHOENIX_HC_WRITE_Q8");
    bool hc_silu_q8 = phoenix_env_one("STRATA_PHOENIX_HC_SILU_Q8");
    bool q8_reuse = phoenix_env_one("STRATA_PHOENIX_Q8_REUSE");
    bool mmq_tiles = phoenix_literal_one("STRATA_PHOENIX_MMQ_TILES");
    bool gr_mix_trim = phoenix_env_one("STRATA_PHOENIX_GR_MIX_TRIM");
    bool swiglu_q8 = phoenix_env_one("STRATA_PHOENIX_SWIGLU_Q8");

private:
    static bool dense_disabled() {
        const char* v = std::getenv("STRATA_DENSE_QUANT_WMMA");
        return v && std::strcmp(v, "0") == 0;
    }
};

inline const PhoenixPrefillPolicy& phoenix_prefill_policy() {
    static const PhoenixPrefillPolicy policy;
    return policy;
}

// Only the mapped mixed K3 path can round its Down output to BF16. Keep this
// threshold fixed for the "phoenix_k3_bf16_dm_large" snapshot mode (version 1).
inline constexpr int kPhoenixK3Bf16DmMinRows = 1792;

// The exact qualification is for gfx1103 with the pinned compiler/geometry, not all gfx11.
// Chunked GDN is not part of the mixed recipe. U4 is rejected because the union of a group
// can make a query's arithmetic depend on future queries, even with correct ID masking.
inline const char* phoenix_exact_override(bool qualified) {
    if (!qualified) return nullptr;
    const auto& policy = phoenix_prefill_policy();
    const auto& gdn = gdn_prefill_policy();
    if (gdn.chunked) return "STRATA_GDN_CHUNKED";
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
        if (gdn.conv_serial) return "STRATA_GDN_CONV_SERIAL";
        if (gdn.override_name) return gdn.override_name;
    } else {
        if (policy.routed_wmma) return "STRATA_UMA_MOE_WMMA";
        if (policy.q4_wmma) return "STRATA_ATTN_Q4_WMMA";
    }
    return nullptr;
}
} // namespace strata::core
