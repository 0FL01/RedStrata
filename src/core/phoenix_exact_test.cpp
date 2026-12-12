#include "strata/core/phoenix_exact.hpp"
#include <cstring>
#include <cstdio>
#include <initializer_list>

static void env(const char* key, const char* value) {
#if defined(_WIN32)
    _putenv_s(key, value ? value : "");
#else
    if (value) setenv(key, value, 1); else unsetenv(key);
#endif
}
static void require(bool ok) { if (!ok) std::abort(); }
// The worker freezes the arithmetic policy at first use. CTest runs each
// distinct startup configuration in a fresh process, just as serve does.
int main(int argc, char** argv) {
    using namespace strata::core;
    for (const char* key : {"STRATA_PHOENIX_APPROX_PREFILL", "STRATA_PHOENIX_FRONTIER", "STRATA_UMA_MOE_WMMA",
                            "STRATA_ATTN_Q4_WMMA", "STRATA_GDN_CHUNKED", "STRATA_ATTN_Q4_WMMA_U4", "STRATA_PLE_BATCH",
                            "STRATA_PROMPT_ATTN_OLD", "STRATA_F16_RANGE", "STRATA_PREFILL_CPU_SHARE", "STRATA_GDN_HEAD",
                            "STRATA_GDN_CONV_SERIAL", "STRATA_GDN_NOY", "STRATA_GDN_PP", "STRATA_GDN_REC_HEADS",
                            "STRATA_GDN_PIPELINE", "STRATA_DENSE_QUANT_WMMA"}) env(key, nullptr);
    // Distinguish presence from enabled value and keep the exact override spelling.
    for (const char* key : {"STRATA_GDN_NOY", "STRATA_GDN_HEAD", "STRATA_GDN_PP", "STRATA_GDN_REC_HEADS",
                            "STRATA_GDN_PIPELINE"}) {
        env(key, "0");
        const GdnPrefillPolicy profile;
        require(!profile.quad2c() && !std::strcmp(profile.override_name, key));
        require(!profile.no_y && !profile.head && profile.columns() == 0);
        env(key, nullptr);
    }
    env("STRATA_GDN_HEAD", "1");
    env("STRATA_GDN_PP", "2");
    env("STRATA_GDN_NOY", "1");
    const GdnPrefillPolicy installed;
    require(installed.head && installed.columns() == 2 && installed.no_y && !installed.quad2c());
    env("STRATA_GDN_REC_HEADS", "0");
    const GdnPrefillPolicy serial;
    require(serial.serial && !serial.head && serial.columns() == 0);
    for (const char* key : {"STRATA_GDN_HEAD", "STRATA_GDN_PP", "STRATA_GDN_NOY", "STRATA_GDN_REC_HEADS"}) env(key, nullptr);
    require(GdnPrefillPolicy{}.quad2c());
    require(argc == 1 || argc == 3);
    const char* expected = nullptr;
    bool mixed = false;
    if (argc == 3) {
        mixed = std::strcmp(argv[1], "mixed") == 0;
        if (mixed) {
            env("STRATA_PHOENIX_APPROX_PREFILL", "1");
            env("STRATA_PHOENIX_FRONTIER", "1");
            env("STRATA_UMA_MOE_WMMA", "1");
            if (std::strcmp(argv[2], "ok") != 0) {
                expected = argv[2];
                env(expected, std::strcmp(expected, "STRATA_PLE_BATCH") == 0 ? "0" : "1");
            }
        } else {
            env(argv[1], argv[2]);
            if (std::atoi(argv[2]) != 0) expected = argv[1];
        }
    }
    env("STRATA_PHOENIX_HC_WRITE_Q8", "1");
    env("STRATA_PHOENIX_HC_SILU_Q8", "0");
    env("STRATA_PHOENIX_QSA_INTERVAL_RESCORE", "1");
    env("STRATA_PHOENIX_QSA_QPREP", "10");
    env("STRATA_PHOENIX_K3_BF16_DM", "1");
    env("STRATA_GDN_WAVE_NORM", "1");
    env("STRATA_GDN_QUAD2C_VOPD", "10");
    require(!phoenix_exact_override(false));
    const char* rejected = phoenix_exact_override(true);
    require(expected ? rejected && std::strcmp(expected, rejected) == 0 : !rejected);
    const auto& policy = phoenix_prefill_policy();
    require(policy.mixed == mixed && policy.dense_wmma == mixed);
    if (mixed) require(policy.routed_wmma && policy.q4_wmma);
    require(!policy.qprep && policy.interval_rescore == mixed && policy.k3_bf16_dm == mixed);
    require(!policy.vopd && policy.wave_norm == policy.frontier);
    env("STRATA_PHOENIX_QSA_QPREP", "1");
    env("STRATA_PHOENIX_QSA_INTERVAL_RESCORE", "0");
    require(!phoenix_prefill_policy().qprep && phoenix_prefill_policy().interval_rescore == mixed);
    require(policy.hc_write_q8 && !policy.hc_silu_q8);
    env("STRATA_PHOENIX_HC_WRITE_Q8", "0");
    env("STRATA_PHOENIX_HC_SILU_Q8", "1");
    const PhoenixPrefillPolicy changed;
    require(!changed.hc_write_q8 && changed.hc_silu_q8);
    require(changed.qprep == mixed && !changed.interval_rescore);
#if defined(STRATA_PHOENIX_FRONTIER)
    require(policy.frontier == mixed);
#else
    require(!policy.frontier);
#endif
    env("STRATA_PHOENIX_APPROX_PREFILL", mixed ? "0" : "1");
    require(phoenix_prefill_policy().mixed == mixed);
    std::puts("phoenix_exact_test: qualified override rejection and retained profiles OK");
}
