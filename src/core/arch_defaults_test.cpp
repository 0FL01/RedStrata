// src/core/arch_defaults_test.cpp - the per-architecture default table (no GPU needed).
#include "strata/core/arch_defaults.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main() {
    using namespace strata::core;
    using namespace strata::kernels;
    unset("STRATA_RDNA2_DEFAULTS");
    for (const char* a : {"gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
                          "gfx1031:sramecc-:xnack-"}) {
        CHECK(gfx_arch_is_rdna2(a));
        CHECK(!gfx_arch_is_rdna3(a) && !gfx_arch_is_gfx11_wmma(a));
        const auto t = arch_default_env(a);
        CHECK(t.size() == 2);
        for (const auto& kv : t) {
            CHECK(kv.first == "STRATA_TSUM" || kv.first == "STRATA_RDNA3_IQ_W2_OWNER8");
            CHECK(kv.second == "1");
        }
    }
    for (const char* a : {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1103:xnack-"}) {
        CHECK(gfx_arch_is_rdna3(a) && gfx_arch_is_gfx11_wmma(a));
        CHECK(!gfx_arch_is_rdna2(a));
        CHECK(arch_default_env(a).empty());
    }
    for (const char* a : {"gfx906", "gfx1010", "gfx1011", "gfx1012", "gfx1150", "gfx1151", "gfx1152",
                          "gfx1200", "gfx1201", "gfx1037", "gfx10310", "gfx11030", "gfx110", "gfx1103-foo", ""}) {
        CHECK(!gfx_arch_is_rdna2(a) && !gfx_arch_is_rdna3(a) && !gfx_arch_is_gfx11_wmma(a));
        CHECK(arch_default_env(a).empty());
    }
    CHECK(arch_default_env(nullptr).empty());
    CHECK(!gfx_arch_is_rdna2(nullptr) && !gfx_arch_is_rdna3(nullptr));
    put("STRATA_RDNA2_DEFAULTS", "0");
    CHECK(arch_default_env("gfx1031").empty());
    CHECK(apply_arch_defaults("gfx1031").empty());
    unset("STRATA_RDNA2_DEFAULTS");
    // Explicit user values win; only absent settings are installed.
    put("STRATA_TSUM", "0");
    unset("STRATA_RDNA3_IQ_W2_OWNER8");
    const auto set = apply_arch_defaults("gfx1031");
    CHECK(std::string(std::getenv("STRATA_TSUM")) == "0");
    const char* owner = std::getenv("STRATA_RDNA3_IQ_W2_OWNER8");
    CHECK(owner != nullptr && std::string(owner) == "1");
    CHECK(set.size() == 1 && set[0] == "STRATA_RDNA3_IQ_W2_OWNER8");
    CHECK(apply_arch_defaults("gfx1031").empty());
    unset("STRATA_TSUM");
    unset("STRATA_RDNA3_IQ_W2_OWNER8");
    std::printf(fails ? "arch_defaults_test: %d FAILED\n" : "arch_defaults_test: OK\n", fails);
    return fails ? 1 : 0;
}
