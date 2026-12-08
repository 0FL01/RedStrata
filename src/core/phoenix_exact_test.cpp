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
int main() {
    for (const char* key : {"STRATA_UMA_MOE_WMMA", "STRATA_ATTN_Q4_WMMA"}) {
    for (const char* off : std::initializer_list<const char*>{nullptr, "", "0"}) {
        env(key, off);
        require(!strata::core::phoenix_exact_override(true));
    }
    env(key, "1");
    require(!strata::core::phoenix_exact_override(false));
    require(std::strcmp(strata::core::phoenix_exact_override(true), key) == 0);
    env(key, nullptr);
    }
    std::puts("phoenix_exact_test: qualified override rejection and retained profiles OK");
}
