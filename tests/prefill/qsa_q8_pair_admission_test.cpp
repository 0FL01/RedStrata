#include "strata/prefill/rdna2_exact.hpp"
// Host-only admission table for the opt-in Q8 prefill leaf. No HIP allocation or device discovery.
#include "qsa_q8_pair_policy.hpp"

#include <cstdio>

using namespace strata::kernels;

int main() {
    int failures = 0;
    int cases = 0;
    const auto check = [&](const char* label, bool actual, bool expected) {
        ++cases;
        if (actual != expected) {
            std::fprintf(stderr, "%s: expected %d, got %d\n", label, expected, actual);
            ++failures;
        }
    };
    for (const char* setting : {static_cast<const char*>(nullptr), "", "0", "10", "true", "4"})
        check("opt-in must be exactly 1", strata::prefill::rdna2_exact::is_one(setting), false);
    check("explicit opt-in", strata::prefill::rdna2_exact::is_one("1"), true);

    for (const char* arch : {"gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036:xnack-"}) {
        check(arch, detail::qsa_q8_pair_device(arch, 32), true);
        check(arch, detail::qsa_q8_pair_device(arch, 64), false);
    }
    for (const char* arch : {static_cast<const char*>(nullptr), "gfx906", "gfx1012", "gfx1037", "gfx10310", "gfx1103"})
        check("other device", detail::qsa_q8_pair_device(arch, 32), false);

    alignas(16) float q[8] = {}, scratch[8] = {};
    alignas(2) int8_t payload[4] = {};
    uint16_t scale = 0;
    int32_t page = 0;
    const auto shape = qsa_real_shapes();
    const auto cap = qsa_selection_width(kTopkMaxCells, shape);
    QsaAttnPools pools{};
    pools.k_q = pools.v_q = payload;
    pools.k_scale = pools.v_scale = &scale;
    pools.page_table = &page;
    const auto eligible = [&](const QsaAttnPools& p, bool enabled = true, int kernel = -1, bool pre75 = true,
                               bool lane_cell = false, int64_t n_q = 32) {
        return detail::qsa_q8_pair_admitted(enabled, kernel, pre75, lane_cell, q, p, cap, shape, scratch, n_q);
    };
    check("full Q8 prompt tile", eligible(pools), true);
    check("off", eligible(pools, false), false);
    check("explicit generic parity kernel", eligible(pools, true, 0), false);
    check("explicit pre75 parity kernel", eligible(pools, true, 1), false);
    check("no pre75 (including STRATA_ATTN_PRE75=0)", eligible(pools, true, -1, false), false);
    check("lane-cell override", eligible(pools, true, -1, true, true), false);
    for (int n_q : {0, 1, 31, 33, 64})
        check("not a full 32-query tile", eligible(pools, true, -1, true, false, n_q), false);

    auto other = pools;
    other.k_q = nullptr;
    check("FP16 K (or absent K)", eligible(other), false);
    other = pools;
    other.v_q = payload + 1;
    check("unaligned V", eligible(other), false);
    other.v_q = nullptr;
    check("FP16 V (or absent V)", eligible(other), false);
    other = pools;
    other.v_q4 = reinterpret_cast<const uint8_t*>(payload);
    check("Q8 K and Q4 V", eligible(other), false);
    other.k_q4 = other.v_q4;
    check("packed Q4 K/V", eligible(other), false);
    other = pools;
    other.k_scale = nullptr;
    check("missing K scales", eligible(other), false);
    other = pools;
    other.v_scale = nullptr;
    check("missing V scales", eligible(other), false);
    other = pools;
    other.page_table = nullptr;
    check("missing page table", eligible(other), false);
    check("unaligned query", detail::qsa_q8_pair_admitted(true, -1, true, false, q + 1, pools, cap, shape, scratch, 32), false);
    check("unaligned scratch", detail::qsa_q8_pair_admitted(true, -1, true, false, q, pools, cap, shape, scratch + 1, 32), false);
    check("nonstandard cap", detail::qsa_q8_pair_admitted(true, -1, true, false, q, pools, cap - 1, shape, scratch, 32), false);
    for (auto dim : {&QsaShapes::n_head, &QsaShapes::n_head_kv, &QsaShapes::head_dim, &QsaShapes::page_size}) {
        auto wrong = shape;
        ++(wrong.*dim);
        check("nonstandard geometry", detail::qsa_q8_pair_admitted(true, -1, true, false, q, pools, cap, wrong, scratch, 32), false);
    }
    std::printf("Q8 pair admission: %d/%d cases passed\n", cases - failures, cases);
    return failures != 0;
}
