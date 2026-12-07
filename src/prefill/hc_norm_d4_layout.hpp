#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::prefill::detail {
// This experiment's view of GGML's D4 image; the stock quantizer TU checks its ABI.
struct HcD4Block {
    float d4[4];
    int8_t qs[128];
};
static_assert(sizeof(HcD4Block) == 144 && offsetof(HcD4Block, qs) == 16);
}  // namespace strata::prefill::detail
