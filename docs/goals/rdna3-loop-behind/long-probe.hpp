#pragma once

#include <array>
#include <cstdint>

namespace strata::poly::long_probe {

inline constexpr int visits = 48, heads = 24, head_width = 128, query = heads * head_width;
inline constexpr int relative = heads * 16, kv_bytes = 2 * (1024 + 64);
inline constexpr std::array layers{10, 11, 16, 17};

struct Visit {
    std::array<float, query> attention, q, gate;
    std::array<float, relative> rel;
    std::array<float, heads> sink;
    std::array<uint8_t, kv_bytes> current, previous;
    bool seen = false;
};

struct Probe {
    int depth, layer, mask;
    int64_t pos;
    int redirects = 0;
    std::array<Visit, visits> tape;
};

extern Probe* active;

}  // namespace strata::poly::long_probe
