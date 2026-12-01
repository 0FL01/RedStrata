#pragma once

#include <cstdint>

#include "strata/kernels/native_mmvq.hpp"

namespace strata::kernels {

// Host-built descriptor for a single slot launch. Only the matrix identity is shared;
// the original index still selects the activation and the independently scattered output.
struct SlotGroups {
    uint8_t start[kMmvqSlotsMax + 1]{};
    uint8_t slot[kMmvqSlotsMax]{};
    int count = 0;
    int largest = 0;
};

#if defined(__HIP_PLATFORM_AMD__)
void iq_rdna3_ragged_slots(int type, const MmvqSlots& slots, const SlotGroups& groups, void* stream);
#endif

inline SlotGroups slot_groups(const MmvqSlots& slots, int count) {
    SlotGroups g;
    uint32_t done = 0;
    int end = 0;
    for (int i = 0; i < count; ++i) {
        if (done & (uint32_t{1} << i)) continue;
        const int first = end;
        for (int j = i; j < count; ++j) {
            if (slots.w[i] != slots.w[j]) continue;
            g.slot[end++] = static_cast<uint8_t>(j);
            done |= uint32_t{1} << j;
        }
        g.start[++g.count] = static_cast<uint8_t>(end);
        if (end - first > g.largest) g.largest = end - first;
    }
    return g;
}

} // namespace strata::kernels
