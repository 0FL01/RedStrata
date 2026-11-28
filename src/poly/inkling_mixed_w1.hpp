#pragma once

#include <cstdint>

namespace strata::kernels {
struct MmvqSlots;
}

namespace strata::poly {

// The caller selects an RDNA2 device. False means no launch: unsupported format, shape, or slot buffers.
bool inkling_mixed_w1_slots(uint32_t type, const kernels::MmvqSlots& slots, int count, int n_in, int n_out, void* stream);

}  // namespace strata::poly
