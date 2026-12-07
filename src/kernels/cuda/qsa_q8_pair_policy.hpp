#pragma once

#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

namespace strata::kernels::detail {

inline bool qsa_q8_pair_device(const char* arch, int wave_size) {
    return wave_size == 32 && gfx_arch_is_rdna2(arch);
}

// Only the existing pre75 chunked Q8 prefill path may use this layout. A named parity kernel,
// generic chunk selection or lane-cell override must win. The caller also checks the active device.
inline bool qsa_q8_pair_admitted(bool enabled, int kernel, bool pre75, bool lane_cell, const float* q,
                                 const QsaAttnPools& pools, int64_t cap, const QsaShapes& s,
                                 const float* scratch, int64_t n_q) {
    if (!enabled || kernel >= 0 || !pre75 || lane_cell || n_q != 32 ||
        !pools.page_table || !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale ||
        pools.k_q4 || pools.v_q4 || !q || !scratch)
        return false;
    const auto shape = qsa_real_shapes();
    return s.n_head == shape.n_head && s.n_head_kv == shape.n_head_kv && s.head_dim == shape.head_dim &&
           s.page_size == shape.page_size && cap == qsa_selection_width(kTopkMaxCells, shape) &&
           (reinterpret_cast<uintptr_t>(q) & 15u) == 0 && (reinterpret_cast<uintptr_t>(pools.v_q) & 1u) == 0 &&
           (reinterpret_cast<uintptr_t>(scratch) & 7u) == 0;
}

}  // namespace strata::kernels::detail
