#pragma once

#include "strata/kernels/f16_bits.hpp"
#include <cuda_runtime.h>

namespace strata::kernels {

/// One full 32-lane group, both append paths. The scale is stored as FP16;
/// the codes use the unrounded FP32 delta, as in the other Q8_0 cache.
__device__ __forceinline__ int8_t kv_quantize_q8_0(float x, uint16_t& scale) {
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o, 32));
    const float d = a / 127.0f;
    scale = f16_from_f32(d);
    return d > 0.0f ? (int8_t) roundf(x * (1.0f / d)) : 0;
}

} // namespace strata::kernels
