// Include at global scope in a CPU translation unit. Scratch format, little-endian.
#pragma once

#include "ggml.h"
#include "strata/kernels/native_mmvq.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::poly {

inline std::size_t lab_sign_bytes(int ni, int no) {
    if (ni <= 0 || ni % 64 || no <= 0) throw std::invalid_argument("invalid sign-shadow matrix shape");
    return std::size_t(ni / 64) * no * 10;
}

inline void lab_sign_pack(const uint8_t* src, int ggml_type, int ni, int no, uint8_t* dst) {
    const std::size_t total = lab_sign_bytes(ni, no) / 10;
    const auto type = static_cast<enum ggml_type>(ggml_type);
    const auto dequant = ggml_get_type_traits(type)->to_float;
    if (!dequant || ni % ggml_blck_size(type)) throw std::invalid_argument("invalid sign-shadow source format");
    const std::size_t stride = ggml_row_size(type, ni);
    std::vector<float> row(ni);
    uint8_t* scales = dst + total * 8;
    for (int r = 0; r < no; ++r) {
        dequant(src + r * stride, row.data(), ni);
        for (int k = 0; k < ni / 64; ++k) {
            const std::size_t g = std::size_t(r) * (ni / 64) + k;
            const float* values = row.data() + k * 64;
            uint32_t mask[2]{};
            float norm = 0.f;
            for (int j = 0; j < 64; ++j) {
                norm += std::abs(values[j]);
                mask[j / 32] |= uint32_t(values[j] >= 0.f) << (j % 32);
            }
            const ggml_fp16_t scale = ggml_fp32_to_fp16(norm / 64.f);
            std::memcpy(dst + g * 8, mask, sizeof(mask));
            std::memcpy(scales + g * 2, &scale, sizeof(scale));
        }
    }
}

void lab_sign_slots(const kernels::MmvqSlots& s, int count, int ni, int no, void* stream);

} // namespace strata::poly
