// Independent scalar reader of the packed matrix and the native 36-byte Q8_1 block layout.
#pragma once

#include "sign-host.inc"

namespace strata::poly {

inline double lab_sign_reference_row(const uint8_t* w, const uint8_t* x, int row, int ni, int no,
                                    double* sum_abs = nullptr) {
    const int blocks = ni / 32;
    const auto* scales = w + std::size_t(no) * blocks * 4;
    double sum = 0.;
    double magnitude = 0.;
    for (int k = 0; k < blocks; ++k) {
        const auto i = std::size_t(row) * blocks + k;
        const auto* activation = x + 36 * k;
        uint32_t word;
        ggml_fp16_t sw, sx;
        std::memcpy(&word, w + i * 4, sizeof(word));
        std::memcpy(&sw, scales + (i / 2) * 2, sizeof(sw));
        std::memcpy(&sx, activation, sizeof(sx));
        const auto* codes = reinterpret_cast<const int8_t*>(activation + 4);
        int dot = 0;
        for (int j = 0; j < 32; ++j) dot += ((word >> j) & 1u) ? int(codes[j]) : -int(codes[j]);
        const double contribution = double(ggml_fp16_to_fp32(sw)) * ggml_fp16_to_fp32(sx) * dot;
        sum += contribution;
        magnitude += std::abs(contribution);
    }
    if (sum_abs) *sum_abs = magnitude;
    return sum;
}

} // namespace strata::poly
