#pragma once

#include <cstdint>

namespace strata::kernels {

// Derived per-block metadata for the bound-certified Q8_4x32 QSA proxy cache.
// Each completed 128-dim FP32 pooled key is quantized into 4 groups of 32 int8 codes
// with 4 FP16 scales packed into s01/s23, a rigorously rounded-up FP32 error radius c_b,
// and an outward-rounded FP32 upper bound norm_kh >= ||k_hat||_2.
struct alignas(16) QsaQ8Meta {
    uint32_t s01;
    uint32_t s23;
    float c_b;
    float norm_kh;
};
static_assert(sizeof(QsaQ8Meta) == 16, "QsaQ8Meta must stay 16 bytes");

constexpr float kQsaQ8MaxK = 1e6f;
constexpr float kQsaQ8MaxQ = 1e6f;
constexpr double kQsaQ8DotGamma = 12.0 * (1.0 / 16777216.0);  // > gamma_9 = 9u / (1 - 9u) for 4 local + 5 XOR rounds

} // namespace strata::kernels
