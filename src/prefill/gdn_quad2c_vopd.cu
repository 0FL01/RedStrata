// The experimental scheduler is confined to this HIP translation unit.
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::prefill {
namespace {
constexpr int S = strata::core::kCompiledGeometry.ssm_state_size;
constexpr int HK = strata::core::kCompiledGeometry.ssm_k_heads;
constexpr int HV = strata::core::kCompiledGeometry.ssm_v_heads;
constexpr int C = strata::core::kCompiledGeometry.ssm_conv_channels;
static_assert(S == 128 && HK == 16 && HV == 32 && C == 8192);
constexpr int HT = 4, QTH = 128, QRS = 36;

#define STRATA_GDN_QUAD2C_VOPD_DEVICE
#include "gdn_quad2c.cuh"
#undef STRATA_GDN_QUAD2C_VOPD_DEVICE
}  // namespace

void launch_gdn_quad2c_vopd(float* state, const float* h, const float* gate, const float* beta,
                           float* y, int64_t T, void* stream) {
    gdn_rec_quad2c_vopd_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
}
}  // namespace strata::prefill
