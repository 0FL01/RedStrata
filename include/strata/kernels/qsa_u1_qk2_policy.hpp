#pragma once
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/phoenix_exact.hpp"

namespace strata::kernels {
inline bool u1_qk2_requested() { return core::phoenix_prefill_policy().frontier; }
inline constexpr char kU1Qk2Key[] = "phoenix_u1_qk2_q4gqa8_group32_rowdepth_v2";
inline constexpr int kU1Qk2MinPos = 32000, kU1Qk2EndPos = 200000;

bool arm_u1_qk2(int device, const QsaShapes&);
bool u1_qk2_effective();
// False means no launch/no writes.
bool try_u1_qk2(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t,
                const QsaShapes&, float*, int64_t, void*);
} // namespace strata::kernels
