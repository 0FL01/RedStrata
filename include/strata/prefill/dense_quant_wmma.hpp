#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill {

/// Returns true when register-held quantized FP16 WMMA dense GEMM will handle this projection
/// under STRATA_PHOENIX_APPROX_PREFILL=1 (so fused Q8_1 MMQ producers do not bypass FP16 inputs).
bool dense_quant_wmma_handles(int ggml_type, int64_t T, int64_t N, int64_t K);

/// Quality-preserving register-held quantized FP16 WMMA dense GEMM for RDNA3 (gfx11):
/// Y[T, N] = beta * Y[T, N] + X[T, K] * dequant(W[N, K])^T
///
/// Decodes Q5_K (13), Q6_K (14), and Q8_0 (8, N>=512) directly into lane VGPRs (zero weight LDS,
/// zero DRAM dequant scratch) using Gufo's RDNA3 K16 parity exchange (`v_permlanex16`), 1 MiB
/// L2-aware X-group raster scheduling, FP32 WMMA accumulation, and coalesced float4 LDS epilogue.
///
/// Active only when STRATA_PHOENIX_APPROX_PREFILL=1 (and STRATA_DENSE_QUANT_WMMA != 0) on gfx11.
/// Returns false when the shape, type, or device is not covered so the caller falls through cleanly.
bool try_dense_quant_wmma_f16(const uint16_t* X, int ggml_type, const void* W_blocks,
                              float* Y, int64_t T, int64_t N, int64_t K,
                              int64_t ldy, float beta, int64_t ldx, void* stream);

#if defined(STRATA_PHOENIX_GDN_PROJ_L2)
// Experimental q4_lite GDN: [T,2048] FP16 X / [2048,8192] native Q5_K / [4,8192] FP32 taps.
// First launch writes the interior of H and at most 6*ceil(T/64)*8192 floats to seam.
// On success the same stream must finish the seams and history before H is consumed.
bool try_dense_q5k_gdn_proj_l2(const uint16_t* X, const void* W, const float* taps,
                               float* seam, size_t seam_floats, float* H, int64_t T, void* stream);
void dense_q5k_gdn_finish_l2(float* history, const float* seam, const float* taps, float* H, int64_t T, void* stream);

/// Frontier GDN: project native Q5_K Z from [T,2048] FP16 x, then use each Z tile to normalize and gate the
/// preceding recurrence's contiguous [T,4096] FP32 raw output. Writes FP16 y with stride ld, never stores Z.
/// The caller must pre-admit the B2 recurrence and resident projection for this T and use the same stream.
void dense_z_retire(const void* w, const uint16_t* x, uint16_t* y, int T, int ld,
                    const float* raw, float*, const float* gamma, float eps, void* stream);
#endif

/// Quality-preserving fused hyper-connection read for native Q6_K up-projection on RDNA3 (gfx11):
///   g[t, c, d] = dot(lo16[t, :], dequant_q6k(W_q6k[c * N_embd + d, :]))
///   mixed[t, d] = (1 / HC) * sum_{c=0..HC-1} (R[t, c * N_embd + d] * rs[t, c] * w_norm[c * N_embd + d] * sigm(g[t, c, d]))
/// Eliminates m.gated (67.1 MB/half @ T=2048) DRAM round-trips; consumes precomputed m.lo16 (1 MB).
/// Active only when STRATA_PHOENIX_APPROX_PREFILL=1 (and STRATA_DENSE_QUANT_WMMA != 0) on gfx11.
bool try_dense_q6k_hc_upmix_f16(const uint16_t* lo16, int wu_type, const void* W_q6k,
                                const float* R, const float* rs, const float* w_norm,
                                float* mixed, uint16_t* mixed_bf, uint16_t* mixed_h, uint16_t* mixed_bf_lo,
                                int64_t T, int64_t N_embd, int64_t LR, int64_t HC, void* stream);

/// Frontier compact HC read: the Q6_K up/mix projection consumes [T,4,2048] BF16 Rb instead of FP32 R.
/// Admission covers the dense kernel and FP16 lo16; the caller checks residual ownership and buffer sizes.
bool hc_bridge_k1_ready(const uint16_t* lo16, const void* w, int64_t T);
bool hc_bridge_k1(const uint16_t* lo16, const void* w, const uint16_t* Rb, const float* rs,
                  const float* norm, float* mix, uint16_t* bf, uint16_t* h, int64_t T, void* stream);

}  // namespace strata::prefill
