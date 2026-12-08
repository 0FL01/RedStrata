#pragma once

// IQ2_XS already has the K16 FP32 scale layout. Keep its I64 whole tiles, with no
// stream-K, so split mapped roles and joined staged weights use the same reduction.
static constexpr __host__ __device__ ggml_cuda_mmq_config strata_mmq_iq1m_config(int J, bool fallback) {
    auto c = ggml_cuda_mmq_get_config_rdna3(GGML_TYPE_IQ2_XS, J, fallback);
    if (c.type == GGML_TYPE_IQ2_XS && c.I == 64) c.type = GGML_TYPE_IQ1_M;
    else c.type = GGML_TYPE_COUNT;
    return c;
}
