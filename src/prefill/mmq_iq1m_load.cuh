#pragma once

// The pin's IQ1 grid has values 0,1,2 instead of -1,0,1. With delta = +/- 1/8,
// the signed LDS bytes are exactly 8*(grid-1) +/- 1. This is unpacking, not
// requantizing. The stock K16 dot then multiplies by (d * odd_scale / 8) and
// the activation's FP32 D4 scale. No rounded activation sums are needed.
template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void strata_mmq_load_tiles_iq1m(
        const char* __restrict__ x, int* __restrict__ tile, int kbx0, int i_max, int stride) {
    static_assert(IQ1M_DELTA == 0.125f && sizeof(block_iq1_m) == 56 && QK_K == 256);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int I = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int nthreads = ggml_cuda_mmq_get_nthreads(type, J, fallback);
    constexpr int lanes_per_row = QK_K / 32;
    const int lane = threadIdx.x % lanes_per_row;
    float* ds = reinterpret_cast<float*>(tile + 2 * MMQ_TILE_NE_K);
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nthreads / lanes_per_row) {
        const int row = i0 + (threadIdx.y * warp_size + threadIdx.x) / lanes_per_row;
        const int src_row = fallback ? min(row, i_max) : row;
        const auto* b = reinterpret_cast<const block_iq1_m*>(x) + kbx0 + src_row * stride;
        const uint32_t qs = get_int_b4(b->qs, lane);
        const uint32_t qh = b->qh[2 * lane] | (uint32_t(b->qh[2 * lane + 1]) << 8);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t h = (qh >> (4 * l)) & 15;
            const uint32_t grid = iq1s_grid_gpu[((qs >> (8 * l)) & 255) | ((h & 7) << 8)];
            // Bias by 128 before adding: the bytes stay in [119, 137], so no carry can cross lanes.
            const uint32_t bias = (h & 8) ? 0x77777777u : 0x79797979u;
            const int k = row * sram_stride + 8 * lane + 2 * l;
            tile[k + 0] = (((grid & 0x0f0f0f0fu) << 3) + bias) ^ 0x80808080u;
            tile[k + 1] = ((((grid >> 4) & 0x0f0f0f0fu) << 3) + bias) ^ 0x80808080u;
        }
        const uint32_t s01 = get_int_b4(b->scales, 0), s23 = get_int_b4(b->scales, 1);
        iq1m_scale_t scale;
        scale.u16 = ((s01 >> 12) & 0x000f) | ((s01 >> 24) & 0x00f0) |
                    ((s23 >> 4) & 0x0f00) | ((s23 >> 16) & 0xf000);
        const float d = __half2float(scale.f16) * 0.125f;
        const uint32_t sc = (lane < 4 ? s01 : s23) >> (16 * ((lane / 2) % 2) + 6 * (lane % 2));
        ds[row * sram_stride + 2 * lane + 0] = d * (2 * ((sc >> 0) & 7) + 1);
        ds[row * sram_stride + 2 * lane + 1] = d * (2 * ((sc >> 3) & 7) + 1);
    }
}
