__global__ void __launch_bounds__(256) gr_write_norm_rs_d4_bridge_out_kernel(const float* __restrict__ R, uint16_t* __restrict__ Rb, const float* __restrict__ bo,
                                                                  const float* __restrict__ inj, int64_t inj_ld,
                                                                  const float* __restrict__ w, float eps,
                                                                  float* __restrict__ rs_out,
                                                                  block_q8_1_mmq* __restrict__ y, int ne1) {
    constexpr int kN = 2048, kHC = 4, kPer = kN / 256;
    __shared__ float sh[32];
    __shared__ uint16_t s_f16[kN];
    const int64_t row = blockIdx.x;
    const int64_t t = row / kHC;
    const int c = (int) (row % kHC);
    const float* r = R + row * kN;
    const float sc = 2.0f * p3::sigm(inj[t * inj_ld + c] / (float) kHC);
    float v[kPer];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < kN; d += 256, ++k) {
        const float x = fmaf(bo[t * kN + d], sc, r[d]);
        uint32_t u = __float_as_uint(x);
        u += 0x7fffu + ((u >> 16) & 1u);
        Rb[row * kN + d] = uint16_t(u >> 16);
        const float xr = __uint_as_float(u & 0xffff0000u);
        v[k] = xr;
        // Match gr_write_norm_rs_kernel under STRATA_PHOENIX_HC_ORDERED_RMS=1: round each square into ss in order.
        ss = __fmaf_rn(xr, xr, ss);
    }
    const float rs = rsqrtf(p3::block_sum(ss, sh) / (float) kN + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < kN; d += 256, ++k) {
        float x = v[k] * rs * w[c * kN + d];
        // Prevent clang from contracting (v*rs)*w + fp16 convert into single-rounded v_fma_mixlo_f16,
        // matching stock gr_write_norm_rs_kernel's separate v_mul_f32 + v_cvt_f16_f32 double rounding.
        asm("" : "+v"(x));
        s_f16[d] = p3::hf(x);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int i0 = (p * 256 + threadIdx.x) * 4;
        const float4 xi = make_float4(__half2float(__ushort_as_half(s_f16[i0 + 0])),
                                      __half2float(__ushort_as_half(s_f16[i0 + 1])),
                                      __half2float(__ushort_as_half(s_f16[i0 + 2])),
                                      __half2float(__ushort_as_half(s_f16[i0 + 3])));
        const int64_t k_block = (int64_t) c * (kN / QK8_1_MMQ) + (i0 / QK8_1_MMQ);
        const int iqs = i0 % QK8_1_MMQ;
        p3::quant_d4_4(xi, y, k_block * ne1 + t, iqs);
    }
}
__global__ void __launch_bounds__(256) gr_write_norm_rs_d4_bridge_in_kernel(float* __restrict__ R, const uint16_t* __restrict__ Rb, const float* __restrict__ bo,
                                                                  const float* __restrict__ inj, int64_t inj_ld,
                                                                  const float* __restrict__ w, float eps,
                                                                  float* __restrict__ rs_out,
                                                                  block_q8_1_mmq* __restrict__ y, int ne1) {
    constexpr int kN = 2048, kHC = 4, kPer = kN / 256;
    __shared__ float sh[32];
    __shared__ uint16_t s_f16[kN];
    const int64_t row = blockIdx.x;
    const int64_t t = row / kHC;
    const int c = (int) (row % kHC);
    float* r = R + row * kN;
    const float sc = 2.0f * p3::sigm(inj[t * inj_ld + c] / (float) kHC);
    float v[kPer];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < kN; d += 256, ++k) {
        const float x = fmaf(bo[t * kN + d], sc, __uint_as_float(uint32_t(Rb[row * kN + d]) << 16));
        r[d] = x;
        v[k] = x;
        // Match gr_write_norm_rs_kernel under STRATA_PHOENIX_HC_ORDERED_RMS=1: round each square into ss in order.
        ss = __fmaf_rn(x, x, ss);
    }
    const float rs = rsqrtf(p3::block_sum(ss, sh) / (float) kN + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < kN; d += 256, ++k) {
        float x = v[k] * rs * w[c * kN + d];
        // Prevent clang from contracting (v*rs)*w + fp16 convert into single-rounded v_fma_mixlo_f16,
        // matching stock gr_write_norm_rs_kernel's separate v_mul_f32 + v_cvt_f16_f32 double rounding.
        asm("" : "+v"(x));
        s_f16[d] = p3::hf(x);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int i0 = (p * 256 + threadIdx.x) * 4;
        const float4 xi = make_float4(__half2float(__ushort_as_half(s_f16[i0 + 0])),
                                      __half2float(__ushort_as_half(s_f16[i0 + 1])),
                                      __half2float(__ushort_as_half(s_f16[i0 + 2])),
                                      __half2float(__ushort_as_half(s_f16[i0 + 3])));
        const int64_t k_block = (int64_t) c * (kN / QK8_1_MMQ) + (i0 / QK8_1_MMQ);
        const int iqs = i0 % QK8_1_MMQ;
        p3::quant_d4_4(xi, y, k_block * ne1 + t, iqs);
    }
}
