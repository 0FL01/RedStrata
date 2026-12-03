// Include once at global scope in a HIP translation unit (Wave32 gfx103x).
#pragma once

#include "strata/kernels/native_mmvq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace strata::poly {
namespace {

struct alignas(4) LabSignQ81 {
    uint16_t d;
    uint16_t unused_sum;
    int32_t q4[8];
};
static_assert(sizeof(LabSignQ81) == 36);

__device__ __forceinline__ int lab_sign_dot32(uint32_t signs, const LabSignQ81& x) {
    int acc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t nibble = (signs >> (4 * i)) & 15u;
        // Spread the bits into byte LSBs, then map 0/1 to signed byte -1/+1.
        const uint32_t low = (nibble * 0x00204081u) & 0x01010101u;
        const int codes = static_cast<int>(0xffffffffu - low * 254u);
#if defined(__HIP_DEVICE_COMPILE__)
        acc = __builtin_amdgcn_sdot4(codes, x.q4[i], acc, false);
#else
        (void) codes;
        (void) x;
#endif
    }
    return acc;
}

constexpr int kLabSignWaves = 4;

template<int Blocks>
__global__ __launch_bounds__(32 * kLabSignWaves)
void lab_sign_kernel(kernels::MmvqSlots slots, int no) {
    const int slot = int(blockIdx.y);
    const int row = int(blockIdx.x) * kLabSignWaves + int(threadIdx.x) / 32;
    if (row >= no) return;
    const int lane = int(threadIdx.x) % 32;
    const auto* words = static_cast<const uint32_t*>(slots.w[slot]);
    const auto* scales = reinterpret_cast<const uint16_t*>(words + std::size_t(no) * Blocks);
    const auto* x = static_cast<const LabSignQ81*>(slots.x[slot]);
    float sum = 0.f;
#pragma unroll
    for (int start = 0; start < Blocks; start += 32) {
        const int k = start + lane;
        if (k < Blocks) {
            const int pos = row * Blocks + k;
            const float sw = __half2float(__ushort_as_half(scales[pos / 2]));
            const float sx = __half2float(__ushort_as_half(x[k].d));
            sum += float(lab_sign_dot32(words[pos], x[k])) * (sw * sx);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_xor(sum, offset, 32);
    if (lane == 0) slots.y[slot][row] = sum;
}

} // namespace

void lab_sign_slots(const kernels::MmvqSlots& s, int count, int ni, int no, void* stream) {
    if (count < 1 || count > kernels::kMmvqSlotsMax || no <= 0 || (ni != 1152 && ni != 2304))
        throw std::invalid_argument("invalid sign-shadow slot shape");
    const dim3 grid((no + kLabSignWaves - 1) / kLabSignWaves, count);
    const auto st = static_cast<hipStream_t>(stream);
    if (ni == 2304) lab_sign_kernel<72><<<grid, 32 * kLabSignWaves, 0, st>>>(s, no);
    else lab_sign_kernel<36><<<grid, 32 * kLabSignWaves, 0, st>>>(s, no);
    const auto err = hipGetLastError();
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

} // namespace strata::poly
