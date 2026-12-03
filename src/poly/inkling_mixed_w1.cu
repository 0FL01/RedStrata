#include "inkling_mixed_w1.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "vendors/hip.h"
#define GGML_COMMON_DECL_HIP
#include "ggml-common.h"
#include "ggml.h"

#include <cstddef>
#include <stdexcept>
#include <string>

#if !defined(__HIP_DEVICE_COMPILE__) || (defined(RDNA2) && !defined(__gfx1037__))
namespace strata::poly {
namespace {

using kernels::MmvqSlots;

constexpr int kWidth = 2304, kHidden = 1152;
constexpr int kWave = 32, kThreads = 4 * kWave;
constexpr int kGuLanes = 16, kGuRows = kThreads / kGuLanes;
constexpr int kDownRowsPerWave = 2, kDownRows = kThreads / kWave * kDownRowsPerWave;

static_assert(QK_NVFP4 == 64 && sizeof(block_nvfp4) == 36 && offsetof(block_nvfp4, qs) == 4);
static_assert(QK4_NL == 32 && sizeof(block_iq4_nl) == 18 && offsetof(block_iq4_nl, qs) == 2);
static_assert(QK8_1 == 32 && sizeof(block_q8_1) == 36 && offsetof(block_q8_1, qs) == 4);
static_assert(kWidth % kGuRows == 0 && kWidth % kDownRows == 0);

// Slot alignment is checked at dispatch; block strides and field offsets preserve it at these loads.
template<typename T>
__device__ __forceinline__ T load(const unsigned char* bytes) {
    T value;
    __builtin_memcpy(&value, __builtin_assume_aligned(bytes, alignof(T)), sizeof(value));
    return value;
}

// Four little-endian bytes, one E2M1 code in each low nibble. Return doubled values for signed dot4.
__device__ __forceinline__ int nvfp4_codes(uint32_t packed) {
    const uint32_t magnitude = packed & 0x07070707u;
    const uint32_t negative = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, magnitude);
    const uint32_t positive = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, magnitude);
    return __builtin_amdgcn_perm(negative, positive, 0x03020100u | ((packed & 0x08080808u) >> 1));
}

__device__ __forceinline__ float nvfp4_scale(uint8_t byte) {
    // UE4M3 divided by two to pair with doubled E2M1. Only 0x7f (not 0xff) maps to zero here.
    float scale = __uint_as_float((119u << 23) + ((byte & 0x7fu) << 20));
    if (!(byte & 0x78u)) scale = float(byte & 7u) * 0x1p-10f;
    if (byte == 0x7fu) scale = 0.f;
    return scale;
}

__device__ __forceinline__ int q8_word(const unsigned char* codes, int word) {
    return load<uint32_t>(codes + word * sizeof(uint32_t));
}

__global__ __launch_bounds__(kThreads) void nvfp4_gate_up(MmvqSlots slots) {
    constexpr int kInputBlocks = kWidth / QK8_1;
    const int part = threadIdx.x % kGuLanes, row = blockIdx.x * kGuRows + threadIdx.x / kGuLanes;
    const int slot = blockIdx.y;
    const auto* w = static_cast<const unsigned char*>(slots.w[slot]);
    const auto* x = static_cast<const unsigned char*>(slots.x[slot]);

    // Match the native L16 path: add two sub-blocks before adding to the lane, then XOR within each half-wave.
    float acc = 0.f;
#pragma unroll 1
    for (int k = part; k < kInputBlocks; k += kGuLanes) {
        const int i = row * kInputBlocks + k;
        const auto* block = w + (i / 2) * sizeof(block_nvfp4);
        const uint32_t scales = load<uint32_t>(block) >> (16 * (i % 2));
        const auto* codes = block + offsetof(block_nvfp4, qs) + 16 * (i % 2);
        const auto* activation = x + k * sizeof(block_q8_1);
        const float d = __half2float(__ushort_as_half(load<uint16_t>(activation)));
        const auto* q = activation + offsetof(block_q8_1, qs);
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t lo = load<uint32_t>(codes + 8 * j);
            const uint32_t hi = load<uint32_t>(codes + 8 * j + 4);
            int dot = __builtin_amdgcn_sdot4(nvfp4_codes(lo), q8_word(q, 4 * j), 0, false);
            dot = __builtin_amdgcn_sdot4(nvfp4_codes(lo >> 4), q8_word(q, 4 * j + 2), dot, false);
            dot = __builtin_amdgcn_sdot4(nvfp4_codes(hi), q8_word(q, 4 * j + 1), dot, false);
            dot = __builtin_amdgcn_sdot4(nvfp4_codes(hi >> 4), q8_word(q, 4 * j + 3), dot, false);
            sum += nvfp4_scale(uint8_t(scales >> (8 * j))) * d * float(dot);
        }
        acc += sum;
    }
#pragma unroll
    for (int offset = kGuLanes / 2; offset > 0; offset >>= 1) acc += __shfl_xor(acc, offset, kWave);
    if (part == 0) slots.y[slot][row] = acc;
}

__device__ __forceinline__ int iq4_codes(uint32_t packed) {
    // ggml's kvalues_iq4nl table, in groups of four signed bytes.
    const uint32_t index = packed & 0x07070707u;
    const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, index);
    const uint32_t lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, index);
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((packed & 0x08080808u) >> 1));
}

__device__ __forceinline__ uint32_t iq4_word(const unsigned char* codes) {
    // IQ4_NL's 18-byte stride guarantees only two-byte alignment.
    return uint32_t(load<uint16_t>(codes)) | (uint32_t(load<uint16_t>(codes + 2)) << 16);
}

__global__ __launch_bounds__(kThreads) void iq4_nl_down(MmvqSlots slots) {
#pragma clang fp contract(off)
    constexpr int kInputBlocks = kHidden / QK4_NL, kBlocksPerWave = kWave / 2;
    constexpr int kRounds = (kInputBlocks + kBlocksPerWave - 1) / kBlocksPerWave;
    const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
    const int row0 = blockIdx.x * kDownRows + wave * kDownRowsPerWave;
    const int slot = blockIdx.y;
    const auto* w = static_cast<const unsigned char*>(slots.w[slot]);
    const auto* x = static_cast<const unsigned char*>(slots.x[slot]);

    // Each round replaces one of the stock kernel's wave partials. Round each product before the add, as in LDS.
    float acc[kDownRowsPerWave] = {};
#pragma unroll
    for (int j = 0; j < kRounds; ++j) {
        const int k = lane / 2 + j * kBlocksPerWave;
        if (k < kInputBlocks) {
            const int word = 2 * (lane % 2);
            const auto* activation = x + k * sizeof(block_q8_1);
            const float d = __half2float(__ushort_as_half(load<uint16_t>(activation)));
            const auto* q = activation + offsetof(block_q8_1, qs);
            const int x0 = q8_word(q, word), x1 = q8_word(q, word + 4);
            const int x2 = q8_word(q, word + 1), x3 = q8_word(q, word + 5);
#pragma unroll
            for (int r = 0; r < kDownRowsPerWave; ++r) {
                const auto* block = w + ((row0 + r) * kInputBlocks + k) * sizeof(block_iq4_nl);
                const auto* codes = block + offsetof(block_iq4_nl, qs) + word * sizeof(uint32_t);
                const uint32_t a = iq4_word(codes), b = iq4_word(codes + sizeof(uint32_t));
                int dot = __builtin_amdgcn_sdot4(iq4_codes(a), x0, 0, false);
                dot = __builtin_amdgcn_sdot4(iq4_codes(a >> 4), x1, dot, false);
                dot = __builtin_amdgcn_sdot4(iq4_codes(b), x2, dot, false);
                dot = __builtin_amdgcn_sdot4(iq4_codes(b >> 4), x3, dot, false);
                const float scale = __half2float(__ushort_as_half(load<uint16_t>(block)));
                acc[r] += (scale * d) * float(dot);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kDownRowsPerWave; ++r) {
        // Stock has a fourth, empty wave partial and writes row r from lane r.
        float sum = acc[r] + 0.f;
#pragma unroll
        for (int offset = kWave / 2; offset > 0; offset >>= 1) sum += __shfl_xor(sum, offset, kWave);
        if (lane == r) slots.y[slot][row0 + r] = sum;
    }
}

}  // namespace

bool inkling_mixed_w1_slots(uint32_t type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) {
    if (count < 2 || count > kernels::kMmvqSlotsMax || n_out != kWidth || !stream) return false;
    const bool gate_up = type == GGML_TYPE_NVFP4 && n_in == kWidth;
    if (!gate_up && !(type == GGML_TYPE_IQ4_NL && n_in == kHidden)) return false;

    const size_t w_alignment = gate_up ? alignof(uint32_t) : alignof(uint16_t);
    for (int i = 0; i < count; ++i) {
        if (!slots.w[i] || !slots.x[i] || !slots.y[i] ||
            reinterpret_cast<uintptr_t>(slots.w[i]) % w_alignment ||
            reinterpret_cast<uintptr_t>(slots.x[i]) % alignof(uint32_t)) return false;
    }

    const auto s = static_cast<hipStream_t>(stream);
    if (gate_up) nvfp4_gate_up<<<dim3(kWidth / kGuRows, count), kThreads, 0, s>>>(slots);
    else iq4_nl_down<<<dim3(kWidth / kDownRows, count), kThreads, 0, s>>>(slots);
    if (const auto err = hipGetLastError(); err != hipSuccess)
        throw std::runtime_error(std::string("Inkling mixed W1 MMVQ: ") + hipGetErrorString(err));
    return true;
}

}  // namespace strata::poly
#endif
