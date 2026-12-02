// Phoenix transfer diagnostic: dense Q8 global KV block, no file I/O or model compute.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using Clock = std::chrono::steady_clock;

static void check(hipError_t error) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(error));
    std::exit(1);
}

__host__ __device__ int stride(int plane) { return plane % 2 == 0 ? 1024 : 64; }
__host__ __device__ int offset(int plane) {
    return plane / 4 * 2176 + (plane % 4) / 2 * 1088 + (plane % 2) * 1024;
}

template<bool Save>
__global__ void mapped_rows(uint4* card, uint4* wire, int rows, int pitch, int first) {
    const int plane = blockIdx.y, row_bytes = stride(plane), wide = rows * row_bytes / sizeof(uint4);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= wide) return;
    const int c = (offset(plane) * pitch + first * row_bytes) / sizeof(uint4) + i;
    const int w = offset(plane) * rows / sizeof(uint4) + i;
    if constexpr (Save) wire[w] = card[c];
    else card[c] = wire[w];
}

int main(int argc, char** argv) {
    const int rows = argc == 2 ? std::atoi(argv[1]) : 0;
    if (rows != 963 && rows != 4096) return 2;
    const int pitch = rows + 33, first = 13, planes = 32;
    const size_t n = size_t(rows) * 17408;
    const size_t cap = size_t(pitch) * 17408;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1103", 7) || !prop.integrated) return 2;
    uint8_t *card = nullptr, *replay = nullptr, *stage = nullptr, *pin = nullptr, *mapped = nullptr;
    hipStream_t stream{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipMalloc(&card, cap));
    check(hipMalloc(&replay, cap));
    check(hipMalloc(&stage, n));
    const auto t0 = Clock::now();
    check(hipHostMalloc(&pin, n, hipHostMallocMapped | hipHostMallocCoherent));
    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&mapped), pin, 0));
    const double pinned_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::printf("pinned_alloc_and_alias,%d,%.4f\n", rows, pinned_ms);

    std::vector<uint8_t> expected(cap, 0), observed(cap);
    uint32_t rng = 74;
    for (int p = 0; p < planes; ++p) {
        const size_t base = size_t(pitch) * offset(p) + first * stride(p);
        for (int i = 0; i < rows * stride(p); ++i) {
            rng = rng * 1664525u + 1013904223u;
            expected[base + i] = uint8_t(rng >> 24);
        }
    }
    check(hipMemcpy(card, expected.data(), cap, hipMemcpyHostToDevice));
    const dim3 grid((rows * 1024 / sizeof(uint4) + 255) / 256, planes);
    // The pinned owner and mapped owner are the same allocation. The bounce arm charges the copy to/from
    // pageable owners used by the current disk parser. Save and restore include their final visibility fence.
    constexpr std::array names{"pageable_planes", "pageable_packed", "pinned_planes", "mapped_owner", "mapped_bounce"};
    auto page = std::make_unique_for_overwrite<uint8_t[]>(n);
    for (int rep = -1; rep < 5; ++rep) for (int leg = 0; leg < (int) names.size(); ++leg) {
        const int mode = rep % 2 == 1 ? int(names.size()) - leg - 1 : leg;
        check(hipMemsetAsync(replay, 0, cap, stream));
        check(hipStreamSynchronize(stream));
        const auto started = Clock::now();
        const auto transfer = [&](bool save) {
            if (mode >= 3) {
                if (!save && mode == 4) std::memcpy(pin, page.get(), n);
                if (save) mapped_rows<true><<<grid, 256, 0, stream>>>(reinterpret_cast<uint4*>(card),
                                             reinterpret_cast<uint4*>(mapped), rows, pitch, first);
                else mapped_rows<false><<<grid, 256, 0, stream>>>(reinterpret_cast<uint4*>(replay),
                                             reinterpret_cast<uint4*>(mapped), rows, pitch, first);
                check(hipGetLastError());
            } else {
                auto* host = mode == 2 ? pin : page.get();
                if (!save && mode == 1) check(hipMemcpyAsync(stage, host, n, hipMemcpyHostToDevice, stream));
                for (int p = 0; p < planes; ++p) {
                    auto* device = (save ? card : replay) + size_t(pitch) * offset(p) + first * stride(p);
                    auto* packed = (mode == 1 ? stage : host) + size_t(rows) * offset(p);
                    const auto kind = mode == 1 ? hipMemcpyDeviceToDevice : save ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice;
                    check(hipMemcpyAsync(save ? packed : device, save ? device : packed, rows * stride(p), kind, stream));
                }
                if (save && mode == 1) check(hipMemcpyAsync(host, stage, n, hipMemcpyDeviceToHost, stream));
            }
            check(hipStreamSynchronize(stream));
            if (save && mode == 4) std::memcpy(page.get(), pin, n);
        };
        transfer(true);
        const auto saved = Clock::now();
        transfer(false);
        const auto done = Clock::now();
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        if (rep >= 0) std::printf("%s,%d,%d,%.4f,%.4f\n", names[mode], rows, rep, ms(started, saved), ms(saved, done));
        check(hipMemcpy(observed.data(), replay, cap, hipMemcpyDeviceToHost));
        if (observed != expected) return 1;
    }
    check(hipFree(replay)); check(hipFree(card)); check(hipFree(stage)); check(hipHostFree(pin));
    check(hipStreamDestroy(stream));
}
