// Private Phoenix probe: keep two banks' physical handles and alternate them at one graph-visible VA.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Clock = std::chrono::steady_clock;

static void check(hipError_t code) {
    if (code == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(code));
    std::exit(1);
}

__global__ void compare(const uint32_t* base, size_t words, const uint32_t* expect, unsigned* failed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        if (base[i] != *expect) {
            atomicOr(failed, 1);
            return;
        }
    }
}

static double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

int main(int argc, char** argv) {
    const int steps = argc == 2 ? std::atoi(argv[1]) : 0;
    if (steps < 1 || steps > 16) return 2;
    hipDeviceProp_t dev{};
    check(hipGetDeviceProperties(&dev, 0));
    if (!dev.integrated || std::strncmp(dev.gcnArchName, "gfx1103", 7)) return 2;
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location = {hipMemLocationTypeDevice, 0};
    hipMemAccessDesc access{};
    access.location = prop.location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    size_t grain = 0;
    check(hipMemGetAllocationGranularity(&grain, &prop, hipMemAllocationGranularityMinimum));
    std::vector<size_t> lengths, offsets;
    size_t bytes = 0;
    for (int step = 0; step < steps; ++step) for (int plane = 0; plane < 32; ++plane) {
        const size_t n = 4096 * (plane % 2 ? 64 : 1024);
        const size_t size = (n + grain - 1) / grain * grain;
        offsets.push_back(bytes);
        lengths.push_back(size);
        bytes += size;
    }
    uint8_t* base = nullptr;
    check(hipMemAddressReserve(reinterpret_cast<void**>(&base), bytes, grain, nullptr, 0));
    std::vector<hipMemGenericAllocationHandle_t> bank[2] = {
        std::vector<hipMemGenericAllocationHandle_t>(lengths.size()),
        std::vector<hipMemGenericAllocationHandle_t>(lengths.size())};
    const auto free_mib = [] {
        size_t free = 0, total = 0;
        check(hipMemGetInfo(&free, &total));
        return double(free) / 1048576;
    };
    const auto map = [&](int b) {
        for (size_t i = 0; i < lengths.size(); ++i) {
            check(hipMemMap(base + offsets[i], lengths[i], 0, bank[b][i], 0));
            check(hipMemSetAccess(base + offsets[i], lengths[i], &access, 1));
        }
    };
    const auto unmap = [&] {
        for (size_t i = lengths.size(); i-- > 0;) check(hipMemUnmap(base + offsets[i], lengths[i]));
    };
    std::printf("steps=%d bytes_per_bank=%zu maps_per_bank=%zu grain=%zu free_before=%.2f\n",
                steps, bytes, lengths.size(), grain, free_mib());
    for (int b = 0; b < 2; ++b) {
        const auto began = Clock::now();
        for (size_t i = 0; i < lengths.size(); ++i) check(hipMemCreate(&bank[b][i], lengths[i], &prop, 0));
        map(b);
        for (size_t i = 0; i < lengths.size(); ++i) check(hipMemset(base + offsets[i], b + 61, lengths[i]));
        check(hipDeviceSynchronize());
        const double elapsed = ms(began);
        std::printf("initialize_bank=%d ms=%.3f mapped_free=%.2f\n", b, elapsed, free_mib());
        unmap();
        std::printf("retained_unmapped_bank=%d free=%.2f\n", b, free_mib());
    }

    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    uint32_t* expected = nullptr;
    unsigned* failed = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipMalloc(&expected, sizeof(*expected)));
    check(hipMalloc(&failed, sizeof(*failed)));
    map(0);
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    compare<<<1024, 256, 0, stream>>>(reinterpret_cast<uint32_t*>(base), bytes / sizeof(uint32_t), expected, failed);
    check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < 9; ++i) {
        const int b = i % 2;
        if (i) {
            const auto t = Clock::now();
            unmap();
            map(b);
            const double elapsed = ms(t);
            std::printf("switch=%d bank=%d ms=%.3f free=%.2f\n", i, b, elapsed, free_mib());
        }
        check(hipMemsetAsync(failed, 0, sizeof(*failed), stream));
        check(hipMemsetAsync(expected, b + 61, sizeof(*expected), stream));
        check(hipGraphLaunch(exec, stream));
        unsigned status = 1;
        check(hipMemcpyAsync(&status, failed, sizeof(status), hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        if (status) return 1;
    }
    check(hipGraphExecDestroy(exec));
    check(hipGraphDestroy(graph));
    check(hipStreamDestroy(stream));
    check(hipFree(failed));
    check(hipFree(expected));
    unmap();
    for (const auto& b : bank) for (auto handle : b) check(hipMemRelease(handle));
    std::printf("released_handles_free=%.2f\n", free_mib());
    check(hipMemAddressFree(base, bytes));
    std::printf("released_va_free=%.2f\nPASS bytes=%zu\n", free_mib(), bytes);
}
