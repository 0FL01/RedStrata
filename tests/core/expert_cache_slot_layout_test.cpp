// Uniform and sized expert-cache layouts retain their slot offsets, capacity and vector alignment.
// Needs a GPU (exits 77 without one).
#include "strata/core/expert_cache.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    using strata::core::ExpertCache;
    std::string err;

    // Alignment is part of the production cache-budget calculation.
    for (int64_t b : {1, 255, 256, 257, 1000, 2457600, 2949120, 3047424}) {
        check(ExpertCache::slot_stride(b) == (b + 255) / 256 * 256, "slot_stride keeps 256-byte alignment");
    }

    {
        ExpertCache c;
        if (!c.open(6, 3, 4, 1024, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
        check(c.slots() == 6 && c.bytes() == 6144, "uniform: unchanged capacity");
        for (int32_t s = 0; s < 6; ++s) {
            check(c.slot_room(s) == 1024, "uniform: slot_room is the blob size");
            check(c.slot_offset(s) == (uint64_t) s * 1024, "uniform: slot_offset");
            check(c.device_slot(s) == c.device_slot(0) + c.slot_offset(s), "uniform: device_slot");
        }
        check(c.slot_offset(6) == 6144, "uniform: end offset");
        c.close();
        check(c.slots() == 0 && c.bytes() == 0, "uniform: closed");
    }

    const std::vector<int64_t> blobs = {1000, 2457600, 700, 3047424, 256, 2949120};
    std::vector<uint64_t> offsets(blobs.size() + 1, 0);
    for (size_t i = 0; i < blobs.size(); ++i)
        offsets[i + 1] = offsets[i] + ((uint64_t) blobs[i] + 255) / 256 * 256;
    ExpertCache c;
    for (int round = 0; round < 2; ++round) {
        if (!c.open_sized(blobs, 3, 4, err)) { std::fprintf(stderr, "open_sized: %s\n", err.c_str()); return 1; }
        check(c.slots() == (int64_t) blobs.size() && c.bytes() == (int64_t) offsets.back(), "sized: unchanged capacity");
        for (size_t s = 0; s < blobs.size(); ++s) {
            check(c.slot_offset(s) == offsets[s], "sized: offsets");
            check(c.slot_room((int32_t) s) == offsets[s + 1] - offsets[s], "sized: aligned slot room");
            check(c.device_slot((int32_t) s) == c.device_slot(0) + offsets[s], "sized: device_slot");
        }
        check(c.slot_offset((int64_t) blobs.size()) == offsets.back(), "sized: end offset");
        // The entire last blob fits; it has no hidden padding requirement.
        check(cudaMemset(c.device_slot((int32_t) blobs.size() - 1), 0, blobs.back()) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess, "sized: last blob is writable");
        c.close();
        check(c.slots() == 0 && c.bytes() == 0, "sized: closed and safe to reopen");
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "expert cache slot layout: %d checks failed\n", g_fail);
        return 1;
    }
    std::puts("expert cache slot layout: uniform and sized caches passed");
    return 0;
}
