// Standalone leaf check. No engine state or deployment. See sign-probe.md for the guarded run.
#include "sign-device.inc"
#include "sign-reference.inc"
#include "strata/kernels/gfx_arch.hpp"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <random>

namespace {

using namespace strata;
constexpr int Slots = kernels::kMmvqSlotsMax;
constexpr int Distinct = 8;
constexpr int Guard = 8;
constexpr uint32_t Sentinel = 0xa5a5a5a5;

void check(hipError_t code) {
    if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}

struct DeviceBytes {
    void* ptr = nullptr;
    explicit DeviceBytes(std::size_t size) { check(hipMalloc(&ptr, size)); }
    ~DeviceBytes() { (void) hipFree(ptr); }
    DeviceBytes(const DeviceBytes&) = delete;
    uint8_t* bytes() { return static_cast<uint8_t*>(ptr); }
};

struct Expected {
    double output;
    double tolerance;
};

void run(hipStream_t stream, int ni, int no, ggml_type type) {
    const std::size_t nw = poly::lab_sign_bytes(ni, no);
    const std::size_t nx = std::size_t(ni / 32) * 36;
    const std::size_t ny = no + 2 * Guard;
    std::vector<uint8_t> weights(Distinct * nw), acts(Slots * nx);
    std::vector<uint8_t> source(ggml_row_size(type, ni) * no);
    std::vector<float> dense(std::size_t(ni) * no);
    std::mt19937 rng(12345);
    const auto weight_quant = ggml_get_type_traits(type)->from_float_ref;
    const auto act_quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_1)->from_float;
    for (int i = 0; i < Distinct; ++i) {
        for (auto& f : dense) f = float(int(rng() % 1025) - 512) / 8192.f;
        for (int r = 0; r < no; r += 97) std::fill_n(dense.data() + std::size_t(r) * ni, 64, 0.f);
        weight_quant(dense.data(), source.data(), dense.size());
        poly::lab_sign_pack(source.data(), type, ni, no, weights.data() + i * nw);
    }
    for (int i = 0; i < Slots; ++i) {
        for (int j = 0; j < ni; ++j) dense[j] = float(int(rng() % 4097) - 2048) / 1024.f;
        act_quant(dense.data(), acts.data() + i * nx, ni);
    }
    std::vector<Expected> reference(Slots * no);
    for (int i = 0; i < Slots; ++i) {
        for (int r = 0; r < no; ++r) {
            double magnitude;
            const double value = poly::lab_sign_reference_row(weights.data() + (i % Distinct) * nw,
                acts.data() + i * nx, r, ni, no, &magnitude);
            reference[i * no + r] = {value, 4e-6 * std::max(magnitude, 1.)};
        }
    }

    DeviceBytes dw(weights.size()), dx(acts.size()), dy(Slots * ny * sizeof(float));
    check(hipMemcpy(dw.ptr, weights.data(), weights.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dx.ptr, acts.data(), acts.size(), hipMemcpyHostToDevice));
    kernels::MmvqSlots slots{};
    for (int i = 0; i < Slots; ++i) {
        slots.w[i] = dw.bytes() + (i % Distinct) * nw;
        slots.x[i] = dx.bytes() + i * nx;
        slots.y[i] = static_cast<float*>(dy.ptr) + i * ny + Guard;
    }
    std::vector<uint32_t> out(Slots * ny);
    double max_error = 0.;
    for (int count = 1; count <= Slots; ++count) {
        check(hipMemsetAsync(dy.ptr, 0xa5, out.size() * sizeof(uint32_t), stream));
        poly::lab_sign_slots(slots, count, ni, no, stream);
        check(hipMemcpyAsync(out.data(), dy.ptr, out.size() * sizeof(uint32_t), hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        for (int i = 0; i < Slots; ++i) {
            for (std::size_t j = 0; j < ny; ++j) {
                const auto bits = out[i * ny + j];
                if (i >= count || j < Guard || j >= std::size_t(Guard + no)) {
                    if (bits != Sentinel) throw std::runtime_error("unexpected slot or guard write");
                    continue;
                }
                float actual;
                std::memcpy(&actual, &bits, sizeof(actual));
                const auto& want = reference[i * no + j - Guard];
                const double err = std::abs(actual - want.output);
                if (!std::isfinite(err) || err > want.tolerance)
                    throw std::runtime_error("GPU sign product differs from CPU reference");
                max_error = std::max(max_error, err);
            }
        }
    }
    std::printf("%d x %d: slots 1..32 passed, max absolute error %.6g\n", ni, no, max_error);

    hipEvent_t start, finish;
    check(hipEventCreate(&start));
    check(hipEventCreate(&finish));
    for (int count : {1, 2, 4, 8, 16, 32}) {
        std::array<float, 5> timing;
        for (float& us : timing) {
            constexpr int repeats = 64;
            check(hipEventRecord(start, stream));
            for (int i = 0; i < repeats; ++i) poly::lab_sign_slots(slots, count, ni, no, stream);
            check(hipEventRecord(finish, stream));
            check(hipEventSynchronize(finish));
            check(hipEventElapsedTime(&us, start, finish));
            us *= 1000.f / repeats;
        }
        std::sort(timing.begin(), timing.end());
        std::printf("%d x %d: count %2d, %.3f us/launch warm\n", ni, no, count, timing[timing.size() / 2]);
    }
    check(hipEventDestroy(finish));
    check(hipEventDestroy(start));
}

} // namespace

int main() {
    try {
        int device;
        hipDeviceProp_t prop{};
        check(hipGetDevice(&device));
        check(hipGetDeviceProperties(&prop, device));
        if (prop.warpSize != 32 || !strata::kernels::gfx_arch_is_rdna2(prop.gcnArchName))
            throw std::runtime_error("sign leaf check requires gfx103x Wave32");
        ggml_cpu_init();
        hipStream_t stream;
        check(hipStreamCreate(&stream));
        run(stream, 2304, 2304, GGML_TYPE_Q4_0);
        run(stream, 1152, 2304, GGML_TYPE_Q5_1);
        check(hipStreamDestroy(stream));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sign check: %s\n", e.what());
        return 1;
    }
}
