// Real 2304-wide gate/up weights, eight experts × one shared synthetic residual.
// Invoke twice (packed-sign switch off/on) and compare the binary result files.
#include <hip/hip_runtime.h>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace sk = strata::kernels;

void ck(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: iq-slots MODEL.gguf out.bin");
    constexpr int n = 2304, experts = 8, repeats = 60;
    strata::GgufFile f(argv[1]);
    std::ofstream out(argv[2], std::ios::binary);
    if (!out) throw std::runtime_error("could not open output");
    std::vector<float> x(n), y(n * experts);
    std::mt19937 rng(1701);
    std::normal_distribution<float> d(0.f, 0.1f);
    for (float& v : x) v = d(rng);
    float *dx = nullptr, *dy = nullptr;
    void* q = nullptr;
    hipStream_t stream = nullptr;
    ck(hipStreamCreate(&stream));
    ck(hipMalloc(&dx, n * sizeof(float))); ck(hipMalloc(&dy, n * experts * sizeof(float)));
    ck(hipMalloc(&q, sk::native_q8_1_bytes(n)));
    ck(hipMemcpyAsync(dx, x.data(), n * sizeof(float), hipMemcpyHostToDevice, stream));
    sk::native_quantize_q8_1(dx, q, n, 1, stream);
    for (uint32_t t : {16, 17, 18, 21, 22}) {
        const auto tensor = std::find_if(f.tensors().begin(), f.tensors().end(), [=](const auto& a) {
            return a.type == t && a.name.ends_with(".ffn_gate_up_exps.weight") && a.shape.size() == 3 &&
                   a.shape[0] == n && a.shape[1] == n && a.shape[2] >= experts;
        });
        if (tensor == f.tensors().end()) throw std::runtime_error("requested IQ tensor missing");
        const size_t stride = strata::tensor_payload_bytes(*tensor) / tensor->shape[2];
        uint8_t* w = nullptr;
        ck(hipMalloc(&w, experts * stride));
        ck(hipMemcpyAsync(w, f.tensor_data(*tensor), experts * stride, hipMemcpyHostToDevice, stream));
        sk::MmvqSlots s{};
        for (int j = 0; j < experts; ++j) { s.w[j] = w + stride*j; s.x[j] = q; s.y[j] = dy + n*j; }
        const auto launch = [&] {
            if (!sk::native_mmvq_slots(t, s, experts, n, n, stream)) throw std::runtime_error("unhandled slot type");
        };
        for (int j = 0; j < 5; ++j) launch();
        hipEvent_t a, b;
        ck(hipEventCreate(&a)); ck(hipEventCreate(&b));
        ck(hipEventRecord(a, stream));
        for (int j = 0; j < repeats; ++j) launch();
        ck(hipEventRecord(b, stream)); ck(hipEventSynchronize(b));
        float ms = 0;
        ck(hipEventElapsedTime(&ms, a, b));
        ck(hipEventDestroy(a)); ck(hipEventDestroy(b));
        ck(hipMemcpy(y.data(), dy, y.size()*sizeof(float), hipMemcpyDeviceToHost));
        out.write(reinterpret_cast<const char*>(y.data()), y.size()*sizeof(float));
        std::cout << tensor->name << " " << t << " " << ms/repeats << " ms\n";
        ck(hipFree(w));
    }
    ck(hipFree(dx)); ck(hipFree(dy)); ck(hipFree(q)); ck(hipStreamDestroy(stream));
    out.close();
    return out ? 0 : 1;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
