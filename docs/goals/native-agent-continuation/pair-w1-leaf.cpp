// Real Inkling weights, one Q8_1 activation shared by 2–8 independent gate/up matrices.
// Run in a new process for each flag and compare the emitted floats as bytes.
#include <hip/hip_runtime.h>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <array>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace sk = strata::kernels;
static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: paired-w1-leaf MODEL OUTPUT");
    strata::GgufFile f(argv[1]);
    std::ofstream out(argv[2], std::ios::binary);
    if (!out) throw std::runtime_error("cannot create output");
    constexpr int width = 2304, limit = 8;
    std::array<float, width> x;
    std::array<float, width * limit> y;
    float *dx = nullptr, *dy = nullptr;
    void *dq = nullptr, *w = nullptr;
    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream));
    check(hipMalloc(&dx, sizeof(x)));
    check(hipMalloc(&dy, sizeof(y)));
    check(hipMalloc(&dq, sk::native_q8_1_bytes(width)));
    for (unsigned type : {16,17,18,19,21,22}) {
        bool seen = false;
        for (const auto& t : f.tensors()) {
            if (t.type != type || !t.name.ends_with(".ffn_gate_up_exps.weight") || t.shape.size() != 3 ||
                t.shape[0] != width || t.shape[1] != width || t.shape[2] < limit) continue;
            const size_t stride = strata::tensor_payload_bytes(t) / t.shape[2];
            check(hipMalloc(&w, stride * limit));
            check(hipMemcpy(w, f.tensor_data(t), stride * limit, hipMemcpyHostToDevice));
            for (int seed : {17, 2909}) {
                std::mt19937 rng(seed);
                std::uniform_real_distribution<float> d(-0.2f, 0.3f);
                for (auto& v : x) v = d(rng);
                check(hipMemcpy(dx, x.data(), sizeof(x), hipMemcpyHostToDevice));
                sk::native_quantize_q8_1(dx, dq, width, 1, stream);
                sk::MmvqSlots s{};
                for (int j = 0; j < limit; ++j) {
                    s.x[j] = dq;
                    s.w[j] = static_cast<const uint8_t*>(w) + j * stride;
                    s.y[j] = dy + j * width;
                }
                for (int n = 2; n <= limit; ++n) {
                    if (!sk::native_mmvq_slots(type, s, n, width, width, stream))
                        throw std::runtime_error("no slot dispatch");
                    check(hipMemcpyAsync(y.data(), dy, n * width * sizeof(float), hipMemcpyDeviceToHost, stream));
                    check(hipStreamSynchronize(stream));
                    out.write(reinterpret_cast<const char*>(y.data()), n * width * sizeof(float));
                }
            }
            std::cout << "Checked shape for type " << type << ' ' << t.name << '\n';
            check(hipFree(w));
            seen = true;
            break;
        }
        if (!seen) throw std::runtime_error("missing joined IQ tensor " + std::to_string(type));
    }
    check(hipFree(dq)); check(hipFree(dy)); check(hipFree(dx));
    check(hipStreamDestroy(stream));
    return out ? 0 : 1;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
