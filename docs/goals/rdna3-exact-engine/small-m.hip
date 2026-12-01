// Real Inkling projection weights: compare W2-W8 against the actual repeated W1 arithmetic.
#include <hip/hip_runtime.h>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace sk = strata::kernels;

void ck(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: small-m MODEL.gguf");
    constexpr int most = 8, reps = 15;
    strata::GgufFile f(argv[1]);
    hipStream_t stream = nullptr;
    hipEvent_t a, b;
    ck(hipStreamCreate(&stream)); ck(hipEventCreate(&a)); ck(hipEventCreate(&b));
    std::mt19937 rng(1701);
    std::normal_distribution<float> d(0.f, 1.f);
    for (const char* name : {"output.weight", "blk.0.attn_output.weight", "blk.2.attn_v.weight"}) {
        const auto* t = f.find(name);
        if (!t || t->shape.size() != 2) throw std::runtime_error(std::string("missing matrix ") + name);
        const int ni = t->shape[0], no = t->shape[1], ty = t->type;
        float *dx = nullptr, *dy = nullptr, *dz = nullptr;
        uint8_t *dw = nullptr, *q = nullptr, *aux = nullptr;
        const size_t bytes = strata::tensor_payload_bytes(*t), stride = sk::native_q8_1_bytes(ni);
        ck(hipMalloc(&dw, bytes)); ck(hipMalloc(&q, most * stride)); ck(hipMalloc(&aux, most * ni * 2));
        ck(hipMalloc(&dx, most * ni * sizeof(float))); ck(hipMalloc(&dy, most * no * sizeof(float)));
        ck(hipMalloc(&dz, most * no * sizeof(float)));
        ck(hipMemcpyAsync(dw, f.tensor_data(*t), bytes, hipMemcpyHostToDevice, stream));
        std::vector<float> x(ni * most), y(no * most), z(no * most);
        for (auto& v : x) v = d(rng);
        ck(hipMemcpyAsync(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, stream));
        sk::native_quantize_q8_1(dx, q, ni, most, stream);
        for (int rows : {2, 3, 4, 5, 6, 7, 8}) {
            sk::MmvqSegments seg{};
            seg.count = 1; seg.w[0] = dw; seg.rows[0] = no;
            const auto one = [&] {
                for (int c = 0; c < rows; ++c) {
                    seg.x[0] = q + c * stride; seg.y[0] = dy + c * no;
                    if (ty == 8 && !sk::native_mmvq_segments(ty, seg, ni, stream)) throw std::runtime_error("W1 not admitted");
                    else if (ty != 8) sk::native_mmvq(ty, dw, seg.x[0], seg.y[0], ni, no, 1, stream);
                }
            };
            const auto native = [&] { sk::native_mmvq(ty, dw, q, dz, ni, no, rows, stream); };
            const auto candidate = [&] {
                seg.x[0] = q; seg.y[0] = dz;
                if (ty == 8 && !sk::native_rdna3_q8_0_segments_cols(seg, ni, rows, stream))
                    throw std::runtime_error("Q8 batch not admitted");
                if (ty == 13 && !sk::native_rdna3_q5_head(dw, q, aux, dz, ni, no, rows, stream))
                    throw std::runtime_error("Q5 head not admitted");
                if (ty == 14 && !sk::native_rdna3_q6_k_cols(dw, q, dz, ni, no, rows, stream))
                    throw std::runtime_error("Q6 batch not admitted");
            };
            const auto timed = [&](auto fn) {
                fn(); ck(hipEventRecord(a, stream));
                for (int i = 0; i < reps; ++i) fn();
                ck(hipEventRecord(b, stream)); ck(hipEventSynchronize(b));
                float ms = 0; ck(hipEventElapsedTime(&ms, a, b));
                return 1000.f * ms / reps;
            };
            const float ta = timed(one), tn = timed(native), tb = timed(candidate);
            const size_t bytes_out = rows * no * sizeof(float);
            ck(hipMemcpy(y.data(), dy, bytes_out, hipMemcpyDeviceToHost));
            ck(hipMemcpy(z.data(), dz, bytes_out, hipMemcpyDeviceToHost));
            const bool exact = std::memcmp(y.data(), z.data(), bytes_out) == 0;
            std::printf("%s W%d repeat %.1f native %.1f candidate %.1f us %s\n", name, rows, ta, tn, tb, exact ? "exact" : "MISMATCH");
            if (!exact) return 1;
        }
        ck(hipFree(aux)); ck(hipFree(dz)); ck(hipFree(dy)); ck(hipFree(dx)); ck(hipFree(q)); ck(hipFree(dw));
    }
    ck(hipEventDestroy(a)); ck(hipEventDestroy(b)); ck(hipStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
