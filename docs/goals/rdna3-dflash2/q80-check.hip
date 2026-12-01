// Exactness and light timing of the experimental batched Q8_0 projection vs repeated W1 segments.
#include <hip/hip_runtime.h>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace strata::kernels {
bool q80_verifier_columns_pilot(const void*, const void*, float*, int, int, int, void*);
}
namespace sk = strata::kernels;

void ck(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: q80-check MODEL.gguf");
    constexpr int k = 2304, n = 1024, most = 8, reps = 75;
    strata::GgufFile f(argv[1]);
    const auto* tensor = f.find("blk.2.attn_v.weight");
    if (!tensor || tensor->type != 8 || tensor->shape.size() != 2 || tensor->shape[0] != k || tensor->shape[1] != n)
        throw std::runtime_error("expected 2304 x 1024 Q8_0 value projection");
    float *dx = nullptr, *dy = nullptr, *dz = nullptr;
    uint8_t *dw = nullptr, *q = nullptr;
    hipStream_t stream = nullptr;
    hipEvent_t a, b;
    ck(hipStreamCreate(&stream)); ck(hipEventCreate(&a)); ck(hipEventCreate(&b));
    const size_t weight_bytes = strata::tensor_payload_bytes(*tensor), stride = sk::native_q8_1_bytes(k);
    ck(hipMalloc(&dw, weight_bytes)); ck(hipMalloc(&q, most * stride));
    ck(hipMalloc(&dx, most * k * sizeof(float))); ck(hipMalloc(&dy, most * n * sizeof(float)));
    ck(hipMalloc(&dz, most * n * sizeof(float)));
    ck(hipMemcpyAsync(dw, f.tensor_data(*tensor), weight_bytes, hipMemcpyHostToDevice, stream));
    std::vector<float> x(k * most), y(n * most), z(n * most);
    std::mt19937 rng(1701);
    std::normal_distribution<float> d(0.f, 1.f);
    for (float& x0 : x) x0 = d(rng);
    ck(hipMemcpyAsync(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    sk::native_quantize_q8_1(dx, q, k, most, stream);
    for (int rows = 2; rows <= most; ++rows) {
        const auto w1 = [&] {
            sk::MmvqSegments segment{};
            segment.count = 1; segment.w[0] = dw; segment.rows[0] = n;
            for (int r = 0; r < rows; ++r) {
                segment.x[0] = q + stride * r; segment.y[0] = dy + n * r;
                if (!sk::native_mmvq_segments(8, segment, k, stream)) throw std::runtime_error("W1 not admitted");
            }
        };
        const auto batch = [&] {
            if (!sk::q80_verifier_columns_pilot(dw, q, dz, k, n, rows, stream))
                throw std::runtime_error("batched control not admitted");
        };
        const auto timed = [&](auto launch) {
            launch(); ck(hipEventRecord(a, stream));
            for (int i = 0; i < reps; ++i) launch();
            ck(hipEventRecord(b, stream)); ck(hipEventSynchronize(b));
            float ms = 0; ck(hipEventElapsedTime(&ms, a, b));
            return 1000.0f * ms / reps;
        };
        const float ta = timed(w1), tb = timed(batch);
        const size_t bytes = rows * n * sizeof(float);
        ck(hipMemcpy(y.data(), dy, bytes, hipMemcpyDeviceToHost));
        ck(hipMemcpy(z.data(), dz, bytes, hipMemcpyDeviceToHost));
        const bool same = std::memcmp(y.data(), z.data(), bytes) == 0;
        std::printf("W%d %.3f -> %.3f us, %s\n", rows, ta, tb, same ? "exact" : "MISMATCH");
        if (!same) return 1;
    }
    ck(hipFree(dz)); ck(hipFree(dy)); ck(hipFree(dx)); ck(hipFree(q)); ck(hipFree(dw));
    ck(hipEventDestroy(a)); ck(hipEventDestroy(b)); ck(hipStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
