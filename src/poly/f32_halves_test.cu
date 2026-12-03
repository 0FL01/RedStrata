// src/poly/f32_halves_test.cu - F32 products from BF16-exact halves against the same products from floats.
//
// STRATA_PHOENIX_BF16_EXACT keeps an F32 tensor as its upper 16 bits when every value's lower 16 bits are zero
// (Inkling-2-Mini's router and loop controllers). Each kernel widens a weight back to its float, so every output
// must be the float kernel's, to the bit: gemv_f32_waves (all lane widths and the block-a-row shape), its dual
// router form with the host copies, the multi-segment form and the verifier router. Every "FAIL" fails the run.
//
// usage: poly_f32_halves_test   (exit 0: every comparison the same bits)
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata;

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(T));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

bool gpu_ok = true;

std::vector<float> down(const float* d, size_t n) {
    std::vector<float> v(n);
    if (const cudaError_t e = cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost); e != cudaSuccess) {
        std::printf("FAIL D2H: %s\n", cudaGetErrorString(e));
        gpu_ok = false;
    }
    return v;
}

// BF16-exact weights: random floats with the lower 16 bits cleared; the halves are their upper 16 bits.
void weights(size_t n, std::mt19937& rng, std::vector<float>& f, std::vector<uint16_t>& h) {
    std::normal_distribution<float> nd(0.f, 0.05f);
    f.resize(n);
    h.resize(n);
    for (size_t i = 0; i < n; ++i) {
        float v = nd(rng);
        uint32_t u;
        std::memcpy(&u, &v, 4);
        u &= 0xffff0000u;
        std::memcpy(&f[i], &u, 4);
        h[i] = (uint16_t) (u >> 16);
    }
}

int same(const char* what, const float* a, const float* b, size_t n) {
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
        gpu_ok = false;
        return 1;
    }
    const auto x = down(a, n), y = down(b, n);
    if (std::memcmp(x.data(), y.data(), n * 4) == 0) return 0;
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i) diff += std::memcmp(&x[i], &y[i], 4) != 0;
    std::printf("FAIL %s: %zu of %zu outputs differ\n", what, diff, n);
    return 1;
}

}  // namespace

int main() {
    cudaStream_t st;
    cudaStreamCreate(&st);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0, checks = 0;
    // shapes the engine runs (router 2304x128, control down 4608x64, gain/forget 64x2304) and each launcher branch
    const int shapes[][2] = {{2304, 128}, {4608, 64}, {64, 2304}, {128, 2304}, {256, 512}, {1024, 1024}, {32, 64}};
    for (const auto& s : shapes) {
        const int n_in = s[0], n_out = s[1];
        std::vector<float> wf;
        std::vector<uint16_t> wh;
        weights((size_t) n_in * n_out, rng, wf, wh);
        float* dwf = upload(wf);
        uint16_t* dwh = upload(wh);
        for (int rows : {1, 2, 3, 8, 16, 31}) {
            std::vector<float> x((size_t) n_in * rows);
            for (float& v : x) v = nd(rng);
            float* dx = upload(x);
            float *y0, *y1;
            cudaMalloc(&y0, (size_t) n_out * rows * 4);
            cudaMalloc(&y1, (size_t) n_out * rows * 4);
            poly::gemv_f32_waves(dwf, dx, y0, n_in, n_out, n_out, rows, st);
            poly::gemv_f32_waves(dwh, dx, y1, n_in, n_out, n_out, rows, st);
            char what[96];
            std::snprintf(what, sizeof what, "gemv_f32_waves %dx%d rows %d", n_in, n_out, rows);
            bad += same(what, y0, y1, (size_t) n_out * rows);
            ++checks;
            cudaFree(dx);
            cudaFree(y0);
            cudaFree(y1);
        }
        cudaFree(dwf);
        cudaFree(dwh);
    }
    // the router: dual form (scores and host copies) and the verifier router, 2304 x 128
    {
        std::vector<float> wf;
        std::vector<uint16_t> wh;
        weights(2304 * 128, rng, wf, wh);
        float* dwf = upload(wf);
        uint16_t* dwh = upload(wh);
        std::vector<float> x(2304 * 8);
        for (float& v : x) v = nd(rng);
        float* dx = upload(x);
        float *y0, *y1, *h0, *h1, *x0, *x1;
        cudaMalloc(&y0, 128 * 8 * 4);
        cudaMalloc(&y1, 128 * 8 * 4);
        cudaMallocHost(&h0, 128 * 4);
        cudaMallocHost(&h1, 128 * 4);
        cudaMallocHost(&x0, 2304 * 4);
        cudaMallocHost(&x1, 2304 * 4);
        const bool a = poly::gemv_f32_waves_dual(dwf, dx, y0, h0, x0, 2304, 128, 128, 1, st);
        const bool b = poly::gemv_f32_waves_dual(dwh, dx, y1, h1, x1, 2304, 128, 128, 1, st);
        cudaDeviceSynchronize();
        if (!a || !b) { std::printf("FAIL dual: launched %d/%d\n", a, b); ++bad; }
        bad += same("dual scores", y0, y1, 128);
        if (std::memcmp(h0, h1, 128 * 4) || std::memcmp(x0, x1, 2304 * 4)) { std::printf("FAIL dual host copies\n"); ++bad; }
        for (int rows = 2; rows <= 8; ++rows) {
            poly::inkling_verifier_router(dwf, dx, y0, rows, st);
            poly::inkling_verifier_router(dwh, dx, y1, rows, st);
            char what[64];
            std::snprintf(what, sizeof what, "verifier router rows %d", rows);
            bad += same(what, y0, y1, (size_t) 128 * rows);
        }
        checks += 9;
    }
    // three control-down segments (the decode heads), 4608 x 64, as floats and as halves
    for (int rows : {1, 4, 31}) {
        poly::F32Segments sf, sh;
        std::vector<float*> keep;
        for (int g = 0; g < 3; ++g) {
            std::vector<float> wf, x((size_t) 4608 * rows);
            std::vector<uint16_t> wh;
            weights(4608 * 64, rng, wf, wh);
            for (float& v : x) v = nd(rng);
            float *y0, *y1;
            cudaMalloc(&y0, 64 * rows * 4);
            cudaMalloc(&y1, 64 * rows * 4);
            sf.w[g] = upload(wf);
            sh.h[g] = upload(wh);
            sf.x[g] = sh.x[g] = upload(x);
            sf.y[g] = y0;
            sh.y[g] = y1;
        }
        poly::gemv_f32_waves_segments(sf, 3, 4608, 64, 64, rows, st);
        poly::gemv_f32_waves_segments(sh, 3, 4608, 64, 64, rows, st);
        for (int g = 0; g < 3; ++g) {
            char what[64];
            std::snprintf(what, sizeof what, "segments g%d rows %d", g, rows);
            bad += same(what, sf.y[g], sh.y[g], (size_t) 64 * rows);
            ++checks;
        }
    }
    if (!gpu_ok) ++bad;
    std::printf("%s: %d comparisons, %d failed\n", bad ? "FAIL" : "ok", checks, bad);
    return bad ? 1 : 0;
}
