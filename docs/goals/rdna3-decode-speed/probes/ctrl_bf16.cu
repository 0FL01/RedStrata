// Leaf: Inkling F32 controller/router GEMVs with weights stored F32 vs BF16 (exact widening). Same math order.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("err %s line %d\n",hipGetErrorString(e),__LINE__); exit(1);}}while(0)
__device__ __forceinline__ float4 ld4(const float* p, int i) { return reinterpret_cast<const float4*>(p)[i]; }
__device__ __forceinline__ float4 ld4(const uint16_t* p, int i) {
    const uint2 v = reinterpret_cast<const uint2*>(p)[i];   // 4 bf16
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}
// gemv_rows_body (block a row, 256 threads, float4 steps) - router 2304->128 and ctrl_down 4608->64
template<typename T> __global__ void __launch_bounds__(256) gemv_rows(const T* w, const float* x, float* y, int n_in) {
    __shared__ float waves[8];
    const int o = blockIdx.x; const T* wr = w + size_t(o) * n_in; float acc = 0.0f;
    for (int i = threadIdx.x; i < n_in / 4; i += 256) { const float4 a = ld4(wr, i), b = ld4(x, i); acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
    for (int d = 16; d > 0; d /= 2) acc += __shfl_xor(acc, d, 32);
    if (threadIdx.x % 32 == 0) waves[threadIdx.x / 32] = acc; __syncthreads();
    if (threadIdx.x == 0) { float s = 0; for (int i = 0; i < 8; ++i) s += waves[i]; y[o] = s; }
}
// control_out_body: 8 lanes an output, gain/forget rows of 64
template<typename T> __global__ void __launch_bounds__(256) ctrl_out(const T* gain, const T* forget, const float* rank, const float* msg, float* cur, int ranks) {
    const int lane = threadIdx.x % 8, o = blockIdx.x * 32 + threadIdx.x / 8;
    const T* g = gain + (size_t) o * ranks; const T* f = forget + (size_t) o * ranks;
    float ga = 0.f, fa = 0.f;
    for (int i = lane; i < ranks / 4; i += 8) { const float4 a = ld4(g, i), b = ld4(f, i), x = ld4(rank, i);
        ga += a.x * x.x + a.y * x.y + a.z * x.z + a.w * x.w; fa += b.x * x.x + b.y * x.y + b.z * x.z + b.w * x.w; }
    for (int d = 4; d > 0; d /= 2) { ga += __shfl_xor(ga, d, 32); fa += __shfl_xor(fa, d, 32); }
    if (lane == 0) cur[o] = (1.f - tanhf(fa)) * msg[o] + tanhf(ga) * msg[o];
}
int main() {
    std::mt19937 rng(1); std::normal_distribution<float> nd(0, 0.05f);
    const int NW = 48;   // distinct weight copies so nothing stays in L2 (like 48 visits)
    auto mkw = [&](size_t n, float** f, uint16_t** b) { std::vector<float> h(n * NW); std::vector<uint16_t> hb(n * NW);
        for (size_t i = 0; i < h.size(); ++i) { uint32_t u; float v = nd(rng); memcpy(&u, &v, 4); u &= 0xffff0000u; memcpy(&h[i], &u, 4); hb[i] = u >> 16; }
        CK(hipMalloc(f, h.size() * 4)); CK(hipMalloc(b, hb.size() * 2)); CK(hipMemcpy(*f, h.data(), h.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(*b, hb.data(), hb.size() * 2, hipMemcpyHostToDevice)); };
    float *rf, *df, *gf, *ff; uint16_t *rb, *db, *gb, *fb;
    mkw(2304 * 128, &rf, &rb); mkw(4608 * 64, &df, &db); mkw(2304 * 64, &gf, &gb); mkw(2304 * 64, &ff, &fb);
    float *x, *y0, *y1, *rank, *msg; CK(hipMalloc(&x, 4608 * 4)); CK(hipMalloc(&y0, 4096 * 4)); CK(hipMalloc(&y1, 4096 * 4)); CK(hipMalloc(&rank, 64 * 4)); CK(hipMalloc(&msg, 2304 * 4));
    std::vector<float> hx(4608); for (auto& v : hx) v = nd(rng) * 20; CK(hipMemcpy(x, hx.data(), 4608 * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(rank, hx.data(), 256, hipMemcpyHostToDevice)); CK(hipMemcpy(msg, hx.data(), 2304 * 4, hipMemcpyHostToDevice));
    hipStream_t st; CK(hipStreamCreate(&st)); hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    auto timeit = [&](const char* name, double bytes, auto fn) {
        for (int w = 0; w < 3000; ++w) fn(w % NW); CK(hipStreamSynchronize(st));
        const int it = 4800; CK(hipEventRecord(a, st)); for (int i = 0; i < it; ++i) fn(i % NW); CK(hipEventRecord(b, st)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b)); printf("%-28s %7.2f us  %6.1f GB/s\n", name, ms * 1000 / it, bytes / (ms * 1000 / it) / 1e3); };
    auto parity = [&](const char* name, auto f0, auto f1, int n) { f0(); f1(); CK(hipStreamSynchronize(st)); std::vector<float> A(n), B(n);
        CK(hipMemcpy(A.data(), y0, n * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(B.data(), y1, n * 4, hipMemcpyDeviceToHost)); printf("%s parity %s\n", name, memcmp(A.data(), B.data(), n * 4) ? "FAIL" : "bitwise ok"); };
    parity("router", [&] { gemv_rows<float><<<128, 256, 0, st>>>(rf, x, y0, 2304); }, [&] { gemv_rows<uint16_t><<<128, 256, 0, st>>>(rb, x, y1, 2304); }, 128);
    parity("ctrl_down", [&] { gemv_rows<float><<<64, 256, 0, st>>>(df, x, y0, 4608); }, [&] { gemv_rows<uint16_t><<<64, 256, 0, st>>>(db, x, y1, 4608); }, 64);
    parity("ctrl_out", [&] { ctrl_out<float><<<72, 256, 0, st>>>(gf, ff, rank, msg, y0, 64); }, [&] { ctrl_out<uint16_t><<<72, 256, 0, st>>>(gb, fb, rank, msg, y1, 64); }, 2304);
    timeit("router f32 (128x2304)", 2304 * 128 * 4., [&](int k) { gemv_rows<float><<<128, 256, 0, st>>>(rf + size_t(k) * 2304 * 128, x, y0, 2304); });
    timeit("router bf16", 2304 * 128 * 2., [&](int k) { gemv_rows<uint16_t><<<128, 256, 0, st>>>(rb + size_t(k) * 2304 * 128, x, y0, 2304); });
    timeit("ctrl_down f32 (64x4608)", 4608 * 64 * 4., [&](int k) { gemv_rows<float><<<64, 256, 0, st>>>(df + size_t(k) * 4608 * 64, x, y0, 4608); });
    timeit("ctrl_down bf16", 4608 * 64 * 2., [&](int k) { gemv_rows<uint16_t><<<64, 256, 0, st>>>(db + size_t(k) * 4608 * 64, x, y0, 4608); });
    timeit("ctrl_out f32 (2x2304x64)", 2 * 2304 * 64 * 4., [&](int k) { ctrl_out<float><<<72, 256, 0, st>>>(gf + size_t(k) * 2304 * 64, ff + size_t(k) * 2304 * 64, rank, msg, y0, 64); });
    timeit("ctrl_out bf16", 2 * 2304 * 64 * 2., [&](int k) { ctrl_out<uint16_t><<<72, 256, 0, st>>>(gb + size_t(k) * 2304 * 64, fb + size_t(k) * 2304 * 64, rank, msg, y0, 64); });
    return 0;
}
