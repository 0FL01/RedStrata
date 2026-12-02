// Temporary exact-parity check of the shipped H2 entry points, not a timing test.
#include "inkling_attend_lean.hpp"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::poly::inkling;
constexpr int N = 2048, H = 24, D = 128, Hkv = 8, R = 16;

void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    std::exit(2);
}

template<class T> T* allocate(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n*sizeof(T)));
    return p;
}

__device__ uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x * 0x846ca68bu;
}

__global__ void random_float(float* p, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        p[i] = (int(mix(i + seed)%4093) - 2046) * (1.f/2048.f);
}

__global__ void random_q8(uint8_t* p, __half* s, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        p[i] = uint8_t(int(mix(i + seed)%255) - 127);
        if (i%32 == 0) s[i/32] = __float2half(float(mix(i/32 + seed)%127 + 1)/32768.f);
    }
}

int check(int pos, int rows) {
    const size_t answers = size_t(rows)*H*D, cache = size_t(pos+rows)*Hkv*D;
    auto* k = allocate<uint8_t>(cache);
    auto* v = allocate<uint8_t>(cache);
    auto* ks = allocate<__half>(cache/32);
    auto* vs = allocate<__half>(cache/32);
    auto* q = allocate<float>(answers);
    auto* rel = allocate<float>(N*H*R);
    auto* table = allocate<float>(1024*R);
    auto* sink = allocate<float>(N*H);
    auto* gate = allocate<float>(answers);
    auto* y = allocate<float>(answers);
    auto* scratch = allocate<uint8_t>(kH2PrestageBytes);
    random_q8<<<256, 256>>>(k, ks, cache, 36828);
    random_q8<<<256, 256>>>(v, vs, cache, 44255);
    random_float<<<256, 256>>>(q, answers, 701);
    random_float<<<128, 256>>>(rel, N*H*R, 234);
    random_float<<<64, 256>>>(table, 1024*R, 407);
    random_float<<<64, 256>>>(sink, N*H, 683);
    random_float<<<256, 256>>>(gate, answers, 741);
    ck(cudaGetLastError());
    Attend a{q, rel, table, sink, gate, {k, reinterpret_cast<uint16_t*>(ks)},
             {v, reinterpret_cast<uint16_t*>(vs)}, pos, rows, 0, 0, y};
    std::vector<float> stock(answers), staged(answers);
    attend_flash_h2(a, nullptr);
    ck(cudaMemcpy(stock.data(), y, answers*sizeof(float), cudaMemcpyDeviceToHost));
    attend_flash_h2(a, nullptr, scratch);
    ck(cudaMemcpy(staged.data(), y, answers*sizeof(float), cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < answers; ++i)
        bad += std::memcmp(&stock[i], &staged[i], sizeof(float)) != 0;
    std::printf("pos=%d rows=%d output_floats=%zu bit_mismatches=%zu\n", pos, rows, answers, bad);
    void* buffers[] = {k, v, ks, vs, q, rel, table, sink, gate, y, scratch};
    for (void* p : buffers) ck(cudaFree(p));
    return bad != 0;
}

int main() { return check(63488, 2047) | check(63491, 2048); }
