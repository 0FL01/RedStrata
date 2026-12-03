// H-lookahead-kv M3 (gfx1103): K256-shaped consumer over a 64K global history (512 pages of 128 rows,
// row-major [row][8 heads x 128] K and V planes as in the engine). 274 chunks x 8 heads random pages.
// Prefetch modes before the consumer: none, translation touch (one dword per 4 KiB of each selected page span),
// full data read of the selected pages; then 0/1/2 real MoE pairs (IQ3_XXS gu + IQ4_NL down); then consume.
// Allocation: hipMalloc vs VMM (hipMemCreate DEVICE, minimum granularity pieces of 32 MiB).
// Clocks warmed 1.5 s. usage: lookahead_m3 GGUF
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"
using namespace strata::kernels;
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("err %s line %d\n",hipGetErrorString(e),__LINE__); exit(1);}}while(0)
constexpr int kRows = 65536, kPage = 128, kPages = kRows / kPage, kHeads = 8, kChunks = 274, kRowB = 1024;
// block = chunk, wave w = head w: reads 128 rows x 128 B of K and of V for page pages[chunk*8+w]
__global__ void __launch_bounds__(256) k256_like(const uint8_t* K, const uint8_t* V, const int* pages, unsigned* sink, int mode) {
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32, p = pages[blockIdx.x * kHeads + w];
  unsigned acc = 0;
  const size_t base = (size_t) p * kPage * kRowB + w * 128;
  if (mode == 1) {   // translation touch: one dword per 4 KiB of the page span (128 rows x 1 KiB = 128 KiB -> 32 touches)
    if (lane < 32) acc ^= *(const unsigned*) (K + base + (size_t) lane * 4096) ^ *(const unsigned*) (V + base + (size_t) lane * 4096);
  } else {
    for (int i = lane; i < kPage * 8; i += 32) {   // 128 rows x 8 uint4
      const int r = i / 8, c = i % 8;
      const uint4 a = *(const uint4*) (K + base + (size_t) r * kRowB + c * 16), b = *(const uint4*) (V + base + (size_t) r * kRowB + c * 16);
      acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
    }
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}
__global__ void __launch_bounds__(256) stream(const uint4* p, size_t n16, unsigned* sink) {
  unsigned acc = 0; for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n16; i += (size_t) gridDim.x * 256) { uint4 v = p[i]; acc ^= v.x ^ v.y; }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}
int main(int argc, char** argv) {
  const char* G = argv[1];
  const size_t off_gu = 4227035264ull, off_dn = 3195926656ull, rb_gu = iq_row_bytes(18, 2304), rb_dn = iq_row_bytes(20, 1152);
  const size_t eb_gu = rb_gu * 2304, eb_dn = rb_dn * 2304;
  int fd = open(G, O_RDONLY);
  auto load = [&](size_t off, size_t bytes) { size_t mo = off & ~size_t(4095); char* m = (char*) mmap(0, bytes + off - mo, PROT_READ, MAP_SHARED, fd, mo);
    char* d; CK(hipMalloc(&d, bytes)); CK(hipMemcpy(d, m + off - mo, bytes, hipMemcpyHostToDevice)); munmap(m, bytes + off - mo); return d; };
  char* gu = load(off_gu, eb_gu * 128); char* dn = load(off_dn, eb_dn * 128);
  hipStream_t s; CK(hipStreamCreate(&s));
  float* xf; CK(hipMalloc(&xf, 4 * 2304 * 8)); std::vector<float> hx(2304 * 8); std::mt19937 rng(5); std::normal_distribution<float> nd;
  for (auto& v : hx) v = nd(rng); CK(hipMemcpy(xf, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
  void *xq, *xq2; CK(hipMalloc(&xq, 2304 / 32 * 36 * 8)); CK(hipMalloc(&xq2, 1152 / 32 * 36 * 8));
  quantize_q8_1_rows(xf, 8, 2304, xq, s); quantize_q8_1_rows(xf, 8, 1152, xq2, s);
  float* y; CK(hipMalloc(&y, 4 * 2304 * 8)); unsigned* sink; CK(hipMalloc(&sink, 4));
  std::vector<int> all(128); for (int i = 0; i < 128; ++i) all[i] = i;
  auto moe = [&] { std::shuffle(all.begin(), all.end(), rng); MmvqSlots a{}, b{};
    for (int c = 0; c < 8; ++c) { a.w[c] = gu + all[c] * eb_gu; a.x[c] = (char*) xq + c * 2304 / 32 * 36; a.y[c] = y + c * 2304;
                                   b.w[c] = dn + all[c] * eb_dn; b.x[c] = (char*) xq2 + c * 1152 / 32 * 36; b.y[c] = y + c * 2304; }
    native_mmvq_slots(18, a, 8, 2304, 2304, s); native_mmvq_slots(20, b, 8, 1152, 2304, s); };
  const size_t plane = (size_t) kRows * kRowB;   // 64 MiB per plane (scales omitted)
  auto vmm_alloc = [&](size_t bytes) {
    hipMemAllocationProp prop{}; prop.type = hipMemAllocationTypePinned; prop.location.type = hipMemLocationTypeDevice; prop.location.id = 0;
    size_t g = 0; CK(hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum));
    hipDeviceptr_t base; CK(hipMemAddressReserve(&base, bytes, 0, 0, 0)); const size_t piece = std::max(g, (size_t) 32 << 20);
    for (size_t o = 0; o < bytes; o += piece) { hipMemGenericAllocationHandle_t h; CK(hipMemCreate(&h, piece, &prop, 0)); CK(hipMemMap((char*) base + o, piece, 0, h, 0));
      hipMemAccessDesc acc{}; acc.location = prop.location; acc.flags = hipMemAccessFlagsProtReadWrite; CK(hipMemSetAccess((char*) base + o, piece, &acc, 1)); }
    printf("VMM granularity %zu bytes, pieces %zu MiB\n", g, piece >> 20); return (uint8_t*) base; };
  char* junk; CK(hipMalloc(&junk, 256ull << 20)); CK(hipMemset(junk, 2, 256ull << 20));
  int* pages; CK(hipMalloc(&pages, 4 * kChunks * kHeads)); std::vector<int> hp(kChunks * kHeads);
  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  auto el = [&] { float ms; CK(hipEventSynchronize(e1)); CK(hipEventElapsedTime(&ms, e0, e1)); return ms * 1000.f; };
  auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  auto t0 = std::chrono::steady_clock::now(); while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1500)) { moe(); CK(hipStreamSynchronize(s)); }
  for (int alloc = 0; alloc < 2; ++alloc) {
    uint8_t *K, *V;
    if (alloc == 0) { CK(hipMalloc(&K, plane)); CK(hipMalloc(&V, plane)); } else { K = vmm_alloc(plane); V = vmm_alloc(plane); }
    CK(hipMemset(K, 1, plane)); CK(hipMemset(V, 3, plane));
    const char* an = alloc ? "vmm" : "hipMalloc";
    { std::vector<float> t; for (int r = 0; r < 15; ++r) { hipLaunchKernelGGL(stream, dim3(96), dim3(256), 0, s, (const uint4*) junk, (256ull << 20) / 16, sink);
        CK(hipEventRecord(e0, s)); hipLaunchKernelGGL(stream, dim3(12), dim3(256), 0, s, (const uint4*) K, plane / 16, sink); CK(hipEventRecord(e1, s)); t.push_back(el()); }
      printf("%-9s dense-plane stream 64 MiB, 12 blocks: %7.1f us %5.1f GB/s\n", an, med(t), plane / med(t) / 1e3); }
    for (int mode : {0, 1, 2}) for (int inter : {0, 1, 2}) {
      std::vector<float> t;
      for (int r = 0; r < 21; ++r) {
        for (int i = 0; i < kChunks * kHeads; ++i) hp[i] = rng() % kPages; CK(hipMemcpyAsync(pages, hp.data(), hp.size() * 4, hipMemcpyHostToDevice, s));
        hipLaunchKernelGGL(stream, dim3(96), dim3(256), 0, s, (const uint4*) junk, (256ull << 20) / 16, sink);   // evict L2
        if (mode) hipLaunchKernelGGL(k256_like, dim3(kChunks), dim3(256), 0, s, K, V, pages, sink, mode == 1 ? 1 : 0);
        for (int i = 0; i < inter; ++i) moe();
        CK(hipEventRecord(e0, s)); hipLaunchKernelGGL(k256_like, dim3(kChunks), dim3(256), 0, s, K, V, pages, sink, 0); CK(hipEventRecord(e1, s)); t.push_back(el());
      }
      const double bytes = 2.0 * kChunks * kHeads * kPage * 128;
      printf("%-9s K256-like consumer (%.1f MB) prefetch=%-11s then %d MoE pairs: %7.1f us %5.1f GB/s\n", an, bytes / 1e6,
             mode == 0 ? "none" : mode == 1 ? "translation" : "data", inter, med(t), bytes / med(t) / 1e3);
    }
  }
  return 0;
}
