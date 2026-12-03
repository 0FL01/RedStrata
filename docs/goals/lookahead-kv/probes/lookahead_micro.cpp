// H-lookahead-kv MICRO on gfx1103. Real expert bytes (IQ3_XXS gate/up blk.8, IQ4_NL down blk.6) as the MoE
// inside the V-2..V window; a KV-sized device buffer read by a 12-block streaming "consumer".
// M0 consumer alone (cold).  M1 prefetch X MB of the consumer's range, then Y MB of intervening traffic (real MoE
// launches), then time the consumer over those X MB vs cold.  M2 MoE on stream A || KV stream on stream B:
// makespan vs sequential.  usage: lookahead_micro GGUF
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <fcntl.h>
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
// decode-attention-shaped reader: `blocks` blocks each stream a contiguous slice
__global__ void __launch_bounds__(256) consume(const uint4* p, size_t n16, unsigned* sink) {
  const size_t per = (n16 + gridDim.x - 1) / gridDim.x, b = blockIdx.x * per, e = b + per < n16 ? b + per : n16;
  unsigned acc = 0;
  for (size_t i = b + threadIdx.x; i < e; i += 256) { uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}
int main(int argc, char** argv) {
  const char* G = argv[1];
  const size_t off_gu = 4227035264ull, off_dn = 3195926656ull;
  const size_t rb_gu = iq_row_bytes(18, 2304), rb_dn = iq_row_bytes(20, 1152);
  const size_t eb_gu = rb_gu * 2304, eb_dn = rb_dn * 2304;
  int fd = open(G, O_RDONLY);
  auto load = [&](size_t off, size_t bytes) { size_t mo = off & ~size_t(4095); char* m = (char*) mmap(0, bytes + off - mo, PROT_READ, MAP_SHARED, fd, mo);
    char* d; CK(hipMalloc(&d, bytes)); CK(hipMemcpy(d, m + off - mo, bytes, hipMemcpyHostToDevice)); munmap(m, bytes + off - mo); return d; };
  char* gu = load(off_gu, eb_gu * 128); char* dn = load(off_dn, eb_dn * 128);
  hipStream_t sa, sb; CK(hipStreamCreate(&sa)); CK(hipStreamCreate(&sb));
  float* xf; CK(hipMalloc(&xf, 4 * 2304 * 8)); std::vector<float> hx(2304 * 8); std::mt19937 rng(3); std::normal_distribution<float> nd;
  for (auto& v : hx) v = nd(rng); CK(hipMemcpy(xf, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
  void *xq, *xq2; CK(hipMalloc(&xq, 2304 / 32 * 36 * 8)); CK(hipMalloc(&xq2, 1152 / 32 * 36 * 8));
  quantize_q8_1_rows(xf, 8, 2304, xq, sa); quantize_q8_1_rows(xf, 8, 1152, xq2, sa);
  float* y; CK(hipMalloc(&y, 4 * 2304 * 8)); unsigned* sink; CK(hipMalloc(&sink, 4));
  std::vector<int> all(128); for (int i = 0; i < 128; ++i) all[i] = i; int round = 0;
  auto moe = [&](hipStream_t s) {   // one visit's routed experts: 8 gate/up + 8 down, fresh random picks
    std::shuffle(all.begin(), all.end(), rng); MmvqSlots a{}, b{};
    for (int c = 0; c < 8; ++c) { a.w[c] = gu + all[c] * eb_gu; a.x[c] = (char*) xq + c * 2304 / 32 * 36; a.y[c] = y + c * 2304;
                                   b.w[c] = dn + all[c] * eb_dn; b.x[c] = (char*) xq2 + c * 1152 / 32 * 36; b.y[c] = y + c * 2304; }
    native_mmvq_slots(18, a, 8, 2304, 2304, s); native_mmvq_slots(20, b, 8, 1152, 2304, s); ++round; };
  const size_t KV = 143ull << 20;   // one 64K global visit of dense Q8 K+V
  char* kv; CK(hipMalloc(&kv, KV)); CK(hipMemset(kv, 1, KV));
  char* junk; CK(hipMalloc(&junk, 256ull << 20)); CK(hipMemset(junk, 2, 256ull << 20));
  hipEvent_t e0, e1, e2; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1)); CK(hipEventCreate(&e2));
  auto flush = [&](hipStream_t s) { hipLaunchKernelGGL(consume, dim3(96), dim3(256), 0, s, (const uint4*) junk, (256ull << 20) / 16, sink); };
  auto warm = [&] { for (int i = 0; i < 300; ++i) moe(sa); CK(hipStreamSynchronize(sa)); };
  auto el = [&](hipEvent_t a, hipEvent_t b) { float ms; CK(hipEventSynchronize(b)); CK(hipEventElapsedTime(&ms, a, b)); return ms * 1000.f; };
  auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  warm();
  // M0: consumer alone, cold, 12 blocks (CU-matched like decode attention) and 96 blocks
  for (int blocks : {12, 96}) { std::vector<float> t; for (int r = 0; r < 15; ++r) { flush(sa); CK(hipEventRecord(e0, sa));
      hipLaunchKernelGGL(consume, dim3(blocks), dim3(256), 0, sa, (const uint4*) kv, KV / 16, sink); CK(hipEventRecord(e1, sa)); t.push_back(el(e0, e1)); }
    printf("M0 consumer %3d blocks, 143 MiB cold: %8.1f us  %5.1f GB/s\n", blocks, med(t), KV / med(t) / 1e3); }
  // MoE alone per visit
  { std::vector<float> t; for (int r = 0; r < 31; ++r) { CK(hipEventRecord(e0, sa)); moe(sa); moe(sa); CK(hipEventRecord(e1, sa)); t.push_back(el(e0, e1)); }
    printf("MoE proxy, 2 visits (2x[IQ3_XXS gu + IQ4_NL down]): %8.1f us\n", med(t)); }
  // M1: prefetch X, intervening traffic, consume X
  for (size_t X : {256u << 10, 1u << 20, 2u << 20, 4u << 20}) {
    for (int inter : {0, 1, 2, 4}) {   // number of MoE launches pairs in between (each ~ 25 MB of weights)
      std::vector<float> hot, cold;
      for (int r = 0; r < 21; ++r) {
        flush(sa); hipLaunchKernelGGL(consume, dim3(12), dim3(256), 0, sa, (const uint4*) kv, X / 16, sink);   // prefetch
        for (int i = 0; i < inter; ++i) moe(sa);
        CK(hipEventRecord(e0, sa)); hipLaunchKernelGGL(consume, dim3(12), dim3(256), 0, sa, (const uint4*) kv, X / 16, sink); CK(hipEventRecord(e1, sa)); hot.push_back(el(e0, e1));
        flush(sa); for (int i = 0; i < inter; ++i) moe(sa);
        CK(hipEventRecord(e0, sa)); hipLaunchKernelGGL(consume, dim3(12), dim3(256), 0, sa, (const uint4*) kv, X / 16, sink); CK(hipEventRecord(e1, sa)); cold.push_back(el(e0, e1));
      }
      printf("M1 X=%5zu KiB after %d MoE launches: prefetched %7.1f us  cold %7.1f us  saved %6.1f us\n", X >> 10, inter, med(hot), med(cold), med(cold) - med(hot));
    }
  }
  // M2: MoE (2 visits) on A concurrently with a KV stream of S MiB on B
  for (size_t S : {16ull << 20, 48ull << 20, 143ull << 20}) {
    std::vector<float> seq, conc, a_only, b_only;
    for (int r = 0; r < 15; ++r) {
      flush(sa); CK(hipStreamSynchronize(sa));
      CK(hipEventRecord(e0, sa)); moe(sa); moe(sa); CK(hipEventRecord(e1, sa));
      hipLaunchKernelGGL(consume, dim3(12), dim3(256), 0, sa, (const uint4*) kv, S / 16, sink); CK(hipEventRecord(e2, sa));
      seq.push_back(el(e0, e2)); a_only.push_back(el(e0, e1)); b_only.push_back(el(e1, e2));
      flush(sa); CK(hipStreamSynchronize(sa));
      CK(hipEventRecord(e0, sa)); CK(hipStreamWaitEvent(sb, e0, 0));
      moe(sa); moe(sa); hipLaunchKernelGGL(consume, dim3(12), dim3(256), 0, sb, (const uint4*) kv, S / 16, sink);
      CK(hipEventRecord(e1, sb)); CK(hipStreamWaitEvent(sa, e1, 0)); CK(hipEventRecord(e2, sa)); conc.push_back(el(e0, e2));
    }
    printf("M2 KV stream %3zu MiB: MoE %7.1f + KV %7.1f = seq %7.1f us; concurrent makespan %7.1f us; hidden %6.1f us (%4.1f%% of KV time)\n",
           S >> 20, med(a_only), med(b_only), med(seq), med(conc), med(seq) - med(conc), 100 * (med(seq) - med(conc)) / med(b_only));
  }
  return 0;
}
