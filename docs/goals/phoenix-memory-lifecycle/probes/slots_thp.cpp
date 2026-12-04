// Leaf replay of Inkling W1 expert slot kernels on real GGUF expert bytes (gfx1103), by backing.
// Phoenix memory-lifecycle H2 copy of rdna3-decode-speed/probes/slots_bench.cpp:
// usage: slots_thp GGUF OFFSET TYPE N_IN N_OUT N_EXPERTS MODE(dev|map|anon4k|thp) [iters]
// anon4k/thp: the bytes copied into anonymous memory with MADV_NOHUGEPAGE / MADV_HUGEPAGE and registered read-only;
// their own VMAs' AnonHugePages (from /proc/self/smaps) are printed before and after registration, with copy and
// registration times, so huge pages are verified rather than assumed.
// Times: stock native_mmvq_slots (what the engine calls) with 8 distinct experts per launch, rotating;
// plus a load-only kernel reading the same rows with 1 wave/row, 4 rows/block (the stock geometry), and a
// contiguous-split load-only kernel (ceiling for the same bytes).
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>
#include <string>
// AnonHugePages (kB) summed over the VMAs that overlap [p, p + n), and their total size (kB)
static void vma_huge(const void* p, size_t n, long& huge_kb, long& size_kb) {
  huge_kb = size_kb = 0; FILE* f = fopen("/proc/self/smaps", "r"); if (!f) return; char line[512]; bool in = false;
  const uintptr_t a = (uintptr_t) p, b = a + n;
  while (fgets(line, sizeof line, f)) {
    unsigned long lo, hi;
    if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2 && strchr(line, '-') < strchr(line, ' ')) { in = lo < b && hi > a; continue; }
    long v; if (in && sscanf(line, "AnonHugePages: %ld kB", &v) == 1) huge_kb += v;
    if (in && sscanf(line, "Size: %ld kB", &v) == 1) size_kb += v;
  }
  fclose(f);
}
#include <algorithm>
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"
using namespace strata::kernels;
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("err %s line %d\n",hipGetErrorString(e),__LINE__); exit(1);}}while(0)

__global__ void __launch_bounds__(128) load_rows(MmvqSlots s, size_t rb, int n_out, unsigned* sink) {
  const int row = blockIdx.x * 4 + threadIdx.y; if (row >= n_out) return;
  const unsigned* w = (const unsigned*)((const char*)s.w[blockIdx.y] + (size_t)row * rb);
  unsigned acc = 0; for (int i = threadIdx.x; i < (int)(rb / 4); i += 32) acc ^= w[i];
  if (acc == 0x9e3779b9u) sink[0] = acc;
}
__global__ void __launch_bounds__(256) load_flat(MmvqSlots s, size_t bytes, unsigned* sink) {
  const uint4* w = (const uint4*)s.w[blockIdx.y]; size_t n = bytes / 16; unsigned acc = 0;
  for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) { uint4 v = w[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}


__global__ void __launch_bounds__(128) load_rows16(MmvqSlots s, size_t rb, int n_out, unsigned* sink) {
  const int row = blockIdx.x * 4 + threadIdx.y; if (row >= n_out) return;
  const char* w = (const char*)s.w[blockIdx.y] + (size_t)row * rb;
  unsigned acc = 0; const int n16 = (int)(rb / 16);
  for (int i = threadIdx.x; i < n16; i += 32) { uint4 v; __builtin_memcpy(&v, w + 16 * i, 16); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  for (int i = n16 * 16 + threadIdx.x * 2; i < (int)rb; i += 64) acc ^= *(const unsigned short*)(w + i);
  if (acc == 0x9e3779b9u) sink[0] = acc;
}
// a block of 128 threads stages R adjacent rows (contiguous R*rb bytes) to LDS with 16B loads, then waves read rows from LDS
template<int R>
__global__ void __launch_bounds__(128) load_tile(MmvqSlots s, size_t rb, int n_out, unsigned* sink) {
  extern __shared__ uint4 lds[];
  const int t = threadIdx.y * 32 + threadIdx.x, row0 = blockIdx.x * R;
  const char* w = (const char*)s.w[blockIdx.y] + (size_t)row0 * rb;
  const int bytes = R * (int)rb, n16 = bytes / 16;
  for (int i = t; i < n16; i += 128) { uint4 v; __builtin_memcpy(&v, w + 16 * i, 16); lds[i] = v; }
  __syncthreads();
  const unsigned* l4 = (const unsigned*)lds; unsigned acc = 0;
  for (int r = threadIdx.y; r < R; r += 4) for (int i = threadIdx.x; i < (int)(rb / 4); i += 32) acc ^= l4[r * (rb / 4) + i];
  if (acc == 0x9e3779b9u) sink[0] = acc;
}
int main(int argc, char** argv) {
  if (argc < 8) { printf("usage\n"); return 1; }
  const char* path = argv[1]; size_t off = strtoull(argv[2], 0, 10); int type = atoi(argv[3]);
  int n_in = atoi(argv[4]), n_out = getenv("NOUT") ? atoi(getenv("NOUT")) : atoi(argv[5]), nexp = atoi(argv[6]); bool map = !strcmp(argv[7], "map");
  int iters = argc > 8 ? atoi(argv[8]) : 400; int count = argc > 9 ? atoi(argv[9]) : 8;
  size_t rb = iq_row_bytes(type, n_in), eb = rb * atoi(argv[5]), tb = eb * nexp;
  int fd = open(path, O_RDONLY); size_t pg = 4096, moff = off & ~(pg - 1), mlen = tb + (off - moff);
  char* m = (char*)mmap(0, mlen, PROT_READ, MAP_SHARED, fd, moff); if (m == MAP_FAILED) { perror("mmap"); return 1; }
  const char* src = m + (off - moff);
  char* base;
  const bool thp = !strcmp(argv[7], "thp"), anon4k = !strcmp(argv[7], "anon4k");
  if (thp || anon4k) {   // the same bytes in anonymous memory (2 MiB-THP or 4 KiB pages), registered read-only
    const size_t al = size_t(2) << 20, len = (tb + al - 1) / al * al;
    char* a = (char*) mmap(0, len + al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char* h = (char*) (((uintptr_t) a + al - 1) & ~(al - 1));
    if (madvise(h, len, thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE)) perror("madvise");
    const auto c0 = std::chrono::steady_clock::now();
    memcpy(h, src, tb);
    const double copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
    long hk, sk; vma_huge(h, len, hk, sk);
    const auto r0 = std::chrono::steady_clock::now();
    CK(hipHostRegister(h, len, hipHostRegisterMapped | hipHostRegisterReadOnly)); char* d; CK(hipHostGetDevicePointer((void**)&d, h, 0)); base = d;
    const double reg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
    long hk2, sk2; vma_huge(h, len, hk2, sk2);
    printf("backing %s: %.1f MiB copy %.1f ms register %.1f ms; VMA AnonHugePages %ld/%ld kB before register, %ld/%ld kB after\n",
           thp ? "thp" : "anon4k", len / 1048576.0, copy_ms, reg_ms, hk, sk, hk2, sk2);
  } else if (map) {
    CK(hipHostRegister(m, mlen, hipHostRegisterMapped | hipHostRegisterReadOnly)); char* d; CK(hipHostGetDevicePointer((void**)&d, m, 0)); base = d + (off - moff);
  } else { CK(hipMalloc(&base, tb)); CK(hipMemcpy(base, src, tb, hipMemcpyHostToDevice)); }
  // activations: count columns of random floats -> q8_1
  float* xf; CK(hipMalloc(&xf, sizeof(float) * n_in * count));
  std::vector<float> hx(n_in * count); std::mt19937 rng(7); std::normal_distribution<float> nd(0, 1);
  for (auto& v : hx) v = nd(rng);
  CK(hipMemcpy(xf, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
  void* xq; CK(hipMalloc(&xq, (size_t)n_in / 32 * 36 * count)); 
  float* y; CK(hipMalloc(&y, sizeof(float) * n_out * count)); unsigned* sink; CK(hipMalloc(&sink, 4));
  // precompute expert picks: 8 distinct per launch
  std::vector<std::vector<int>> picks(iters); std::vector<int> all(nexp); for (int i = 0; i < nexp; i++) all[i] = i;
  const bool hot = getenv("HOT") != nullptr;
  for (auto& p : picks) { std::shuffle(all.begin(), all.end(), rng); p.assign(all.begin(), all.begin() + count); if (hot) for (auto& v : p) v = 0; }
  auto mk = [&](int it) { MmvqSlots s{}; for (int c = 0; c < count; c++) { s.w[c] = base + (size_t)picks[it][c] * eb; s.x[c] = (char*)xq + (size_t)c * n_in / 32 * 36; s.y[c] = y + (size_t)c * n_out; } return s; };
  hipStream_t st; CK(hipStreamCreate(&st));
  hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
  quantize_q8_1_rows(xf, count, n_in, xq, st);
  auto timeit = [&](const char* name, auto fn) {
    for (int w = 0; w < 6; w++) { for (int it = 0; it < iters; it++) fn(it); CK(hipStreamSynchronize(st)); }
    CK(hipEventRecord(a, st)); for (int it = 0; it < iters; it++) fn(it); CK(hipEventRecord(b, st)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b)); double us = ms * 1000 / iters; double bytes = (double)rb * n_out * count;
    printf("%-22s type=%2d %s n_in=%d n_out=%d rb=%zu  %8.1f us/launch  %6.2f GB/s\n", name, type, thp ? "thp" : anon4k ? "anon4k" : map ? "map" : "dev", n_in, n_out, rb, us, bytes / us / 1e3);
  };
  if (const char* dump = getenv("DUMP")) {   // one launch on picks[0], outputs to a file for flag on/off comparison
    native_mmvq_slots(type, mk(0), count, n_in, n_out, st); CK(hipStreamSynchronize(st));
    std::vector<float> h((size_t) n_out * count); CK(hipMemcpy(h.data(), y, h.size() * 4, hipMemcpyDeviceToHost));
    FILE* f = fopen(dump, "wb"); fwrite(h.data(), 4, h.size(), f); fclose(f);
  }
  if (!getenv("NOSTOCK")) timeit("stock_slots", [&](int it) { if (!native_mmvq_slots(type, mk(it), count, n_in, n_out, st)) { printf("not supported\n"); exit(1);} });
  timeit("load_rows(1wave/row)", [&](int it) { hipLaunchKernelGGL(load_rows, dim3((n_out + 3) / 4, count), dim3(32, 4), 0, st, mk(it), rb, n_out, sink); });
  timeit("load_rows16B", [&](int it) { hipLaunchKernelGGL(load_rows16, dim3((n_out + 3) / 4, count), dim3(32, 4), 0, st, mk(it), rb, n_out, sink); });
  timeit("load_tile4", [&](int it) { hipLaunchKernelGGL(load_tile<4>, dim3(n_out / 4, count), dim3(32, 4), 4 * rb, st, mk(it), rb, n_out, sink); });
  timeit("load_tile16", [&](int it) { hipLaunchKernelGGL(load_tile<16>, dim3(n_out / 16, count), dim3(32, 4), 16 * rb, st, mk(it), rb, n_out, sink); });
  timeit("load_flat", [&](int it) { hipLaunchKernelGGL(load_flat, dim3(96, count), dim3(256), 0, st, mk(it), rb * n_out, sink); });
  return 0;
}
