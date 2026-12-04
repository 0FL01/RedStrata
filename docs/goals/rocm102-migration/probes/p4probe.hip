// P4 (same source on both SDKs): allocation/registration/map cost and GPU streaming read bandwidth for the
// backings the engine uses or could use on the 780M: hipMalloc (GTT), VMM device pieces, VMM host-NUMA
// pieces (if the runtime supports them), read-only registered file pages of the real GGUF (4K page cache,
// as UMA experts), registered anonymous THP memory. p4probe GGUF [MiB]
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
__global__ void rd(const uint4* p, size_t n, unsigned* out) {
  unsigned s = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) { uint4 v = p[i]; s ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (s == 0x12345678u) *out = s;
}
static unsigned* dout;
static double bw(const void* p, size_t bytes) {   // best of 5 cold-ish passes (buffer >> 2 MiB L2)
  double best = 1e9; hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
  for (int r = 0; r < 6; ++r) { hipEventRecord(a); rd<<<12 * 32, 256>>>((const uint4*)p, bytes / 16, dout); hipEventRecord(b); hipEventSynchronize(b);
    float t; hipEventElapsedTime(&t, a, b); if (r) best = std::min(best, (double)t); }
  return bytes / best / 1e6; }
static void warm() { auto w = clk::now(); std::vector<char> x(1); void* p; hipMalloc(&p, 64 << 20); while (ms(w, clk::now()) < 1500) bw(p, 64 << 20); hipFree(p); }
int main(int argc, char** argv) {
  const char* gguf = argc > 1 ? argv[1] : nullptr; size_t mib = argc > 2 ? atoi(argv[2]) : 1024, bytes = mib << 20;
  hipMalloc(&dout, 64); warm();
  int rt; hipRuntimeGetVersion(&rt); printf("runtime %d, %zu MiB\n", rt, mib);
  { auto a = clk::now(); void* p; hipError_t e = hipMalloc(&p, bytes); auto b = clk::now(); hipMemset(p, 1, bytes); hipDeviceSynchronize(); auto c = clk::now();
    printf("hipMalloc            alloc %7.2f ms  memset %7.2f ms  read %6.1f GB/s  %s\n", ms(a, b), ms(b, c), bw(p, bytes), hipGetErrorString(e));
    a = clk::now(); hipFree(p); printf("                     free %7.2f ms\n", ms(a, clk::now())); }
  for (int loc = 0; loc < 2; ++loc) {
    hipMemAllocationProp prop = {}; prop.type = hipMemAllocationTypePinned;
    if (loc == 0) { prop.location.type = hipMemLocationTypeDevice; prop.location.id = 0; }
    else { prop.location.type = hipMemLocationTypeHostNuma; prop.location.id = 0; }
    const char* nm = loc ? "VMM host-NUMA" : "VMM device";
    size_t g = 0; hipError_t e = hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended);
    size_t gmin = 0; hipMemGetAllocationGranularity(&gmin, &prop, hipMemAllocationGranularityMinimum);
    if (e != hipSuccess) { printf("%-20s granularity: %s\n", nm, hipGetErrorString(e)); continue; }
    size_t piece = 32ull << 20; int np = bytes / piece; void* va = nullptr;
    auto a = clk::now(); e = hipMemAddressReserve(&va, bytes, 0, nullptr, 0);
    std::vector<hipMemGenericAllocationHandle_t> h(np); int ok = 0;
    for (int i = 0; i < np && e == hipSuccess; ++i) { e = hipMemCreate(&h[i], piece, &prop, 0); if (e == hipSuccess) e = hipMemMap((char*)va + i * piece, piece, 0, h[i], 0); ok += e == hipSuccess; }
    hipMemAccessDesc acc = {}; acc.location.type = hipMemLocationTypeDevice; acc.location.id = 0; acc.flags = hipMemAccessFlagsProtReadWrite;
    if (e == hipSuccess) e = hipMemSetAccess(va, bytes, &acc, 1);
    auto b = clk::now();
    if (e != hipSuccess) { printf("%-20s gran %zu/%zu: create/map failed after %d pieces: %s\n", nm, gmin, g, ok, hipGetErrorString(e)); hipGetLastError(); }
    else { hipMemset(va, 1, bytes); hipDeviceSynchronize(); auto c = clk::now();
      printf("%-20s gran %zu/%zu  create+map %7.2f ms  memset %7.2f ms  read %6.1f GB/s\n", nm, gmin, g, ms(a, b), ms(b, c), bw(va, bytes)); }
    a = clk::now(); for (int i = 0; i < ok; ++i) { hipMemUnmap((char*)va + i * piece, piece); hipMemRelease(h[i]); } if (va) hipMemAddressFree(va, bytes);
    printf("                     unmap+release %7.2f ms\n", ms(a, clk::now()));
  }
  if (gguf) {
    int fd = open(gguf, O_RDONLY); off_t off = 4ll << 30;   // a 1 GiB range deep in the experts
    void* p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, off);
    std::vector<char> pc((bytes + 4095) / 4096); mincore(p, bytes, (unsigned char*)pc.data()); size_t res = 0; for (char c : pc) res += c & 1;
    volatile unsigned s = 0; for (size_t i = 0; i < bytes; i += 4096) s += ((const unsigned char*)p)[i];   // fault in
    auto a = clk::now(); hipError_t e = hipHostRegister(p, bytes, hipHostRegisterMapped | hipHostRegisterReadOnly); auto b = clk::now();
    void* dp = nullptr; hipHostGetDevicePointer(&dp, p, 0);
    printf("file pages register  %7.2f ms (page cache %.0f%% before)  read %6.1f GB/s  %s\n", ms(a, b), 100.0 * res / pc.size(), e == hipSuccess ? bw(dp, bytes) : 0.0, hipGetErrorString(e));
    a = clk::now(); hipHostUnregister(p); printf("                     unregister %7.2f ms\n", ms(a, clk::now())); munmap(p, bytes); close(fd);
  }
  { void* p = mmap(nullptr, bytes + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char* q = (char*)(((uintptr_t)p + (2 << 20) - 1) & ~uintptr_t((2 << 20) - 1)); madvise(q, bytes, MADV_HUGEPAGE); memset(q, 1, bytes);
    auto a = clk::now(); hipError_t e = hipHostRegister(q, bytes, hipHostRegisterMapped | hipHostRegisterReadOnly); auto b = clk::now();
    void* dp = nullptr; hipHostGetDevicePointer(&dp, q, 0);
    printf("THP anon register    %7.2f ms  read %6.1f GB/s  %s\n", ms(a, b), e == hipSuccess ? bw(dp, bytes) : 0.0, hipGetErrorString(e));
    a = clk::now(); hipHostUnregister(q); printf("                     unregister %7.2f ms\n", ms(a, clk::now())); munmap(p, bytes + (2 << 20)); }
  return 0;
}
