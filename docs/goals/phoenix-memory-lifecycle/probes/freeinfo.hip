// When does hipMemGetInfo show VMM memory as free again after cuMemUnmap + cuMemRelease on this device, and does the
// engine's address free / re-reserve change it? freeinfo [MiB]. Reads: before unmap, right after unmap+release,
// after address free+reserve, then every 1 ms for 300 ms.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
static size_t freeb() { size_t f = 0, t = 0; hipMemGetInfo(&f, &t); return f; }
int main(int argc, char** argv) {
  const size_t mib = argc > 1 ? atoi(argv[1]) : 128, piece = 32ull << 20, bytes = mib << 20;
  hipFree(nullptr);
  hipMemAllocationProp prop = {}; prop.type = hipMemAllocationTypePinned; prop.location.type = hipMemLocationTypeDevice; prop.location.id = 0;
  hipMemAccessDesc acc = {}; acc.location = prop.location; acc.flags = hipMemAccessFlagsProtReadWrite;
  for (int rep = 0; rep < 3; ++rep) {
    void* va = nullptr; hipMemAddressReserve(&va, bytes * 2, 0, nullptr, 0);
    std::vector<hipMemGenericAllocationHandle_t> h(bytes / piece);
    for (size_t i = 0; i < h.size(); ++i) { hipMemCreate(&h[i], piece, &prop, 0); hipMemMap((char*)va + i * piece, piece, 0, h[i], 0); }
    hipMemSetAccess(va, bytes, &acc, 1); hipMemset(va, 1, bytes); hipDeviceSynchronize();
    const size_t f0 = freeb();
    for (size_t i = 0; i < h.size(); ++i) { hipMemUnmap((char*)va + i * piece, piece); hipMemRelease(h[i]); }
    const size_t f1 = freeb();
    hipMemAddressFree(va, bytes * 2); void* va2 = nullptr; hipMemAddressReserve(&va2, bytes * 2, 0, va, 0);
    const size_t f2 = freeb();
    const auto t0 = std::chrono::steady_clock::now(); size_t f = f2; double reach78 = -1;
    for (int i = 0; i < 300; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); f = freeb();
      if (reach78 < 0 && f >= f0 + bytes / 8 * 7) reach78 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
    printf("rep %d: %zu MiB returned; free delta vs before unmap: after release %+.1f MiB, after addr free/reserve %+.1f MiB, "
           "after 300 ms %+.1f MiB; engine target (after-unmap reading + 7/8) %s; before-unmap + 7/8 reached at %.1f ms\n",
           rep, mib, (double(f1) - f0) / 1048576, (double(f2) - f0) / 1048576, (double(f) - f0) / 1048576,
           f >= f1 + bytes / 8 * 7 ? "reached" : "NOT reached", reach78);
    hipMemAddressFree(va2, bytes * 2);
  }
  return 0;
}
