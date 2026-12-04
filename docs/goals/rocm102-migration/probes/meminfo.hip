// hipMemGetInfo after init, after a kernel and after hipblasCreate: the runtime's own footprint per SDK.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdio>
__global__ void k(int* p) { if (p) *p = 1; }
static void show(const char* s) { size_t f = 0, t = 0; hipMemGetInfo(&f, &t); printf("%-16s free %.1f MiB total %.1f MiB\n", s, f / 1048576.0, t / 1048576.0); }
int main() {
  hipFree(nullptr); show("init");
  k<<<1, 1>>>(nullptr); hipDeviceSynchronize(); show("after kernel");
  hipblasHandle_t h; hipblasCreate(&h); show("after hipblas");
  int* p; hipMalloc(&p, 64 << 20); show("after 64 MiB");
  return 0;
}
