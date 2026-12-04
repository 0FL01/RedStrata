// ROCm SDK smoke on gfx1103: device, kernel, hipBLAS SGEMM, VMM map, read-only host registration,
// then every loaded ROCm/HIP library from /proc/self/maps (to prove which SDK actually ran).
// Build: $SDK/bin/hipcc -O2 --offload-arch=gfx1103 smoke.hip -lhipblas -o smoke
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("FAIL %s: %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)

__global__ void axpy(float* y, const float* x, float a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}
__global__ void sum_u32(const unsigned* p, size_t n, unsigned long long* out) {
  unsigned long long s = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) s += p[i];
  atomicAdd(out, s);
}

int main() {
  int rt = 0, drv = 0; CK(hipRuntimeGetVersion(&rt)); CK(hipDriverGetVersion(&drv));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
  printf("runtime %d driver %d device %s arch %s CUs %d wave %d\n", rt, drv, p.name, p.gcnArchName, p.multiProcessorCount, p.warpSize);
  if (!strstr(p.gcnArchName, "gfx1103")) { printf("FAIL not gfx1103\n"); return 1; }

  // kernel
  const int n = 1 << 20; std::vector<float> hx(n, 1.5f), hy(n, 2.0f);
  float *x, *y; CK(hipMalloc(&x, n * 4)); CK(hipMalloc(&y, n * 4));
  CK(hipMemcpy(x, hx.data(), n * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(y, hy.data(), n * 4, hipMemcpyHostToDevice));
  axpy<<<n / 256, 256>>>(y, x, 2.0f, n); CK(hipGetLastError());
  CK(hipMemcpy(hy.data(), y, n * 4, hipMemcpyDeviceToHost));
  printf("kernel %s\n", hy[123] == 5.0f ? "PASS" : "FAIL");

  // hipBLAS SGEMM 256^3 vs host
  const int m = 256; std::vector<float> A(m * m), B(m * m), C(m * m, 0.f), R(m * m, 0.f);
  for (int i = 0; i < m * m; ++i) { A[i] = float((i * 7) % 13) - 6; B[i] = float((i * 5) % 11) - 5; }
  for (int j = 0; j < m; ++j) for (int k = 0; k < m; ++k) for (int i = 0; i < m; ++i) R[i + j * m] += A[i + k * m] * B[k + j * m];
  float *dA, *dB, *dC; CK(hipMalloc(&dA, m * m * 4)); CK(hipMalloc(&dB, m * m * 4)); CK(hipMalloc(&dC, m * m * 4));
  CK(hipMemcpy(dA, A.data(), m * m * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dB, B.data(), m * m * 4, hipMemcpyHostToDevice));
  hipblasHandle_t h; if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS) { printf("FAIL hipblasCreate\n"); return 1; }
  float one = 1, zero = 0;
  if (hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, m, m, m, &one, dA, m, dB, m, &zero, dC, m) != HIPBLAS_STATUS_SUCCESS) { printf("FAIL sgemm\n"); return 1; }
  CK(hipMemcpy(C.data(), dC, m * m * 4, hipMemcpyDeviceToHost));
  int bad = 0; for (int i = 0; i < m * m; ++i) bad += C[i] != R[i];
  printf("hipblas sgemm %s (%d mismatches)\n", bad ? "FAIL" : "PASS", bad);
  hipblasDestroy(h);

  // VMM: reserve, create 2 granules, map, access, unmap
  hipMemAllocationProp prop = {}; prop.type = hipMemAllocationTypePinned; prop.location.type = hipMemLocationTypeDevice; prop.location.id = 0;
  size_t gran = 0; CK(hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum));
  size_t vsz = 2 * gran; hipDeviceptr_t va; CK(hipMemAddressReserve((void**)&va, vsz * 2, 0, nullptr, 0));
  hipMemGenericAllocationHandle_t hd; CK(hipMemCreate(&hd, vsz, &prop, 0));
  CK(hipMemMap((void*)va, vsz, 0, hd, 0));
  hipMemAccessDesc acc = {}; acc.location = prop.location; acc.flags = hipMemAccessFlagsProtReadWrite;
  CK(hipMemSetAccess((void*)va, vsz, &acc, 1));
  CK(hipMemset((void*)va, 0x01, vsz));
  unsigned long long* dsum; CK(hipMalloc(&dsum, 8)); CK(hipMemset(dsum, 0, 8));
  sum_u32<<<48, 256>>>((const unsigned*)va, vsz / 4, dsum); CK(hipDeviceSynchronize());
  unsigned long long s = 0; CK(hipMemcpy(&s, dsum, 8, hipMemcpyDeviceToHost));
  printf("vmm granularity %zu sum %s\n", gran, s == (vsz / 4) * 0x01010101ull ? "PASS" : "FAIL");
  CK(hipMemUnmap((void*)va, vsz)); CK(hipMemRelease(hd)); CK(hipMemAddressFree((void*)va, vsz * 2));

  // read-only mapped host registration of file-like anonymous pages
  size_t hsz = 64ull << 20; void* hp = mmap(nullptr, hsz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  memset(hp, 0x02, hsz);
  CK(hipHostRegister(hp, hsz, hipHostRegisterMapped | hipHostRegisterReadOnly));
  void* dp = nullptr; CK(hipHostGetDevicePointer(&dp, hp, 0));
  CK(hipMemset(dsum, 0, 8)); sum_u32<<<48, 256>>>((const unsigned*)dp, hsz / 4, dsum); CK(hipDeviceSynchronize());
  CK(hipMemcpy(&s, dsum, 8, hipMemcpyDeviceToHost));
  printf("host register (ro|mapped) %s\n", s == (hsz / 4) * 0x02020202ull ? "PASS" : "FAIL");
  CK(hipHostUnregister(hp)); munmap(hp, hsz);

  // loaded libraries
  FILE* f = fopen("/proc/self/maps", "r"); char line[4096]; std::set<std::string> libs;
  while (fgets(line, sizeof line, f)) { char* q = strchr(line, '/'); if (!q) continue; q[strcspn(q, "\n")] = 0;
    if (strstr(q, ".so") && (strstr(q, "rocm") || strstr(q, "hip") || strstr(q, "hsa") || strstr(q, "roc") || strstr(q, "amd") || strstr(q, "drm") || strstr(q, "comgr"))) libs.insert(q); }
  fclose(f);
  for (auto& l : libs) printf("lib %s\n", l.c_str());
  return 0;
}
