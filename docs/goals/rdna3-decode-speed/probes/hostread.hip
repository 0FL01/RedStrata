#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
// CPU argmax over 200058 floats right after a GPU->host copy, in buffers of different kinds.
#include <algorithm>
#include <cmath>
constexpr int kLanes = 8;
static float largest(const float* x, int n) {
    float mx[kLanes]; std::fill(mx, mx + kLanes, -INFINITY); int i = 0;
    for (; i + kLanes <= n; i += kLanes) for (int j = 0; j < kLanes; ++j) mx[j] = std::max(mx[j], x[i + j]);
    float best = -INFINITY; for (int j = 0; j < kLanes; ++j) best = std::max(best, mx[j]);
    for (; i < n; ++i) best = std::max(best, x[i]); return best; }
static int most_likely(const float* logits, int n) { const float* at = std::find(logits, logits + n, largest(logits, n)); return at == logits + n ? 0 : (int) (at - logits); }
static int argmax_scalar(const float* p, int n) { int b = 0; float m = p[0]; for (int i = 1; i < n; ++i) if (p[i] > m) { m = p[i]; b = i; } return b; }
int main() {
  const int n = 200058; const size_t bytes = n * 4;
  float* d; hipMalloc(&d, bytes); std::vector<float> h0(n); for (int i = 0; i < n; ++i) h0[i] = float((i * 7919) % 1000) / 1000.f; hipMemcpy(d, h0.data(), bytes, hipMemcpyHostToDevice);
  hipStream_t st; hipStreamCreate(&st);
  struct Kind { const char* name; float* p; };
  std::vector<Kind> kinds;
  float* a; hipHostMalloc((void**) &a, bytes, hipHostMallocDefault); kinds.push_back({"hipHostMalloc default", a});
  float* b; hipHostMalloc((void**) &b, bytes, hipHostMallocNonCoherent); kinds.push_back({"hipHostMalloc noncoherent", b});
  float* c = (float*) aligned_alloc(4096, bytes); hipHostRegister(c, bytes, hipHostRegisterDefault); kinds.push_back({"malloc+hipHostRegister", c});
  float* m = (float*) aligned_alloc(4096, bytes); kinds.push_back({"plain malloc (memcpy D2H sync)", m});
  for (auto& k : kinds) {
    double copy_us = 0, scan_us = 0; int r = 0;
    for (int it = 0; it < 200; ++it) {
      auto t0 = std::chrono::steady_clock::now();
      hipMemcpyAsync(k.p, d, bytes, hipMemcpyDeviceToHost, st); hipStreamSynchronize(st);
      auto t1 = std::chrono::steady_clock::now();
      r += most_likely(k.p, n);
      auto t2 = std::chrono::steady_clock::now();
      if (it >= 20) { copy_us += std::chrono::duration<double, std::micro>(t1 - t0).count(); scan_us += std::chrono::duration<double, std::micro>(t2 - t1).count(); }
    }
    printf("%-32s copy+sync %7.1f us  CPU argmax %7.1f us  (%d)\n", k.name, copy_us / 180, scan_us / 180, r & 1);
  }
  return 0;
}
