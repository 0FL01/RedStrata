// Which host threads burn CPU while the GPU runs a long chain of small kernels with no host waits in between
// (as a device-routed decode token would), versus one hipEventSynchronize per 22 kernels (as now).
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <map>
#include <string>
#include <thread>
#include <vector>
__global__ void busy(float* x, int n) { float v = x[threadIdx.x]; for (int i = 0; i < n; ++i) v = v * 1.0000001f + 1e-7f; x[threadIdx.x] = v; }
static std::map<std::string, long> cpu() {   // per-thread utime+stime (ticks)
  std::map<std::string, long> m; DIR* d = opendir("/proc/self/task"); dirent* e;
  while ((e = readdir(d))) { if (e->d_name[0] == '.') continue; std::string p = std::string("/proc/self/task/") + e->d_name;
    char comm[64] = {0}; FILE* f = fopen((p + "/comm").c_str(), "r"); if (f) { fscanf(f, "%63s", comm); fclose(f); }
    f = fopen((p + "/stat").c_str(), "r"); if (!f) continue; char buf[1024]; fgets(buf, sizeof buf, f); fclose(f);
    char* s = strrchr(buf, ')'); long ut, st; int k = 0; char* tok = strtok(s + 2, " ");
    while (tok) { ++k; if (k == 12) ut = atol(tok); if (k == 13) { st = atol(tok); break; } tok = strtok(nullptr, " "); }
    m[std::string(comm) + ":" + e->d_name] = ut + st; }
  closedir(d); return m; }
int main() {
  float* x; hipMalloc(&x, 4096); hipStream_t s; hipStreamCreate(&s); hipEvent_t ev; hipEventCreateWithFlags(&ev, hipEventDisableTiming);
  for (int mode = 0; mode < 2; ++mode) {
    auto t0 = cpu(); auto w0 = std::chrono::steady_clock::now();
    for (int tok = 0; tok < 200; ++tok) {
      for (int k = 0; k < 1086; ++k) {
        hipLaunchKernelGGL(busy, dim3(1), dim3(64), 0, s, x, 1200);   // ~ tens of us each
        if (mode == 1 && k % 22 == 21) { hipEventRecord(ev, s); hipEventSynchronize(ev); }
      }
      hipStreamSynchronize(s);
    }
    auto w1 = std::chrono::steady_clock::now(); auto t1 = cpu();
    printf("mode %s: wall %.1f s\n", mode ? "sync every 22 kernels (like now)" : "no host waits (device-routed)", std::chrono::duration<double>(w1 - w0).count());
    for (auto& [k, v] : t1) { long d = v - (t0.count(k) ? t0[k] : 0); if (d > 5) printf("   %-28s %6.2f s CPU\n", k.c_str(), d / 100.0); }
  }
  return 0;
}
