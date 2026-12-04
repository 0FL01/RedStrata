// P1b (same source on both SDKs): host wait modes. waitmode {spin|yield|block|auto}
// Wake latency of kernel + event sync, and a W1-shaped visit loop (22 ~20 us kernels, then an event wait
// and ~5 us of host work, 48 visits a "token") with per-thread CPU and APU PPT.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <map>
#include <string>
#include <thread>
#include <vector>
using clk = std::chrono::steady_clock;
__global__ void empty() {}
__global__ void busy(float* x, int n) { float v = x[threadIdx.x]; for (int i = 0; i < n; ++i) v = v * 1.0000001f + 1e-7f; x[threadIdx.x] = v; }
static long cpu_ticks() { long tot = 0; DIR* d = opendir("/proc/self/task"); dirent* e;
  while ((e = readdir(d))) { if (e->d_name[0] == '.') continue; char p[128]; snprintf(p, sizeof p, "/proc/self/task/%s/stat", e->d_name);
    FILE* f = fopen(p, "r"); if (!f) continue; char buf[1024]; if (!fgets(buf, sizeof buf, f)) { fclose(f); continue; } fclose(f);
    char* s = strrchr(buf, ')'); int k = 0; char* tok = strtok(s + 2, " "); long ut = 0, st = 0;
    while (tok) { ++k; if (k == 12) ut = atol(tok); if (k == 13) { st = atol(tok); break; } tok = strtok(nullptr, " "); } tot += ut + st; }
  closedir(d); return tot; }
static double ppt_now() { for (int i = 0; i < 16; ++i) { char p[128]; snprintf(p, sizeof p, "/sys/class/hwmon/hwmon%d/name", i); FILE* f = fopen(p, "r"); if (!f) continue;
    char n[64] = {0}; if (fscanf(f, "%63s", n) != 1) n[0] = 0; fclose(f); if (strcmp(n, "amdgpu")) continue;
    snprintf(p, sizeof p, "/sys/class/hwmon/hwmon%d/power1_input", i); f = fopen(p, "r"); long uw = 0; if (f) { if (fscanf(f, "%ld", &uw) != 1) uw = 0; fclose(f); } return uw / 1e6; } return 0; }
int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "auto";
  unsigned fl = !strcmp(m, "spin") ? hipDeviceScheduleSpin : !strcmp(m, "yield") ? hipDeviceScheduleYield : !strcmp(m, "block") ? hipDeviceScheduleBlockingSync : hipDeviceScheduleAuto;
  hipSetDeviceFlags(fl);
  float* x; hipMalloc(&x, 4096); hipMemset(x, 0, 4096); hipStream_t s; hipStreamCreate(&s);
  hipEvent_t ev; hipEventCreateWithFlags(&ev, hipEventDisableTiming | (fl == hipDeviceScheduleBlockingSync ? hipEventBlockingSync : 0));
  auto w = clk::now(); while (std::chrono::duration<double>(clk::now() - w).count() < 1.5) { busy<<<12, 64, 0, s>>>(x, 20000); hipStreamSynchronize(s); }
  std::vector<double> l;
  for (int i = 0; i < 2000; ++i) { auto a = clk::now(); empty<<<1, 32, 0, s>>>(); hipEventRecord(ev, s); hipEventSynchronize(ev); l.push_back(std::chrono::duration<double, std::micro>(clk::now() - a).count()); }
  std::sort(l.begin(), l.end());
  // visit loop
  std::atomic<bool> on{true}; std::atomic<double> psum{0}; std::atomic<int> pn{0};
  std::thread pt([&] { while (on) { psum = psum + ppt_now(); pn = pn + 1; std::this_thread::sleep_for(std::chrono::milliseconds(100)); } });
  long c0 = cpu_ticks(); auto a = clk::now(); const int tokens = 60;
  for (int t = 0; t < tokens; ++t) for (int v = 0; v < 48; ++v) {
    for (int k = 0; k < 22; ++k) busy<<<12, 64, 0, s>>>(x, 600);
    hipEventRecord(ev, s); hipEventSynchronize(ev);
    auto h = clk::now(); while (std::chrono::duration<double, std::micro>(clk::now() - h).count() < 5) {}   // host routing
  }
  hipStreamSynchronize(s); double wall = std::chrono::duration<double>(clk::now() - a).count(); long c1 = cpu_ticks(); on = false; pt.join();
  printf("%-6s wake p10 %6.1f p50 %6.1f p90 %6.1f us | visit loop %.3f ms/token, CPU %.2f cores, PPT %.1f W\n", m,
         l[l.size() / 10], l[l.size() / 2], l[l.size() * 9 / 10], wall / tokens * 1e3, (c1 - c0) / 100.0 / wall, psum / std::max(1, (int)pn));
  return 0;
}
