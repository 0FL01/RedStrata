// P1 runtime probe (same source for both SDKs): launch cost, event/stream wake latency, pinned D2H round trip,
// and per-thread host CPU while the GPU runs W1-like chains (1086 small kernels a "token"; sync every 22 vs none),
// plus idle CPU after work (does ROCr keep polling?). APU power (amdgpu PPT) is averaged per phase.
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
static std::map<std::string, long> cpu() {
  std::map<std::string, long> m; DIR* d = opendir("/proc/self/task"); dirent* e;
  while ((e = readdir(d))) { if (e->d_name[0] == '.') continue; std::string p = std::string("/proc/self/task/") + e->d_name;
    char comm[64] = {0}; FILE* f = fopen((p + "/comm").c_str(), "r"); if (f) { if (fscanf(f, "%63s", comm) != 1) comm[0] = 0; fclose(f); }
    f = fopen((p + "/stat").c_str(), "r"); if (!f) continue; char buf[1024]; if (!fgets(buf, sizeof buf, f)) { fclose(f); continue; } fclose(f);
    char* s = strrchr(buf, ')'); long ut = 0, st = 0; int k = 0; char* tok = strtok(s + 2, " ");
    while (tok) { ++k; if (k == 12) ut = atol(tok); if (k == 13) { st = atol(tok); break; } tok = strtok(nullptr, " "); }
    m[std::string(comm) + ":" + e->d_name] = ut + st; }
  closedir(d); return m; }
static std::string hwmon() {
  for (int i = 0; i < 16; ++i) { char p[128]; snprintf(p, sizeof p, "/sys/class/hwmon/hwmon%d/name", i); FILE* f = fopen(p, "r"); if (!f) continue;
    char n[64] = {0}; if (fscanf(f, "%63s", n) != 1) n[0] = 0; fclose(f); if (!strcmp(n, "amdgpu")) { snprintf(p, sizeof p, "/sys/class/hwmon/hwmon%d/power1_input", i); return p; } }
  return ""; }
struct Power { std::string path = hwmon(); std::atomic<bool> on{false}; std::atomic<double> sum{0}; std::atomic<long> n{0}; std::thread t;
  void start() { sum = 0; n = 0; on = true; t = std::thread([this] { while (on) { FILE* f = fopen(path.c_str(), "r"); long uw = 0;
      if (f) { if (fscanf(f, "%ld", &uw) != 1) uw = 0; fclose(f); } sum = sum + uw / 1e6; n = n + 1; std::this_thread::sleep_for(std::chrono::milliseconds(100)); } }); }
  double stop() { on = false; t.join(); return n ? sum / n : 0; } };
static void report(const char* what, double wall, const std::map<std::string, long>& t0, const std::map<std::string, long>& t1, double watts) {
  long tot = 0; for (auto& [k, v] : t1) tot += v - (t0.count(k) ? t0.at(k) : 0);
  printf("%-44s wall %6.2f s  CPU %5.2f cores  PPT %5.1f W\n", what, wall, tot / 100.0 / wall, watts);
  for (auto& [k, v] : t1) { long d = v - (t0.count(k) ? t0.at(k) : 0); if (d > 2) printf("    %-26s %5.2f cores\n", k.c_str(), d / 100.0 / wall); } }
static double pct(std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[size_t(p * (v.size() - 1))]; }
int main() {
  float* x; hipMalloc(&x, 4096); hipMemset(x, 0, 4096); hipStream_t s; hipStreamCreate(&s);
  hipEvent_t ev; hipEventCreateWithFlags(&ev, hipEventDisableTiming);
  int* pin; hipHostMalloc(&pin, 64); int* dv; hipMalloc(&dv, 64); hipMemset(dv, 0, 64);
  // warm the clocks and code objects
  auto w = clk::now(); while (std::chrono::duration<double>(clk::now() - w).count() < 1.5) { busy<<<12, 64, 0, s>>>(x, 20000); hipStreamSynchronize(s); }
  // 1. launch cost (host enqueue) and GPU drain rate of empty kernels
  for (int rep = 0; rep < 2; ++rep) {
    auto a = clk::now(); for (int i = 0; i < 20000; ++i) hipLaunchKernelGGL(empty, dim3(1), dim3(32), 0, s);
    auto b = clk::now(); hipStreamSynchronize(s); auto c = clk::now();
    printf("empty launch: host %.2f us/launch, drained %.2f us/kernel\n", std::chrono::duration<double, std::micro>(b - a).count() / 20000,
           std::chrono::duration<double, std::micro>(c - a).count() / 20000); }
  // 2. wake latency: tiny kernel + event record + hipEventSynchronize; and hipStreamSynchronize; and pinned D2H 4 B + event sync
  std::vector<double> le, ls, lc;
  for (int i = 0; i < 3000; ++i) { auto a = clk::now(); empty<<<1, 32, 0, s>>>(); hipEventRecord(ev, s); hipEventSynchronize(ev); le.push_back(std::chrono::duration<double, std::micro>(clk::now() - a).count()); }
  for (int i = 0; i < 3000; ++i) { auto a = clk::now(); empty<<<1, 32, 0, s>>>(); hipStreamSynchronize(s); ls.push_back(std::chrono::duration<double, std::micro>(clk::now() - a).count()); }
  for (int i = 0; i < 3000; ++i) { auto a = clk::now(); empty<<<1, 32, 0, s>>>(); hipMemcpyAsync(pin, dv, 4, hipMemcpyDeviceToHost, s); hipEventRecord(ev, s); hipEventSynchronize(ev); lc.push_back(std::chrono::duration<double, std::micro>(clk::now() - a).count()); }
  printf("kernel+event sync   p10 %.1f p50 %.1f p90 %.1f us\n", pct(le, .1), pct(le, .5), pct(le, .9));
  printf("kernel+stream sync  p10 %.1f p50 %.1f p90 %.1f us\n", pct(ls, .1), pct(ls, .5), pct(ls, .9));
  printf("kernel+D2H 4B+event p10 %.1f p50 %.1f p90 %.1f us\n", pct(lc, .1), pct(lc, .5), pct(lc, .9));
  // 3. W1-like chains with per-thread CPU and PPT
  Power pw;
  for (int mode = 0; mode < 2; ++mode) {
    pw.start(); auto t0 = cpu(); auto a = clk::now();
    for (int tok = 0; tok < 150; ++tok) { for (int k = 0; k < 1086; ++k) { hipLaunchKernelGGL(busy, dim3(1), dim3(64), 0, s, x, 1200);
        if (mode == 1 && k % 22 == 21) { hipEventRecord(ev, s); hipEventSynchronize(ev); } } hipStreamSynchronize(s); }
    double wall = std::chrono::duration<double>(clk::now() - a).count(); auto t1 = cpu(); double W = pw.stop();
    report(mode ? "chain, event sync every 22 kernels" : "chain, no host waits", wall, t0, t1, W); }
  // 4. idle after work: does any runtime thread keep polling?
  pw.start(); auto t0 = cpu(); auto a = clk::now(); std::this_thread::sleep_for(std::chrono::seconds(3));
  double wall = std::chrono::duration<double>(clk::now() - a).count(); auto t1 = cpu(); report("idle 3 s after work", wall, t0, t1, pw.stop());
  return 0;
}
