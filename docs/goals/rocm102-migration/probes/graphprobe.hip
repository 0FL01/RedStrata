// P5 leaf (same source on both SDKs): reproduce the old "empty chain vs graph chain" leaf and measure what a
// W1 visit would see. Per kernel: stream chain vs captured graph; per visit (22 kernels then a host wait, as
// after each router sync): stream launches vs graph launch vs graph launch after updating 8 kernel nodes.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
using clk = std::chrono::steady_clock;
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("FAIL %s: %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)
__global__ void empty() {}
__global__ void busy(float* x, int n) { float v = x[threadIdx.x]; for (int i = 0; i < n; ++i) v = v * 1.0000001f + 1e-7f; x[threadIdx.x] = v; }
static double us(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main() {
  float* x; CK(hipMalloc(&x, 4096)); CK(hipMemset(x, 0, 4096)); hipStream_t s; CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  auto w = clk::now(); while (us(w, clk::now()) < 1.5e6) { busy<<<12, 64, 0, s>>>(x, 20000); CK(hipStreamSynchronize(s)); }
  for (int kind = 0; kind < 2; ++kind) {   // 0: empty kernels, 1: ~10 us kernels (12 blocks)
    auto launch = [&](int i) { if (kind) busy<<<12, 64, 0, s>>>(x, 300 + (i & 7)); else empty<<<1, 32, 0, s>>>(); };
    const char* kn = kind ? "busy~10us" : "empty";
    // long chain: GPU drain cost per kernel
    std::vector<double> ts, tg;
    hipGraph_t g; hipGraphExec_t ge;
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal)); for (int i = 0; i < 1086; ++i) launch(i); CK(hipStreamEndCapture(s, &g));
    CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int r = 0; r < 30; ++r) {
      auto a = clk::now(); for (int i = 0; i < 1086; ++i) launch(i); CK(hipStreamSynchronize(s)); ts.push_back(us(a, clk::now()) / 1086);
      a = clk::now(); CK(hipGraphLaunch(ge, s)); CK(hipStreamSynchronize(s)); tg.push_back(us(a, clk::now()) / 1086);
    }
    printf("%-9s chain of 1086: stream %.2f us/kernel, graph %.2f us/kernel\n", kn, med(ts), med(tg));
    // visit: 22 kernels then wait; 48 visits a token
    hipGraph_t gv; hipGraphExec_t gve;
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal)); for (int i = 0; i < 22; ++i) launch(i); CK(hipStreamEndCapture(s, &gv));
    CK(hipGraphInstantiate(&gve, gv, nullptr, nullptr, 0));
    size_t nn = 0; CK(hipGraphGetNodes(gv, nullptr, &nn)); std::vector<hipGraphNode_t> nodes(nn); CK(hipGraphGetNodes(gv, nodes.data(), &nn));
    std::vector<hipKernelNodeParams> kp(nn); for (size_t i = 0; i < nn; ++i) CK(hipGraphKernelNodeGetParams(nodes[i], &kp[i]));
    std::vector<double> vs, vg, vu;
    for (int r = 0; r < 40; ++r) {
      auto a = clk::now(); for (int v = 0; v < 48; ++v) { for (int i = 0; i < 22; ++i) launch(i); CK(hipStreamSynchronize(s)); } vs.push_back(us(a, clk::now()) / 48);
      a = clk::now(); for (int v = 0; v < 48; ++v) { CK(hipGraphLaunch(gve, s)); CK(hipStreamSynchronize(s)); } vg.push_back(us(a, clk::now()) / 48);
      a = clk::now(); for (int v = 0; v < 48; ++v) { for (int i = 0; i < 8; ++i) CK(hipGraphExecKernelNodeSetParams(gve, nodes[i], &kp[i]));
        CK(hipGraphLaunch(gve, s)); CK(hipStreamSynchronize(s)); } vu.push_back(us(a, clk::now()) / 48);
    }
    printf("%-9s visit of 22 + sync: stream %.1f us, graph %.1f us, graph+8 node updates %.1f us\n", kn, med(vs), med(vg), med(vu));
    CK(hipGraphExecDestroy(ge)); CK(hipGraphDestroy(g)); CK(hipGraphExecDestroy(gve)); CK(hipGraphDestroy(gv));
  }
  return 0;
}
