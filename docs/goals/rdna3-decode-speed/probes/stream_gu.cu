// L3 leaf: persistent streaming IQ gate/up slots (2304 -> 2304, 8 experts) vs stock mmvq_slots_kernel<TY,..,packed>.
// Includes iq_kernels.cu verbatim for the exact vec_dot functions and the stock kernel. Byte source: a persistent block
// streams 16-row groups of each expert through double-buffered LDS (16-byte coalesced loads). Math from LDS in two
// exact modes: Pack=0 the stock per-row lane order (k = lane, +32, +64), Pack=1 four rows per wave with the 4x8
// leftover calls packed into one pass (accumulator moved, FMA contraction kept). Both end in rdna3_slot_sum.
// usage: stream_gu GGUF OFFSET TYPE MODE(dev|map) ITERS [P...]
#include "../src-l1b/src/kernels/cuda/iq_kernels.cu"
#include <sys/mman.h>
#include <fcntl.h>
#include <chrono>
#include <vector>
#include <random>
#include <algorithm>
#include <cstring>
using namespace strata::kernels;
namespace v {
template<int TY>
__device__ __forceinline__ float call(const uint8_t* row, const block_q8_1* x, int k) {
    using F = Fmt<TY>;
    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
    const auto* xb = x + kbx * (F::qk / 32);
    if constexpr (TY == 16) return vec_dot_iq2_xxs_q8_1<true>(row, xb, kbx, iqs);
    else if constexpr (TY == 17) return vec_dot_iq2_xs_q8_1<true>(row, xb, kbx, iqs);
    else if constexpr (TY == 18) return vec_dot_iq3_xxs_q8_1<true>(row, xb, kbx, iqs);
    else if constexpr (TY == 21) return vec_dot_iq3_s_q8_1<true>(row, xb, kbx, iqs);
    else if constexpr (TY == 22) return vec_dot_iq2_s_q8_1<true>(row, xb, kbx, iqs);
    else return F::dot(row, xb, kbx, iqs);
}
struct S8 { const uint8_t* w[8]; const block_q8_1* x[8]; float* y[8]; };
constexpr int kRows = 16, kGpe = 2304 / kRows;
template<int TY, int RB, int Pack, bool Compute>
__global__ void __launch_bounds__(128) stream_gu(S8 s, int groups_total, unsigned* sink) {
    constexpr int GB = kRows * RB, G16 = GB / 16, PER = (G16 + 127) / 128;
    __shared__ uint4 buf[2][PER * 128];
    const int t = threadIdx.x, wv = t >> 5, lane = t & 31;
    const int g0 = int((long long) blockIdx.x * groups_total / gridDim.x), g1 = int((long long) (blockIdx.x + 1) * groups_total / gridDim.x);
    if (g0 >= g1) return;
    uint4 reg[PER];
    auto load = [&](int g) {
        const uint4* src = reinterpret_cast<const uint4*>(s.w[g / kGpe] + size_t(g % kGpe) * GB);
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int j = t + 128 * i; if (j < G16) reg[i] = src[j]; }
    };
    auto store = [&](int b) {
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int j = t + 128 * i; if (j < G16) buf[b][j] = reg[i]; }
    };
    unsigned keep = 0;
    load(g0); store(0); __syncthreads();
    for (int g = g0; g < g1; ++g) {
        const int b = (g - g0) & 1;
        if (g + 1 < g1) load(g + 1);
        if constexpr (Compute) {
            const int e = g / kGpe, row0 = (g % kGpe) * kRows;
            const uint8_t* lds = reinterpret_cast<const uint8_t*>(buf[b]);
            const block_q8_1* x = s.x[e];
            if constexpr (Pack == 0) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* wr = lds + size_t(wv * 4 + r) * RB;
                    float acc = 0.0f;
                    for (int k = lane; k < 72; k += 32) acc += call<TY>(wr, x, k);
                    const float o = rdna3_slot_sum(acc);
                    if (lane == 0) s.y[e][row0 + wv * 4 + r] = o;
                }
            } else {
                const int mr = lane >> 3, ml = lane & 7;
                float acc[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* wr = lds + size_t(wv * 4 + r) * RB;
                    acc[r] = 0.0f;
                    acc[r] += call<TY>(wr, x, lane);
                    acc[r] += call<TY>(wr, x, lane + 32);
                }
                float a0 = __shfl(acc[0], ml, 32), a1 = __shfl(acc[1], ml, 32), a2 = __shfl(acc[2], ml, 32), a3 = __shfl(acc[3], ml, 32);
                float mine = mr == 0 ? a0 : mr == 1 ? a1 : mr == 2 ? a2 : a3;
                mine += call<TY>(lds + size_t(wv * 4 + mr) * RB, x, 64 + ml);
#pragma unroll
                for (int r = 0; r < 4; ++r) { const float back = __shfl(mine, r * 8 + ml, 32); if (lane < 8) acc[r] = back; }
#pragma unroll
                for (int r = 0; r < 4; ++r) { const float o = rdna3_slot_sum(acc[r]); if (lane == 0) s.y[e][row0 + wv * 4 + r] = o; }
            }
        } else {
            const unsigned* l4 = reinterpret_cast<const unsigned*>(buf[b]);
            for (int i = t; i < GB / 4; i += 128) keep ^= l4[i];
        }
        if (g + 1 < g1) { __syncthreads(); store(b ^ 1); }
        __syncthreads();
    }
    if (keep == 0x9e3779b9u) sink[0] = keep;
}
}  // namespace v

#include <fstream>
#include <sstream>
#include <string>
// ROUTES=file LAYER=n: replay captured W1 picks of one physical layer; R picks read the device copy, U picks the
// registered GGUF mapping (as resident and UMA experts in the engine). Returns launches as (expert, mapped) x 8.
static std::vector<std::vector<std::pair<int, bool>>> load_routes() {
    std::vector<std::vector<std::pair<int, bool>>> out;
    const char* f = getenv("ROUTES"); const char* l = getenv("LAYER"); if (!f || !l) return out;
    std::ifstream in(f); std::string line; const int layer = atoi(l);
    while (std::getline(in, line)) {
        std::istringstream is(line); std::string tag; long long pos; int visit, il; if (!(is >> tag >> pos >> visit >> il) || tag != "RT" || il != layer) continue;
        std::vector<std::pair<int, bool>> v; std::string r; bool cpu = false;
        while (is >> r) { if (r[0] == 'C') cpu = true; v.push_back({atoi(r.c_str() + 1), r[0] == 'U'}); }
        if (!cpu && v.size() == 8) out.push_back(v);
    }
    return out;
}
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("err %s line %d\n",hipGetErrorString(e),__LINE__); exit(1);}}while(0)
template<int TY, int RB> int run(int argc, char** argv) {
    const char* path = argv[1]; size_t off = strtoull(argv[2], 0, 10); bool map = !strcmp(argv[4], "map"); int iters = atoi(argv[5]);
    std::vector<int> Ps; for (int i = 6; i < argc; ++i) Ps.push_back(atoi(argv[i])); if (Ps.empty()) Ps = {24, 48, 96};
    const int n_in = 2304, n_out = 2304, count = 8; const size_t rb = RB, eb = rb * n_out, tb = eb * 128;
    if (iq_row_bytes(TY, n_in) != rb) { printf("row bytes mismatch\n"); return 1; }
    int fd = open(path, O_RDONLY); size_t moff = off & ~size_t(4095), mlen = tb + (off - moff);
    char* m = (char*) mmap(0, mlen, PROT_READ, MAP_SHARED, fd, moff);
    uint8_t* base; uint8_t* mbase = nullptr;
    const auto routes = load_routes();
    if (map || !routes.empty()) { CK(hipHostRegister(m, mlen, hipHostRegisterMapped | hipHostRegisterReadOnly)); char* d; CK(hipHostGetDevicePointer((void**) &d, m, 0)); mbase = (uint8_t*) d + (off - moff); }
    if (map) base = mbase;
    else { CK(hipMalloc(&base, tb)); CK(hipMemcpy(base, m + (off - moff), tb, hipMemcpyHostToDevice)); }
    hipStream_t st; CK(hipStreamCreate(&st));
    float* xf; CK(hipMalloc(&xf, 4 * n_in * count)); std::vector<float> hx(n_in * count); std::mt19937 rng(7); std::normal_distribution<float> nd;
    for (auto& q : hx) q = nd(rng); CK(hipMemcpy(xf, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    void* xq; CK(hipMalloc(&xq, (size_t) n_in / 32 * 36 * count)); quantize_q8_1_rows(xf, count, n_in, xq, st);
    float *y0, *y1; CK(hipMalloc(&y0, 4 * n_out * count)); CK(hipMalloc(&y1, 4 * n_out * count)); unsigned* sink; CK(hipMalloc(&sink, 4));
    std::vector<std::vector<int>> picks(iters); std::vector<int> all(128); for (int i = 0; i < 128; ++i) all[i] = i;
    std::vector<std::vector<char>> mapped(iters, std::vector<char>(count, map ? 1 : 0)); int nmap = 0;
    for (int it = 0; it < iters; ++it) {
        auto& p = picks[it];
        if (!routes.empty()) { const auto& r = routes[it % routes.size()]; p.clear(); for (int c = 0; c < count; ++c) { p.push_back(r[c].first); mapped[it][c] = r[c].second; nmap += r[c].second; } }
        else { std::shuffle(all.begin(), all.end(), rng); p.assign(all.begin(), all.begin() + count); }
    }
    if (!routes.empty()) printf("replaying %zu captured launches, %.1f%% of picks mapped\n", routes.size(), 100.0 * nmap / (iters * count));
    auto wptr = [&](int it, int c) { return (mapped[it][c] ? mbase : base) + (size_t) picks[it][c] * eb; };
    auto ms = [&](int it, float* y) { MmvqSlots s{}; for (int c = 0; c < count; c++) { s.w[c] = wptr(it, c); s.x[c] = (char*) xq + (size_t) c * n_in / 32 * 36; s.y[c] = y + (size_t) c * n_out; } return s; };
    auto s8 = [&](int it, float* y) { v::S8 s{}; for (int c = 0; c < count; c++) { s.w[c] = wptr(it, c); s.x[c] = (const block_q8_1*) ((char*) xq + (size_t) c * n_in / 32 * 36); s.y[c] = y + (size_t) c * n_out; } return s; };
    auto stock = [&](int it, float* y) { if constexpr (TY == 19) mmvq_slots_kernel<19, MmvqSlots, false><<<dim3(n_out / 4, count), dim3(32, 4), 0, st>>>(ms(it, y), rb, n_in, n_out);
                                          else mmvq_slots_kernel<TY, MmvqSlots, true><<<dim3(n_out / 4, count), dim3(32, 4), 0, st>>>(ms(it, y), rb, n_in, n_out); };
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto timeit = [&](const char* name, int p, auto fn) {
        auto t0 = std::chrono::steady_clock::now(); while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1200)) { for (int it = 0; it < 50; ++it) fn(it, y0); CK(hipStreamSynchronize(st)); }
        CK(hipEventRecord(e0, st)); for (int it = 0; it < iters; ++it) fn(it, y0); CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        float tm; CK(hipEventElapsedTime(&tm, e0, e1)); const double us = tm * 1000 / iters;
        printf("%-12s type=%2d P=%4d %s%s %8.1f us/launch %6.2f GB/s\n", name, TY, p, map ? "map" : "dev", routes.empty() ? "" : "+routes", us, eb * 8.0 / us / 1e3); };
    auto parity = [&](const char* name, auto fn) { for (int it = 0; it < 2; ++it) { stock(it, y0); fn(it, y1); CK(hipStreamSynchronize(st));
        std::vector<float> a(n_out * count), b(n_out * count); CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
        if (memcmp(a.data(), b.data(), a.size() * 4)) { int bad = 0; for (size_t i = 0; i < a.size(); ++i) bad += memcmp(&a[i], &b[i], 4) != 0; printf("PARITY FAIL %s: %d differ\n", name, bad); } } };
    timeit("stock", 0, stock);
    for (int P : Ps) {
        auto k_load = [&](int it, float* y) { v::stream_gu<TY, RB, 0, false><<<P, 128, 0, st>>>(s8(it, y), 8 * v::kGpe, sink); };
        auto k_s0 = [&](int it, float* y) { v::stream_gu<TY, RB, 0, true><<<P, 128, 0, st>>>(s8(it, y), 8 * v::kGpe, sink); };
        auto k_s1 = [&](int it, float* y) { v::stream_gu<TY, RB, 1, true><<<P, 128, 0, st>>>(s8(it, y), 8 * v::kGpe, sink); };
        parity("stream_stock", k_s0); parity("stream_pack4", k_s1);
        timeit("stream_load", P, k_load); timeit("stream_stock", P, k_s0); timeit("stream_pack4", P, k_s1);
    }
    return 0;
}
int main(int argc, char** argv) {
    switch (atoi(argv[3])) {
        case 18: return run<18, 882>(argc, argv);
        case 21: return run<21, 990>(argc, argv);
        case 16: return run<16, 594>(argc, argv);
        case 17: return run<17, 666>(argc, argv);
        case 22: return run<22, 738>(argc, argv);
        case 19: return run<19, 450>(argc, argv);
    }
    return 1;
}
