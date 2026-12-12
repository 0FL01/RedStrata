// gfx1103: compare certified W2 sparse logits with the full two-column Q6_K head.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/lm_head_screen.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <vector>

namespace {
namespace k = strata::kernels;
constexpr int K = 2048, V = 131072 + 4;  // All ties overflow the 131072-entry candidate list.
constexpr int row_bytes = K / 256 * 210;
constexpr int tied_head = 19 + 8;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template<class T> T* alloc(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

// A finite result outside the top 20 is fine, but it too must be an exact rescore.
bool compare(const char* name, int col, const float* ref, const float* got, int id, int expected, bool sparse) {
    std::vector<float> rank(ref, ref + V);
    if (!std::all_of(rank.begin(), rank.end(), [](float v) { return std::isfinite(v); })) {
        std::fprintf(stderr, "%s col %d: nonfinite reference\n", name, col);
        return false;
    }
    const int best = int(std::max_element(ref, ref + V) - ref);  // first ID wins ties
    std::nth_element(rank.begin(), rank.begin() + 19, rank.end(), std::greater<float>());
    const float cut = rank[19];
    int required = 0, kept = 0;
    for (int v = 0; v < V; ++v) {
        const bool masked = got[v] == -std::numeric_limits<float>::infinity();
        required += ref[v] >= cut;
        kept += !masked;
        if (masked ? ref[v] >= cut : std::memcmp(ref + v, got + v, sizeof(float)) != 0) {
            std::fprintf(stderr, "%s col %d id %d: cut %a ref %a got %a\n", name, col, v, cut, ref[v], got[v]);
            return false;
        }
    }
    std::printf("%s col %d: greedy %d (want %d), required %d, kept %d/%d\n", name, col, id, best, required, kept, V);
    return id == best && (!expected || required == expected) && (!sparse || kept < V);
}
}  // namespace

int main() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || (status == cudaSuccess && devices == 0)) {
        std::puts("SKIP: no HIP device");
        return 77;
    }
    check(status, "device count");
    int dev = 0;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&dev), "device");
    check(cudaGetDeviceProperties(&prop, dev), "properties");
    if (prop.warpSize != 32 || !k::gfx_arch_is(prop.gcnArchName, "gfx1103")) {
        std::printf("SKIP: requires gfx1103 Wave32, got %s\n", prop.gcnArchName);
        return 77;
    }
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(20);
    std::vector<uint8_t> w(V * row_bytes);
    for (auto& b : w) b = uint8_t(rng());
    for (size_t i = 208; i < w.size(); i += 210) w[i + 1] = 8 + (rng() & 3);  // FP16 d in [2^-13, 2^-12)
    // Opposite signs select disjoint groups. Each has 19 stronger rows and 8 tied at rank 20.
    for (int j = 0; j < 2 * tied_head; ++j) {
        const int row = (V - 1 + j * 7919) % V;
        for (int b = 0; b < K / 256; ++b) {
            auto* p = w.data() + row * row_bytes + b * 210;
            std::memset(p, 0xff, 192);  // Q6_K ql + qh: all +31
            std::memset(p + 192, 104 - std::min(j / 2, 19), 16);
            p[208] = 0;
            p[209] = (j & 1) ? 0x90 : 0x10;  // d = +/-2^-11
        }
    }
    auto* dw = alloc<uint8_t>(w.size());
    auto* proxy = alloc<uint8_t>(k::lm_head_screen_proxy_bytes(V, true));
    auto* scratch = alloc<uint8_t>(k::lm_head_screen_scratch_bytes());
    check(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "weights");
    k::LmHeadScreenMeta meta;
    if (!k::lm_head_screen_build(dw, proxy, meta, K, V, s, true) || !meta.valid || !meta.top20) {
        std::fprintf(stderr, "top20 proxy build failed\n");
        return 1;
    }
    auto* dx = alloc<float>(2 * K);
    auto* q = alloc<uint8_t>(k::native_q8_1_bytes(K, 2));
    auto* dense = alloc<float>(2 * V);
    auto* logits = alloc<float>(2 * V);
    auto* tokens = alloc<int32_t>(2);
    auto* ids = alloc<int32_t>(2);
    auto* flags = alloc<uint32_t>(2 * k::kNonfiniteBlocks);
    check(cudaMemset(tokens, 0, 2 * sizeof(int32_t)), "draft");
    std::vector<float> x(2 * K), ref(2 * V), got(2 * V);
    const size_t bytes = ref.size() * sizeof(float);
    int bad = 0;
    auto run = [&](const char* name, int expected, bool guard, bool poison = false) {
        int32_t id[2];
        uint32_t nf[2 * k::kNonfiniteBlocks];
        check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "input");
        k::native_quantize_q8_1(dx, q, K, 2, s);
        check(cudaMemsetAsync(dense, 0xff, bytes, s), "poison reference");
        k::native_mmvq(14, dw, q, dense, K, V, 2, s);
        // Inject a NaN scale only after the finite oracle call. Column 0 is unchanged.
        if (poison) check(cudaMemsetAsync(q + k::native_q8_1_bytes(K), 0xff, 2, s), "NaN scale");
        check(cudaMemsetAsync(logits, 0xff, bytes, s), "poison logits");
        check(cudaMemsetAsync(ids, 0xff, sizeof(id), s), "poison IDs");
        check(cudaMemsetAsync(flags, 0xff, sizeof(nf), s), "poison flags");
        k::lm_head_screen_w2(dw, proxy, meta, q, logits, scratch, tokens, K, V, ids, guard ? flags : nullptr, s);
        check(cudaStreamSynchronize(s), name);
        check(cudaMemcpy(ref.data(), dense, bytes, cudaMemcpyDeviceToHost), "dense");
        check(cudaMemcpy(got.data(), logits, bytes, cudaMemcpyDeviceToHost), "sparse");
        check(cudaMemcpy(id, ids, sizeof(id), cudaMemcpyDeviceToHost), "IDs");
        check(cudaMemcpy(nf, flags, sizeof(nf), cudaMemcpyDeviceToHost), "flags");
        for (int c = 0; c < 2; ++c) {
            const bool nan = poison && c == 1;
            uint32_t flag = 0;
            for (int b = 0; b < k::kNonfiniteBlocks; ++b) flag |= nf[c * k::kNonfiniteBlocks + b];
            if ((guard && flag != unsigned(nan)) || (nan && id[c] != 0)) {
                std::fprintf(stderr, "%s col %d: flag %u, greedy %d\n", name, c, flag, id[c]);
                ++bad;
            }
            if (!nan) {
                const bool require_masks = expected == tied_head && !poison;
                bad += !compare(name, c, ref.data() + c * V, got.data() + c * V, id[c], expected, require_masks);
            }
        }
    };
    std::normal_distribution<float> normal;
    for (auto& v : x) v = normal(rng);
    run("random", 0, false);
    std::fill(x.begin(), x.end(), 0.0f);
    run("zero overflow", V, true);
    for (int i = 0; i < 2 * K; ++i) x[i] = (i < K ? 1.f : -1.f) + 0.2f * normal(rng);
    run("cutoff ties", tied_head, true);
    run("NaN scale", tied_head, true, true);
    run("reset after fallback", tied_head, true);
    void* buffers[] = {flags, ids, tokens, logits, dense, q, dx, scratch, proxy, dw};
    for (void* p : buffers) check(cudaFree(p), "free");
    check(cudaStreamDestroy(s), "destroy stream");
    std::printf("lm_head_screen_top20_parity: %d failures\n", bad);
    return bad ? 1 : 0;
}
