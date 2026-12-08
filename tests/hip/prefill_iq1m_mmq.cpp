#include "strata/prefill/moe_mmq.hpp"
#include "ggml.h"
#include <hip/hip_runtime.h>

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mmq = strata::prefill::mmq;
constexpr int experts = 4, tokens = 43, rows = 2 * tokens;

// Audited GGML Q8_1 MMQ D4 layout, transposed by 128-value block then routed row.
struct D4Block { float d[4]; int8_t qs[128]; };
static_assert(sizeof(D4Block) == 144);

void ck(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t bytes) { ck(hipMalloc(&p, bytes)); }
    ~Buffer() { (void) hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
    template <class T> void upload(const std::vector<T>& v) {
        ck(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    template <class T> void download(std::vector<T>& v) const {
        ck(hipMemcpy(v.data(), p, v.size() * sizeof(T), hipMemcpyDeviceToHost));
    }
};

template <ggml_type type, typename Block, int K, int N>
void test() {
    constexpr int ld = 2 * N + 7, blocks_per_row = K / QK_K, blocks_per_role = N * blocks_per_row;
    constexpr bool variable_i = type == GGML_TYPE_IQ2_S;
    if (!mmq::fits(type, N) || !mmq::fits(type, 2 * N) || !mmq::whole_tiles(type, N, experts, variable_i) ||
        mmq::overread_bytes(type, K) != 0 || mmq::matrix_bytes(type, N, K) != blocks_per_role * sizeof(Block))
        throw std::runtime_error("MMQ tile or role admission");

    std::mt19937 rng(34729);
    std::vector<Block> joined(experts * 2 * blocks_per_role);
    for (auto& b : joined) {
        for (auto& q : b.qs) q = rng() & 255;
        for (auto& q : b.qh) q = rng() & 255;
        const uint16_t scale = (rng() & 0x83ff) | 0x2000;
        if constexpr (variable_i) {
            std::memcpy(&b.d, &scale, sizeof(scale));
            for (auto& q : b.scales) q = rng() & 255;
        } else {
            // The IQ1_M fp16 scale is stored across the high nibbles of the four scale words.
            for (int i = 0; i < 4; ++i) {
                b.scales[2 * i + 0] = rng() & 255;
                b.scales[2 * i + 1] = (rng() & 15) | (((scale >> (4 * i)) & 15) << 4);
            }
        }
    }
    std::vector<Block> gate(experts * blocks_per_role), up(gate.size());
    for (int e = 0; e < experts; ++e) {
        std::copy_n(joined.begin() + 2 * e * blocks_per_role, blocks_per_role, gate.begin() + e * blocks_per_role);
        std::copy_n(joined.begin() + (2 * e + 1) * blocks_per_role, blocks_per_role, up.begin() + e * blocks_per_role);
    }
    // Skew, a hole, and multiple J tiles; dst is not an identity scatter.
    constexpr int max_rows = variable_i ? 64 : 65;  // 64 forces the IQ2_S I128 tile.
    std::vector<int32_t> bounds = {0, 17, 17, 17 + max_rows, rows};
    std::vector<int32_t> src(rows), dst(rows + 128, 0), slots(rows), used(tokens, 0);
    for (int r = 0; r < rows; ++r) {
        src[r] = (r * 5 + 13) % tokens;
        slots[2 * src[r] + used[src[r]]++] = r;
        dst[r] = (r * 7 + 11) % rows;
    }
    std::vector<float> x(tokens * K);
    for (float& v : x) v = (int(rng() % 2049) - 1024) * 0.0007f;
    std::fill_n(x.data() + (tokens - 1) * K, K, 0.0f);
    std::vector<float> a(rows * ld, std::numeric_limits<float>::quiet_NaN()), b = a;
    const size_t qbytes = mmq::q8_bytes(rows, K), role_bytes = blocks_per_role * sizeof(Block);
    Buffer dx(x.size() * sizeof(float)), dq(qbytes), dqs(qbytes), dsrc(src.size() * sizeof(int32_t)),
           dslots(slots.size() * sizeof(int32_t)), dids(dst.size() * sizeof(int32_t)),
           dbounds(bounds.size() * sizeof(int32_t)), dj(experts * 2 * role_bytes),
           dg(experts * role_bytes), du(experts * role_bytes), da(a.size() * sizeof(float)), db(a.size() * sizeof(float));
    dx.upload(x); dsrc.upload(src); dslots.upload(slots); dids.upload(dst); dbounds.upload(bounds);
    dj.upload(joined); dg.upload(gate); du.upload(up); da.upload(a); db.upload(b);
    mmq::quantize(dx.as<float>(), dsrc.as<int32_t>(), dq.p, type, K, K, rows, nullptr);
    mmq::quantize_scatter(dx.as<float>(), dslots.as<int32_t>(), dsrc.as<int32_t>(), dqs.p,
                          type, K, K, tokens, 2, nullptr);
    mmq::Context ctx;
    mmq::Product p{};
    p.w = dj.p; p.type = type; p.w_rows = 2 * N; p.w_cols = K; p.expert_bytes = 2 * role_bytes;
    p.n = experts; p.xq = dq.p; p.ids = dids.as<int32_t>(); p.bounds = dbounds.as<int32_t>();
    p.total_rows = rows; p.max_rows = max_rows; p.dst = da.as<float>(); p.ld_dst = ld;
    ctx.run(p, nullptr);
    p.w_rows = N; p.expert_bytes = role_bytes; p.xq = dqs.p;
    for (int e0 : {0, 2}) {
        p.n = 2; p.bounds = dbounds.as<int32_t>() + e0; p.max_rows = e0 == 0 ? 17 : max_rows;
        p.w = dg.as<uint8_t>() + e0 * role_bytes; p.dst = db.as<float>();
        ctx.run(p, nullptr);
        p.w = du.as<uint8_t>() + e0 * role_bytes; p.dst = db.as<float>() + N;
        ctx.run(p, nullptr);
    }
    ck(hipDeviceSynchronize());
    da.download(a); db.download(b);
    std::vector<D4Block> q(rows * K / 128), qs(q.size());
    dq.download(q); dqs.download(qs);
    if (std::memcmp(q.data(), qs.data(), q.size() * sizeof(D4Block)) != 0)
        throw std::runtime_error("MMQ activation gather and scatter differ");
    std::vector<double> xq(rows * K);
    for (int r = 0; r < rows; ++r) for (int k = 0; k < K; ++k) {
        const auto& q8 = q[(k / 128) * rows + r];
        xq[r * K + k] = double(q8.d[(k / 32) % 4]) * q8.qs[k % 128];
    }
    const auto decode = ggml_get_type_traits(type)->to_float;
    double error2 = 0.0, ref2 = 0.0, worst = 0.0;
    for (int e = 0; e < experts; ++e) for (int o = 0; o < 2 * N; ++o) {
        float w[K];
        decode(joined.data() + (e * 2 * N + o) * blocks_per_row, w, K);
        for (int r = bounds[e]; r < bounds[e + 1]; ++r) {
            const size_t i = size_t(dst[r]) * ld + o;
            double ref = 0.0, abs_terms = 0.0;
            for (int k = 0; k < K; ++k) {
                const double term = w[k] * xq[r * K + k];
                ref += term;
                abs_terms += std::abs(term);
            }
            const double error = std::abs(a[i] - ref);
            if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float)) != 0 ||
                error > 2e-6 * abs_terms + 1e-8 || (src[r] == tokens - 1 && a[i] != 0.0f))
                throw std::runtime_error("MMQ product differs at expert/row/output " + std::to_string(e) + "/" +
                                         std::to_string(r) + "/" + std::to_string(o));
            ref2 += ref * ref; error2 += error * error; worst = std::max(worst, error);
        }
    }
    for (int r = 0; r < rows; ++r) for (int o = 2 * N; o < ld; ++o) {
        if (!std::isnan(a[r * ld + o]) || !std::isnan(b[r * ld + o])) throw std::runtime_error("output stride overrun");
    }
    std::printf("%s K=%d N=%d joined/split bitwise; GGML/D4 FP64 oracle rel L2 %.3g, max abs %.3g\n",
                ggml_type_name(type), K, N, std::sqrt(error2 / ref2), worst);
}
}  // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 1) return 77;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess || std::strncmp(prop.gcnArchName, "gfx1103", 7) != 0) return 77;
    }
    try {
        test<GGML_TYPE_IQ1_M, block_iq1_m, 2048, 512>();
        test<GGML_TYPE_IQ2_S, block_iq2_s, 2048, 512>();
        test<GGML_TYPE_IQ2_S, block_iq2_s, 512, 2048>();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
