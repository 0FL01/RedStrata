// CPU-only replay of a few routed experts. Build/run recipe: shadow_probe.md.
#include "ggml.h"
#include "ggml-cpu.h"
#include "sign-reference.inc"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <immintrin.h>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using strata::poly::lab_sign_bytes;
using strata::poly::lab_sign_pack;
using strata::poly::lab_sign_reference_row;

constexpr int N = 2304;
constexpr int F = 1152;
constexpr int MaxWidth = 4;
using Clock = std::chrono::steady_clock;

struct File {
    int fd;
    explicit File(const char* path) : fd(open(path, O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) throw std::runtime_error(path);
    }
    ~File() { close(fd); }
    File(const File&) = delete;
    void read(void* data, size_t size, uint64_t offset) const {
        if (pread(fd, data, size, offset) != static_cast<ssize_t>(size)) throw std::runtime_error("short read");
    }
};

struct Placement {
    int type = 0;
    uint64_t offset = 0;
    friend std::istream& operator>>(std::istream& in, Placement& p) { return in >> p.type >> p.offset; }
};

struct Matrix {
    ggml_type type;
    int cols;
    size_t stride;
    std::vector<uint8_t> bytes;
    Matrix(ggml_type t, int c, int r) : type(t), cols(c), stride(ggml_row_size(t, c)), bytes(stride * r) {}
    Matrix(const File& file, Placement p, int c, int r) : Matrix(ggml_type(p.type), c, r) {
        file.read(bytes.data(), bytes.size(), p.offset);
    }
    std::vector<float> dense(float scale) const {
        std::vector<float> values(bytes.size() / stride * cols);
        ggml_get_type_traits(type)->to_float(bytes.data(), values.data(), values.size());
        for (auto& v : values) v *= scale;
        return values;
    }
};

struct Expert {
    const Matrix& gu;
    const Matrix& down;
    float gu_scale = 1.f;
    const std::vector<int>* kept_groups = nullptr;
    size_t bytes() const { return gu.bytes.size() + down.bytes.size(); }
};

// The native Q2_0 reconstruction levels are scale * {-1, 0, 1, 2}. Try both scale signs
// and refit the scale by least squares. Round the scale to the actual stored half before scoring.
int code(float normalized) {
    return int(normalized >= -0.5f) + int(normalized >= 0.5f) + int(normalized >= 1.5f) - 1;
}

Matrix fit_q2(const std::vector<float>& values, int cols, int rows) {
    Matrix matrix(GGML_TYPE_Q2_0, cols, rows);
    for (size_t block = 0; block < values.size() / 64; ++block) {
        const float* original = values.data() + block * 64;
        float squares = 0.f;
        for (int j = 0; j < 64; ++j) squares += original[j] * original[j];
        if (squares == 0) continue;
        const float rms = std::sqrt(squares / 64.f);
        float best_err = squares;
        ggml_fp16_t best_half = 0;
        for (float factor : {0.7f, 1.4f, -0.7f, -1.4f}) {
            float scale = rms * factor;
            for (int iteration = 0; iteration < 4; ++iteration) {
                float dot = 0.f;
                int norm = 0;
                const float inv = 1.f / scale;
                for (int j = 0; j < 64; ++j) {
                    int q = code(original[j] * inv);
                    dot += original[j] * q;
                    norm += q * q;
                }
                if (!norm) break;
                scale = dot / norm;
                if (scale == 0.f) break;
            }
            const ggml_fp16_t half = ggml_fp32_to_fp16(scale);
            scale = ggml_fp16_to_fp32(half);
            if (scale == 0.f) continue;
            const float inv = 1.f / scale;
            float err = 0;
            for (int j = 0; j < 64; ++j) {
                const float delta = original[j] - scale * code(original[j] * inv);
                err += delta * delta;
            }
            if (err < best_err) {
                best_err = err;
                best_half = half;
            }
        }
        uint8_t* out = matrix.bytes.data() + 18 * block;
        std::memcpy(out, &best_half, sizeof(best_half));
        if (best_half == 0) continue;
        const float inv = 1.f / ggml_fp16_to_fp32(best_half);
        for (int j = 0; j < 64; ++j) out[2 + j / 4] |= (code(original[j] * inv) + 1) << (j % 4 * 2);
    }
    return matrix;
}

struct Results {
    std::array<float, 2 * F> gu;
    std::array<float, F> h;
    std::array<float, N> out;
};

struct SignExpert {
    std::vector<uint8_t> gu = std::vector<uint8_t>(lab_sign_bytes(N, 2 * F));
    std::vector<uint8_t> down = std::vector<uint8_t>(lab_sign_bytes(F, N));
    const float gu_scale;

    SignExpert(const Matrix& source_gu, const Matrix& source_down, float scale) : gu_scale(scale) {
        lab_sign_pack(source_gu.bytes.data(), source_gu.type, N, 2 * F, gu.data());
        lab_sign_pack(source_down.bytes.data(), source_down.type, F, N, down.data());
    }
    std::size_t bytes() const { return gu.size() + down.size(); }

    void eval(const float* x, Results& out) const {
        const auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_1)->from_float;
        alignas(32) uint8_t xq[N / 32 * 36], hq[F / 32 * 36];
        quant(x, xq, N);
        for (int i = 0; i < F; ++i) {
            const float g = float(lab_sign_reference_row(gu.data(), xq, i, N, 2 * F)) * gu_scale;
            const float u = float(lab_sign_reference_row(gu.data(), xq, i + F, N, 2 * F)) * gu_scale;
            out.gu[i] = g;
            out.gu[i + F] = u;
            out.h[i] = 4.f * std::tanh(g / 4.f) / (1.f + std::exp(-g)) * (25.f * std::tanh(u / 25.f));
        }
        quant(out.h.data(), hq, F);
        for (int i = 0; i < N; ++i) out.out[i] = float(lab_sign_reference_row(down.data(), hq, i, F, N));
    }
};

struct Workspace {
    std::array<Results, MaxWidth> rows;
    alignas(32) uint8_t xq[MaxWidth][N * 2];
    alignas(32) uint8_t hq[MaxWidth][F * 2];
    std::array<std::array<float, F>, MaxWidth> packed_h;

    void eval(const Expert& e, const float* x, int w) {
        const auto* gu = ggml_get_type_traits_cpu(e.gu.type);
        const auto* dn = ggml_get_type_traits_cpu(e.down.type);
        const auto quant_x = ggml_get_type_traits_cpu(gu->vec_dot_type)->from_float;
        const auto quant_h = ggml_get_type_traits_cpu(dn->vec_dot_type)->from_float;
        for (int a = 0; a < w; ++a) quant_x(x + a * N, xq[a], N);
        const int channels = e.down.cols;
        if (e.kept_groups) {
            for (int a = 0; a < w; ++a) {
                rows[a].gu.fill(0.f);
                rows[a].h.fill(0.f);
            }
        }
        for (int r = 0; r < channels; ++r) {
            const uint8_t* gate = e.gu.bytes.data() + r * e.gu.stride;
            const uint8_t* up = gate + channels * e.gu.stride;
            const int original = e.kept_groups ? (*e.kept_groups)[r / 32] * 32 + r % 32 : r;
            for (int a = 0; a < w; ++a) {
                float g, u;
                gu->vec_dot(N, &g, 0, gate, 0, xq[a], 0, 1);
                gu->vec_dot(N, &u, 0, up, 0, xq[a], 0, 1);
                g *= e.gu_scale;
                u *= e.gu_scale;
                rows[a].gu[original] = g;
                rows[a].gu[F + original] = u;
                const float h = 4.f * std::tanh(g / 4.f) / (1.f + std::exp(-g)) * (25.f * std::tanh(u / 25.f));
                rows[a].h[original] = h;
                if (e.kept_groups) packed_h[a][r] = h;
            }
        }
        for (int a = 0; a < w; ++a) quant_h(e.kept_groups ? packed_h[a].data() : rows[a].h.data(), hq[a], channels);
        for (int r = 0; r < N; ++r) {
            const uint8_t* dw = e.down.bytes.data() + r * e.down.stride;
            for (int a = 0; a < w; ++a) dn->vec_dot(channels, &rows[a].out[r], 0, dw, 0, hq[a], 0, 1);
        }
    }
};

std::vector<int> rank_channel_groups(const std::vector<float>& gu, const std::vector<float>& down) {
    std::array<double, F> down_norm{};
    for (int r = 0; r < N; ++r) {
        for (int j = 0; j < F; ++j) down_norm[j] += down[r * F + j] * down[r * F + j];
    }
    std::array<double, F / 32> score{};
    for (int c = 0; c < F; ++c) {
        double g = 0, u = 0;
        for (int j = 0; j < N; ++j) {
            g += gu[c * N + j] * gu[c * N + j];
            u += gu[(F + c) * N + j] * gu[(F + c) * N + j];
        }
        score[c / 32] += g * u * down_norm[c];
    }
    std::vector<int> rank(F / 32);
    std::iota(rank.begin(), rank.end(), 0);
    std::stable_sort(rank.begin(), rank.end(), [&](int a, int b) { return score[a] > score[b]; });
    return rank;
}

struct Trimmed {
    std::vector<int> groups;
    Matrix gu, down;

    Trimmed(const Matrix& full_gu, const Matrix& full_down, const std::vector<int>& rank, int count)
        : groups(rank.begin(), rank.begin() + count), gu(full_gu.type, N, 2 * 32 * count),
          down(full_down.type, 32 * count, N) {
        std::sort(groups.begin(), groups.end());
        if (ggml_blck_size(down.type) != 32) throw std::runtime_error("pruning requires 32-element down blocks");
        const size_t block = ggml_type_size(down.type);
        for (int j = 0; j < count; ++j) {
            for (int side : {0, 1}) {
                std::memcpy(gu.bytes.data() + (side * count + j) * 32 * gu.stride,
                            full_gu.bytes.data() + (side * F / 32 + groups[j]) * 32 * full_gu.stride, 32 * gu.stride);
            }
            for (int r = 0; r < N; ++r) {
                std::memcpy(down.bytes.data() + r * down.stride + j * block,
                            full_down.bytes.data() + r * full_down.stride + groups[j] * block, block);
            }
        }
    }
};

double rel(const float* oracle, const float* trial, int n) {
    double num = 0., den = 0.;
    for (int i = 0; i < n; ++i) {
        const double diff = oracle[i] - trial[i];
        num += diff * diff;
        den += double(oracle[i]) * oracle[i];
    }
    if (!(den > 0) || !std::isfinite(num)) throw std::runtime_error("invalid output");
    return std::sqrt(num / den);
}

void evict(const Matrix& m) {
    for (size_t i = 0; i < m.bytes.size(); i += 64) _mm_clflush(m.bytes.data() + i);
    _mm_clflush(m.bytes.data() + m.bytes.size() - 1);
}

double bench(const Expert& e, const float* x, int w, bool grouped, bool cold) {
    Workspace batch, serial;
    batch.eval(e, x, w);
    for (int a = 0; a < w; ++a) {
        serial.eval(e, x + a * N, 1);
        if (std::memcmp(batch.rows[a].out.data(), serial.rows[0].out.data(), N * sizeof(float)))
            throw std::runtime_error("CPU grouping changed the output bits");
    }
    std::array<double, 9> timings;
    for (double& elapsed : timings) {
        if (cold) {
            evict(e.gu);
            evict(e.down);
            _mm_mfence();
        }
        const auto t = Clock::now();
        if (grouped) batch.eval(e, x, w);
        else for (int a = 0; a < w; ++a) serial.eval(e, x + a * N, 1);
        elapsed = std::chrono::duration<double, std::micro>(Clock::now() - t).count();
    }
    std::sort(timings.begin(), timings.end());
    return timings[timings.size() / 2];
}

struct RouteResult {
    std::array<float, N> oracle{}, shadow{}, low_delta{}, low_exact{};
    float min_weight = INFINITY;
    int picks = 0;
};

double bench_sign(const SignExpert& e, const float* x) {
    Results out;
    e.eval(x, out);
    std::array<double, 9> timings;
    for (double& elapsed : timings) {
        const auto start = Clock::now();
        e.eval(x, out);
        elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (!std::isfinite(out.out[0])) throw std::runtime_error("invalid sign-shadow output");
    }
    std::sort(timings.begin(), timings.end());
    return timings[timings.size() / 2];
}

using RouteMap = std::map<std::pair<int, std::string>, RouteResult>;

void add_route(RouteMap& routes, int pos, const char* arm, float weight, const Results& ref, const Results& trial) {
    if (pos != 127 && pos != 1537) return;
    auto& r = routes[{pos, arm}];
    for (int i = 0; i < N; ++i) {
        r.oracle[i] += weight * ref.out[i];
        r.shadow[i] += weight * trial.out[i];
        if (weight < r.min_weight) {
            r.low_exact[i] = weight * ref.out[i];
            r.low_delta[i] = weight * (trial.out[i] - ref.out[i]);
        }
    }
    r.min_weight = std::min(r.min_weight, weight);
    ++r.picks;
}

void replay(const File& target, const File& donor, const File& parent, const File& act, std::istream& plan) {
    int layer, expert, count;
    Placement gu, dn, donor_gu, donor_dn, parent_dn;
    float scale, donor_scale;
    RouteMap route;
    bool first = true;
    while (plan >> layer >> expert >> gu >> dn >> scale >> donor_gu >> donor_dn >> donor_scale >> parent_dn >> count) {
        Matrix base_gu(target, gu, N, 2 * F), base_dn(target, dn, F, N);
        Matrix cheap_gu(donor, donor_gu, N, 2 * F), same_dn(donor, donor_dn, F, N);
        Matrix old_dn(parent, parent_dn, F, N);
        if (base_dn.type != same_dn.type || base_dn.bytes != same_dn.bytes)
            throw std::runtime_error("the donor has different down bytes");
        const auto dense_gu = base_gu.dense(scale);
        const auto dense_dn = base_dn.dense(1.f);
        const auto start = Clock::now();
        Matrix q2_gu = fit_q2(dense_gu, N, 2 * F);
        Matrix q2_dn = fit_q2(dense_dn, F, N);
        const auto middle = Clock::now();
        Matrix q3_gu(GGML_TYPE_Q3_K, N, 2 * F);
        if (ggml_quantize_chunk(q3_gu.type, dense_gu.data(), q3_gu.bytes.data(), 0, 2 * F, N, nullptr)
            != q3_gu.bytes.size()) throw std::runtime_error("unexpected Q3_K length");
        std::printf("pack,%d,%d,%.3f,%.3f\n", layer, expert,
                    std::chrono::duration<double, std::milli>(middle - start).count(),
                    std::chrono::duration<double, std::milli>(Clock::now() - middle).count());
        const auto rank = rank_channel_groups(dense_gu, dense_dn);
        const Trimmed half(base_gu, base_dn, rank, 18);
        const Trimmed three_quarters(base_gu, base_dn, rank, 27);
        const auto sign_start = Clock::now();
        const SignExpert sign(base_gu, base_dn, scale);
        std::printf("sign_pack,%d,%d,%.3f\n", layer, expert,
                    std::chrono::duration<double, std::milli>(Clock::now() - sign_start).count());
        const Expert base{base_gu, base_dn, scale};
        const std::pair<const char*, Expert> arms[] = {
            {"target", base},
            {"donor", {cheap_gu, same_dn, donor_scale}},
            {"gsq-parent-down", {cheap_gu, old_dn, donor_scale}},
            {"fit-q2-all", {q2_gu, q2_dn}},
            {"fit-q2-gu", {q2_gu, base_dn}},
            {"fit-q2-down", {base_gu, q2_dn, scale}},
            {"q3k-gu", {q3_gu, base_dn}},
            {"q3k-gu-fit-q2-down", {q3_gu, q2_dn}},
            {"donor-gu-fit-q2-down", {cheap_gu, q2_dn, donor_scale}},
            {"trim-half", {half.gu, half.down, scale, &half.groups}},
            {"trim-three-quarters", {three_quarters.gu, three_quarters.down, scale, &three_quarters.groups}},
        };
        Workspace ref, trial;
        std::vector<float> samples(count * N);
        std::vector<int> positions(count);
        std::vector<float> weights(count);
        for (int a = 0; a < count; ++a) {
            if (!(plan >> positions[a] >> weights[a])) throw std::runtime_error("truncated samples");
            act.read(samples.data() + a * N, N * sizeof(float), uint64_t(positions[a]) * N * sizeof(float));
        }
        for (int a = 0; a < count; ++a) {
            const float* x = samples.data() + a * N;
            ref.eval(base, x, 1);
            const auto& r = ref.rows[0];
            const auto report = [&](const char* label, std::size_t bytes, const Results& t) {
                std::printf("error,%d,%d,%d,%s,%zu,%.7f,%.7f,%.7f,%.7f\n", layer, expert, positions[a], label,
                            bytes, rel(r.gu.data(), t.gu.data(), F), rel(r.gu.data() + F, t.gu.data() + F, F),
                            rel(r.h.data(), t.h.data(), F), rel(r.out.data(), t.out.data(), N));
                if (layer == 0) add_route(route, positions[a], label, weights[a], r, t);
            };
            for (const auto& [label, arm] : arms) {
                trial.eval(arm, x, 1);
                report(label, arm.bytes(), trial.rows[0]);
            }
            sign.eval(x, trial.rows[0]);
            report("sign", sign.bytes(), trial.rows[0]);
        }
        if ((first || layer == 11) && count >= MaxWidth) {
            std::printf("sign_cpu,%d,%d,%.3f\n", layer, expert, bench_sign(sign, samples.data()));
            for (const auto& [label, arm] : arms) {
                for (bool cold : {false, true}) {
                    for (int width : {1, 2, 4}) {
                        const double serial = bench(arm, samples.data(), width, false, cold);
                        const double grouped = bench(arm, samples.data(), width, true, cold);
                        std::printf("latency,%d,%d,%s,%d,%d,%.3f,%.3f\n", layer, expert, label, cold, width, serial, grouped);
                    }
                }
            }
        }
        first = false;
    }
    for (const auto& [key, r] : route) {
        const auto& [pos, name] = key;
        if (r.picks != 8) throw std::runtime_error("incomplete route");
        std::array<float, N> low, skip;
        for (int i = 0; i < N; ++i) {
            low[i] = r.oracle[i] + r.low_delta[i];
            skip[i] = r.oracle[i] - r.low_exact[i];
        }
        std::printf("route,%d,%s,%.7f,%.7f,%.7f,%.7f\n", pos, name.c_str(), r.min_weight / 8.f,
                    rel(r.oracle.data(), r.shadow.data(), N), rel(r.oracle.data(), low.data(), N),
                    rel(r.oracle.data(), skip.data(), N));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: shadow_probe TARGET DONOR GSQ_PARENT ACTIVATION_BIN PLAN_TSV\n");
        return 2;
    }
    try {
        ggml_cpu_init();
        std::ifstream plan(argv[5]);
        if (!plan) throw std::runtime_error(argv[5]);
        replay(File(argv[1]), File(argv[2]), File(argv[3]), File(argv[4]), plan);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "shadow_probe: %s\n", e.what());
        return 1;
    }
}
