// Price the cached-slot products of W2/W3 on real routes and real GGUF weights.
// Reuse the exact verifier leaf. Gates use one seeded activation per token;
// downs use one per expert slot. Each treatment writes the same FP32 outputs.
#include <hip/hip_runtime.h>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
namespace sk = strata::kernels;

constexpr int kTop = 8, kMaxWidth = 3, kSlots = kTop * kMaxWidth;
constexpr int kEmbed = 2304, kExpert = 1152;
static_assert(kSlots <= sk::kMmvqSlotsMax);

void check(hipError_t error) {
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

template <typename T>
struct DeviceBuffer {
    explicit DeviceBuffer(size_t count) { check(hipMalloc(&data, count * sizeof(T))); }
    ~DeviceBuffer() { (void)hipFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data = nullptr;
};

struct Timing {
    Timing() {
        check(hipStreamCreate(&stream));
        check(hipEventCreate(&start));
        check(hipEventCreate(&stop));
    }
    ~Timing() {
        (void)hipEventDestroy(stop);
        (void)hipEventDestroy(start);
        (void)hipStreamDestroy(stream);
    }

    template <typename Run>
    double measure(int repeats, const Run& run) const {
        check(hipEventRecord(start, stream));
        for (int i = 0; i < repeats; ++i) run();
        check(hipEventRecord(stop, stream));
        check(hipEventSynchronize(stop));
        float ms = 0;
        check(hipEventElapsedTime(&ms, start, stop));
        return ms * 1000.0 / repeats;
    }

    hipStream_t stream = nullptr;
    hipEvent_t start = nullptr, stop = nullptr;
};

struct Window {
    int case_id, width;
    int64_t anchor;
    std::array<int, kSlots> ids{};
};

std::map<int, std::vector<Window>> read_tape(const char* path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(std::string("cannot open tape: ") + path);
    std::map<int, std::vector<Window>> layers;
    std::set<std::tuple<int, int64_t, int, int>> seen;
    int line_no = 0;
    for (std::string line; std::getline(in, line);) {
        ++line_no;
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line);
        Window window{};
        int layer;
        const auto invalid = [&] { return std::runtime_error("invalid tape line " + std::to_string(line_no)); };
        if (!(row >> window.case_id >> window.anchor >> layer >> window.width) || window.case_id < 0 ||
            layer < 6 || layer >= 18 || window.width < 2 || window.width > kMaxWidth ||
            window.anchor < window.width - 1 || !seen.emplace(window.case_id, window.anchor, layer, window.width).second)
            throw invalid();
        for (int token = 0; token < window.width; ++token) {
            std::set<int> ids;
            for (int j = 0; j < kTop; ++j) {
                auto& id = window.ids[token * kTop + j];
                if (!(row >> id) || id < 0 || !ids.insert(id).second) throw invalid();
            }
        }
        std::string extra;
        if (row >> extra) throw invalid();
        layers[layer].push_back(window);
    }
    if (!in.eof() || layers.empty()) throw std::runtime_error("failed to read a nonempty replay tape");
    return layers;
}

void replay(const strata::GgufModel& model, int layer, const std::vector<Window>& windows,
            bool down, int repeats, const Timing& time) {
    const auto name = "blk." + std::to_string(layer) +
                      (down ? ".ffn_down_exps.weight" : ".ffn_gate_up_exps.weight");
    const int ni = down ? kExpert : kEmbed;
    const int no = down ? kEmbed : 2 * kExpert;
    size_t shard;
    const auto* tensor = model.find(name, &shard);
    if (!tensor || tensor->shape.size() != 3 || tensor->shape[0] != size_t(ni) || tensor->shape[1] != size_t(no) ||
        tensor->shape[2] == 0 || !model.in_bounds(*tensor, shard))
        throw std::runtime_error("unexpected GGUF tensor: " + name);
    const int type = tensor->type;
    if (!sk::native_mmvq_ids_supported(type)) throw std::runtime_error("no native slot kernel for " + name);

    // Load only expert IDs used by the tape for this physical tensor. Equal IDs
    // must share the same pointer for the grouped kernel to detect reuse.
    std::map<int, size_t> weight_index;
    for (const auto& w : windows)
        for (int j = 0; j < w.width * kTop; ++j) {
            const int id = w.ids[j];
            if (size_t(id) >= tensor->shape[2]) throw std::runtime_error("expert ID out of range: " + name);
            weight_index.try_emplace(id, weight_index.size());
        }
    const size_t stride = strata::tensor_payload_bytes(*tensor) / tensor->shape[2];
    DeviceBuffer<uint8_t> weights(stride * weight_index.size());
    const auto* source = model.shard(shard).tensor_data(*tensor);
    for (const auto& [id, index] : weight_index)
        check(hipMemcpyAsync(weights.data + stride * index, source + stride * id, stride,
                             hipMemcpyHostToDevice, time.stream));

    const int activations = down ? kSlots : kMaxWidth;
    const size_t qb = sk::native_q8_1_bytes(ni);
    std::vector<float> x(ni * activations), baseline(no * kSlots), actual(no * kSlots);
    DeviceBuffer<float> dx(x.size()), dy(actual.size());
    DeviceBuffer<uint8_t> dq(qb * activations);
    std::mt19937 rng(1701);
    std::normal_distribution<float> normal(0.f, 0.1f);
    for (auto& value : x) value = normal(rng);
    check(hipMemcpyAsync(dx.data, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, time.stream));
    sk::native_quantize_q8_1(dx.data, dq.data, ni, activations, time.stream);
    check(hipStreamSynchronize(time.stream));

    for (const auto& w : windows) {
        sk::MmvqSlots flat{};
        std::array<sk::MmvqSlots, kMaxWidth> single{};
        std::map<int, int> counts;
        int max_count = 0;
        const int slots = w.width * kTop;
        for (int j = 0; j < slots; ++j) {
            const int id = w.ids[j], row = j / kTop, local = j % kTop;
            flat.w[j] = single[row].w[local] = weights.data + stride * weight_index.at(id);
            flat.x[j] = single[row].x[local] = dq.data + qb * (down ? j : row);
            flat.y[j] = single[row].y[local] = dy.data + j * no;
            max_count = std::max(max_count, ++counts[id]);
        }
        const auto run_slots = [&](const sk::MmvqSlots& s, int count) {
            if (!sk::native_mmvq_slots(type, s, count, ni, no, time.stream))
                throw std::runtime_error("no native slot kernel for " + name);
        };
        const auto independent = [&] {
            for (int r = 0; r < w.width; ++r) run_slots(single[r], kTop);
        };
        const auto batched = [&] { run_slots(flat, slots); };
        const auto try_grouped = [&] {
            return sk::native_inkling_rdna3_grouped_slots(type, flat, slots, ni, no, time.stream);
        };

        const int values = slots * no;
        const size_t bytes = values * sizeof(float);
        const auto poison = [&] { check(hipMemsetAsync(dy.data, 0xff, bytes, time.stream)); };
        const auto read = [&](std::vector<float>& dst) {
            check(hipMemcpyAsync(dst.data(), dy.data, bytes, hipMemcpyDeviceToHost, time.stream));
            check(hipStreamSynchronize(time.stream));
        };
        const auto context = name + " CASE " + std::to_string(w.case_id) + " pos " + std::to_string(w.anchor) +
                             " W" + std::to_string(w.width);
        const auto compare = [&](const char* arm) {
            read(actual);
            if (std::memcmp(baseline.data(), actual.data(), bytes) != 0)
                throw std::runtime_error(std::string(arm) + " FP32 mismatch: " + context);
        };
        poison();
        independent();
        read(baseline);
        if (std::any_of(baseline.begin(), baseline.begin() + values, [](float v) { return !std::isfinite(v); }))
            throw std::runtime_error("nonfinite or unwritten baseline output: " + context);
        poison();
        batched();
        compare("flat slots");
        poison();
        const bool grouped = try_grouped();
        if (grouped) compare("grouped slots");

        // ABCCBA when the grouped kernel is eligible, otherwise ABBA.
        const auto group = [&] {
            if (!try_grouped()) throw std::runtime_error("grouped eligibility changed: " + context);
        };
        const double a1 = time.measure(repeats, independent), b1 = time.measure(repeats, batched);
        double c = 0;
        if (grouped) {
            const double c1 = time.measure(repeats, group), c2 = time.measure(repeats, group);
            c = (c1 + c2) / 2;
        }
        const double b2 = time.measure(repeats, batched), a2 = time.measure(repeats, independent);
        std::cout << w.case_id << ',' << w.anchor << ',' << layer << ',' << w.width << ',' << name << ','
                  << type << ',' << slots << ',' << counts.size() << ',' << max_count << ',' << stride << ','
                  << (a1 + a2) / 2 << ',' << (b1 + b2) / 2 << ',' << int(grouped) << ',';
        if (grouped) std::cout << c;
        std::cout << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4) throw std::runtime_error("usage: leaf MODEL.gguf DIAGONAL_TAPE [REPEATS]");
    const int repeats = argc == 4 ? std::stoi(argv[3]) : 8;
    if (repeats < 1) throw std::runtime_error("REPEATS must be positive");
    const auto layers = read_tape(argv[2]);
    const auto model = strata::GgufModel::open(argv[1]);

    int device;
    hipDeviceProp_t prop{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&prop, device));
    if (!sk::gfx_arch_is_rdna3(prop.gcnArchName) || prop.warpSize != 32)
        throw std::runtime_error("leaf requires an RDNA3 Wave32 device");
    std::cerr << "leaf device=" << prop.gcnArchName << " repeats=" << repeats << '\n';

    const Timing time;
    std::cout << "case,anchor,layer,width,tensor,type,slots,unique,maxcount,expert_bytes,"
                 "independent_us,flat_us,grouped_used,grouped_us\n" << std::fixed << std::setprecision(3);
    for (const auto& [layer, windows] : layers) {
        replay(model, layer, windows, false, repeats, time);
        replay(model, layer, windows, true, repeats, time);
    }
    if (!std::cout) throw std::runtime_error("failed to write benchmark output");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
