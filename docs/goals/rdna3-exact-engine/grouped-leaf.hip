// Replay complete slot launches with real expert weights and captured expert IDs.
// Activation values are seeded; gate/up shares the activation by token as in the
// engine, while down has one activation per slot. Check every output bit first.
#include <hip/hip_runtime.h>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sk = strata::kernels;

void ck(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

struct Tape {
    int ni, type;
    std::vector<std::pair<int, int>> slots;
};

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: grouped-leaf MODEL.gguf ROUTE_TAPE");
    std::ifstream route(argv[2]);
    if (!route) throw std::runtime_error("cannot open route tape");
    // Sample at most 5 launches per physical layer and multiplicity class.
    // Restrict neither placement nor width in a way that changes the expert union.
    std::map<std::string, std::vector<Tape>> tapes;
    std::map<std::pair<std::string, int>, int> samples;
    for (std::string line; std::getline(route, line);) {
        std::istringstream s(line);
        std::string tag;
        long long pos;
        int visit, layer, width, gu, up, down;
        if (!(s >> tag >> pos >> visit >> layer >> width >> gu >> up >> down) || tag != "slot_tape") continue;
        std::vector<std::pair<int, int>> slots;
        std::map<int, int> count;
        int largest = 0;
        for (std::string at; s >> at;) {
            const auto colon = at.find(':');
            const int expert = std::stoi(at.substr(0, colon));
            const int row = std::stoi(at.substr(colon + 1));
            slots.emplace_back(expert, row);
            largest = std::max(largest, ++count[expert]);
        }
        for (const bool is_down : {false, true}) {
            const int ty = is_down ? down : gu;
            if (ty == 42) continue;  // the tested grouped Q2_0 did not beat independent Wave32 slots
            std::string name = "blk." + std::to_string(layer) + (is_down ? ".ffn_down_exps.weight" : ".ffn_gate_up_exps.weight");
            if (largest < 2 || ++samples[{name, largest}] > 5) continue;
            tapes[name].push_back({is_down ? 1152 : 2304, ty, slots});
        }
    }
    if (tapes.empty()) throw std::runtime_error("no repeated routes in tape");

    constexpr int no = 2304, capacity = sk::kMmvqSlotsMax, repeats = 8;
    strata::GgufFile f(argv[1]);
    hipStream_t stream;
    hipEvent_t a, b;
    float *dx = nullptr, *dy = nullptr;
    uint8_t* dq = nullptr;
    const size_t max_qrow = sk::native_q8_1_bytes(2304);
    ck(hipStreamCreate(&stream)); ck(hipEventCreate(&a)); ck(hipEventCreate(&b));
    ck(hipMalloc(&dx, 2304 * capacity * sizeof(float)));
    ck(hipMalloc(&dq, max_qrow * capacity));
    ck(hipMalloc(&dy, no * capacity * sizeof(float)));
    std::vector<float> x(2304 * capacity), y0(no * capacity), y1(no * capacity);
    std::mt19937 rng(1701);
    std::normal_distribution<float> d(0.f, 0.1f);
    for (auto& v : x) v = d(rng);
    ck(hipMemcpyAsync(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    std::cout << "type,layer,count,unique,maxcount,baseline_us,grouped_us,digest\n";
    for (const auto& [name, launches] : tapes) {
        const auto tensor = std::find_if(f.tensors().begin(), f.tensors().end(), [&](const auto& t) { return t.name == name; });
        const auto [ni, type, unused] = launches.front();
        if (tensor == f.tensors().end() || tensor->shape.size() != 3 || tensor->shape[0] != ni ||
            tensor->shape[1] != no || tensor->type != static_cast<unsigned>(type))
            throw std::runtime_error("unexpected shape/type: " + name);
        const size_t bytes = strata::tensor_payload_bytes(*tensor), stride = bytes / tensor->shape[2];
        const size_t qb = sk::native_q8_1_bytes(ni);
        uint8_t* w = nullptr;
        ck(hipMalloc(&w, bytes));
        ck(hipMemcpyAsync(w, f.tensor_data(*tensor), bytes, hipMemcpyHostToDevice, stream));
        for (int j = 0; j < capacity; ++j)
            sk::native_quantize_q8_1(dx + j * 2304, dq + j * qb, ni, 1, stream);
        for (const auto& tape : launches) {
            sk::MmvqSlots s{};
            const int count = tape.slots.size();
            if (count > capacity) throw std::runtime_error("slot launch exceeds capacity");
            std::map<int, int> use;
            int largest = 0;
            for (int j = 0; j < count; ++j) {
                const auto [e, row] = tape.slots[j];
                if (e < 0 || size_t(e) >= tensor->shape[2] || row < 0 || row >= capacity)
                    throw std::runtime_error("invalid tape entry");
                s.w[j] = w + stride * e;
                s.x[j] = dq + qb * (ni == 1152 ? j : row);
                s.y[j] = dy + no * j;
                largest = std::max(largest, ++use[e]);
            }
            const auto base = [&] { return sk::native_mmvq_slots(type, s, count, ni, no, stream); };
            const auto grouped = [&] { return sk::native_inkling_rdna3_grouped_slots(type, s, count, ni, no, stream); };
            const auto read = [&](std::vector<float>& y) {
                ck(hipMemcpyAsync(y.data(), dy, count * no * sizeof(float), hipMemcpyDeviceToHost, stream));
                ck(hipStreamSynchronize(stream));
            };
            if (!base()) throw std::runtime_error("no baseline " + name);
            read(y0);
            if (!grouped()) throw std::runtime_error("not grouped " + name);
            read(y1);
            if (std::memcmp(y0.data(), y1.data(), count * no * sizeof(float)) != 0) {
                int mismatches = 0;
                for (int j = 0; j < count * no; ++j) mismatches += std::memcmp(&y0[j], &y1[j], sizeof(float)) != 0;
                throw std::runtime_error("bitwise mismatch " + name + ": " + std::to_string(mismatches));
            }
            const auto timed = [&](auto fn) {
                ck(hipEventRecord(a, stream));
                for (int i = 0; i < repeats; ++i) fn();
                ck(hipEventRecord(b, stream)); ck(hipEventSynchronize(b));
                float ms = 0;
                ck(hipEventElapsedTime(&ms, a, b));
                return ms * 1000 / repeats;
            };
            const float a1 = timed(base), b1 = timed(grouped), b2 = timed(grouped), a2 = timed(base);
            uint64_t digest = 14695981039346656037ull;
            const auto* bytes_out = reinterpret_cast<const uint8_t*>(y0.data());
            for (size_t j = 0; j < size_t(count) * no * sizeof(float); ++j)
                digest = (digest ^ bytes_out[j]) * 1099511628211ull;
            std::cout << type << ',' << name << ',' << count << ',' << use.size() << ',' << largest << ','
                      << (a1 + a2) / 2 << ',' << (b1 + b2) / 2 << ',' << digest << '\n';
        }
        ck(hipFree(w));
    }
    ck(hipEventDestroy(a)); ck(hipEventDestroy(b));
    ck(hipFree(dy)); ck(hipFree(dq)); ck(hipFree(dx)); ck(hipStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
