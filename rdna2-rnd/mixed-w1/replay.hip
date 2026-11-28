#include "inkling_mixed_w1.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "ggml.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace k = strata::kernels;
constexpr int kSlots = 8, kExperts = 128, kOutputs = 2304, kValues = kOutputs * kSlots, kSeededRecords = 64;
using Route = std::array<int32_t, kSlots>;
static_assert(std::endian::native == std::endian::little && sizeof(Route) == 32 && sizeof(float) == 4);

void check(hipError_t error, const char* operation) {
    if (error != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(error));
}

template<typename T>
struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) { check(hipMalloc(&data, count * sizeof(T)), "allocate device buffer"); }
    ~Buffer() { (void) hipFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Stream {
    hipStream_t handle = nullptr;
    Stream() { check(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking), "create stream"); }
    ~Stream() { (void) hipStreamDestroy(handle); }
};

struct Event {
    hipEvent_t handle = nullptr;
    Event() { check(hipEventCreate(&handle), "create event"); }
    ~Event() { (void) hipEventDestroy(handle); }
};

template<typename T>
std::vector<T> read_records(const std::string& path, size_t items_per_record) {
    if (path.empty()) return {};
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff end = file.tellg();
    if (end <= 0 || size_t(end) % (items_per_record * sizeof(T)))
        throw std::runtime_error(path + ": empty, inaccessible, or incomplete record");
    std::vector<T> data(size_t(end) / sizeof(T));
    if (!file.seekg(0).read(reinterpret_cast<char*>(data.data()), end)) throw std::runtime_error("read " + path);
    return data;
}

void load_weights(const std::string& path, std::streamoff offset, size_t expert_bytes, std::byte* device) {
    std::ifstream file(path, std::ios::binary);
    file.seekg(offset);
    std::vector<std::byte> weight(expert_bytes);
    for (int expert = 0; expert < kExperts; ++expert) {
        if (!file.read(reinterpret_cast<char*>(weight.data()), expert_bytes)) throw std::runtime_error("read " + path);
        check(hipMemcpy(device + expert * expert_bytes, weight.data(), expert_bytes, hipMemcpyHostToDevice),
              "copy raw expert");
    }
}

struct Projection {
    const char* name;
    int type, n_in, inputs;
    size_t expert_bytes;
    std::string file, q8;
    std::streamoff offset;
};

struct Options {
    int iterations, warmup, repeats;
    uint32_t seed;
    bool smoke;
};

float median(std::vector<float> samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) * 0.5f;
}

void replay(const Projection& p, const Options& opt, const std::vector<Route>& captures, hipStream_t stream) {
    const size_t q8_row = k::native_q8_1_bytes(p.n_in);
    const size_t input_bytes = q8_row * p.inputs;
    auto input = read_records<std::byte>(p.q8, input_bytes);
    const size_t records = input.empty() ? kSeededRecords : input.size() / input_bytes;
    Buffer<std::byte> weights(kExperts * p.expert_bytes), q8(records * input_bytes);
    load_weights(p.file, p.offset, p.expert_bytes, weights.data);
    if (input.empty()) {
        std::mt19937 rng(opt.seed ^ uint32_t(p.type));
        std::vector<float> row(p.n_in * p.inputs);
        Buffer<float> seeded(row.size());
        for (size_t i = 0; i < records; ++i) {
            for (float& x : row) x = (int(rng() >> 16) - 32768) * 0x1p-15f;
            check(hipMemcpy(seeded.data, row.data(), row.size() * sizeof(float), hipMemcpyHostToDevice), "copy seed row");
            k::native_quantize_q8_1(seeded.data, q8.data + i * input_bytes, p.n_in, p.inputs, stream);
            check(hipStreamSynchronize(stream), "quantize seed row");
        }
    } else {
        check(hipMemcpy(q8.data, input.data(), input.size(), hipMemcpyHostToDevice), "copy captured Q8_1");
    }
    std::printf("%s %d->%d slots=%d experts=%d weight_bytes=%zu q8=%s records=%zu\n",
                p.name, p.n_in, kOutputs, kSlots, kExperts, p.expert_bytes * kExperts,
                p.q8.empty() ? "seeded" : "captured", records);

    Buffer<float> stock(kValues), clean(kValues);
    std::vector<float> a(kValues), b(kValues);
    Event start, stop;
    const std::array policies{"hot-eight", "rotating-128", "captured-routes"};
    for (size_t policy = 0; policy < (captures.empty() ? 2u : 3u); ++policy) {
        std::vector<k::MmvqSlots> cases(std::max(opt.warmup, opt.iterations));
        for (size_t i = 0; i < cases.size(); ++i) {
            auto& slots = cases[i];
            const auto* x = q8.data + (i % records) * input_bytes;
            for (int j = 0; j < kSlots; ++j) {
                const size_t expert = policy == 0 ? j : policy == 1 ? (i * kSlots + j) % kExperts
                                                                   : captures[i % captures.size()][j];
                slots.w[j] = weights.data + expert * p.expert_bytes;
                slots.x[j] = x + (p.inputs == 1 ? 0 : j * q8_row);
            }
        }
        const auto launch = [&](bool candidate, int i, float* out) {
            auto& slots = cases[i];
            for (int j = 0; j < kSlots; ++j) slots.y[j] = out + j * kOutputs;
            const bool ok = candidate ? strata::poly::inkling_mixed_w1_slots(p.type, slots, kSlots, p.n_in, kOutputs, stream)
                                      : k::native_mmvq_slots(p.type, slots, kSlots, p.n_in, kOutputs, stream);
            if (!ok) throw std::runtime_error(candidate ? "clean dispatcher refused" : "stock dispatcher refused");
        };
        for (int i = 0; i < opt.iterations; ++i) {
            check(hipMemsetAsync(stock.data, 0xa5, a.size() * sizeof(float), stream), "poison stock output");
            check(hipMemsetAsync(clean.data, 0x5a, b.size() * sizeof(float), stream), "poison clean output");
            launch(false, i, stock.data);
            launch(true, i, clean.data);
            check(hipMemcpyAsync(a.data(), stock.data, a.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "read stock");
            check(hipMemcpyAsync(b.data(), clean.data, b.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "read clean");
            check(hipStreamSynchronize(stream), "compare outputs");
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
                for (int j = 0; j < kValues; ++j) {
                    const auto u = std::bit_cast<uint32_t>(a[j]), v = std::bit_cast<uint32_t>(b[j]);
                    if (u == v) continue;
                    std::fprintf(stderr, "%s %s dispatch=%d slot=%d row=%d stock=%08x clean=%08x\n",
                                 p.name, policies[policy], i, j / kOutputs, j % kOutputs, u, v);
                    throw std::runtime_error("bitwise parity failed");
                }
            }
        }
        std::printf("%s %s exact_fp32=%zu\n", p.name, policies[policy], size_t(opt.iterations) * kValues);
        if (opt.smoke) continue;

        std::vector<float> samples[2];
        for (int rep = 0; rep < opt.repeats; ++rep) {
            for (int arm = 0; arm < 2; ++arm) {
                const int candidate = arm ^ (rep & 1);
                for (int i = 0; i < opt.warmup; ++i) launch(candidate, i, stock.data);
                check(hipEventRecord(start.handle, stream), "record start");
                for (int i = 0; i < opt.iterations; ++i) launch(candidate, i, stock.data);
                check(hipEventRecord(stop.handle, stream), "record stop");
                check(hipEventSynchronize(stop.handle), "wait for sample");
                float ms = 0.f;
                check(hipEventElapsedTime(&ms, start.handle, stop.handle), "read elapsed time");
                const float us = ms * 1000.f / opt.iterations;
                samples[candidate].push_back(us);
                std::printf("%s %s rep=%d arm=%s us=%.3f\n", p.name, policies[policy], rep,
                            candidate ? "clean" : "stock", us);
            }
        }
        const float ref = median(samples[0]), trial = median(samples[1]);
        std::printf("%s %s median_us stock=%.3f clean=%.3f ratio=%.3f\n", p.name, policies[policy], ref, trial, ref / trial);
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 13) throw std::runtime_error("invoke through replay.py to resolve GGUF tensors");
    const Options opt{std::stoi(argv[5]), std::stoi(argv[6]), std::stoi(argv[7]),
                      uint32_t(std::stoul(argv[8])), std::string(argv[12]) == "smoke"};
    if (opt.iterations < 16 || opt.warmup < 1 || opt.repeats < 1) throw std::runtime_error("invalid iteration counts");
    auto routes = read_records<Route>(argv[11], 1);
    for (const auto& route : routes) {
        auto ordered = route;
        std::sort(ordered.begin(), ordered.end());
        if (ordered.front() < 0 || ordered.back() >= kExperts ||
            std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end())
            throw std::runtime_error("each captured route must contain eight distinct IDs in [0,128)");
    }

    int device = 0;
    hipDeviceProp_t props{};
    check(hipGetDevice(&device), "get device");
    check(hipGetDeviceProperties(&props, device), "get device properties");
    if (!k::gfx_arch_is_rdna2(props.gcnArchName) || props.warpSize != 32) throw std::runtime_error("requires RDNA2 wave32");
    std::printf("device=%s arch=%s iterations=%d warmup=%d repeats=%d seed=%u\n",
                props.name, props.gcnArchName, opt.iterations, opt.warmup, opt.repeats, opt.seed);
    const char* select = std::getenv("STRATA_HIP_NVFP4_SLOT_SELECT");
    std::printf("stock STRATA_HIP_NVFP4_SLOT_SELECT=%s\n", select ? select : "<unset>");
    const Stream stream;
    k::iq_set_slot_lanes(true);   // The stock NVFP4 L16 variant used by Inkling decode.
    replay({"NVFP4-GU", GGML_TYPE_NVFP4, 2304, 1, 2304 * kOutputs / 64 * 36, argv[1], argv[9], std::stoll(argv[2])},
           opt, routes, stream.handle);
    replay({"IQ4_NL-down", GGML_TYPE_IQ4_NL, 1152, kSlots, 1152 * kOutputs / 32 * 18, argv[3], argv[10], std::stoll(argv[4])},
           opt, routes, stream.handle);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "mixed-w1-replay: %s\n", e.what());
    return 1;
}
