// Linux/gfx1103: hipcc -x hip -O3 -std=c++17 --offload-arch=gfx1103 backing-probe.cu -o backing-probe
// Run under the shared Phoenix GPU guard, with the worker stopped. Use the original GGUF, read-only.
// Pick OFFSET and EXPERT_BYTES from a contiguous expert tensor (OFFSET is absolute, including the GGUF header).
// This measures logical weight reads from two backings. It has no dequantization, WMMA, staging, or model eval;
// the four integer accumulators model weight reuse/indirection, not MMQ throughput or actual DDR traffic.

#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr size_t kMiB = 1u << 20;
constexpr unsigned kExpertsPerLaunch = 16, kWave = 32, kThreads = 128, kVectorsPerThread = 16;
static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16);

void check(hipError_t code, const char* operation) {
    if (code != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(code));
}

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

uint64_t number(std::string_view text, const char* name) {
    int base = 10;
    if (text.substr(0, 2) == "0x") {
        text.remove_prefix(2);
        base = 16;
    }
    uint64_t value = 0;
    const auto end = text.data() + text.size();
    const auto [last, error] = std::from_chars(text.data(), end, value, base);
    if (error != std::errc{} || last != end) throw std::runtime_error(std::string("invalid ") + name);
    return value;
}

void usage(const char* program) {
    std::fprintf(stderr,
        "Usage: %s GGUF OFFSET EXPERT_BYTES EXPERTS [ROUNDS=8] [DEVICE=0]\n"
        "  Numbers are decimal or 0x-prefixed hex. OFFSET and EXPERT_BYTES must be 16-byte aligned.\n"
        "  EXPERTS must be a multiple of 16, from 64 to 512; each launch reads 16 expert slices.\n"
        "  Total slice: 64-512 MiB. Per launch: at least 8 MiB. ROUNDS: 2-32 full rotations.\n"
        "  Page-rounded registration must fit inside the original, unmodified GGUF.\n", program);
}

struct FileMap {
    int fd = -1;
    void* base = MAP_FAILED;
    size_t size = 0;
    bool registered = false;

    ~FileMap() {
        if (base != MAP_FAILED && (!registered || hipHostUnregister(base) == hipSuccess)) munmap(base, size);
        if (fd >= 0) close(fd);
    }
};

template<class T> struct DeviceBuffer {
    T* data = nullptr;
    void allocate(size_t count) {
        void* value = nullptr;
        check(hipMalloc(&value, count * sizeof(T)), "hipMalloc");
        data = static_cast<T*>(value);
    }
    void release() {
        check(hipFree(data), "hipFree");
        data = nullptr;
    }
    ~DeviceBuffer() { if (data) (void) hipFree(data); }
};

// Construct after the allocations so exceptional exits drain the stream before freeing any backing.
struct Timer {
    hipStream_t stream = nullptr;
    hipEvent_t start = nullptr, end = nullptr;
    ~Timer() {
        if (stream) (void) hipStreamSynchronize(stream);
        if (end) (void) hipEventDestroy(end);
        if (start) (void) hipEventDestroy(start);
        if (stream) (void) hipStreamDestroy(stream);
    }
};

template<unsigned M> __global__ void read_weights(const uint4* base, const uint4* const* table,
                                                  const uint32_t* routes, unsigned first,
                                                  size_t expert_vectors, uint32_t* result) {
    const unsigned expert = first + blockIdx.y;
    const uint4* weights;
    if constexpr (M == 1) weights = base + expert * expert_vectors;
    else weights = table[routes[expert]];

    uint32_t sum[M] = {};
    const size_t tile = size_t(blockIdx.x) * kThreads * kVectorsPerThread;
    for (unsigned step = 0; step < kVectorsPerThread; ++step) {
        const size_t i = tile + step * kThreads + threadIdx.x;
        if (i >= expert_vectors) break;
        // Consecutive lanes read consecutive 16-byte vectors in both patterns.
        const uint4 w = weights[i];
        if constexpr (M == 1) {
            sum[0] += w.x + w.y + w.z + w.w;
        } else {
            #pragma unroll
            for (unsigned row = 0; row < M; ++row) {
                const uint32_t a = uint32_t(i) ^ (0x9e3779b9u * (row + 1));
                sum[row] += w.x * a + w.y * (a ^ 3u) + w.z * (a ^ 5u) + w.w * (a ^ 7u);
            }
        }
    }
    const size_t wave = (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * (kThreads / kWave) + threadIdx.x / kWave;
    #pragma unroll
    for (unsigned row = 0; row < M; ++row) {
        for (unsigned lane = kWave / 2; lane > 0; lane /= 2)
            sum[row] += __shfl_down(sum[row], lane, kWave);
        if (threadIdx.x % kWave == 0) result[wave * M + row] = sum[row];
    }
}

double median(std::vector<float>& values) {
    std::sort(values.begin(), values.end());
    return 0.5 * (double(values[(values.size() - 1) / 2]) + values[values.size() / 2]);
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 5 || argc > 7 || std::string_view(argv[1]) == "--help") {
        usage(argv[0]);
        return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 2;
    }
    const uint64_t offset = number(argv[2], "OFFSET");
    const uint64_t stride = number(argv[3], "EXPERT_BYTES"), experts = number(argv[4], "EXPERTS");
    const uint64_t rounds = argc >= 6 ? number(argv[5], "ROUNDS") : 8;
    const uint64_t device = argc == 7 ? number(argv[6], "DEVICE") : 0;
    if (offset % sizeof(uint4) || stride % sizeof(uint4) || stride < 8 * kMiB / kExpertsPerLaunch ||
        experts < 64 || experts > 512 || experts % kExpertsPerLaunch || stride > 512 * kMiB / experts ||
        stride * experts < 64 * kMiB || rounds < 2 || rounds > 32 || device > INT32_MAX) {
        usage(argv[0]);
        return 2;
    }
    const size_t bytes = stride * experts;
    const unsigned groups = experts / kExpertsPerLaunch;
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("cannot determine host page size");
    const uint64_t map_offset = offset / page * page;
    const size_t prefix = offset - map_offset;

    FileMap file;
    file.fd = open(argv[1], O_RDONLY | O_CLOEXEC);
    struct stat status{};
    char magic[4]{};
    if (file.fd < 0 || fstat(file.fd, &status) || !S_ISREG(status.st_mode) ||
        pread(file.fd, magic, sizeof(magic), 0) != sizeof(magic) || std::memcmp(magic, "GGUF", sizeof(magic)))
        throw std::runtime_error("expected a readable, regular GGUF file");
    file.size = (prefix + bytes + page - 1) / page * page;
    const uint64_t file_size = status.st_size;
    if (map_offset >= file_size || file.size > file_size - map_offset)
        throw std::runtime_error("page-rounded slice extends past the GGUF file");

    auto began = Clock::now();
    check(hipInit(0), "hipInit");
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, int(device)), "hipGetDeviceProperties");
    const std::string_view arch(prop.gcnArchName);
    if (arch.substr(0, arch.find(':')) != "gfx1103" || !prop.integrated || prop.warpSize != kWave)
        throw std::runtime_error("expected an integrated gfx1103 Wave32 device");
    check(hipSetDevice(int(device)), "hipSetDevice");
    check(hipFree(nullptr), "initialize HIP context");
    size_t free = 0, total = 0;
    check(hipMemGetInfo(&free, &total), "hipMemGetInfo");
    if (free < bytes + file.size + 512 * kMiB)
        throw std::runtime_error("insufficient reported device headroom for both backings plus 512 MiB");
    const double init_ms = ms(began);

    began = Clock::now();
    file.base = mmap(nullptr, file.size, PROT_READ, MAP_PRIVATE, file.fd, map_offset);
    if (file.base == MAP_FAILED) throw std::runtime_error("mmap failed");
    const double mmap_ms = ms(began);
    const auto* host = static_cast<const uint8_t*>(file.base) + prefix;
    began = Clock::now();
    const volatile auto* pages = static_cast<const uint8_t*>(file.base);
    for (size_t p = 0; p < file.size; p += page) (void) pages[p];
    const double prefault_ms = ms(began);

    DeviceBuffer<uint4> device_weights;
    began = Clock::now();
    device_weights.allocate(bytes / sizeof(uint4));
    const double alloc_ms = ms(began);
    began = Clock::now();
    check(hipMemcpy(device_weights.data, host, bytes, hipMemcpyHostToDevice), "copy pageable GGUF slice");
    check(hipDeviceSynchronize(), "finish initial copy");
    const double copy_ms = ms(began);

    began = Clock::now();
    check(hipHostRegister(file.base, file.size, hipHostRegisterReadOnly | hipHostRegisterMapped), "hipHostRegister");
    file.registered = true;
    const double register_ms = ms(began);
    began = Clock::now();
    void* alias = nullptr;
    check(hipHostGetDevicePointer(&alias, file.base, 0), "hipHostGetDevicePointer");
    if (!alias || (reinterpret_cast<uintptr_t>(alias) + prefix) % alignof(uint4))
        throw std::runtime_error("returned device alias is null or misaligned");
    const auto* mapped_weights = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(alias) + prefix);
    const double alias_ms = ms(began);
    std::printf("device=%s offset=%llu expert_bytes=%llu experts=%llu bytes=%zu registered_bytes=%zu "
                "free_before=%zu total_reported=%zu\n", prop.gcnArchName, (unsigned long long) offset,
                (unsigned long long) stride, (unsigned long long) experts, bytes, file.size, free, total);
    std::printf("host_slice=%p device_slice=%p alias_slice=%p\n", static_cast<const void*>(host),
                static_cast<void*>(device_weights.data), static_cast<const void*>(mapped_weights));
    std::printf("setup_ms hip=%.3f mmap=%.3f prefault=%.3f device_alloc=%.3f pageable_h2d=%.3f "
                "register=%.3f get_alias=%.3f\n", init_ms, mmap_ms, prefault_ms, alloc_ms, copy_ms, register_ms, alias_ms);
    std::fflush(stdout);

    const uint4* bases[] = {device_weights.data, mapped_weights};
    const size_t expert_vectors = stride / sizeof(uint4);
    const size_t tile = kThreads * kVectorsPerThread;
    const dim3 grid((expert_vectors + tile - 1) / tile, kExpertsPerLaunch);
    const size_t waves = size_t(grid.x) * grid.y * (kThreads / kWave);
    DeviceBuffer<const uint4*> tables[2];
    DeviceBuffer<uint32_t> outputs[2], routes;
    std::vector<uint32_t> order(experts);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937 rng(1103);
    std::shuffle(order.begin(), order.end(), rng);
    began = Clock::now();
    routes.allocate(experts);
    check(hipMemcpy(routes.data, order.data(), experts * sizeof(order[0]), hipMemcpyHostToDevice), "upload routes");
    for (unsigned arm = 0; arm < 2; ++arm) {
        std::vector<const uint4*> ptrs(experts);
        for (size_t e = 0; e < experts; ++e) ptrs[e] = bases[arm] + e * expert_vectors;
        tables[arm].allocate(experts);
        check(hipMemcpy(tables[arm].data, ptrs.data(), experts * sizeof(ptrs[0]), hipMemcpyHostToDevice), "upload expert table");
        outputs[arm].allocate(4 * waves);
    }
    Timer timer;
    check(hipStreamCreateWithFlags(&timer.stream, hipStreamNonBlocking), "create stream");
    check(hipEventCreate(&timer.start), "create start event");
    check(hipEventCreate(&timer.end), "create end event");
    std::printf("setup_ms tables_outputs_stream=%.3f\n", ms(began));

    uint32_t reference = 0;
    for (size_t i = 0; i < bytes; i += sizeof(uint32_t)) {
        uint32_t word;
        std::memcpy(&word, host + i, sizeof(word));
        reference += word;
    }
    const auto bench = [&](auto rows, const char* pattern) {
        constexpr unsigned m = decltype(rows)::value;
        const auto launch = [&](unsigned arm, unsigned group) {
            read_weights<m><<<grid, kThreads, 0, timer.stream>>>(bases[arm], tables[arm].data, routes.data,
                group * kExpertsPerLaunch, expert_vectors, outputs[arm].data);
            check(hipGetLastError(), "launch weight reader");
        };
        // Warm both readers once through the whole slice and compare their per-wave digests outside timing.
        std::vector<uint32_t> before(waves * m), after(before.size());
        uint32_t linear_sum = 0;
        uint64_t digest = 14695981039346656037ull;
        for (unsigned group = 0; group < groups; ++group) {
            launch(0, group);
            launch(1, group);
            check(hipStreamSynchronize(timer.stream), "finish checksum kernels");
            const size_t n = before.size() * sizeof(before[0]);
            check(hipMemcpy(before.data(), outputs[0].data, n, hipMemcpyDeviceToHost), "read device checksum");
            check(hipMemcpy(after.data(), outputs[1].data, n, hipMemcpyDeviceToHost), "read mapped checksum");
            if (before != after) throw std::runtime_error(std::string(pattern) + " backing mismatch in group " +
                                                         std::to_string(group));
            for (uint32_t word : before) {
                linear_sum += word;
                digest = (digest ^ word) * 1099511628211ull;
            }
        }
        if (m == 1 && linear_sum != reference) throw std::runtime_error("linear checksum differs from original GGUF slice");

        std::vector<float> timings[2];
        for (unsigned round = 0; round < rounds; ++round) {
            for (unsigned group = 0; group < groups; ++group) {
                for (unsigned leg = 0; leg < 2; ++leg) {
                    const unsigned arm = (round + group + leg) % 2;
                    check(hipEventRecord(timer.start, timer.stream), "record start");
                    launch(arm, group);
                    check(hipEventRecord(timer.end, timer.stream), "record end");
                    check(hipEventSynchronize(timer.end), "finish timed kernel");
                    float elapsed = 0.f;
                    check(hipEventElapsedTime(&elapsed, timer.start, timer.end), "measure kernel");
                    if (!(elapsed > 0.f)) throw std::runtime_error("invalid device event time");
                    timings[arm].push_back(elapsed);
                }
            }
        }
        const char* names[] = {"device", "registered_mmap"};
        const size_t sample_bytes = stride * kExpertsPerLaunch;
        std::printf("pattern=%s checksum=%016llx parity=PASS groups=%u\n", pattern,
                    (unsigned long long) digest, groups);
        for (unsigned arm = 0; arm < 2; ++arm) {
            const double elapsed = median(timings[arm]);
            std::printf("pattern=%s backing=%s samples=%zu bytes_per_sample=%zu total_timed_bytes=%llu "
                        "median_ms=%.4f logical_GBps=%.2f\n", pattern, names[arm], timings[arm].size(), sample_bytes,
                        (unsigned long long) sample_bytes * timings[arm].size(), elapsed, sample_bytes / (elapsed * 1e6));
        }
    };
    bench(std::integral_constant<unsigned, 1>{}, "linear_wave32");
    bench(std::integral_constant<unsigned, 4>{}, "indirect_experts_m4");

    check(hipStreamSynchronize(timer.stream), "drain weight readers");
    began = Clock::now();
    device_weights.release();
    const double free_ms = ms(began);
    began = Clock::now();
    check(hipHostUnregister(file.base), "hipHostUnregister");
    file.registered = false;
    const double unregister_ms = ms(began);
    began = Clock::now();
    if (munmap(file.base, file.size)) throw std::runtime_error("munmap failed");
    file.base = MAP_FAILED;
    std::printf("release_ms device_free=%.3f host_unregister=%.3f munmap=%.3f\n", free_ms, unregister_ms, ms(began));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "backing-probe: %s\n", e.what());
    return 1;
}
