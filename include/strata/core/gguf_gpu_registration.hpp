#pragma once

// Linux HIP registration of existing read-only GGUF mappings. The owner must drain
// every GPU reader and destroy the registration before closing its mmap views.
#include <hip/hip_runtime_api.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

// Registration admission is a startup stage, before the verifier/MMQ selects its final route.
// A missing memory sample is null in the receipt; zero effective bytes is the refusal policy.
struct GgufGpuAdmission {
    static constexpr uint64_t reserve_bytes = 3ull << 30;
    uint64_t requested_bytes;
    std::optional<uint64_t> available_bytes;
    size_t required_page_bytes;

    uint64_t effective_bytes() const {
        return available_bytes && *available_bytes > reserve_bytes
                   ? std::min(requested_bytes, *available_bytes - reserve_bytes) : 0;
    }
    const char* limiting_reason() const {
        if (!available_bytes) return "available_unknown";
        if (*available_bytes <= reserve_bytes) return "host_headroom";
        return requested_bytes <= *available_bytes - reserve_bytes ? "requested" : "host_available";
    }
    void write(const char* outcome, const char* reason, size_t layers = 0, size_t role_triples = 0,
               uint64_t rows = 0, uint64_t registration_us = 0, FILE* out = stderr) const {
        const auto available = available_bytes ? std::to_string(*available_bytes) : "null";
        std::fprintf(out, "strata: gguf_gpu_admission {\"schema_version\":1,\"scope\":\"registration\","
                         "\"requested_bytes\":%llu,\"available_bytes\":%s,\"reserve_bytes\":%llu,"
                         "\"effective_bytes\":%llu,\"required_page_bytes\":%zu,\"limiting_reason\":\"%s\","
                         "\"outcome\":\"%s\",\"reason\":\"%s\",\"route\":\"%s\",\"admitted_layers\":%zu,"
                         "\"admitted_role_triples\":%zu,\"admitted_rows\":%llu,\"registration_us\":%llu}\n",
                     (unsigned long long) requested_bytes, available.c_str(), (unsigned long long) reserve_bytes,
                     (unsigned long long) effective_bytes(), required_page_bytes, limiting_reason(), outcome, reason,
                     layers ? "mapped" : "cpu_vram", layers, role_triples, (unsigned long long) rows,
                     (unsigned long long) registration_us);
    }
};

class GgufGpuRegistration {
public:
    struct Span { const uint8_t* base; size_t bytes; };

    GgufGpuRegistration() = default;
    GgufGpuRegistration(const GgufGpuRegistration&) = delete;
    GgufGpuRegistration& operator=(const GgufGpuRegistration&) = delete;
    ~GgufGpuRegistration() {
        int errors = 0;
        for (const auto& range : ranges_) {
            if (!range.registered) continue;
            if (hipHostUnregister((void*) range.begin) != hipSuccess) ++errors;
        }
        if (pinned_bytes_)
            std::fprintf(stderr, "strata: GGUF GPU teardown pinned_mib=%zu unregister_errors=%d\n", pinned_bytes_ >> 20, errors);
        // The owner unmaps next, including after a partial startup failure. If HIP could not release a
        // range, leave its mapping to process teardown instead of unmapping memory still owned by HIP.
        if (errors) {
            std::fflush(stderr);
            std::_Exit(EXIT_FAILURE);
        }
    }

    // Merge overlapping pages (e.g. adjacent gate/up tensors starting at a sub-page offset).
    // Keep distinct page ranges separate so HIP is not asked to register unrelated model tensors.
    // The complete plan also supplies the receipt's required bytes, including when admission is refused.
    // Planning never calls HIP. open() applies the budget once, to this same plan.
    bool prepare(const std::vector<Span>& spans, std::string& err, uintptr_t max_register = 256ull << 20) {
        const long page_size = sysconf(_SC_PAGESIZE);
        if (page_size <= 0 || (page_size & (page_size - 1)) || !ranges_.empty() || spans.empty() ||
            max_register == 0 || max_register % (size_t) page_size) {
            err = "cannot initialize GGUF GPU registration";
            return false;
        }
        const auto page = (uintptr_t) page_size;
        std::vector<Range> pages;
        for (const auto& span : spans) {
            const auto begin = (uintptr_t) span.base;
            if (!span.base || !span.bytes || begin > UINTPTR_MAX - span.bytes || begin + span.bytes > UINTPTR_MAX - page) {
                err = "invalid GGUF registration span";
                return false;
            }
            pages.push_back({begin & ~(page - 1), (begin + span.bytes + page - 1) & ~(page - 1)});
        }
        std::sort(pages.begin(), pages.end(), [](const Range& a, const Range& b) { return a.begin < b.begin; });
        std::vector<Range> merged;
        for (const auto& range : pages) {
            if (merged.empty() || merged.back().end <= range.begin) merged.push_back(range);
            else merged.back().end = std::max(merged.back().end, range.end);
        }
        size_t required = 0;
        std::vector<Range> planned;
        for (const auto& range : merged) {
            const size_t bytes = range.end - range.begin;
            if (bytes > SIZE_MAX - required) {
                err = "GGUF registration page byte count overflows";
                return false;
            }
            required += bytes;
            for (uintptr_t begin = range.begin; begin < range.end;) {
                const uintptr_t end = begin + std::min(max_register, range.end - begin);
                planned.push_back({begin, end});
                begin = end;
            }
        }
        bytes_ = required;
        ranges_ = std::move(planned);
        return true;
    }

    bool open(size_t byte_limit, std::string& err) {
        if (ranges_.empty() || opened_) {
            err = "cannot open an unprepared or already opened GGUF registration";
            return false;
        }
        opened_ = true;
        if (bytes_ > byte_limit) {
            err = "GGUF role pages exceed the registration budget";
            return false;
        }
        for (auto& range : ranges_) {
            void* const base = (void*) range.begin;
            hipError_t rc = hipHostRegister(base, range.end - range.begin, hipHostRegisterReadOnly | hipHostRegisterMapped);
            if (rc == hipSuccess) {
                range.registered = true;
                pinned_bytes_ += range.end - range.begin;
                rc = hipHostGetDevicePointer(&range.device, base, 0);
            }
            if (rc != hipSuccess || !range.device) {
                err = "GGUF GPU registration failed at range " + std::to_string(&range - ranges_.data()) +
                      " (" + std::to_string((range.end - range.begin) >> 20) + " MiB): " +
                      (rc == hipSuccess ? "null device alias" : hipGetErrorString(rc));
                (void) hipGetLastError();
                return false;
            }
        }
        return true;
    }

    const uint8_t* alias(const uint8_t* host, size_t bytes, bool* crosses_registration = nullptr) const {
        const auto address = (uintptr_t) host;
        if (bytes == 0 || address > UINTPTR_MAX - bytes) return nullptr;
        const auto last = address + bytes;
        auto it = std::upper_bound(ranges_.begin(), ranges_.end(), address,
                                   [](uintptr_t a, const Range& range) { return a < range.end; });
        if (it == ranges_.end() || address < it->begin || !it->device) return nullptr;
        const auto alias_base = (uintptr_t) it->device;
        const auto offset = address - it->begin;
        if (alias_base > UINTPTR_MAX - offset || alias_base + offset > UINTPTR_MAX - bytes) return nullptr;
        const auto device = alias_base + offset;
        const bool crosses = last > it->end;
        while (last > it->end) {
            const auto next = it->end;
            ++it;
            if (it == ranges_.end() || it->begin != next || !it->device || (uintptr_t) it->device != device + (next - address))
                return nullptr;   // reject a tensor crossing aliases that are not contiguous
        }
        if (crosses_registration) *crosses_registration = crosses;
        return (const uint8_t*) device;
    }

    size_t bytes() const { return bytes_; }

private:
    struct Range {
        uintptr_t begin, end;
        void* device = nullptr;
        bool registered = false;
    };
    std::vector<Range> ranges_;
    size_t bytes_ = 0;
    size_t pinned_bytes_ = 0;
    bool opened_ = false;
};

}  // namespace strata::core
