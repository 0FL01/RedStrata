// Actual page planning, admission receipt and partial-failure teardown with a CPU HIP call recorder.
// This does not establish HIP runtime support or GPU parity.
#include "strata/core/gguf_gpu_registration.hpp"

#include <cstring>
#include <utility>

using strata::core::GgufGpuAdmission;
using strata::core::GgufGpuRegistration;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); ++failed; } } while (0)
static std::vector<std::pair<uintptr_t, size_t>> registered;
static std::vector<uintptr_t> unregistered;
static size_t register_calls = 0, alias_calls = 0, fail_register = 0, fail_alias = 0, null_alias = 0;
static constexpr uintptr_t alias_delta = 1ull << 32;

hipError_t hipHostRegister(void* base, size_t bytes, unsigned flags) {
    CHECK(flags == (hipHostRegisterReadOnly | hipHostRegisterMapped));
    if (++register_calls == fail_register) return hipErrorUnknown;
    registered.emplace_back((uintptr_t) base, bytes);
    return hipSuccess;
}
hipError_t hipHostUnregister(void* base) {
    unregistered.push_back((uintptr_t) base);
    return hipSuccess;
}
hipError_t hipHostGetDevicePointer(void** out, void* base, unsigned flags) {
    CHECK(flags == 0);
    if (++alias_calls == fail_alias) return hipErrorUnknown;
    *out = alias_calls == null_alias ? nullptr : (void*) ((uintptr_t) base + alias_delta);
    return hipSuccess;
}
hipError_t hipGetLastError() { return hipSuccess; }
const char* hipGetErrorString(hipError_t) { return "injected HIP registration failure"; }

static void reset_calls() {
    registered.clear();
    unregistered.clear();
    register_calls = alias_calls = fail_register = fail_alias = null_alias = 0;
}
static const uint8_t* at(uintptr_t address) { return (const uint8_t*) address; }
static std::string receipt(const GgufGpuAdmission& admission, const char* outcome, const char* reason,
                           size_t layers = 0, size_t triples = 0, uint64_t rows = 0) {
    FILE* out = std::tmpfile();
    if (!out) { CHECK(out); return {}; }
    admission.write(outcome, reason, layers, triples, rows, 123, out);
    std::rewind(out);
    std::string line;
    char buffer[2048];
    while (std::fgets(buffer, sizeof(buffer), out)) line += buffer;
    std::fclose(out);
    return line;
}
static void has(const std::string& line, const std::string& field) {
    CHECK(line.find(field) != std::string::npos);
}

int main() {
    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    CHECK(page > 0 && (page & (page - 1)) == 0);
    const uintptr_t base = 16 * page;
    // Two overlapping, rounded tensors cover three pages. The adjacent fourth page stays a separate range.
    const std::vector<GgufGpuRegistration::Span> spans = {
        {at(base + 16), page}, {at(base + page + 16), page}, {at(base + 3 * page), page}
    };
    const size_t required = 4 * page;
    std::string err;
    reset_calls();
    {
        GgufGpuRegistration registration;
        CHECK(registration.prepare(spans, err, 2 * page));
        CHECK(registration.bytes() == required);
        CHECK(register_calls == 0);
        const GgufGpuAdmission admission{required, GgufGpuAdmission::reserve_bytes + 8 * page, registration.bytes()};
        CHECK(admission.effective_bytes() == required);
        CHECK(registration.open(admission.effective_bytes(), err));
        CHECK(register_calls == 3 && registered.size() == 3);  // two chunks plus separate adjacent page
        CHECK(registered[0] == std::make_pair(base, (size_t) (2 * page)));
        CHECK(registered[1] == std::make_pair(base + 2 * page, (size_t) page));
        CHECK(registered[2] == std::make_pair(base + 3 * page, (size_t) page));
        bool crosses = false;
        CHECK(registration.alias(at(base + 16), 3 * page, &crosses) == at(base + 16 + alias_delta));
        CHECK(crosses);
        CHECK(registration.alias(at(base - 1), 1) == nullptr);
        CHECK(registration.alias(at(base), required + 1) == nullptr);
        const auto line = receipt(admission, "admitted", "none", 40, 10240, 10485760);
        has(line, "strata: gguf_gpu_admission {\"schema_version\":1,\"scope\":\"registration\"");
        has(line, "\"available_bytes\":" + std::to_string(GgufGpuAdmission::reserve_bytes + 8 * page));
        has(line, "\"requested_bytes\":" + std::to_string(required));
        has(line, "\"required_page_bytes\":" + std::to_string(required));
        has(line, "\"reserve_bytes\":3221225472");
        has(line, "\"limiting_reason\":\"requested\"");
        has(line, "\"outcome\":\"admitted\",\"reason\":\"none\",\"route\":\"mapped\"");
        has(line, "\"admitted_layers\":40,\"admitted_role_triples\":10240,\"admitted_rows\":10485760");
        has(line, "\"registration_us\":123}\n");
    }
    CHECK(unregistered.size() == 3);

    // A clamped budget fails before any HIP call and still reports the complete merged requirement.
    reset_calls();
    {
        GgufGpuRegistration registration;
        CHECK(registration.prepare(spans, err));
        const GgufGpuAdmission admission{8 * page, GgufGpuAdmission::reserve_bytes + required - 1, registration.bytes()};
        CHECK(admission.effective_bytes() == required - 1);
        CHECK(!registration.open(admission.effective_bytes(), err));
        CHECK(err == "GGUF role pages exceed the registration budget");
        CHECK(register_calls == 0 && registration.bytes() == required);
        const auto line = receipt(admission, "budget_refused", "page_budget");
        has(line, "\"effective_bytes\":" + std::to_string(required - 1));
        has(line, "\"required_page_bytes\":" + std::to_string(required));
        has(line, "\"limiting_reason\":\"host_available\"");
        has(line, "\"outcome\":\"budget_refused\",\"reason\":\"page_budget\",\"route\":\"cpu_vram\"");
        has(line, "\"admitted_layers\":0,\"admitted_role_triples\":0,\"admitted_rows\":0");
    }
    CHECK(unregistered.empty());

    const GgufGpuAdmission unknown{required, std::nullopt, required};
    CHECK(unknown.effective_bytes() == 0);
    const auto unknown_line = receipt(unknown, "budget_refused", "available_unknown");
    has(unknown_line, "\"available_bytes\":null");
    has(unknown_line, "\"effective_bytes\":0");
    has(unknown_line, "\"limiting_reason\":\"available_unknown\"");
    for (const uint64_t available : {uint64_t{0}, GgufGpuAdmission::reserve_bytes}) {
        const GgufGpuAdmission low{required, available, required};
        CHECK(low.effective_bytes() == 0);
        has(receipt(low, "budget_refused", "host_headroom"), "\"limiting_reason\":\"host_headroom\"");
    }

    // HIP register / alias failures and a null alias retain exactly the successfully pinned owners.
    for (int failure = 0; failure < 3; ++failure) {
        reset_calls();
        if (failure == 0) fail_register = 2;
        if (failure == 1) fail_alias = 2;
        if (failure == 2) null_alias = 2;
        {
            GgufGpuRegistration registration;
            CHECK(registration.prepare(spans, err, page));
            const GgufGpuAdmission admission{required, GgufGpuAdmission::reserve_bytes + required, registration.bytes()};
            CHECK(!registration.open(admission.effective_bytes(), err));
            CHECK(register_calls == 2);
            CHECK(err.find("range 1") != std::string::npos);
            const auto line = receipt(admission, "registration_failed", "hip_registration");
            has(line, "\"required_page_bytes\":" + std::to_string(required));
            has(line, "\"outcome\":\"registration_failed\",\"reason\":\"hip_registration\",\"route\":\"cpu_vram\"");
            has(line, "\"admitted_layers\":0,\"admitted_role_triples\":0,\"admitted_rows\":0");
        }
        CHECK(unregistered.size() == (failure == 0 ? 1u : 2u));
        for (size_t i = 0; i < unregistered.size(); ++i) CHECK(unregistered[i] == registered[i].first);
    }

    reset_calls();
    for (const auto& invalid : std::vector<std::vector<GgufGpuRegistration::Span>>{
             {}, {{nullptr, page}}, {{at(base), 0}}, {{at(UINTPTR_MAX - page), 2 * page}}}) {
        GgufGpuRegistration registration;
        CHECK(!registration.prepare(invalid, err));
        CHECK(registration.bytes() == 0);
    }
    {
        GgufGpuRegistration registration;
        CHECK(!registration.open(required, err));
        CHECK(!registration.prepare(spans, err, page + 1));
    }
    CHECK(register_calls == 0);
    if (!failed) std::puts("gguf_gpu_registration_test: page plan, budget, receipt and HIP failure teardown ok (CPU stub)");
    return failed ? 1 : 0;
}
