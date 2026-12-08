// Synthetic hipBLASLt headers: retained RDNA3 dGPU siblings may share solution IDs.
// Phoenix and RDNA2 require their own table; retired targets and version mismatches
// must reject even when the file and runtime architecture names are identical.
#include "hipblaslt_tuning.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

using strata::prefill::hipblaslt::TuningTable;

namespace {

// A portable scratch directory.  This test is host-only but builds on Windows/MSVC too, so it cannot use
// <unistd.h>/getpid() or a hard-coded /tmp: std::filesystem::temp_directory_path plus a steady-clock token is
// the shape tests/core/gguf_split_test.cpp uses.
struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-tuning-header-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

bool load(const fs::path& dir, const std::string& file_arch, int file_version, const std::string& runtime_arch,
          int runtime_version, std::string& err, size_t& rows) {
    const fs::path path = dir / ("case-" + file_arch + "-" + std::to_string(file_version) + "-" + runtime_arch +
                                 "-" + std::to_string(runtime_version) + ".txt");
    {
        std::ofstream out(path);
        out << "# solution IDs are scoped to this hipBLASLt version and device architecture\n"
            << "STRATA_HIPBLASLT_TUNING_V1 " << file_arch << " " << file_version << "\n"
            << "bf16 1 2560 1 4096 110508\n"
            << "bf16 2560 320 2560 8192 135699\n";
        if (!out) {   // otherwise a write failure reads as a gate rejection and the case "passes" for the wrong reason
            err = "cannot write the synthetic table at " + path.string();
            rows = 0;
            return false;
        }
    }
    TuningTable table;
    const bool ok = table.load(path.string(), runtime_arch, runtime_version, err);
    rows = table.rows().size();
    std::error_code ignored;
    fs::remove(path, ignored);
    return ok;
}

struct Expect {
    const char* file_arch;
    int file_version;
    const char* runtime_arch;
    int runtime_version;
    bool accept;
    const char* why;
};

}  // namespace

int main() {
    TempDir dir;
    const Expect cases[] = {
        {"gfx1100", 100500, "gfx1100", 100500, true, "retained dGPU exact match"},
        {"gfx1031", 100500, "gfx1031", 100500, true, "RDNA2 exact match"},
        {"gfx1103", 100500, "gfx1103", 100500, true, "Phoenix exact match"},
        {"gfx1100", 100202, "gfx1101", 100202, true, "RDNA3 dGPU siblings"},
        {"gfx1102", 100202, "gfx1101", 100202, true, "RDNA3 third sibling"},
        {"gfx1101", 100202, "gfx1100", 100202, true, "symmetric siblings"},
        {"gfx1100", 100202, "gfx1100", 100500, false, "version mismatch"},
        {"gfx1100", 100202, "gfx1103", 100202, false, "Phoenix is not a dGPU sibling"},
        {"gfx1103", 100202, "gfx1100", 100202, false, "symmetric Phoenix isolation"},
        {"gfx1030", 100202, "gfx1031", 100202, false, "RDNA2 table is architecture exact"},
        {"gfx1201", 100500, "gfx1201", 100500, false, "retired exact match"},
        {"gfx1200", 100500, "gfx1201", 100500, false, "retired siblings"},
        {"gfx1151", 100500, "gfx1151", 100500, false, "retired Strix exact match"},
        {"gfx1010", 100202, "gfx1010", 100202, false, "retired RDNA1 exact match"},
        {"gfx1010", 100202, "gfx1030", 100202, false, "shared prefix is not a family"},
        {"gfx1030", 100202, "gfx1010", 100202, false, "symmetric prefix rejection"},
    };
    int failures = 0;
    for (const auto& c : cases) {
        std::string err;
        size_t rows = 0;
        const bool ok = load(dir.path, c.file_arch, c.file_version, c.runtime_arch, c.runtime_version, err, rows);
        const bool good = ok == c.accept && (!ok || rows == 2);
        if (!good) ++failures;
        std::printf("%s %s/%d vs %s/%d rows=%zu  %s\n", good ? "ok  " : "FAIL", c.file_arch, c.file_version,
                    c.runtime_arch, c.runtime_version, rows, c.why);
        if (!ok) std::printf("      err: %s\n", err.c_str());
    }
    const int total = int(sizeof(cases) / sizeof(cases[0]));
    std::printf("tuning_header_arch_family_test: %d cases, %d failures\n", total, failures);
    return failures == 0 ? 0 : 1;
}