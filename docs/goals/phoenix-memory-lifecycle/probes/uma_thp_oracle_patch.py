#!/usr/bin/env python3
"""Private ORACLE build (not a candidate): back every UMA-mapped expert with a THP anonymous copy.

uma_thp_oracle_patch.py SRC_DIR  (patches SRC_DIR/src/poly/engine.cpp in place; use on a copy)
With ORACLE_UMA_THP=1, register_uma_outside() copies each refresh's page-aligned GGUF gaps into one 2 MiB-aligned
MADV_HUGEPAGE arena (4 KiB-aligned offsets), registers the arena once, and points the spans at it. The expert bytes are
identical, so greedy IDs must match; the arena's AnonHugePages (smaps) is printed. Teardown does not unregister the
arena (oracle only). Upper bound of a THP tier holding all mapped experts.
"""
import sys
p = f"{sys.argv[1]}/src/poly/engine.cpp"
s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b, 1)
rep('''    size_t bytes = 0;
    bool refused = false;
    volatile uint8_t sink = 0;
    for (const auto& [a, b] : gaps) {''', '''    size_t bytes = 0;
    bool refused = false;
    volatile uint8_t sink = 0;
    static const bool oracle_thp = std::getenv("ORACLE_UMA_THP") && std::getenv("ORACLE_UMA_THP")[0] == '1';
    if (oracle_thp && !gaps.empty()) {
        size_t total = 0;
        for (const auto& [a, b] : gaps) total += b - a;
        const size_t huge = size_t(2) << 20, len = (total + huge - 1) / huge * huge;
        uint8_t* raw = (uint8_t*) mmap(nullptr, len + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        uint8_t* arena = (uint8_t*) (((uintptr_t) raw + huge - 1) / huge * huge);
        madvise(arena, len, MADV_HUGEPAGE);
        const auto t0 = std::chrono::steady_clock::now();
        size_t at = 0;
        for (const auto& [a, b] : gaps) { std::memcpy(arena + at, (const void*) a, b - a); at += b - a; }
        const double copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const auto t1 = std::chrono::steady_clock::now();
        void* dbase = nullptr;
        if (cudaHostRegister(arena, len, cudaHostRegisterReadOnly | cudaHostRegisterMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&dbase, arena, 0) != cudaSuccess || !dbase) {
            std::fprintf(stderr, "ORACLE_UMA_THP: registration failed\\n");
            std::abort();
        }
        const double reg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        long huge_kb = 0, size_kb = 0;
        if (FILE* f = std::fopen("/proc/self/smaps", "r")) {
            char line[512]; bool in = false;
            while (std::fgets(line, sizeof line, f)) {
                unsigned long lo, hi; long v;
                if (std::sscanf(line, "%lx-%lx ", &lo, &hi) == 2 && std::strchr(line, '-') < std::strchr(line, ' ')) {
                    in = lo < (uintptr_t) arena + len && hi > (uintptr_t) arena; continue; }
                if (in && std::sscanf(line, "AnonHugePages: %ld kB", &v) == 1) huge_kb += v;
                if (in && std::sscanf(line, "Size: %ld kB", &v) == 1) size_kb += v;
            }
            std::fclose(f);
        }
        at = 0;
        for (const auto& [a, b] : gaps) {
            const auto span = std::make_pair(a, b);
            registered_.insert(std::lower_bound(registered_.begin(), registered_.end(), span), span);
            uma_spans_.push_back({a, b, (uintptr_t) dbase + at});
            at += b - a; bytes += b - a;
        }
        std::fprintf(stderr, "ORACLE_UMA_THP: %zu gaps, %.1f MiB copied in %.1f ms, registered in %.1f ms; arena AnonHugePages %ld/%ld kB\\n",
                     gaps.size(), total / 1048576.0, copy_ms, reg_ms, huge_kb, size_kb);
    }
    for (const auto& [a, b] : (oracle_thp ? decltype(gaps){} : gaps)) {''')
if "#include <sys/mman.h>" not in s:
    s = "#include <sys/mman.h>\n" + s
open(p, "w").write(s)
print("patched", p)
