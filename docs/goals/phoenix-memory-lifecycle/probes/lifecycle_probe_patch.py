#!/usr/bin/env python3
"""Private probe build: time the KV-growth / expert-arena / UMA-refresh path; behaviour unchanged.

lifecycle_probe_patch.py SRC_DIR  (patches SRC_DIR/src/poly/engine.cpp in place; use on a copy)
Prints to stderr:
  LIFECYCLE cover from=<rows> to=<rows> more_mib=.. cut_mib=.. shrink_ms=.. map_ms=.. total_ms=..
  LIFECYCLE unmap returned_mib=.. iters=.. poll_ms=.. reached=0|1 total_ms=..
  LIFECYCLE refresh_uma ms=..
"""
import sys
p = f"{sys.argv[1]}/src/poly/engine.cpp"
s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b, 1)
helper = '''
namespace {
inline double lc_ms(std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
}
}  // namespace
'''
rep("void Engine::vmm_map(Mapped& m, size_t bytes, size_t piece, const char* what) {",
    helper + "void Engine::vmm_map(Mapped& m, size_t bytes, size_t piece, const char* what) {")
# vmm_unmap: count the free-memory polling
rep('''void Engine::vmm_unmap(Mapped& m, size_t bytes, bool wait) {
    const size_t had = m.mapped;''', '''void Engine::vmm_unmap(Mapped& m, size_t bytes, bool wait) {
    const auto lc_u0 = std::chrono::steady_clock::now();
    const size_t had = m.mapped;''')
rep('''    for (int i = 0; wait && i < 100 && free_b < want; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        (void) cudaMemGetInfo(&free_b, &total_b);
    }''', '''    const auto lc_p0 = std::chrono::steady_clock::now();
    int lc_iters = 0;
    for (int i = 0; wait && i < 100 && free_b < want; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        (void) cudaMemGetInfo(&free_b, &total_b);
        ++lc_iters;
    }
    std::fprintf(stderr, "LIFECYCLE unmap returned_mib=%.1f iters=%d poll_ms=%.2f reached=%d total_ms=%.2f\\n",
                 (had - m.mapped) / 1048576.0, lc_iters, lc_ms(lc_p0), free_b >= want ? 1 : 0, lc_ms(lc_u0));''')
# cover: shrink and map times
rep('''    const int64_t rows = kv_rows_for(end);
    const auto size = [rows](const Kv& k)''', '''    const int64_t rows = kv_rows_for(end);
    const auto lc_c0 = std::chrono::steady_clock::now();
    double lc_shrink = 0;
    size_t lc_cut = 0;
    const int64_t lc_from = kv_rows_;
    const auto size = [rows](const Kv& k)''')
rep('''        if (cut) shrink_cache(cut);''', '''        if (cut) {
            const auto lc_s0 = std::chrono::steady_clock::now();
            shrink_cache(cut);
            lc_shrink = lc_ms(lc_s0);
            lc_cut = cut;
        }''')
rep('''    try {
        for (Kv& k : kv_)
            vmm_map(k, size(k), (size_t) ((kKvGrow + k.per - 1) / k.per) * k.bytes, "the attention cache");''',
'''    const auto lc_m0 = std::chrono::steady_clock::now();
    try {
        for (Kv& k : kv_)
            vmm_map(k, size(k), (size_t) ((kKvGrow + k.per - 1) / k.per) * k.bytes, "the attention cache");''')
rep('''    kv_reach_ = std::max(kv_reach_, end);
    kv_rows_ = rows;''', '''    std::fprintf(stderr, "LIFECYCLE cover from=%lld to=%lld more_mib=%.1f cut_mib=%.1f shrink_ms=%.2f map_ms=%.2f total_ms=%.2f\\n",
                 (long long) lc_from, (long long) rows, more / 1048576.0, lc_cut / 1048576.0, lc_shrink, lc_ms(lc_m0),
                 lc_ms(lc_c0));
    kv_reach_ = std::max(kv_reach_, end);
    kv_rows_ = rows;''')
rep('''    if (uma_dirty_ && n == 1) refresh_uma(true);   // after committed cover, never per RESTORE chunk''',
'''    if (uma_dirty_ && n == 1) {   // after committed cover, never per RESTORE chunk
        const auto lc_r0 = std::chrono::steady_clock::now();
        refresh_uma(true);
        std::fprintf(stderr, "LIFECYCLE refresh_uma ms=%.2f\\n", lc_ms(lc_r0));
    }''')
open(p, "w").write(s)
print("patched", p)
