// Private cold/warm replay-worker only. Device work remains on the Inkling
// stream. No cache sees the folded suffix until complete late replay.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace strata::poly {
namespace {

constexpr int kFastDrainMaxRows = 512;
constexpr int kFastDrainPlanes = 4;
using FastClock = std::chrono::steady_clock;

struct FastDrain {
    enum Phase { idle, capture, replay } phase = idle;
    int64_t first = 0, cap = 0, seen = 0, replayed = 0;
    int width = 0, early_conv = 0;
    bool restored = false;
    float* buffer = nullptr;
    float* live_conv = nullptr;
    void* stream = nullptr;
    FastClock::time_point rewind_at;

    float* rows(int plane, int64_t offset) const { return buffer + (plane * cap + offset) * width; }
    float* saved_conv() const { return rows(kFastDrainPlanes, 0); }

    void copy(float* dst, const float* src, size_t values) const {
        ck(cudaMemcpyAsync(dst, src, values * sizeof(float), cudaMemcpyDeviceToDevice, cs(stream)),
           "fast drain copy");
    }

    void record(int64_t pos, int w, int early, void* st, float* conv, const float* const* src) {
        if (phase != capture || pos != first + seen || seen >= cap)
            throw std::logic_error("unexpected fast drain capture frontier");
        if (!buffer) {
            width = w;
            early_conv = early;
            stream = st;
            live_conv = conv;
            void* ptr = nullptr;
            ck(cudaMalloc(&ptr, (kFastDrainPlanes * cap * width + early_conv) * sizeof(float)),
               "fast drain bounded activations");
            buffer = static_cast<float*>(ptr);
        }
        if (w != width || early != early_conv || st != stream || conv != live_conv)
            throw std::logic_error("fast drain engine changed during capture");
        for (int p = 0; p < kFastDrainPlanes; ++p) copy(rows(p, seen), src[p], width);
        ++seen;
    }

    void restore_rows(int64_t pos, int count, float* const* dst) {
        if (phase != replay || pos != first + replayed || count < 1 || count > seen - replayed)
            throw std::logic_error("unexpected fast drain replay frontier");
        for (int p = 0; p < kFastDrainPlanes; ++p) copy(dst[p], rows(p, replayed), size_t(count) * width);
        replayed += count;
    }

    void finish_rows() {
        if (phase != replay || replayed != seen) return;
        copy(live_conv, saved_conv(), early_conv);
        restored = true;
    }
};

thread_local FastDrain fast_drain;

}  // namespace

bool lb_drain_fast_enabled() {
    const char* value = std::getenv("LB_DRAIN_FAST");
    if (!value || std::string_view(value) == "0") return false;
    if (std::string_view(value) != "1") throw std::invalid_argument("LB_DRAIN_FAST expects 0 or 1");
    const char* fold = std::getenv("LB_FOLD");
    const char* depth = std::getenv("LB_PROBE_DEPTH");
    if (!fold || std::string_view(fold) != "2" || (depth && std::string_view(depth) != "3"))
        throw std::invalid_argument("fast drain requires LB_FOLD=2 and native full prefill");
    return true;
}

bool lb_drain_fast_begin(int64_t from, int64_t max_fed, int64_t ring) {
    auto& d = fast_drain;
    if (d.phase != FastDrain::idle || d.buffer) throw std::logic_error("fast drain leaked a request");
    // The rewind writes only rows < from. Every suffix row must have a unique
    // physical slot outside that interval. Otherwise use the complete drain.
    if (from < 1 || max_fed < 1 || max_fed > kFastDrainMaxRows || from > ring - max_fed) {
        std::fprintf(stderr, "DRAIN_FAST fallback prompt=%lld max_fed=%lld ring=%lld\n",
                     (long long)from, (long long)max_fed, (long long)ring);
        return false;
    }
    d.first = from;
    d.cap = max_fed;
    d.phase = FastDrain::capture;
    return true;
}

void lb_drain_fast_rewind(int64_t tip) {
    auto& d = fast_drain;
    if (d.phase != FastDrain::capture || !d.buffer || d.seen < 1 || tip != d.first + d.seen)
        throw std::logic_error("fast drain cannot rewind an incomplete suffix");
    d.rewind_at = FastClock::now();
    // load_state() fences this stream before restoring the boundary. Save only
    // visits 0..17. The other visits are not at an eligible shared frontier.
    d.copy(d.saved_conv(), d.live_conv, d.early_conv);
    d.phase = FastDrain::replay;
}

void lb_drain_fast_end(int64_t tip) {
    auto& d = fast_drain;
    if (d.phase == FastDrain::capture && tip == d.first && !d.buffer && !d.seen) {
        d = {};
        return;
    }
    if (d.phase != FastDrain::replay || !d.restored || d.replayed != d.seen || tip != d.first + d.seen)
        throw std::logic_error("fast drain cannot publish a mixed frontier");
    ck(cudaStreamSynchronize(cs(d.stream)), "fast drain publication fence");
    ck(cudaFree(d.buffer), "fast drain release");
    std::fprintf(stderr, "DRAIN_FAST rows=%lld from=%lld tip=%lld bytes=%zu ms=%.2f\n",
                 (long long)d.seen, (long long)d.first, (long long)tip,
                 size_t(kFastDrainPlanes * d.cap * d.width + d.early_conv) * sizeof(float),
                 std::chrono::duration<double, std::milli>(FastClock::now() - d.rewind_at).count());
    d = {};
}

}  // namespace strata::poly
