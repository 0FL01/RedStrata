// include/strata/platform/kfd_events.hpp - Linux AMD: when the GPU driver has suspended this process's queues.
//
// The kernel driver (KFD) suspends all GPU queues of a process while it moves or re-validates host memory the GPU
// may touch: registered pages that the kernel migrated (compaction), reclaimed or swapped. Nothing fails and nothing
// is logged; the GPU simply stops until the restore. On an RX 6700 XT with ROCm 10.2 such suspensions lasted up to
// 18.4 s, and a verify window that waited 20 s for one layer ended the engine as hung (#267) although the GPU was
// only parked. KFD reports both edges (QUEUE_EVICTION / QUEUE_RESTORE) on an SMI event stream that an unprivileged
// process can open for its own pid; `start()` listens there, and the waits that would end the engine subtract the
// suspended time from what they count as a hang.
//
// The tracker below is the header-only part (no GPU, no kernel: tests/platform/kfd_events_test.cpp).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace strata::platform::kfd {

struct Stats {
    uint64_t evictions = 0;          ///< queue suspensions seen
    uint64_t by_trigger[4] = {};     ///< SVM, USERPTR, TTM, suspend/other
    uint64_t retries = 0;            ///< restores the driver rescheduled ('R')
    int64_t suspended_ns = 0;        ///< finished suspensions, summed
    int64_t longest_ns = 0;          ///< the longest finished one
};

/// Suspension intervals from the SMI stream's lines, in CLOCK_BOOTTIME ns (the stream's clock).
class Tracker {
public:
    /// One line of the stream ("9 <ts> -<pid> <node> <trigger>" eviction, "a <ts> -<pid> <node> <0|R>" restore;
    /// the event id and the node are hex). Other events and malformed lines are ignored. True when parsed.
    bool feed(const char* line) {
        if (line == nullptr) return false;
        char* end = nullptr;
        const unsigned long id = std::strtoul(line, &end, 16);
        if (end == line || (id != 9 && id != 10)) return false;
        const char* p = end;
        const long long ts = std::strtoll(p, &end, 10);
        if (end == p || ts <= 0) return false;
        p = end;
        while (*p == ' ') ++p;
        if (*p != '-') return false;
        const long pid = std::strtol(p + 1, &end, 10);
        if (end == p + 1) return false;
        if (pid_ != 0 && pid != pid_) return false;    // another process's (a privileged listener sees them all)
        p = end;
        std::strtoul(p, &end, 16);                    // node
        if (end == p) return false;
        p = end;
        while (*p == ' ') ++p;
        std::lock_guard<std::mutex> g(m_);
        if (id == 9) {
            const unsigned long trig = std::strtoul(p, &end, 10);
            ++s_.evictions;
            ++s_.by_trigger[end == p ? 3 : std::min<unsigned long>(trig, 3)];
            if (depth_++ == 0) open_ = ts;              // KFD counts evictions: one restore event for each
            return true;
        }
        if (*p == 'R') {                                // the restore was rescheduled: still suspended
            ++s_.retries;
            return true;
        }
        if (depth_ == 0) return true;                   // the stream started inside a suspension
        if (--depth_ > 0) return true;                  // another eviction still holds the queues
        if (ts >= open_) {
            const int64_t d = ts - open_;
            s_.suspended_ns += d;
            s_.longest_ns = std::max(s_.longest_ns, d);
            window_longest_ = std::max(window_longest_, d);
            hist_[next_ % hist_.size()] = {open_, ts};
            ++next_;
        }
        open_ = 0;
        return true;
    }

    /// Nanoseconds of [from, to] (CLOCK_BOOTTIME ns) during which the queues were suspended, counting an open
    /// suspension up to `to`. Only the last kHistory finished intervals are kept (enough for one 20 s wait).
    int64_t suspended_between(int64_t from, int64_t to) const {
        if (to <= from) return 0;
        std::lock_guard<std::mutex> g(m_);
        int64_t sum = 0;
        const size_t n = std::min<size_t>(next_, hist_.size());
        for (size_t i = 0; i < n; ++i) sum += overlap(hist_[i].a, hist_[i].b, from, to);
        if (open_ != 0) sum += overlap(open_, to, from, to);
        return sum;
    }
    bool suspended_now() const {
        std::lock_guard<std::mutex> g(m_);
        return open_ != 0;
    }
    /// The finished-suspension totals, and how long the open one has lasted at `now` (0: none open)
    Stats stats(int64_t now, int64_t* open_ns = nullptr) const {
        std::lock_guard<std::mutex> g(m_);
        if (open_ns != nullptr) *open_ns = open_ != 0 && now > open_ ? now - open_ : 0;
        return s_;
    }

    /// Lines of other processes are ignored once this is set (0: all lines count)
    void set_pid(long pid) {
        std::lock_guard<std::mutex> g(m_);
        pid_ = pid;
    }
    /// The longest suspension that finished since the last call (a per-request figure), then starts over
    int64_t take_window_longest() {
        std::lock_guard<std::mutex> g(m_);
        const int64_t v = window_longest_;
        window_longest_ = 0;
        return v;
    }

private:
    static int64_t overlap(int64_t a, int64_t b, int64_t from, int64_t to) {
        const int64_t lo = std::max(a, from), hi = std::min(b, to);
        return hi > lo ? hi - lo : 0;
    }
    struct Span { int64_t a = 0, b = 0; };
    static constexpr size_t kHistory = 256;
    mutable std::mutex m_;
    Stats s_;
    int64_t open_ = 0;
    int depth_ = 0;
    long pid_ = 0;
    int64_t window_longest_ = 0;
    std::array<Span, kHistory> hist_{};
    size_t next_ = 0;
};

/// The process-wide tracker that start() feeds.
inline Tracker& tracker() {
    static Tracker t;
    return t;
}

/// CLOCK_BOOTTIME in ns (the SMI stream's clock); 0 where there is none.
int64_t now_ns();

/// Linux: listen to this process's queue evictions on the KFD node of the GPU at PCI domain:bus:device. False (and
/// `why` set) where that is not possible: not Linux, no /dev/kfd, no such node, an old kernel. Idempotent.
bool start(int pci_domain, int pci_bus, int pci_device, char* why, size_t why_len);
/// Whether start() succeeded.
bool listening();

/// #267: whether a host wait of `waited_ms` without progress is a hung GPU: more than `hung_ms` of it outside the
/// driver's queue suspensions (`suspended_ms` of it), or more than `cap_ms` in all.
inline bool wait_counts_as_hung(int64_t waited_ms, int64_t suspended_ms, int64_t hung_ms, int64_t cap_ms) {
    return waited_ms - suspended_ms > hung_ms || waited_ms > cap_ms;
}

/// Milliseconds of the last `wait_ms` during which the queues were suspended (0 when not listening).
inline int64_t suspended_ms_in_last(int64_t wait_ms) {
    if (!listening() || wait_ms <= 0) return 0;
    const int64_t now = now_ns();
    return tracker().suspended_between(now - wait_ms * 1000000, now) / 1000000;
}

}  // namespace strata::platform::kfd
