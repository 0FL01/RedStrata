// tests/platform/kfd_events_test.cpp - the KFD SMI line tracker (no GPU, no kernel).
#include "strata/platform/kfd_events.hpp"

#include <cstdint>
#include <cstdio>

using strata::platform::kfd::Stats;
using strata::platform::kfd::Tracker;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    constexpr long long S = 1000000000LL;
    Tracker t;
    // lines as the kernel writes them (event id and node in hex); other events are ignored
    CHECK(!t.feed("b 100 -42 @7f00(12) 7dbb 2"));
    CHECK(!t.feed("garbage"));
    CHECK(!t.suspended_now());
    // an SVM eviction at 10 s, one rescheduled restore, restored at 12 s
    CHECK(t.feed("9 10000000000 -42 7dbb 0"));
    CHECK(t.suspended_now());
    CHECK(t.feed("a 11000000000 -42 7dbb R"));
    CHECK(t.suspended_now());
    CHECK(t.suspended_between(9 * S, 11 * S) == 1 * S);     // open: counted up to `to`
    CHECK(t.feed("a 12000000000 -42 7dbb 0"));
    CHECK(!t.suspended_now());
    // a USERPTR eviction from 20 s to 20.5 s
    CHECK(t.feed("9 20000000000 -42 7dbb 1"));
    CHECK(t.feed("a 20500000000 -42 7dbb 0"));
    CHECK(t.suspended_between(0, 30 * S) == 2 * S + S / 2);
    CHECK(t.suspended_between(11 * S, 20 * S + S / 4) == 1 * S + S / 4);
    CHECK(t.suspended_between(13 * S, 19 * S) == 0);
    CHECK(t.suspended_between(5 * S, 5 * S) == 0);
    Stats s = t.stats(30 * S);
    CHECK(s.evictions == 2);
    CHECK(s.by_trigger[0] == 1 && s.by_trigger[1] == 1);
    CHECK(s.retries == 1);
    CHECK(s.suspended_ns == 2 * S + S / 2);
    CHECK(s.longest_ns == 2 * S);
    CHECK(t.take_window_longest() == 2 * S);
    CHECK(t.take_window_longest() == 0);
    // a second eviction while one is open: the queues come back with the second restore; an open one reports its age
    CHECK(t.feed("9 40000000000 -42 7dbb 0"));
    CHECK(t.feed("9 41000000000 -42 7dbb 1"));
    int64_t open_ns = 0;
    s = t.stats(45 * S, &open_ns);
    CHECK(open_ns == 5 * S);
    CHECK(s.evictions == 4);
    CHECK(t.suspended_between(39 * S, 45 * S) == 5 * S);
    CHECK(t.feed("a 45500000000 -42 7dbb 0"));
    CHECK(t.suspended_now());
    CHECK(t.feed("a 46000000000 -42 7dbb 0"));
    CHECK(!t.suspended_now());
    CHECK(t.stats(50 * S).longest_ns == 6 * S);
    // another process's lines are ignored once the pid is set
    t.set_pid(42);
    CHECK(!t.feed("9 47000000000 -7 7dbb 0"));
    CHECK(!t.suspended_now());
    // a restore without an eviction (the stream started mid-suspension) changes nothing
    CHECK(t.feed("a 60000000000 -42 7dbb 0"));
    CHECK(t.stats(70 * S).suspended_ns == 2 * S + S / 2 + 6 * S);
    // the hang rule: 20 s outside suspensions, 300 s at most; no suspension = the old 20 s limit
    using strata::platform::kfd::wait_counts_as_hung;
    CHECK(!wait_counts_as_hung(20000, 0, 20000, 300000));
    CHECK(wait_counts_as_hung(20001, 0, 20000, 300000));
    CHECK(!wait_counts_as_hung(35000, 18400, 20000, 300000));   // an 18.4 s suspension inside a 35 s wait
    CHECK(wait_counts_as_hung(45000, 18400, 20000, 300000));
    CHECK(!wait_counts_as_hung(299000, 290000, 20000, 300000));
    CHECK(wait_counts_as_hung(300001, 300001, 20000, 300000));  // the cap holds even while suspended
    if (failed == 0) std::printf("kfd_events_test: ok\n");
    return failed ? 1 : 0;
}
