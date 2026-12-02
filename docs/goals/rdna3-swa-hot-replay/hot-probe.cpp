// Re-link against the qualified Phoenix objects; never installed as the worker.
#include "engine.hpp"
#include "conversations.hpp"
#include "strata/core/conversation_memory.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using strata::poly::CacheOptions;
using strata::poly::Conversations;
using strata::poly::Engine;
using strata::poly::KvFmt;
using strata::poly::Options;

namespace {

using Tokens = std::vector<int32_t>;
constexpr int kPrompt = 2560, kPin = 1536, kDelta = 256;
constexpr int kTip = kPrompt + kDelta + 64;
constexpr int kCheckpoint = kPrompt - 1 + kDelta;   // the last prompt mark is just before its final row
constexpr int kEdit = kCheckpoint + 16;
constexpr int kTitle = 96, kBranch = 64;
constexpr uint64_t kRamFloor = uint64_t{3584} << 20;

struct Snapshot {
    int64_t pos = 0;
    std::vector<uint8_t> bytes;
};

Snapshot capture(Engine& e) {
    const int64_t pos = e.pos();
    Snapshot image{pos, std::vector<uint8_t>(e.state_bytes() + size_t(pos) * e.row_bytes())};
    e.save_state(image.bytes.data());
    e.save_rows(0, pos, image.bytes.data() + e.state_bytes());
    return image;
}

void require_exact(Engine& e, const Snapshot& expected, const char* label) {
    if (e.pos() != expected.pos || expected.bytes.empty())
        throw std::runtime_error(std::string(label) + ": missing checkpoint or wrong position");
    const Snapshot actual = capture(e);
    if (actual.bytes.size() != expected.bytes.size())
        throw std::runtime_error(std::string(label) + ": wrong checkpoint size");
    const auto diff = std::mismatch(expected.bytes.begin(), expected.bytes.end(), actual.bytes.begin());
    if (diff.first != expected.bytes.end()) {
        const size_t at = diff.first - expected.bytes.begin();
        const size_t state = e.state_bytes();
        throw std::runtime_error(std::string(label) + (at < state ? ": conv+SWA byte " : ": global KV byte ") +
                                 std::to_string(at < state ? at : at - state) + " differs");
    }
    std::cout << "exact=" << label << " pos=" << actual.pos << " state_bytes=" << e.state_bytes()
              << " global_bytes=" << actual.bytes.size() - e.state_bytes() << '\n';
}

void resume(Engine& e, Conversations<Engine>& kept, const Tokens& request, int64_t expected, const char* label) {
    const int64_t reused = kept.resume(request);
    const auto& seq = kept.seq();
    if (reused != expected || e.pos() != reused || seq.size() != size_t(reused) || seq.size() > request.size() ||
        !std::equal(seq.begin(), seq.end(), request.begin()))
        throw std::runtime_error(std::string(label) + ": expected resume at " + std::to_string(expected) +
                                 ", got " + std::to_string(reused));
    std::cout << "resume=" << label << " reused=" << reused << " parked=" << kept.parked()
              << " parked_bytes=" << kept.parked_bytes() << " evictions=" << kept.evictions()
              << " trims=" << kept.component_trims() << " fast_rollbacks=" << kept.swa_fast_rollbacks() << '\n';
}

void read_prompt(Engine& e, Conversations<Engine>& kept, const Tokens& request, int64_t pin = 0,
                 Snapshot* pinned = nullptr) {
    const int64_t n = request.size();
    if (pin > 0) {
        kept.turn_at(pin);
        kept.pin_at(pin);
    }
    // As in Session::generate, marks are relative to each read; the hot callback runs before read() commits the IDs.
    const std::function<void(int64_t)> on_mark = [&](int64_t pos) {
        kept.capture_mark_at(pos);
        if (pinned && pos == pin) *pinned = capture(e);
    };
    std::vector<std::pair<int64_t, uint8_t*>> due;
    std::vector<Engine::Mark> marks;
    for (int64_t at = e.pos(); at < n - 1;) {
        kept.before(at, false);
        const int rows = int(std::min<int64_t>(e.max_read(), n - 1 - at));
        kept.inside(at, rows, due);
        marks.clear();
        for (const auto& [offset, dst] : due) marks.push_back({int(offset), dst});
        if (!e.read(request.data() + at, rows, marks.data(), int(marks.size()), nullptr, 0, &on_mark))
            throw std::runtime_error("unexpected prompt cancellation");
        kept.read(request.data() + at, rows);
        at += rows;
    }
    if (e.pos() != n - 1) throw std::runtime_error("expected one prompt row for logits");
    kept.before(n - 1, true);
    e.end_read();
    e.eval(&request.back(), 1, true);
    kept.read(&request.back(), 1);
    kept.prompt_was(n);
}

int32_t different_id(const Tokens& fixture, int32_t original) {
    const auto found = std::find_if(fixture.begin(), fixture.end(), [original](int32_t id) { return id != original; });
    if (found == fixture.end()) throw std::runtime_error("fixture has no distinct tokens");
    return *found;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: hot-probe MODEL TAPE");
        Options o;
        o.model = argv[1];
        o.max_context = 200000;
        o.prompt_batch = 2048;
        o.threads = 8;
        o.vram_reserve_mib = 3072;
        o.expert_swaps = 0;
        o.cpu_share = 0;
        o.kv_format = KvFmt::kQ8_0;
        o.window = 1;
        o.draft = false;
        auto e = Engine::open(o);
        if (e->max_window() != 1 || !e->has_swa_delta() || e->swa_ring_rows() != 1024)
            throw std::runtime_error("expected compact W1 dense Q8 SWA");

        constexpr int kNeeded = kTip + 1 + kTitle;
        Tokens ids;
        std::ifstream in(argv[2]);
        for (int32_t id; ids.size() < kNeeded && in >> id;) {
            if (id < 0 || id >= e->n_vocab()) throw std::runtime_error("fixture ID outside vocabulary");
            ids.push_back(id);
            in >> std::ws;
            if (in.peek() == ',') in.ignore();
        }
        if (ids.size() != kNeeded) throw std::runtime_error("expected at least " + std::to_string(kNeeded) + " token IDs");

        CacheOptions cache;
        cache.hot_cache = true;
        cache.park_mib = 4096;
        cache.l2_ram_mib = 2048;
        cache.park_slots = 4;
        cache.checkpoints = 8;
        cache.swa_delta_every = kDelta;
        cache.log = stderr;
        cache.admit = [](size_t bytes) {
            return strata::core::conversation_memory_admit(strata::core::available_host_bytes(), bytes, kRamFloor);
        };
        cache.l2_ok = [] {
            return strata::core::conversation_memory_admit(strata::core::available_host_bytes(), 0, kRamFloor + (1ull << 30));
        };
        Conversations<Engine> kept(*e, cache);
        if (!kept.uses_swa_delta()) throw std::runtime_error("hot SWA replay unavailable");
        std::cout << "ring=" << e->swa_ring_rows() << " delta=" << kDelta << " cache_mib=" << cache.park_mib
                  << " l2_mib=" << cache.l2_ram_mib << " slots=" << cache.park_slots
                  << " checkpoints=" << cache.checkpoints << " resident_experts=" << e->cached_experts() << '\n';

        const Tokens a(ids.begin(), ids.begin() + kPrompt);
        Snapshot pinned, delta;
        resume(*e, kept, a, 0, "cold-a");
        read_prompt(*e, kept, a, kPin, &pinned);
        e->begin_decode_turn();
        // Feed known fixture IDs as committed decode rows. The next uncommitted ID only requests a resume past the tip.
        for (int at = kPrompt; at < kTip; ++at) {
            e->eval_decode(ids[at]);
            kept.read(&ids[at], 1);
            kept.on_decode_commit();
            if (e->pos() == kCheckpoint) delta = capture(*e);
        }
        const Snapshot tip = capture(*e);
        kept.release();

        Tokens title(ids.begin() + kTip + 1, ids.end());
        if (title.front() == a.front()) title.front() = different_id(title, a.front());
        resume(*e, kept, title, 0, "title");
        if (kept.parked() != 1) throw std::runtime_error("switch to title did not park A");
        read_prompt(*e, kept, title);
        kept.release();
        const Tokens return_a(ids.begin(), ids.begin() + kTip + 1);
        resume(*e, kept, return_a, kTip, "return-a-from-title");
        require_exact(*e, tip, "parked-tip");

        Tokens branch(ids.begin(), ids.begin() + kPin + kBranch);
        branch[kPin] = different_id(title, branch[kPin]);
        resume(*e, kept, branch, kPin, "branch-at-pin");
        require_exact(*e, pinned, "pinned-prefix");
        read_prompt(*e, kept, branch, kPin);
        kept.release();
        resume(*e, kept, return_a, kTip, "return-a-from-branch");
        require_exact(*e, tip, "original-tip-after-branch");

        Tokens edited = return_a;
        edited[kEdit] = different_id(title, edited[kEdit]);
        const size_t fast_before = kept.swa_fast_rollbacks();
        resume(*e, kept, edited, kCheckpoint, "edited-decode");
        if (kept.swa_fast_rollbacks() != fast_before + 1)
            throw std::runtime_error("decode edit did not use an in-VRAM SWA fast rollback");
        require_exact(*e, delta, "decode-delta");
        std::cout << "PASS tip=" << kTip << " pin=" << kPin << " edit=" << kEdit << " checkpoint=" << kCheckpoint
                  << " fast_rollback_delta=" << kept.swa_fast_rollbacks() - fast_before << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
