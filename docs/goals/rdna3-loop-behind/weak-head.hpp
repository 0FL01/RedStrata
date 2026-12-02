#pragma once

#include "spec-fast.hpp"

#include <algorithm>
#include <bit>
#include <bitset>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly::weak_head {

constexpr int kVocab = 200058, kControlFirst = 199998, kMax = 8192;
using Clock = std::chrono::steady_clock;

enum class Mode { Full, Packed, Audit };
inline Mode mode() {
    const char* value = std::getenv("WEAK_HEAD_MODE");
    const std::string_view text(value ? value : "full");
    if (text == "full") return Mode::Full;
    if (text == "packed") return Mode::Packed;
    if (text == "audit") return Mode::Audit;
    throw std::invalid_argument("WEAK_HEAD_MODE expects full, packed or audit");
}

inline int limit() {
    const char* value = std::getenv("WEAK_HEAD_ROWS");
    const std::string_view text(value ? value : "4096");
    int rows;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), rows);
    if (error != std::errc{} || end != text.data() + text.size() || rows < 256 || rows > kMax)
        throw std::invalid_argument("WEAK_HEAD_ROWS expects 256..8192");
    return rows;
}

inline std::vector<int32_t> load_ranked() {
    const char* path = std::getenv("WEAK_HEAD_VOCAB");
    if (!path) throw std::invalid_argument("packed weak head needs WEAK_HEAD_VOCAB");
    std::ifstream input(path);
    std::vector<int32_t> ids;
    std::bitset<kVocab> seen;
    for (std::string word; input >> word;) {
        int32_t token;
        const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), token);
        if (error != std::errc{} || end != word.data() + word.size() || token < 0 || token >= kControlFirst ||
            seen.test(token) || ids.size() == kMax)
            throw std::invalid_argument("invalid ranked weak vocabulary");
        seen.set(token);
        ids.push_back(token);
    }
    if (!input.eof() || ids.empty()) throw std::invalid_argument("missing or malformed ranked weak vocabulary");
    return ids;
}

inline std::vector<int32_t> select(const std::vector<int32_t>& prompt, const std::vector<int32_t>& ranked, int cap) {
    std::vector<int32_t> compact;
    compact.reserve(cap);
    std::bitset<kVocab> seen;
    const auto add = [&](int32_t id) {
        if (id < 0 || id >= kVocab) throw std::invalid_argument("weak head token outside vocabulary");
        if (!seen.test(id)) { seen.set(id); compact.push_back(id); }
    };
    for (int id = kControlFirst; id < kVocab; ++id) add(id);
    // At most half the cap is filled from the prompt (besides the controls).
    // Prefer recent IDs when the prompt exceeds that budget.
    const size_t prompt_end = std::min(cap, cap / 2 + kVocab - kControlFirst);
    for (auto it = prompt.rbegin(); it != prompt.rend() && compact.size() < prompt_end; ++it) add(*it);
    for (int id : ranked) {
        if (compact.size() == size_t(cap)) break;
        add(id);
    }
    std::sort(compact.begin(), compact.end());
    return compact;
}

struct Top {
    spec_fast::Proposal pick;
    int32_t second;
};

inline Top top2(const float* scores, int count) {
    float best = -std::numeric_limits<float>::infinity(), second = best;
    int32_t winner = -1, runner = -1;
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(scores[i])) return {{-1, -1.f}, -1};
        if (scores[i] > best) {
            second = best; runner = winner;
            best = scores[i]; winner = i;
        } else if (scores[i] > second) {
            second = scores[i]; runner = i;
        }
    }
    return {{winner, best - second}, runner};
}

struct Turn {
    Mode mode = Mode::Full;
    std::vector<int32_t> ids;
    std::vector<float> scores, full;
    void* buffer = nullptr;
    float* device_scores = nullptr;
    float cap = 0;
    size_t bytes = 0;
    int heads = 0, winner_in = 0, top2_in = 0, margin_flip = 0, nonfinite = 0;
    int canonical_in = 0, rejects = 0;
    double select_ms = 0, pack_ms = 0, head_ms = 0, free_ms = 0;
    int (*free_buffer)(void*) = nullptr;  // on the HIP side; zero on success

    bool has(int token) const { return std::binary_search(ids.begin(), ids.end(), token); }
    ~Turn() { if (buffer) (void) free_buffer(buffer); }
};

inline thread_local Turn* active = nullptr;

class Scope {
public:
    Scope(const std::vector<int32_t>& ids, bool enabled) {
        if (active) throw std::logic_error("nested weak-head turn");
        const auto m = mode();
        if (!enabled || m == Mode::Full) return;
        const auto t = Clock::now();
        static const auto ranked = load_ranked();
        turn_ = std::make_unique<Turn>();
        turn_->mode = m;
        turn_->ids = select(ids, ranked, limit());
        turn_->scores.resize(turn_->ids.size());
        if (m == Mode::Audit) turn_->full.resize(kVocab);
        turn_->select_ms = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        active = turn_.get();
    }
    ~Scope() { active = nullptr; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

    void finish() {
        if (!turn_) return;
        auto& t = *turn_;
        if (t.buffer) {
            const auto time = Clock::now();
            if (t.free_buffer(std::exchange(t.buffer, nullptr)))
                throw std::runtime_error("weak head buffer release failed");
            t.free_ms = std::chrono::duration<double, std::milli>(Clock::now() - time).count();
        }
        std::fprintf(stderr, "WEAK_HEAD rows=%zu bytes=%zu heads=%d audit=%d winner_in=%d top2_in=%d margin_flip=%d "
                             "nonfinite=%d canonical_in=%d rejects=%d select_ms=%.3f pack_ms=%.3f head_ms=%.3f free_ms=%.3f\n",
                     t.ids.size(), t.bytes, t.heads, t.mode == Mode::Audit, t.winner_in, t.top2_in, t.margin_flip,
                     t.nonfinite, t.canonical_in, t.rejects, t.select_ms, t.pack_ms, t.head_ms, t.free_ms);
    }

private:
    std::unique_ptr<Turn> turn_;
};

inline spec_fast::Proposal proposal(const float* full, int width, float threshold) {
    if (!active) return spec_fast::top2(full, width);
    auto& t = *active;
    auto compact = top2(t.scores.data(), int(t.ids.size())).pick;
    if (compact.token >= 0) compact.token = t.ids[compact.token];
    if (t.mode != Mode::Audit) return compact;

    const auto whole = top2(t.full.data(), width);
    for (size_t j = 0; j < t.ids.size(); ++j)
        if (std::bit_cast<uint32_t>(t.full[t.ids[j]]) != std::bit_cast<uint32_t>(t.scores[j]))
            throw std::logic_error("weak head bit mismatch on an included Q5_K row");
    if (whole.pick.token < 0 || compact.token < 0) {
        ++t.nonfinite;
        return {-1, -1.f};
    }
    const bool winner = t.has(whole.pick.token), pair = winner && t.has(whole.second);
    t.winner_in += winner;
    t.top2_in += pair;
    t.margin_flip += (compact.margin >= threshold) != (whole.pick.margin >= threshold);
    if ((winner && compact.token != whole.pick.token) || (pair && compact.margin != whole.pick.margin))
        throw std::logic_error("weak head top-two mismatch on covered IDs");
    return compact;
}

inline void canonical(int32_t token, int32_t offered = -1) {
    if (!active) return;
    active->canonical_in += active->has(token);
    active->rejects += offered >= 0 && token != offered;
}

}  // namespace strata::poly::weak_head
