#pragma once

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <deque>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace suffix_pilot {

enum class Mode { off, bare, w1, price, local, consensus, adaptive };

struct Config {
    Mode mode = Mode::off;
    int width = 1;
    std::vector<int32_t> reference;
};

inline const Config& config() {
    static const Config cfg = [] {
        Config c;
        const char* raw = std::getenv("POLY_P2_MODE");
        if (!raw) return c;
        const std::string_view mode(raw);
        if (mode == "bare" || mode == "w1") {
            c.mode = mode == "bare" ? Mode::bare : Mode::w1;
            return c;
        }
        if (mode == "adaptive") {
            c.mode = Mode::adaptive;
            c.width = 4;
            return c;
        }
        if (mode.empty() || mode.back() < '2' || mode.back() > '4')
            throw std::invalid_argument("P2 expected bare, w1, price[234], local[234] or consensus[234]");
        c.width = mode.back() - '0';
        const auto source = mode.substr(0, mode.size() - 1);
        if (source == "local") c.mode = Mode::local;
        else if (source == "consensus") c.mode = Mode::consensus;
        else if (source == "price") {
            c.mode = Mode::price;
            const char* path = std::getenv("POLY_P2_REFERENCE");
            if (!path) throw std::invalid_argument("P2 price needs POLY_P2_REFERENCE");
            std::ifstream in(path);
            for (int32_t token; in >> token;) c.reference.push_back(token);
            if (!in.eof() || c.reference.size() < 5)
                throw std::invalid_argument("P2 invalid reference IDs");
        } else throw std::invalid_argument("P2 invalid source");
        return c;
    }();
    return cfg;
}

// Set after prompt evaluation. Both timed paths witness the same first-decode placement.
inline thread_local bool placement_pending = false;

class Completed {
public:
    void add(const std::vector<int32_t>& history, size_t start) {
        constexpr size_t max_response = 1024, max_responses = 32;
        if (history.size() - start < 7 || history.size() - start > max_response) return;
        std::vector<int32_t> answer(history.begin() + start, history.end());
        if (std::find(answers_.begin(), answers_.end(), answer) != answers_.end()) return;
        if (answers_.size() == max_responses) answers_.pop_front();
        answers_.push_back(std::move(answer));
    }

    // Each distinct completed answer has at most one vote at its longest match.
    // Ambiguous occurrences in that answer abstain; tied overall votes abstain.
    bool propose(const std::vector<int32_t>& history, size_t start, int k, int32_t* out,
                 double minimum_expected = 0.) const {
        constexpr size_t min_match = 6, max_match = 32;
        if (history.size() - start < min_match || answers_.size() < 2) return false;
        using Continuation = std::array<int32_t, 3>;
        std::map<Continuation, int> votes;
        const size_t limit = std::min(max_match, history.size() - start);
        for (const auto& answer : answers_) {
            size_t best = 0;
            bool ambiguous = false;
            Continuation choice{};
            for (size_t end = min_match; end + k <= answer.size(); ++end) {
                if (!std::equal(answer.begin() + end - min_match, answer.begin() + end,
                                history.end() - min_match)) continue;
                size_t len = min_match;
                while (len < limit && len < end && answer[end - len - 1] == history[history.size() - len - 1]) ++len;
                if (len < best) continue;
                Continuation next{};
                std::copy_n(answer.begin() + end, k, next.begin());
                if (len > best) {
                    best = len;
                    choice = next;
                    ambiguous = false;
                } else if (next != choice) ambiguous = true;
            }
            if (best && !ambiguous) ++votes[choice];
        }
        int best = 1, total = 0;
        bool unique = false;
        for (const auto& [tokens, count] : votes) {
            total += count;
            if (count > best) {
                best = count;
                unique = true;
                std::copy_n(tokens.begin(), k, out);
            } else if (count == best) unique = false;
        }
        return unique && k * ((best + 1.) / (total + 2.)) >= minimum_expected;
    }

    int choose(const std::vector<int32_t>& history, size_t start, int most, int32_t* out) const {
        // 64K matched-allocation break-even prices plus margin. This is a fixed diagnostic
        // rule, not a calibrated probability for a different client or context.
        constexpr double minimum[] = {0., .51, 1.01, 1.37};
        for (int k = std::min(most, 4) - 1; k >= 1; --k)
            if (propose(history, start, k, out, minimum[k])) return k + 1;
        return 1;
    }

private:
    std::deque<std::vector<int32_t>> answers_;
};

struct Metrics {
    struct Width {
        int calls = 0, committed = 0, incomplete = 0, replay = 0;
        double verify_ms = 0., round_ms = 0.;
    };
    std::array<Width, 5> rows{};
    int eligible = 0, denied = 0, missed = 0;
    double proposal_ms = 0.;

    void add(int width, int committed, bool replay, double verify_ms, double round_ms) {
        auto& w = rows[width];
        ++w.calls;
        w.committed += committed;
        w.incomplete += committed < width;
        w.replay += replay;
        w.verify_ms += verify_ms;
        w.round_ms += round_ms;
    }

    void print() const {
        for (int w = 1; w <= 4; ++w) {
            const auto& r = rows[w];
            std::fprintf(stderr, "P2 width=%d calls=%d committed=%d incomplete=%d replay=%d verify_ms=%.3f round_ms=%.3f\n",
                         w, r.calls, r.committed, r.incomplete, r.replay, r.verify_ms, r.round_ms);
        }
        std::fprintf(stderr, "P2 admission eligible=%d denied=%d missed=%d proposal_ms=%.3f\n",
                     eligible, denied, missed, proposal_ms);
    }
};

}  // namespace suffix_pilot
