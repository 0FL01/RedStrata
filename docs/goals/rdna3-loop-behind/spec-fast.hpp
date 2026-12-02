#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace strata::poly::spec_fast {

enum class Phase { Idle, Proposal, Resume, Verify };
struct Anchor {
    Phase phase = Phase::Idle;
    int64_t pos = -1;
    int32_t token = -1;
    bool saved = false;
    bool finished = false;
    int rows = 2;
};
inline thread_local Anchor anchor;

struct PaidRound {
    PaidRound(int64_t pos, int32_t token) {
        if (anchor.phase != Phase::Idle) throw std::logic_error("nested spec-fast round");
        anchor = {Phase::Proposal, pos, token};
    }
    ~PaidRound() { anchor = {}; }
    PaidRound(const PaidRound&) = delete;
    PaidRound& operator=(const PaidRound&) = delete;

    void resume_or_verify(Phase phase) const {
        if (!anchor.saved || anchor.finished || anchor.phase != Phase::Proposal ||
            (phase != Phase::Resume && phase != Phase::Verify))
            throw std::logic_error("missing spec-fast anchor");
        anchor.phase = phase;
    }
    void committed() const {
        if (!anchor.finished) throw std::logic_error("spec-fast did not finish the saved anchor");
        anchor = {};
    }
};

enum class Mode { Stock, All, Tool };
inline Mode mode() {
    const char* value = std::getenv("SPEC_FAST_MODE");
    const std::string_view text(value ? value : "stock");
    if (text == "stock") return Mode::Stock;
    if (text == "all") return Mode::All;
    if (text == "tool") return Mode::Tool;
    throw std::invalid_argument("SPEC_FAST_MODE expects stock, all or tool");
}

inline float threshold() {
    const char* value = std::getenv("SPEC_FAST_MARGIN");
    if (!value) return 3.f;
    char* end = nullptr;
    const float result = std::strtof(value, &end);
    if (end == value || *end || !std::isfinite(result) || result < 0.f)
        throw std::invalid_argument("SPEC_FAST_MARGIN expects a nonnegative finite logit margin");
    return result;
}

struct Proposal { int32_t token; float margin; };
inline Proposal top2(const float* logits, int n) {
    float best = -std::numeric_limits<float>::infinity(), second = best;
    int32_t token = -1;
    for (int32_t i = 0; i < n; ++i) {
        const float value = logits[i];
        if (!std::isfinite(value)) return {-1, -1.f};
        if (value > best) {
            second = best;
            best = value;
            token = i;
        } else if (value > second) second = value;
    }
    return {token, best - second};
}

// Official Inkling-2-Mini tokens. Enter only after a committed invoke marker.
// Any other control token (including end_message or EOS) closes the span.
inline bool tool_span(bool inside, int32_t token) {
    if (token == 200049 || token == 200057) return true;
    return inside && token < 199998;
}

}  // namespace strata::poly::spec_fast
