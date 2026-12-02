#pragma once

#include "spec-fast.hpp"

#include <exception>

namespace strata::poly {
class Engine;

namespace profile_qual {

enum class Mode { Off, Matched, All, Tool };

inline Mode mode() {
    static const Mode selected = [] {
        const char* value = std::getenv("PROFILE_QUAL_MODE");
        const std::string_view text(value ? value : "off");
        if (text == "off") return Mode::Off;
        if (text == "matched") return Mode::Matched;
        if (text == "all") return Mode::All;
        if (text == "tool") return Mode::Tool;
        throw std::invalid_argument("PROFILE_QUAL_MODE expects off, matched, all or tool");
    }();
    return selected;
}

inline bool extend() {
    const char* value = std::getenv("PROFILE_QUAL_EXTEND");
    return value && std::string_view(value) == "1";
}

inline int kv_floor() {
    static const int rows = [] {
        const char* value = std::getenv("PROFILE_QUAL_KV_FLOOR");
        const std::string_view text(value ? value : "0");
        if (text == "0") return 0;
        if (text == "8192") return 8192;
        throw std::invalid_argument("PROFILE_QUAL_KV_FLOOR expects 0 or 8192");
    }();
    return rows;
}

// The native single-engine GEN dispatch and placement mutations share this thread.
// The target is bound only when Inkling chooses the private allocation at load.
inline thread_local bool request_w4 = false;
inline thread_local const Engine* target = nullptr;
inline thread_local bool failed_round = false;
struct Declines { int geometry = 0, backing = 0, experts = 0; };
inline thread_local Declines declines;

inline bool allocated(const Engine* engine) { return target == engine; }

inline spec_fast::Mode policy(const Engine* engine) {
    if (!allocated(engine)) return spec_fast::Mode::Stock;
    if (mode() == Mode::All) return spec_fast::Mode::All;
    if (mode() == Mode::Tool) return spec_fast::Mode::Tool;
    return spec_fast::Mode::Stock;
}

// A thrown device operation after paying the prefix may leave shifted scratch
// views or a partially written state. Never publish or reuse that worker.
class RoundGuard {
public:
    ~RoundGuard() { if (std::uncaught_exceptions() > exceptions_) failed_round = true; }
private:
    const int exceptions_ = std::uncaught_exceptions();
};

}  // namespace profile_qual
}  // namespace strata::poly
