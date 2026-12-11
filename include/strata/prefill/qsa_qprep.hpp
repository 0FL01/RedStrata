#pragma once

#include "strata/kernels/mrope.hpp"
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::prefill {

inline constexpr int64_t kQsaQprepMinTokens = 1792;

inline bool qsa_qprep_requested(bool mixed, bool dense_wmma, bool mapped_wmma) {
    if (!mixed || !dense_wmma || !mapped_wmma) return false;
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_PHOENIX_QSA_QPREP");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

struct QsaQprepShape {
    int64_t tokens, pos0, heads, dim, n_rot, qf_stride, q_stride;
    bool fwht;
};
enum class QsaQprepPlan { Fallback, Analytic, AnalyticFwht, Table, TableFwht };
enum class QsaQprepResult { Fallback, Launched };

// The standalone gfx1103 leaf covered unscaled 64-channel RoPE with or without
// the angle table (including analytic fallback), with or without FWHT. Other
// layouts/arithmetic keep the stock chain. A valid M-RoPE position map is OK.
inline QsaQprepPlan qsa_qprep_plan(QsaQprepShape s, const kernels::RopeScaling& rope, kernels::RopeTab table) {
    constexpr int64_t max_i32 = std::numeric_limits<int32_t>::max();
    // Bound the standalone kernel's signed row*512 index before launching.
    if (s.tokens < kQsaQprepMinTokens || s.tokens > (max_i32 + 1) / 8192 ||
        s.pos0 < 0 || s.pos0 > max_i32 - s.tokens + 1 ||
        s.heads != 16 || s.dim != 256 || s.n_rot != 64 || s.qf_stride != 8192 || s.q_stride != 4096 ||
        rope.type != kernels::RopeScalingType::None || rope.freq_base != 1e7) return QsaQprepPlan::Fallback;
    if (!table.cos && !table.sin && table.max_pos == 0)
        return s.fwht ? QsaQprepPlan::AnalyticFwht : QsaQprepPlan::Analytic;
    if (!table.cos || !table.sin || table.max_pos <= 0) return QsaQprepPlan::Fallback;
    return s.fwht ? QsaQprepPlan::TableFwht : QsaQprepPlan::Table;
}

// Only the primary, non-streamed Q4_0 and plain FP16 layouts are in scope.
inline bool qsa_qprep_kv_allowed(int mode, bool int8, bool hybrid, bool q4, bool fwht) {
    return mode == 0 && !int8 && !hybrid && q4 == fwht;
}

// Caller has admitted the qualified device and mapped mixed worker. Fallback
// means no kernel was queued. A failed launch terminates the worker.
QsaQprepResult try_qsa_qprep(const float* qf, float* q, const float* norm, QsaQprepShape shape,
                           const kernels::RopeScaling& rope, void* stream);

} // namespace strata::prefill
