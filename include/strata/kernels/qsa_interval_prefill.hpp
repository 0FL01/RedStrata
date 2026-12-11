#pragma once
#include "strata/kernels/qsa_select.hpp"
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

inline bool qsa_interval_prefill_requested(bool mixed, bool dense_wmma, bool mapped_roles) {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_PHOENIX_QSA_INTERVAL_RESCORE");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled && mixed && dense_wmma && mapped_roles && qsa_phoenix_q8_bound_requested();
}

// Private mapped direct-Q4_0 prefill entry. The stock entry remains available
// and cannot initiate interval pruning. Normal decline/fallback semantics apply.
bool qsa_select_phoenix_q8_bound_batch_mapped_interval(const float* pooled, const int8_t* q8_data, const void* q8_meta,
        void* q8_scratch, const float* dead, const float* q_idx, const int32_t* steps,
        int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, float* scores,
        int64_t scores_rows, int32_t* ids, void* stream, int64_t active_blocks);

}  // namespace strata::kernels
