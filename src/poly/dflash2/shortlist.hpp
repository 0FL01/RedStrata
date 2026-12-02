#pragma once

#include "runtime.hpp"

#include <span>
#include <vector>

namespace dflash2 {

inline constexpr int shortlist_proposals = 3, shortlist_cap = 1316;
inline constexpr int q8_1_block_bytes = 36, q5_k_block_bytes = 176;
inline constexpr int shortlist_q8_bytes = shortlist_proposals * (hidden / 32) * q8_1_block_bytes;
inline constexpr int shortlist_weight_row_bytes = (hidden / 256) * q5_k_block_bytes;
using ShortlistTop = std::array<Candidate, shortlist_proposals * top_k>;
static_assert(sizeof(ShortlistTop) == 384);

// Request-local archive. Pending logits are borrowed from the synchronized target logit buffers;
// flush before another target evaluation writes them. No shortlist state is serialized.
class Shortlist {
public:
    explicit Shortlist(const std::vector<int32_t>& history) : history_(history) {}
    void note(const float* committed_logits);
    void flush();
    std::span<const int32_t> gather();
    int calls = 0;

private:
    static constexpr int depth = 8, rank = 128;
    static_assert(depth * rank < shortlist_cap);
    struct Rank {
        int size = 0;
        std::array<Candidate, rank> candidates;
    };
    const std::vector<int32_t>& history_;
    std::array<const float*, block> pending_;
    int pending_size_ = 0;
    std::array<Rank, depth> archive_;
    int next_ = 0, size_ = 0;
    std::array<int32_t, shortlist_cap> ids_;
};

bool cpu_shortlist_supported();
// Only called with the supported ISA, validated raw Q5_K weights and the GPU's contiguous Q8_1 rows.
bool shortlist_top(const uint8_t* weights, std::span<const uint8_t, shortlist_q8_bytes> input,
                   std::span<const int32_t> ids, ShortlistTop& top, strata::poly::Workers* workers, int jobs);

} // namespace dflash2
