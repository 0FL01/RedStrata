#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Metadata computed once on the GPU when building the certified Q3_LM64 or Q4_LM64 proxy for a Q6_K LM head
/// (n_in == 2048). `valid` is true only when every Q6_K superblock scale across all `n_out` rows is finite.
struct LmHeadScreenMeta {
    float max_row_l1 = 0.0f;   ///< Outward-rounded upper bound on max_v max(||w_v||_1, ||wp_v||_1).
    bool valid = false;
    bool top20 = false;  ///< Q4 table; scatter exact scores for sampling rather than just returning the maxima.
};

/// True when the current GPU device should enable the certified Q3_LM64 W2 target LM head screening path.
/// Qualified default-on on gfx1103 (RDNA3 Wave32) unless STRATA_LM_HEAD_SCREEN=0; opt-in on other RDNA3 parts
/// with STRATA_LM_HEAD_SCREEN=1.
bool lm_head_screen_wanted();

/// Additional opt-in Q4_LM64 table on qualified Phoenix devices only.
bool lm_head_top20_wanted();

/// Q3: 848 bytes/row. Q4: 1104 bytes/row. Both require 16-byte alignment.
uint64_t lm_head_screen_proxy_bytes(int n_out, bool top20 = false);

/// Bytes required for the per-Verifier device scratch buffer (state + candidate index array).
uint64_t lm_head_screen_scratch_bytes();

/// Build the selected proxy table directly on the GPU from device Q6_K weights (`n_in == 2048`).
/// Synchronizes `stream` before returning so `meta` is populated on the host.
bool lm_head_screen_build(const void* q6k_weights, void* proxy_out, LmHeadScreenMeta& meta,
                          int n_in, int n_out, void* stream, bool top20 = false);

/// Certified W2 (2-column) greedy target LM head screening + exact Q6_K rescore + exact argmax (+ optional
/// nonfinite row flags).
/// - `q6k_weights`: device Q6_K output.weight (`n_out` x `n_in`, `n_in == 2048`)
/// - `proxy`: device proxy built by `lm_head_screen_build`
/// - `x_q8_1`: 2 columns of Q8_1 activations (`2 * (n_in / 32)` blocks)
/// - `ub_scratch`: caller's existing `head_logits_` buffer (`>= 2 * n_out * sizeof(float)` bytes, reused as
///   interleaved FP16 upper-bound pairs — 993 KB for 248,320 rows)
///   With meta.top20, returns [2,n_out] float scores at original IDs, -inf for excluded rows.
///   Only valid for unmodified top-k (1..20), not a full-logit output. Cutoff ties are retained.
/// - `screen_scratch`: `lm_head_screen_scratch_bytes()` device buffer
/// - `d_tokens`: device token buffer (`d_tokens[1]` is the W2 draft token used to seed row 0's exact lower bound)
/// - `out_ids`: device output `[2]` receiving bit-exact greedy argmax IDs (smallest ID on ties, 0 if none > -inf)
/// - `nf_flags`: optional device nonfinite flags (`2 * kNonfiniteBlocks` uint32_t, or nullptr when nan guard is off)
void lm_head_screen_w2(const void* q6k_weights, const void* proxy, const LmHeadScreenMeta& meta,
                       const void* x_q8_1, void* ub_scratch, void* screen_scratch,
                       const int32_t* d_tokens, int n_in, int n_out,
                       int32_t* out_ids, uint32_t* nf_flags, void* stream);

}  // namespace strata::kernels
