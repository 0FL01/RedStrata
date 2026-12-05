#pragma once

#include "strata/core/geometry.hpp"

#include <utility>

namespace strata::core {

inline constexpr int kGdnSavedWidth = 2, kGdnSavedLayers = 30, kGdnSavedRows = 128;
inline constexpr int kGdnSavedKH = 16, kGdnSavedVH = 32;
inline constexpr int kGdnSavedValue = kGdnSavedVH * kGdnSavedRows;
inline constexpr int kGdnSavedChannels = (2 * kGdnSavedKH + kGdnSavedVH) * kGdnSavedRows;

inline bool gdn_saved_w2_shape(const ModelGeometry& g, int max_t, int64_t lo, int64_t hi,
                               int64_t ord0, int64_t allocated) {
    return max_t == kGdnSavedWidth && g.family == ModelFamily::Qwen4Exp && g.n_mtp_layers == 1 &&
           g.n_embd == 2048 && g.n_layers == 40 && g.qsa_interval == 4 &&
           g.ssm_state_size == kGdnSavedRows && g.ssm_d_conv == 4 &&
           g.ssm_k_heads == kGdnSavedKH && g.ssm_v_heads == kGdnSavedVH &&
           g.ssm_value_dim == kGdnSavedValue && g.ssm_conv_channels == kGdnSavedChannels &&
           lo == 0 && hi == g.n_layers && ord0 == 0 && allocated == kGdnSavedLayers;
}

// Host-side record for a successful regular run(). One commit may consume
// its saved terms; a subsequent window or a caller's state fence discards it.
struct GdnSavedWindow {
    void invalidate() { state_ = nullptr; }
    void complete(const float* state, int64_t pos) { state_ = state; pos_ = pos; }
    bool take(const float* state, int64_t pos, int width, int keep) {
        const auto* completed = std::exchange(state_, nullptr);
        return completed && completed == state && pos == pos_ && width == kGdnSavedWidth && 1 <= keep && keep <= width;
    }

private:
    const float* state_ = nullptr;
    int64_t pos_ = 0;
};

}  // namespace strata::core
