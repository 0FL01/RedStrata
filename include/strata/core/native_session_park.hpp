#pragma once

#include "strata/core/conversation_buffer.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_nextn.hpp"
#include "strata/core/session.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace strata::core {

/// Per-QSA-layer segmented host backup of page-aligned K/V prefix and `idx_pooled` rows.
struct NativeParkedKvLayer {
    ConversationBuffer k;
    ConversationBuffer v;
    ConversationBuffer k_scale;
    ConversationBuffer v_scale;
    ConversationBuffer pooled;

    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

/// One parked native-MTP session (either GPU-tail-resident with monotonic COW prefix backup, or full-RAM).
struct NativeParkedSlot {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    bool cvec = false;
    bool image_request = false;

    ConversationCheckpoint live_ckpt;
    std::vector<uint8_t> live_draft;

    // Optional `--native-turn-cache` rewind checkpoint belonging to this session (e.g. before stripped thinking).
    ConversationCheckpoint turn_ckpt;
    std::vector<uint8_t> turn_draft;
    bool turn_image = false;

    // Page-aligned K/V extent and independent pooled-row extent backed up in `kv` (for all owned trunk QSA + NextN).
    bool has_gpu_tail = false;
    int64_t aligned_live_cells = 0;   // round_up(ids.size(), page_size)
    int64_t total_pool_rows = 0;      // ids.size() / idx_block + 1
    int64_t backed_kv_cells = 0;      // monotonic high-water multiple of page_size
    int64_t backed_pool_rows = 0;     // monotonic high-water pooled rows
    std::vector<NativeParkedKvLayer> kv;

    uint64_t used = 0;

    int64_t live_len() const { return (int64_t) ids.size(); }
    size_t bytes() const;
};

struct NativeParkMatch {
    bool found = false;
    bool is_tail = false;
    bool from_turn = false;
    size_t ram_index = 0;
    int64_t resume = 0;
};

struct NativeParkConfig {
    uint64_t budget_bytes = 0;            // 0 = disabled
    uint64_t min_free_bytes = 2560ull << 20;
    uint64_t registered_file_bytes = 0;   // HIP-registered file-backed GGUF pages excluded from safe MemAvailable
    int64_t min_park_tokens = 512;
    size_t max_ram_slots = 4;
    bool trace = false;
};

/// Bounded in-memory native-MTP session parker.
///
/// Preserves a hot primary session across unrelated auxiliary requests (title, summary, short chats) by keeping
/// its untouched GPU K/V + `idx_pooled` + derived `q8_proxy` tail in place while monotonically backing up only
/// the overwritten prefix `[0, backed)` into host RAM on demand. Smaller secondary sessions that fit within the
/// host RAM budget are held in full-RAM LRU slots so multi-session switching also avoids cold re-prefill.
class NativeParkCache {
public:
    void configure(const NativeParkConfig& cfg) { cfg_ = cfg; }
    bool enabled() const { return cfg_.budget_bytes > 0; }
    bool has_tail() const { return tail_.has_value(); }
    bool lazy_zero_active() const { return lazy_zero_active_; }
    size_t slot_count() const { return (tail_.has_value() ? 1u : 0u) + ram_.size(); }
    size_t bytes() const;

    /// Drop all parked sessions and clear lazy-zero tracking (e.g. on #879 nan_flush or disk RESTORE).
    void clear();

    /// Park the outgoing live sealed session before an unrelated request starts.
    /// Caller must have already called `ver.wait_commit()` and synchronized the device.
    /// If `tail_` is empty, the outgoing session becomes the GPU-tail owner (zero K/V copy upfront).
    /// If `tail_` is already owned by an earlier session (A->B->C), `tail_` stays intact and the outgoing
    /// session B is saved as a full-RAM slot if it fits in budget (never D2H-copying A from B's GPU state).
    bool park_live(const std::vector<int32_t>& live_ids,
                   const std::vector<ConversationImageKey>& live_imgs,
                   bool cvec,
                   bool live_image_request,
                   ConversationCheckpoint* native_turn,
                   std::vector<uint8_t>* native_turn_draft,
                   bool native_turn_image,
                   const SessionState& ss,
                   const ModelGeometry& g,
                   const NativeNextn& nextn,
                   std::string& err);

    /// Begin a fresh `resume == 0` request while preserving `tail_`'s untouched GPU suffix.
    /// Resets per-request zeroing watermarks to 0 (independent of `tail_->backed_*`).
    void begin_lazy_zero();

    /// Fast-path host-only check: true iff `reserve_gpu_prefix(end_cell, ...)` would perform GPU backup or zeroing.
    bool needs_reserve(int64_t end_cell,
                       const SessionState& ss,
                       const QsaState* draft,
                       bool zero_for_active = true) const;

    /// Ensure `[0, align_up(end_cell, 4))` K/V pages and `[0, end_cell / 4 + 2)` `idx_pooled` rows are:
    ///   1. Backed up from `tail_` into host RAM (if not already backed up; drops `tail_` cleanly if over budget).
    ///   2. Zeroed on GPU (if `lazy_zero_active_` and not yet zeroed for the current request).
    /// Fast-path no-op (zero sync, zero GPU work) when the requested extent is already covered.
    bool reserve_gpu_prefix(int64_t end_cell,
                            SessionState& ss,
                            const ModelGeometry& g,
                            const QsaState* draft,
                            void* stream,
                            std::string& err,
                            bool zero_for_active = true);

    /// Find the longest parked prefix (live or optional turn rewind) matching `ids[0..n-1)`.
    NativeParkMatch find_match(const std::vector<int64_t>& ids,
                               const std::vector<ConversationImageKey>& req_imgs,
                               bool want_cvec,
                               bool gguf_gpu_roles,
                               bool image_request,
                               bool allow_turn_rewind) const;

    /// Unpark the matched slot onto GPU (restoring K/V prefix, rebuilding dirty completed Q8 proxy blocks < C/4,
    /// restoring trunk recurrent state + open row, and restoring NextN sealed state + open row).
    /// Optionally parks the outgoing live session into a RAM slot (or tail slot) before overwriting GPU state.
    /// Caller must have already called `ver.wait_commit()` and synchronized the device.
    bool unpark_match(const NativeParkMatch& match,
                      bool outgoing_live_ok,
                      const std::vector<int32_t>& outgoing_ids,
                      const std::vector<ConversationImageKey>& outgoing_imgs,
                      bool outgoing_cvec,
                      bool outgoing_image_request,
                      ConversationCheckpoint* outgoing_turn,
                      std::vector<uint8_t>* outgoing_turn_draft,
                      bool outgoing_turn_image,
                      SessionState& ss,
                      const ModelGeometry& g,
                      NativeNextn& nextn,
                      void* stream,
                      std::vector<int32_t>& live_ids_out,
                      std::vector<ConversationImageKey>& live_imgs_out,
                      bool& live_cvec_out,
                      bool& live_image_request_out,
                      ConversationCheckpoint& native_turn_out,
                      std::vector<uint8_t>& native_turn_draft_out,
                      bool& native_turn_image_out,
                      std::string& err);

private:
    bool supported_states(const SessionState& ss, const QsaState* draft) const;
    bool admit_delta(size_t extra_bytes, bool allow_evict_ram, bool preserve_recycled = false);
    bool evict_one_ram();
    bool copy_kv_delta_d2h(NativeParkedSlot& slot,
                           int64_t want_cells,
                           int64_t want_pool_rows,
                           const SessionState& ss,
                           const ModelGeometry& g,
                           const QsaState* draft,
                           std::string& err);
    bool save_full_ram_slot(const std::vector<int32_t>& live_ids,
                            const std::vector<ConversationImageKey>& live_imgs,
                            bool cvec,
                            bool live_image_request,
                            ConversationCheckpoint* native_turn,
                            std::vector<uint8_t>* native_turn_draft,
                            bool native_turn_image,
                            const SessionState& ss,
                            const ModelGeometry& g,
                            const NativeNextn& nextn,
                            std::string& err);
    bool restore_slot_to_gpu(NativeParkedSlot& slot,
                             bool from_turn,
                             SessionState& ss,
                             const ModelGeometry& g,
                             NativeNextn& nextn,
                             std::string& err);

    NativeParkConfig cfg_;
    std::optional<NativeParkedSlot> tail_;
    std::vector<NativeParkedSlot> ram_;
    // At most one pre-faulted 66 MiB ConversationCheckpoint buffer recycled across park/unpark cycles so repeat
    // parking avoids fresh minor page faults (~65 ms -> ~11 ms). Counted in bytes() and dropped first on pressure.
    std::optional<ConversationCheckpoint> recycled_ckpt_;
    uint64_t clock_ = 0;
    size_t inflight_bytes_ = 0;

    bool lazy_zero_active_ = false;
    int64_t aux_zeroed_cells_ = 0;
    int64_t aux_zeroed_pool_rows_ = 0;
};

} // namespace strata::core
