#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

struct ModelGeometry;
struct QsaState;
class NativeHead;
class WeightTable;

/// Single-sequence, W2 drafter for the original qwen4exp NextN block. Independent of Flash-Next runtime packs.
/// Each append consumes a known input, with the previous target residual. A rejected candidate is never appended.
class NativeNextn {
public:
#if defined(STRATA_NATIVE_NEXTN)
    static constexpr bool available = true;
    NativeNextn();
    ~NativeNextn();

    bool load(const std::vector<std::string>& shards, const ModelGeometry& geometry, const WeightTable& trunk,
              const NativeHead& head, const QsaState& trunk_qsa, std::string& err,
              const std::string& draft_vocab = {});
    bool reset(std::string& err);
    /// Zeroes only recurrent NextN state (tail, dead, block_pos, previous) without wiping K/V or idx_pooled.
    bool reset_recurrent(std::string& err);
    /// Begin a ranked-draft request from its complete prompt, including any reused or restored prefix.
    void set_draft_context(const std::vector<int64_t>& tokens);
    /// Append the known token at `pos`. Non-null `proposal` requests the full layer and a greedy output.
    /// A nonfinite draft head returns -1, with the anchor already appended and still requiring seal().
    /// A projected image row replaces the token embedding, but not the token's cell index.
    bool append(int32_t token, int64_t pos, int32_t* proposal, std::string& err, const float* image_row = nullptr);
    /// Keep a private copy before the caller overwrites the preceding target row. Required after every append.
    bool seal(const float* target_residual, std::string& err);
    /// Append and seal a prompt chunk. Each row consumes the preceding target residual; images (if present)
    /// and target rows are borrowed only until this call returns. `images` is local to this chunk.
    bool append_prompt(const int64_t* tokens, const float* target_rows, const float* const* images,
                       int64_t count, int64_t pos, std::string& err);
    /// The prompt path's batched append (Prefill::nextn_prompt) borrows the block's weights, indexed K/V and
    /// preceding target residual from prompt_begin(pos, count) until prompt_end(pos + count, stream). prompt_begin
    /// requires a sealed frontier at `pos` and leaves the drafter's stream idle; until prompt_end the frontier is
    /// unsealed. prompt_end synchronizes `stream`, the producer of the appended rows.
    struct PromptView {
        const WeightTable* table = nullptr;
        int64_t layer = 0;
        QsaState* state = nullptr;
        float* previous = nullptr;
    };
    bool prompt_begin(int64_t pos, int64_t count, PromptView& view, std::string& err);
    bool prompt_end(int64_t frontier, void* stream, std::string& err);
    /// True only at a committed frontier with both indexed K/V and the preceding target residual available.
    bool sealed_at(int64_t cells) const;
    /// Read-only pointers for the sealed-state witness. Usable only while sealed_at(cells) is true.
    const QsaState* kv_state() const;
    const float* previous_residual() const;
    /// Disk state outside the paged K/V and pooled rows: tail, dead key, cursor and pending target residual.
    size_t snapshot_state_bytes() const;
    bool snapshot_state_save(int64_t cells, std::vector<uint8_t>& out, std::string& err) const;
    bool snapshot_state_restore(int64_t cells, const std::vector<uint8_t>& input, std::string& err);
    /// Restore running state at an earlier frontier whose K/V and completed pools are still resident.
    bool rewind(int64_t cells, const std::vector<uint8_t>& input, std::string& err);
    /// Restore running state and open pooled row (`idx_pooled[cells/idx_block] = idx_dead`) from any prior frontier.
    bool restore_sealed_state(int64_t cells, const std::vector<uint8_t>& input, std::string& err);
    uint64_t bytes() const;
    /// Full digest of the NextN tensor views used by load(), for disk session identity.
    uint64_t weights_fingerprint() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
#else
    static constexpr bool available = false;
    bool load(const std::vector<std::string>&, const ModelGeometry&, const WeightTable&, const NativeHead&,
              const QsaState&, std::string&, const std::string& = {}) { return false; }
    bool reset(std::string&) { return false; }
    bool reset_recurrent(std::string&) { return false; }
    void set_draft_context(const std::vector<int64_t>&) {}
    bool append(int32_t, int64_t, int32_t*, std::string&, const float* = nullptr) { return false; }
    bool seal(const float*, std::string&) { return false; }
    bool append_prompt(const int64_t*, const float*, const float* const*, int64_t, int64_t, std::string&) { return false; }
    struct PromptView {
        const WeightTable* table = nullptr;
        int64_t layer = 0;
        QsaState* state = nullptr;
        float* previous = nullptr;
    };
    bool prompt_begin(int64_t, int64_t, PromptView&, std::string&) { return false; }
    bool prompt_end(int64_t, void*, std::string&) { return false; }
    bool sealed_at(int64_t) const { return false; }
    const QsaState* kv_state() const { return nullptr; }
    const float* previous_residual() const { return nullptr; }
    size_t snapshot_state_bytes() const { return 0; }
    bool snapshot_state_save(int64_t, std::vector<uint8_t>&, std::string&) const { return false; }
    bool snapshot_state_restore(int64_t, const std::vector<uint8_t>&, std::string&) { return false; }
    bool rewind(int64_t, const std::vector<uint8_t>&, std::string&) { return false; }
    bool restore_sealed_state(int64_t, const std::vector<uint8_t>&, std::string&) { return false; }
    uint64_t bytes() const { return 0; }
#endif
};

} // namespace strata::core
