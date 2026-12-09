#include "strata/core/native_session_park.hpp"

#include "strata/core/conversation_memory.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "conversation_copy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;

struct KvSliceGeom {
    int64_t page_size = 4;
    int64_t idx_block = 4;
    size_t k_per_cell = 0;
    size_t v_per_cell = 0;
    size_t k_scale_per_cell = 0;
    size_t v_scale_per_cell = 0;
    size_t pool_per_row = 0;
};

KvSliceGeom slice_geom(const QsaState& st, const ModelGeometry& g) {
    const auto sh = strata::kernels::qsa_real_shapes();
    KvSliceGeom m{};
    m.page_size = sh.page_size;
    m.idx_block = sh.idx_block;
    const size_t nh = (size_t) g.n_head_kv;
    if (st.kv_hybrid) {
        m.k_per_cell = nh * (size_t) g.head_dim;
        m.v_per_cell = nh * (size_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim);
        m.k_scale_per_cell = nh * (size_t) (g.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
        m.v_scale_per_cell = 0;
    } else if (st.kv_q4) {
        const size_t qb = (size_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim);
        m.k_per_cell = nh * qb;
        m.v_per_cell = nh * qb;
    } else if (st.kv_int8) {
        const size_t sb = (size_t) (g.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
        m.k_per_cell = nh * (size_t) g.head_dim;
        m.v_per_cell = nh * (size_t) g.head_dim;
        m.k_scale_per_cell = nh * sb;
        m.v_scale_per_cell = nh * sb;
    } else {
        m.k_per_cell = nh * (size_t) g.head_dim * 2;
        m.v_per_cell = nh * (size_t) g.head_dim * 2;
    }
    m.pool_per_row = (size_t) g.idx_key_dim * sizeof(float);
    return m;
}

std::array<void*, 5> dev_pools(const QsaState& st) {
    if (st.kv_hybrid) return {st.k_q, st.v_q4, st.k_scale, nullptr, st.idx_pooled};
    if (st.kv_q4) return {st.k_q4, st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8) return {st.k_q, st.v_q, st.k_scale, st.v_scale, st.idx_pooled};
    return {st.k_pool, st.v_pool, nullptr, nullptr, st.idx_pooled};
}

int64_t align_up_page(int64_t cells, int64_t page_size) {
    if (cells <= 0) return 0;
    return ((cells + page_size - 1) / page_size) * page_size;
}

bool imgs_match_prefix(const std::vector<ConversationImageKey>& req_imgs,
                       const std::vector<ConversationImageKey>& prefix_imgs,
                       size_t prefix_len) {
    size_t k = 0;
    for (const auto& img : req_imgs) {
        if ((uint64_t) img.start >= prefix_len) break;
        if (k >= prefix_imgs.size() || !(prefix_imgs[k++] == img)) return false;
    }
    return k == prefix_imgs.size();
}

bool matches_prefix(const std::vector<int64_t>& ids,
                    const std::vector<ConversationImageKey>& req_imgs,
                    const std::vector<int32_t>& prefix_ids,
                    const std::vector<ConversationImageKey>& prefix_imgs) {
    if (prefix_ids.empty() || prefix_ids.size() >= ids.size()) return false;
    for (size_t i = 0; i < prefix_ids.size(); ++i)
        if ((int64_t) prefix_ids[i] != ids[i]) return false;
    return imgs_match_prefix(req_imgs, prefix_imgs, prefix_ids.size());
}

bool rebuild_q8_proxy_blocks(const QsaState& st, int64_t n_blocks, std::string& err) {
    if (n_blocks <= 0 || !st.idx_q8_data || !st.idx_q8_meta) return true;
    cudaStream_t ps = nullptr;
    const cudaError_t se = conversation_detail::private_stream(ps);
    if (se != cudaSuccess) {
        err = std::string("native park q8 proxy stream: ") + cudaGetErrorString(se);
        return false;
    }
    try {
        strata::kernels::native_qsa_indexer_rebuild_proxy(st.idx_pooled, st.idx_q8_data, st.idx_q8_meta, n_blocks, ps);
    } catch (const std::exception& ex) {
        err = std::string("native park q8 proxy rebuild: ") + ex.what();
        return false;
    }
    const cudaError_t e = cudaStreamSynchronize(ps);
    if (e != cudaSuccess) {
        err = std::string("native park q8 proxy sync: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

size_t sat_add_size(size_t a, size_t b) {
    return a > SIZE_MAX - b ? SIZE_MAX : a + b;
}

size_t estimate_slot_fixed_growth(const std::optional<ConversationCheckpoint>& recycled,
                                  const ConversationStateSizes& z,
                                  const SessionState& ss,
                                  size_t draft_bytes,
                                  size_t n_ids,
                                  size_t n_imgs) {
    auto vec_growth = [](const std::vector<uint8_t>& v, size_t need) -> size_t {
        return v.capacity() >= need ? 0 : need;
    };
    const size_t n_qsa = (size_t) std::max<int64_t>(0, ss.qsa_alloc);
    const size_t need_gdn = z.gdn;
    const size_t need_ple = ss.ple_hist ? z.ple : 0;
    const size_t need_tails = n_qsa * z.tail;
    const size_t need_dead = n_qsa * z.dead;
    const size_t need_bpos = n_qsa * z.block_pos;
    size_t fresh = 0;
    if (recycled.has_value()) {
        fresh = sat_add_size(fresh, vec_growth(recycled->gdn, need_gdn));
        fresh = sat_add_size(fresh, vec_growth(recycled->ple, need_ple));
        fresh = sat_add_size(fresh, vec_growth(recycled->tails, need_tails));
        fresh = sat_add_size(fresh, vec_growth(recycled->dead, need_dead));
        fresh = sat_add_size(fresh, vec_growth(recycled->block_pos, need_bpos));
    } else {
        fresh = sat_add_size(fresh, need_gdn);
        fresh = sat_add_size(fresh, need_ple);
        fresh = sat_add_size(fresh, need_tails);
        fresh = sat_add_size(fresh, need_dead);
        fresh = sat_add_size(fresh, need_bpos);
    }
    fresh = sat_add_size(fresh, draft_bytes);
    fresh = sat_add_size(fresh, 2 * n_ids * sizeof(int32_t));
    fresh = sat_add_size(fresh, 2 * n_imgs * sizeof(ConversationImageKey));
    fresh = sat_add_size(fresh, (1u << 20));
    return fresh;
}

size_t estimate_kv_growth_peak(const NativeParkedSlot* existing,
                               const SessionState& ss,
                               const ModelGeometry& g,
                               const QsaState* draft,
                               int64_t want_cells,
                               int64_t want_pool_rows) {
    const size_t n_trunk = (size_t) std::max<int64_t>(0, ss.qsa_alloc);
    const size_t n_qsa = n_trunk + (draft ? 1u : 0u);
    if (!n_qsa) return 0;
    size_t extra = (!existing || existing->kv.size() < n_qsa) ? n_qsa * sizeof(NativeParkedKvLayer) : 0;
    const ConversationBuffer empty_buf;
    for (size_t i = 0; i < n_qsa; ++i) {
        const QsaState& st = i < n_trunk ? ss.qsa_states[ss.qsa_ord0 + (int64_t) i] : *draft;
        const KvSliceGeom m = slice_geom(st, g);
        const std::array<size_t, 5> want_sz = {
            (size_t) std::max<int64_t>(0, want_cells) * m.k_per_cell,
            (size_t) std::max<int64_t>(0, want_cells) * m.v_per_cell,
            (size_t) std::max<int64_t>(0, want_cells) * m.k_scale_per_cell,
            (size_t) std::max<int64_t>(0, want_cells) * m.v_scale_per_cell,
            (size_t) std::max<int64_t>(0, want_pool_rows) * m.pool_per_row
        };
        const bool has_layer = existing && i < existing->kv.size();
        const std::array<const ConversationBuffer*, 5> cur = has_layer
            ? std::array<const ConversationBuffer*, 5>{
                  &existing->kv[i].k, &existing->kv[i].v, &existing->kv[i].k_scale,
                  &existing->kv[i].v_scale, &existing->kv[i].pooled}
            : std::array<const ConversationBuffer*, 5>{
                  &empty_buf, &empty_buf, &empty_buf, &empty_buf, &empty_buf};
        for (size_t p = 0; p < 5; ++p) {
            if (!want_sz[p]) continue;
            const size_t peak = cur[p]->allocation_peak(want_sz[p]);
            if (peak == SIZE_MAX) return SIZE_MAX;
            const size_t held = cur[p]->bytes();
            extra = sat_add_size(extra, peak > held ? peak - held : 0);
        }
    }
    return extra;
}

} // namespace

size_t NativeParkedSlot::bytes() const {
    size_t total = ids.capacity() * sizeof(int32_t) +
                   imgs.capacity() * sizeof(ConversationImageKey) +
                   live_ckpt.bytes() + live_draft.capacity() +
                   turn_ckpt.bytes() + turn_draft.capacity();
    for (const auto& l : kv) total += l.bytes();
    return total;
}

size_t NativeParkCache::bytes() const {
    size_t total = inflight_bytes_ +
                   (tail_.has_value() ? tail_->bytes() : 0) +
                   (recycled_ckpt_.has_value() ? recycled_ckpt_->bytes() : 0);
    for (const auto& s : ram_) total += s.bytes();
    return total;
}

void NativeParkCache::clear() {
    tail_.reset();
    ram_.clear();
    recycled_ckpt_.reset();
    lazy_zero_active_ = false;
    aux_zeroed_cells_ = 0;
    aux_zeroed_pool_rows_ = 0;
}

bool NativeParkCache::supported_states(const SessionState& ss, const QsaState* draft) const {
    if (!draft || ss.qsa_alloc <= 0 || !ss.qsa_states) return false;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        const auto& st = ss.qsa_states[ss.qsa_ord0 + j];
        if (st.kv_mode != 0 || st.kv_elastic >= 0) return false;
    }
    return draft->kv_mode == 0 && draft->kv_elastic < 0;
}

bool NativeParkCache::evict_one_ram() {
    if (ram_.empty()) return false;
    auto it = std::min_element(ram_.begin(), ram_.end(),
                               [](const NativeParkedSlot& a, const NativeParkedSlot& b) { return a.used < b.used; });
    if (cfg_.trace) {
        std::fprintf(stderr, "strata native park: evict ram slot len=%lld bytes=%zu\n",
                     (long long) it->live_len(), it->bytes());
    }
    ram_.erase(it);
    return true;
}

bool NativeParkCache::admit_delta(size_t extra_bytes, bool allow_evict_ram, bool preserve_recycled) {
    if (!enabled() || extra_bytes == SIZE_MAX) return false;
    if (!preserve_recycled && recycled_ckpt_.has_value() && sat_add_size(bytes(), extra_bytes) > cfg_.budget_bytes) {
        recycled_ckpt_.reset();
    }
    while (allow_evict_ram && !ram_.empty() && sat_add_size(bytes(), extra_bytes) > cfg_.budget_bytes) {
        evict_one_ram();
    }
    if (sat_add_size(bytes(), extra_bytes) > cfg_.budget_bytes) return false;
    auto check_host = [&]() -> bool {
        const auto mem = sample_host_memory();
        if (!mem) return false;
        // On UMA Linux with HIP-registered file-backed GGUF pages, Linux MemAvailable counts those file pages as
        // reclaimable, but reclaiming them triggers KFD queue suspension. Subtract them conservatively when checking
        // host headroom so parking never triggers a reclaim storm.
        const uint64_t safe_avail = mem->available > cfg_.registered_file_bytes
                                        ? mem->available - cfg_.registered_file_bytes
                                        : 0;
        return conversation_memory_admit(std::optional<uint64_t>(safe_avail), extra_bytes, cfg_.min_free_bytes);
    };
    if (check_host()) return true;
    if (!preserve_recycled && recycled_ckpt_.has_value()) {
        recycled_ckpt_.reset();
        return check_host();
    }
    return false;
}

bool NativeParkCache::copy_kv_delta_d2h(NativeParkedSlot& slot,
                                        int64_t want_cells,
                                        int64_t want_pool_rows,
                                        const SessionState& ss,
                                        const ModelGeometry& g,
                                        const QsaState* draft,
                                        std::string& err) {
    const size_t n_trunk = (size_t) ss.qsa_alloc;
    const size_t n_qsa = n_trunk + (draft ? 1u : 0u);
    if (slot.kv.size() != n_qsa) slot.kv.resize(n_qsa);
    const int64_t old_cells = slot.backed_kv_cells;
    const int64_t old_pool = slot.backed_pool_rows;
    if (want_cells <= old_cells && want_pool_rows <= old_pool) return true;

    for (size_t i = 0; i < n_qsa; ++i) {
        const QsaState& st = i < n_trunk ? ss.qsa_states[ss.qsa_ord0 + (int64_t) i] : *draft;
        const KvSliceGeom m = slice_geom(st, g);
        const auto src = dev_pools(st);
        auto& dst_layer = slot.kv[i];
        const std::array<ConversationBuffer*, 5> dst = {
            &dst_layer.k, &dst_layer.v, &dst_layer.k_scale, &dst_layer.v_scale, &dst_layer.pooled
        };
        const std::array<size_t, 5> old_sz = {
            (size_t) old_cells * m.k_per_cell,
            (size_t) old_cells * m.v_per_cell,
            (size_t) old_cells * m.k_scale_per_cell,
            (size_t) old_cells * m.v_scale_per_cell,
            (size_t) old_pool * m.pool_per_row
        };
        const std::array<size_t, 5> new_sz = {
            (size_t) std::max(old_cells, want_cells) * m.k_per_cell,
            (size_t) std::max(old_cells, want_cells) * m.v_per_cell,
            (size_t) std::max(old_cells, want_cells) * m.k_scale_per_cell,
            (size_t) std::max(old_cells, want_cells) * m.v_scale_per_cell,
            (size_t) std::max(old_pool, want_pool_rows) * m.pool_per_row
        };
        for (size_t p = 0; p < 5; ++p) {
            if (new_sz[p] <= old_sz[p]) continue;
            if (!src[p]) { err = "native park: missing device KV pool"; return false; }
            dst[p]->resize(new_sz[p]);
            const bool ok = dst[p]->visit(old_sz[p], new_sz[p] - old_sz[p], [&](uint8_t* ptr, size_t n, size_t at) {
                const cudaError_t e = conversation_detail::copy_nonblocking(
                    ptr, static_cast<const uint8_t*>(src[p]) + at, n, false);
                if (e != cudaSuccess) {
                    err = std::string("native park D2H copy: ") + cudaGetErrorString(e);
                    return false;
                }
                return true;
            });
            if (!ok) return false;
        }
    }
    slot.backed_kv_cells = std::max(old_cells, want_cells);
    slot.backed_pool_rows = std::max(old_pool, want_pool_rows);
    if (slot.backed_kv_cells >= slot.aligned_live_cells && slot.backed_pool_rows >= slot.total_pool_rows) {
        slot.has_gpu_tail = false;
    }
    return true;
}

bool NativeParkCache::save_full_ram_slot(const std::vector<int32_t>& live_ids,
                                         const std::vector<ConversationImageKey>& live_imgs,
                                         bool cvec,
                                         bool live_image_request,
                                         ConversationCheckpoint* native_turn,
                                         std::vector<uint8_t>* native_turn_draft,
                                         bool native_turn_image,
                                         const SessionState& ss,
                                         const ModelGeometry& g,
                                         const NativeNextn& nextn,
                                         std::string& err) {
    const QsaState* draft = nextn.kv_state();
    if (!enabled() || !supported_states(ss, draft)) return false;
    const int64_t L = (int64_t) live_ids.size();
    if (L < cfg_.min_park_tokens || !nextn.sealed_at(L)) return false;

    const auto sh = strata::kernels::qsa_real_shapes();
    const int64_t aligned_cells = align_up_page(L, sh.page_size);
    const int64_t pool_rows = L / sh.idx_block + 1;
    ConversationStateSizes z{};
    if (!conversation_session_sizes(g, ss, z, err)) return false;
    const size_t net_fixed = estimate_slot_fixed_growth(
        recycled_ckpt_, z, ss, nextn.snapshot_state_bytes(), live_ids.size(), live_imgs.size());
    const size_t kv_bytes = estimate_kv_growth_peak(nullptr, ss, g, draft, aligned_cells, pool_rows);
    const size_t total_need = sat_add_size(net_fixed, kv_bytes);
    err.clear();
    if (!admit_delta(total_need, true, recycled_ckpt_.has_value())) return false;
    while (ram_.size() >= cfg_.max_ram_slots && cfg_.max_ram_slots > 0) evict_one_ram();
    if (cfg_.max_ram_slots == 0) return false;

    const auto t0 = Clock::now();
    NativeParkedSlot slot;
    if (recycled_ckpt_.has_value()) {
        slot.live_ckpt = std::move(*recycled_ckpt_);
        recycled_ckpt_.reset();
    }
    slot.ids = live_ids;
    slot.imgs = live_imgs;
    slot.cvec = cvec;
    slot.image_request = live_image_request;
    slot.live_ckpt.ids = live_ids;
    slot.live_ckpt.imgs = live_imgs;
    if (!conversation_checkpoint_save(slot.live_ckpt, ss, g, err) ||
        !nextn.snapshot_state_save(L, slot.live_draft, err)) {
        return false;
    }
    if (native_turn && !native_turn->ids.empty() && native_turn_draft && !native_turn_draft->empty()) {
        // Turn checkpoint is already allocated in host RAM; charge only the budget, not fresh host memory.
        const size_t turn_need = native_turn->bytes() + native_turn_draft->capacity();
        if (sat_add_size(sat_add_size(bytes(), slot.bytes()), sat_add_size(kv_bytes, turn_need)) <= cfg_.budget_bytes) {
            slot.turn_ckpt = std::move(*native_turn);
            slot.turn_draft = std::move(*native_turn_draft);
            slot.turn_image = native_turn_image;
        }
    }
    slot.has_gpu_tail = false;
    slot.aligned_live_cells = aligned_cells;
    slot.total_pool_rows = pool_rows;
    slot.backed_kv_cells = 0;
    slot.backed_pool_rows = 0;
    if (!copy_kv_delta_d2h(slot, aligned_cells, pool_rows, ss, g, draft, err)) return false;
    slot.used = ++clock_;
    if (cfg_.trace) {
        std::fprintf(stderr, "strata native park: saved ram slot len=%lld bytes=%zu ms=%.2f total_slots=%zu\n",
                     (long long) L, slot.bytes(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                     slot_count() + 1);
    }
    ram_.push_back(std::move(slot));
    return true;
}

bool NativeParkCache::park_live(const std::vector<int32_t>& live_ids,
                                const std::vector<ConversationImageKey>& live_imgs,
                                bool cvec,
                                bool live_image_request,
                                ConversationCheckpoint* native_turn,
                                std::vector<uint8_t>* native_turn_draft,
                                bool native_turn_image,
                                const SessionState& ss,
                                const ModelGeometry& g,
                                const NativeNextn& nextn,
                                std::string& err) {
    const QsaState* draft = nextn.kv_state();
    if (!enabled() || !supported_states(ss, draft)) return false;
    const int64_t L = (int64_t) live_ids.size();
    if (L < cfg_.min_park_tokens || !nextn.sealed_at(L)) return false;

    // A->B->C invariant: if `tail_` already owns the untouched GPU tail for session A, NEVER overwrite `tail_`
    // or D2H-copy A from B's GPU image. Instead keep A in `tail_` and optionally save B into a full-RAM slot.
    err.clear();
    if (tail_.has_value()) {
        std::string ram_err;
        if (!save_full_ram_slot(live_ids, live_imgs, cvec, live_image_request,
                                native_turn, native_turn_draft, native_turn_image,
                                ss, g, nextn, ram_err) && !ram_err.empty()) {
            err = ram_err;
            return false;
        }
        return true;
    }

    ConversationStateSizes z{};
    if (!conversation_session_sizes(g, ss, z, err)) return false;
    const size_t net_fixed = estimate_slot_fixed_growth(
        recycled_ckpt_, z, ss, nextn.snapshot_state_bytes(), live_ids.size(), live_imgs.size());
    if (!admit_delta(net_fixed, true, recycled_ckpt_.has_value())) {
        if (cfg_.trace) {
            std::fprintf(stderr, "strata native park: skip tail park len=%lld (budget/headroom)\n", (long long) L);
        }
        return false;
    }

    const auto t0 = Clock::now();
    const auto sh = strata::kernels::qsa_real_shapes();
    NativeParkedSlot slot;
    if (recycled_ckpt_.has_value()) {
        slot.live_ckpt = std::move(*recycled_ckpt_);
        recycled_ckpt_.reset();
    }
    slot.ids = live_ids;
    slot.imgs = live_imgs;
    slot.cvec = cvec;
    slot.image_request = live_image_request;
    slot.live_ckpt.ids = live_ids;
    slot.live_ckpt.imgs = live_imgs;
    if (!conversation_checkpoint_save(slot.live_ckpt, ss, g, err) ||
        !nextn.snapshot_state_save(L, slot.live_draft, err)) {
        return false;
    }
    if (native_turn && !native_turn->ids.empty() && native_turn_draft && !native_turn_draft->empty()) {
        const size_t turn_need = native_turn->bytes() + native_turn_draft->capacity();
        if (sat_add_size(sat_add_size(bytes(), slot.bytes()), turn_need) <= cfg_.budget_bytes) {
            slot.turn_ckpt = std::move(*native_turn);
            slot.turn_draft = std::move(*native_turn_draft);
            slot.turn_image = native_turn_image;
        }
    }
    slot.has_gpu_tail = true;
    slot.aligned_live_cells = align_up_page(L, sh.page_size);
    slot.total_pool_rows = L / sh.idx_block + 1;
    slot.backed_kv_cells = 0;
    slot.backed_pool_rows = 0;
    slot.used = ++clock_;

    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (cfg_.trace) {
        std::fprintf(stderr, "strata native park: parked tail len=%lld turn=%zu bytes=%zu ms=%.2f\n",
                     (long long) L, slot.turn_ckpt.ids.size(), slot.bytes(), ms);
    }
    tail_ = std::move(slot);
    return true;
}

void NativeParkCache::begin_lazy_zero() {
    lazy_zero_active_ = true;
    aux_zeroed_cells_ = 0;
    aux_zeroed_pool_rows_ = 0;
}

bool NativeParkCache::needs_reserve(int64_t end_cell,
                                    const SessionState& ss,
                                    const QsaState* draft,
                                    bool zero_for_active) const {
    if ((!tail_.has_value() && !lazy_zero_active_) || end_cell <= 0) return false;
    if (!supported_states(ss, draft)) return true;
    const auto sh = strata::kernels::qsa_real_shapes();
    const int64_t need_cells = std::min<int64_t>(ss.max_cells, align_up_page(end_cell, sh.page_size));
    const int64_t max_pool = ss.qsa_states[ss.qsa_ord0].idx_pooled_rows;
    const int64_t need_pool_rows = std::min<int64_t>(max_pool, end_cell / sh.idx_block + 2);
    const bool need_backup = tail_.has_value() && tail_->has_gpu_tail &&
        (std::min(tail_->aligned_live_cells, need_cells) > tail_->backed_kv_cells ||
         std::min(tail_->total_pool_rows, need_pool_rows) > tail_->backed_pool_rows);
    const bool need_zero = zero_for_active && lazy_zero_active_ &&
        (need_cells > aux_zeroed_cells_ || need_pool_rows > aux_zeroed_pool_rows_);
    return need_backup || need_zero;
}

bool NativeParkCache::reserve_gpu_prefix(int64_t end_cell,
                                         SessionState& ss,
                                         const ModelGeometry& g,
                                         const QsaState* draft,
                                         void* stream,
                                         std::string& err,
                                         bool zero_for_active) {
    if (!tail_.has_value() && !lazy_zero_active_) return true;
    if (end_cell <= 0) return true;
    if (!supported_states(ss, draft)) {
        clear();
        return true;
    }
    const auto sh = strata::kernels::qsa_real_shapes();
    const int64_t need_cells = std::min<int64_t>(ss.max_cells, align_up_page(end_cell, sh.page_size));
    const int64_t max_pool = ss.qsa_states[ss.qsa_ord0].idx_pooled_rows;
    const int64_t need_pool_rows = std::min<int64_t>(max_pool, end_cell / sh.idx_block + 2);

    const bool need_backup = tail_.has_value() && tail_->has_gpu_tail &&
        (std::min(tail_->aligned_live_cells, need_cells) > tail_->backed_kv_cells ||
         std::min(tail_->total_pool_rows, need_pool_rows) > tail_->backed_pool_rows);
    const bool need_zero = zero_for_active && lazy_zero_active_ &&
        (need_cells > aux_zeroed_cells_ || need_pool_rows > aux_zeroed_pool_rows_);
    if (!need_backup && !need_zero) return true;

    const cudaError_t se = cudaDeviceSynchronize();
    if (se != cudaSuccess) {
        err = std::string("native park reserve sync: ") + cudaGetErrorString(se);
        return false;
    }

    if (need_backup) {
        const int64_t want_cells = std::max(tail_->backed_kv_cells, std::min(tail_->aligned_live_cells, need_cells));
        const int64_t want_pool = std::max(tail_->backed_pool_rows, std::min(tail_->total_pool_rows, need_pool_rows));
        const int64_t d_cells = std::max<int64_t>(0, want_cells - tail_->backed_kv_cells);
        const int64_t d_pool = std::max<int64_t>(0, want_pool - tail_->backed_pool_rows);
        const size_t delta_bytes = estimate_kv_growth_peak(&*tail_, ss, g, draft, want_cells, want_pool);
        if (!admit_delta(delta_bytes, true)) {
            if (cfg_.trace) {
                std::fprintf(stderr, "strata native park: drop tail len=%lld (cow delta=%zu exceeds budget/headroom)\n",
                             (long long) tail_->live_len(), delta_bytes);
            }
            tail_.reset();
        } else {
            const auto t0 = Clock::now();
            if (!copy_kv_delta_d2h(*tail_, want_cells, want_pool, ss, g, draft, err)) {
                tail_.reset();
                return false;
            }
            if (cfg_.trace) {
                std::fprintf(stderr, "strata native park: cow backup cells=%lld->%lld pool=%lld->%lld delta=%zu ms=%.2f\n",
                             (long long) (tail_->backed_kv_cells - d_cells), (long long) tail_->backed_kv_cells,
                             (long long) (tail_->backed_pool_rows - d_pool), (long long) tail_->backed_pool_rows,
                             delta_bytes,
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        }
    }

    if (need_zero) {
        const int64_t c0 = aux_zeroed_cells_;
        const int64_t c1 = std::max(aux_zeroed_cells_, need_cells);
        const int64_t p0 = aux_zeroed_pool_rows_;
        const int64_t p1 = std::max(aux_zeroed_pool_rows_, need_pool_rows);
        for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
            const auto zr = (cudaError_t) qsa_state_zero_range(ss.qsa_states[ss.qsa_ord0 + j], g, c0, c1, p0, p1, stream);
            if (zr != cudaSuccess) {
                err = std::string("native park zero range enqueue: ") + cudaGetErrorString(zr);
                return false;
            }
        }
        if (draft) {
            const auto zr = (cudaError_t) qsa_state_zero_range(*draft, g, c0, c1, p0, p1, stream);
            if (zr != cudaSuccess) {
                err = std::string("native park draft zero range enqueue: ") + cudaGetErrorString(zr);
                return false;
            }
        }
        const cudaError_t ze = cudaStreamSynchronize((cudaStream_t) stream);
        if (ze != cudaSuccess) {
            err = std::string("native park zero range sync: ") + cudaGetErrorString(ze);
            return false;
        }
        aux_zeroed_cells_ = c1;
        aux_zeroed_pool_rows_ = p1;
    }
    return true;
}

NativeParkMatch NativeParkCache::find_match(const std::vector<int64_t>& ids,
                                            const std::vector<ConversationImageKey>& req_imgs,
                                            bool want_cvec,
                                            bool gguf_gpu_roles,
                                            bool image_request,
                                            bool allow_turn_rewind) const {
    NativeParkMatch best{};
    auto consider = [&](const NativeParkedSlot& slot, bool is_tail, size_t idx) {
        if (slot.cvec != want_cvec) return;
        if ((!gguf_gpu_roles || slot.image_request == image_request) &&
            matches_prefix(ids, req_imgs, slot.ids, slot.imgs)) {
            const int64_t len = (int64_t) slot.ids.size();
            if (len > best.resume) {
                best = {true, is_tail, false, idx, len};
            }
        }
        if (allow_turn_rewind && !slot.turn_ckpt.ids.empty() && !slot.turn_draft.empty() &&
            (!gguf_gpu_roles || slot.turn_image == image_request) &&
            matches_prefix(ids, req_imgs, slot.turn_ckpt.ids, slot.turn_ckpt.imgs)) {
            const int64_t len = (int64_t) slot.turn_ckpt.ids.size();
            if (len > best.resume) {
                best = {true, is_tail, true, idx, len};
            }
        }
    };
    if (tail_.has_value()) consider(*tail_, true, 0);
    for (size_t i = 0; i < ram_.size(); ++i) consider(ram_[i], false, i);
    return best;
}

bool NativeParkCache::restore_slot_to_gpu(NativeParkedSlot& slot,
                                          bool from_turn,
                                          SessionState& ss,
                                          const ModelGeometry& g,
                                          NativeNextn& nextn,
                                          std::string& err) {
    const QsaState* draft = nextn.kv_state();
    if (!supported_states(ss, draft)) {
        err = "native park: unsupported QSA state for restore";
        return false;
    }
    const auto& sel_ckpt = from_turn ? slot.turn_ckpt : slot.live_ckpt;
    const auto& sel_draft = from_turn ? slot.turn_draft : slot.live_draft;
    const int64_t C = (int64_t) sel_ckpt.ids.size();
    const auto sh = strata::kernels::qsa_real_shapes();
    const int64_t copy_cells = std::min(slot.backed_kv_cells, align_up_page(C, sh.page_size));
    const int64_t copy_pool_rows = std::min(slot.backed_pool_rows, C / sh.idx_block + 1);
    const int64_t rebuild_blocks = std::min(slot.backed_pool_rows, C / sh.idx_block);

    const size_t n_trunk = (size_t) ss.qsa_alloc;
    const size_t n_qsa = n_trunk + (draft ? 1u : 0u);
    if ((copy_cells > 0 || copy_pool_rows > 0) && slot.kv.size() != n_qsa) {
        err = "native park: corrupted KV backup layer count";
        return false;
    }

    // Step 1: H2D restore only the dirty/backed-up K/V pages and idx_pooled rows clipped to C.
    for (size_t i = 0; i < n_qsa; ++i) {
        const QsaState& st = i < n_trunk ? ss.qsa_states[ss.qsa_ord0 + (int64_t) i] : *draft;
        const KvSliceGeom m = slice_geom(st, g);
        const auto dst = dev_pools(st);
        if (i < slot.kv.size()) {
            const auto& src_layer = slot.kv[i];
            const std::array<const ConversationBuffer*, 5> src = {
                &src_layer.k, &src_layer.v, &src_layer.k_scale, &src_layer.v_scale, &src_layer.pooled
            };
            const std::array<size_t, 5> want_sz = {
                (size_t) copy_cells * m.k_per_cell,
                (size_t) copy_cells * m.v_per_cell,
                (size_t) copy_cells * m.k_scale_per_cell,
                (size_t) copy_cells * m.v_scale_per_cell,
                (size_t) copy_pool_rows * m.pool_per_row
            };
            for (size_t p = 0; p < 5; ++p) {
                if (!want_sz[p]) continue;
                if (!dst[p] || src[p]->size() < want_sz[p]) {
                    err = "native park: KV backup shorter than restore extent";
                    return false;
                }
                const bool ok = src[p]->visit(0, want_sz[p], [&](const uint8_t* ptr, size_t n, size_t at) {
                    const cudaError_t e = conversation_detail::copy_nonblocking(
                        static_cast<uint8_t*>(dst[p]) + at, ptr, n, false);
                    if (e != cudaSuccess) {
                        err = std::string("native park H2D copy: ") + cudaGetErrorString(e);
                        return false;
                    }
                    return true;
                });
                if (!ok) return false;
            }
        }
        // Step 2: Rebuild derived Q8_4x32 proxy ONLY for dirty completed blocks strictly below C / idx_block.
        if (!rebuild_q8_proxy_blocks(st, rebuild_blocks, err)) return false;
    }

    // Step 3: Restore selected recurrent state (GDN, PLE, QSA tails/deads/block_pos + open pooled row for trunk),
    // then NextN sealed running state + NextN open pooled row.
    if (!conversation_checkpoint_restore(sel_ckpt, ss, g, err) ||
        !nextn.restore_sealed_state(C, sel_draft, err)) {
        return false;
    }
    return true;
}

bool NativeParkCache::unpark_match(const NativeParkMatch& match,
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
                                   std::string& err) {
    if (!match.found) return false;
    const auto t0 = Clock::now();
    const cudaError_t se = cudaDeviceSynchronize();
    if (se != cudaSuccess) {
        err = std::string("native park unpark sync: ") + cudaGetErrorString(se);
        return false;
    }

    NativeParkedSlot target;
    struct InflightGuard {
        size_t& slot;
        explicit InflightGuard(size_t& s, size_t n) : slot(s) { slot = n; }
        ~InflightGuard() { slot = 0; }
    };
    const auto sh = strata::kernels::qsa_real_shapes();
    if (match.is_tail) {
        if (!tail_.has_value()) { err = "native park: missing tail slot"; return false; }
        // Save outgoing live session into a full-RAM slot BEFORE overwriting GPU (outgoing is 100% live on GPU).
        if (outgoing_live_ok) {
            std::string ram_err;
            if (!save_full_ram_slot(outgoing_ids, outgoing_imgs, outgoing_cvec, outgoing_image_request,
                                    outgoing_turn, outgoing_turn_draft, outgoing_turn_image,
                                    ss, g, nextn, ram_err) && !ram_err.empty()) {
                err = ram_err;
                return false;
            }
        }
        target = std::move(*tail_);
        tail_.reset();
        lazy_zero_active_ = false;
        aux_zeroed_cells_ = 0;
        aux_zeroed_pool_rows_ = 0;
    } else {
        if (match.ram_index >= ram_.size()) { err = "native park: invalid ram slot"; return false; }
        target = std::move(ram_[match.ram_index]);
        ram_.erase(ram_.begin() + (std::ptrdiff_t) match.ram_index);
        // Keep `target`'s resident RAM accounted for while admitting outgoing park + tail COW delta.
        InflightGuard guard(inflight_bytes_, target.bytes());
        if (outgoing_live_ok) {
            std::string park_err;
            if (!park_live(outgoing_ids, outgoing_imgs, outgoing_cvec, outgoing_image_request,
                           outgoing_turn, outgoing_turn_draft, outgoing_turn_image,
                           ss, g, nextn, park_err) && !park_err.empty()) {
                err = park_err;
                return false;
            }
        }
        const int64_t C = match.from_turn ? (int64_t) target.turn_ckpt.ids.size() : target.live_len();
        if (tail_.has_value()) {
            // Back up `tail_` through the full extent `target` will write (without zeroing `target`'s live prefix).
            if (!reserve_gpu_prefix(C, ss, g, nextn.kv_state(), stream, err, false)) return false;
        }
        // If `tail_` still owns GPU pages past `align_up_page(C, page_size)`, arm lazy-zero starting strictly at
        // `align_up_page(C, page_size)` so extending this session into untouched tail pages zeroes them after COW.
        if (tail_.has_value()) {
            lazy_zero_active_ = true;
            aux_zeroed_cells_ = align_up_page(C, sh.page_size);
            aux_zeroed_pool_rows_ = C / sh.idx_block + 1;
        } else {
            lazy_zero_active_ = false;
            aux_zeroed_cells_ = 0;
            aux_zeroed_pool_rows_ = 0;
        }
    }

    const int64_t backed_cells_log = target.backed_kv_cells;
    const int64_t backed_pool_log = target.backed_pool_rows;
    if (!restore_slot_to_gpu(target, match.from_turn, ss, g, nextn, err)) return false;

    if (match.from_turn) {
        live_ids_out = std::move(target.turn_ckpt.ids);
        live_imgs_out = std::move(target.turn_ckpt.imgs);
        live_image_request_out = target.turn_image;
        native_turn_out.ids.clear();
        native_turn_draft_out.clear();
        native_turn_image_out = false;
    } else {
        live_ids_out = std::move(target.ids);
        live_imgs_out = std::move(target.imgs);
        live_image_request_out = target.image_request;
        native_turn_out = std::move(target.turn_ckpt);
        native_turn_draft_out = std::move(target.turn_draft);
        native_turn_image_out = target.turn_image;
    }
    live_cvec_out = target.cvec;

    std::vector<int32_t>().swap(target.live_ckpt.ids);
    std::vector<ConversationImageKey>().swap(target.live_ckpt.imgs);
    if (!recycled_ckpt_.has_value() && target.live_ckpt.bytes() > 0 &&
        sat_add_size(bytes(), target.live_ckpt.bytes()) <= cfg_.budget_bytes) {
        recycled_ckpt_ = std::move(target.live_ckpt);
    }

    if (cfg_.trace) {
        std::fprintf(stderr, "strata native park: unparked %s (%s) resume=%lld cow_cells=%lld cow_pool=%lld ms=%.2f\n",
                     match.is_tail ? "tail" : "ram", match.from_turn ? "turn" : "live",
                     (long long) match.resume, (long long) backed_cells_log, (long long) backed_pool_log,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    return true;
}

} // namespace strata::core
