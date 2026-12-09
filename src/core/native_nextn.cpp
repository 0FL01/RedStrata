#include "strata/core/native_nextn.hpp"

#include "strata/core/layer.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/native_nextn_weights.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#ifdef STRATA_NATIVE_EXPERTS
#include "ggml.h"   // STRATA_NEXTN_HEAD_QUANT: the draft head rows requantized at load
#endif

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <cstdio>
#include <utility>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
// Qwen4-35B-A3B's control/special tokens occupy IDs 248044.. (token_type != normal); a draft head subset keeps them.
constexpr int64_t kSpecialFirst = 248044;
constexpr int kVocabSize = 248320;


using namespace strata::kernels;
constexpr int N = 2048, HC = 4, FF = 512, K = 8, NE = 256;
constexpr int BF16 = 30, F32 = 0, NVFP4 = 40;

void checked(cudaError_t status, const char* step) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(step) + ": " + cudaGetErrorString(status));
}

struct ExpertPlan {
    unsigned long long ptr[K];
    int32_t starts[K + 1], count, dst[K], tok[K];
};

// Leave space for up to 8K request-specific rows on top of a 64K file and the special tail.
// A larger union scores the original full head, so a long diverse prompt cannot grow the allocation.
constexpr size_t kContextRows = 8192;
constexpr size_t kMaxCompactRows = 65536 + kContextRows + (kVocabSize - kSpecialFirst);

struct DraftVocabulary {
    explicit DraftVocabulary(const std::string& path) : base(kVocabSize, 0), members(kVocabSize, 0) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("cannot open draft vocabulary " + path);
        const auto size = in.tellg();
        if (size <= 0 || size % 4 != 0 || size > 4 * kVocabSize)
            throw std::runtime_error("draft vocabulary must contain 1 to 248320 little-endian int32 IDs: " + path);
        std::vector<unsigned char> bytes(static_cast<size_t>(size));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), size))
            throw std::runtime_error("cannot read draft vocabulary " + path);
        for (size_t i = 0; i < bytes.size(); i += 4) {
            const uint32_t id = uint32_t(bytes[i]) | (uint32_t(bytes[i + 1]) << 8) |
                                (uint32_t(bytes[i + 2]) << 16) | (uint32_t(bytes[i + 3]) << 24);
            if (id >= kVocabSize) throw std::runtime_error("invalid token ID in draft vocabulary " + path);
            base[id] = 1;
        }
        std::fill(base.begin() + kSpecialFirst, base.end(), 1);
        base_rows = std::count(base.begin(), base.end(), 1);
        if (base_rows <= kMaxCompactRows) {
            capacity = std::min(kMaxCompactRows, base_rows + kContextRows);
            row_ids.reserve(capacity);
        }
    }

    void begin_request(const std::vector<int64_t>& tokens) {
        active = true;
        dirty = true;
        rows = base_rows;
        if (!compact()) return;
        std::copy(base.begin(), base.end(), members.begin());
        for (int64_t id : tokens) {
            include(id);
            if (!compact()) break;
        }
    }

    void include(int64_t id) {
        if (!compact() || id < 0 || id >= kSpecialFirst || members[(size_t) id]) return;
        members[(size_t) id] = 1;
        ++rows;
        dirty = true;
    }

    bool compact() const { return active && rows <= capacity; }

    // Called on the proposal stream. The host IDs stay valid through append()'s final stream fence.
    void gather(const NativeHead& head, cudaStream_t cs) {
        if (!dirty) return;
        row_ids.clear();
        for (int id = 0; id < kVocabSize; ++id)
            if (members[(size_t) id]) row_ids.push_back(id);
        checked(cudaMemcpyAsync(device_ids, row_ids.data(), row_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs),
                "uploading ranked NextN draft IDs");
        gather_rows(static_cast<const uint8_t*>(head.weights()), head.row_bytes(), device_ids, (int64_t) row_ids.size(), weights, cs);
        dirty = false;
    }

    std::vector<uint8_t> base, members;
    std::vector<int32_t> row_ids;
    size_t base_rows = 0, rows = 0, capacity = 0;
    bool active = false, dirty = false;
    int32_t* device_ids = nullptr;
    uint8_t* weights = nullptr;
};

} // namespace

struct NativeNextn::Impl {
    ~Impl() {
        if (cs) (void) cudaStreamSynchronize(cs);
        if (state.host_step) (void) cudaFreeHost(state.host_step);
        if (state.host_pos) (void) cudaFreeHost(state.host_pos);
        for (void* b : allocations) (void) cudaFree(b);
        if (cs) (void) cudaStreamDestroy(cs);
    }

    template <class T = uint8_t> T* alloc(size_t elems) {
        void* p = nullptr;
        checked(cudaMalloc(&p, elems * sizeof(T)), "allocating NextN device storage");
        allocations.push_back(p);
        allocated += elems * sizeof(T);
        return static_cast<T*>(p);
    }
    void upload(void* dst, const void* src, size_t bytes) {
        checked(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "uploading original NextN weights");
    }
    const WeightRef& w(const char* role) const {
        const auto* ref = table.find(prefix + role);
        if (!ref) throw std::runtime_error("missing " + prefix + role);
        return *ref;
    }
    GrQuantizedProjection projection(const char* role) const {
        const auto& ref = w(role);
        return {ref.native_data, ref.native_type};
    }
    const float* gamma(const char* role) const { return static_cast<const float*>(w(role).data); }
    bool enqueue_attention(int32_t token, const float* prev, int64_t pos, const QsaState& kv, float* out,
                           const float* image, std::string& err);
    auto snapshot_parts() const {
        const size_t key = (size_t) g->idx_key_dim * sizeof(float);
        return std::array<std::pair<void*, size_t>, 4>{{
            {state.idx_tail, (size_t) (g->idx_block - 1) * key}, {state.idx_dead, key},
            {state.idx_block_pos, sizeof(int32_t)}, {previous, HC * N * sizeof(float)},
        }};
    }

    std::vector<void*> allocations;
    uint64_t allocated = 0;
    const ModelGeometry* g = nullptr;
    const WeightTable* trunk = nullptr;
    const NativeHead* head = nullptr;
    std::string prefix;
    WeightTable table;
    cudaStream_t cs = nullptr;
    QsaState state;
    QsaBuffers qsa;
    MoEBuffers moe;
    GrWorkspace gr;
    GrShapes shape;
    NativeExpertLayout expert_layout;
    int64_t frontier = 0;
    uint64_t weights_fingerprint = 0;
    bool pending = false;
    float *previous = nullptr, *residual = nullptr, *embedding = nullptr, *en = nullptr, *hn = nullptr,
          *pair = nullptr, *mixed = nullptr, *inject = nullptr, *block = nullptr, *parts = nullptr, *logits = nullptr;
    int head_rows = 0;   // STRATA_NEXTN_HEAD_ROWS: draft head prefix rows (0 = the whole vocabulary)
    // STRATA_NEXTN_HEAD_QUANT: the draft head's scored rows (the prefix, then the special tail) requantized at load;
    // only the drafts read it (the verify head is the model's own), so the emitted tokens do not change
    const uint8_t* dh_weights = nullptr;
    int dh_type = 0;
    size_t dh_row_bytes = 0;
    std::unique_ptr<DraftVocabulary> draft_vocab;
    int32_t* pick = nullptr;
    uint8_t* arg_scratch = nullptr;   // argmax_rows (RDNA2): its partials and counter
    uint32_t* nonfinite = nullptr;
    ExpertPlan* plan = nullptr;
    ExpertPlan plan_host{};
    uint8_t *scratch = nullptr, *experts = nullptr, *expert_scratch = nullptr, *routed_q8 = nullptr;
};

NativeNextn::NativeNextn() = default;
NativeNextn::~NativeNextn() = default;
uint64_t NativeNextn::bytes() const { return p_ ? p_->allocated : 0; }
uint64_t NativeNextn::weights_fingerprint() const { return p_ ? p_->weights_fingerprint : 0; }

bool NativeNextn::load(const std::vector<std::string>& shards, const ModelGeometry& g, const WeightTable& trunk,
                       const NativeHead& head, const QsaState& trunk_qsa, std::string& err,
                       const std::string& draft_vocab) {
    if (p_ || g.n_layers != 40 || g.n_mtp_layers != 1 || g.n_embd != N || g.hc != HC || g.hc_lr != 256 ||
        g.n_expert != NE || g.n_expert_used != K || g.n_ff != FF || g.n_ff_shexp != FF || !head.loaded() ||
        (head.type() != 14 && head.type() != 8)) {
        // the head is read through native_mmvq by its own type and row size: the original Q6_K head, or a Q8_0 one
        // (a merged-adapter head, e.g. the Abliterated Multilingual v2 file)
        err = "native NextN requires a Qwen4-35B-A3B tail and a Q6_K or Q8_0 head";
        return false;
    }
    try {
        const char* prefix_rows = std::getenv("STRATA_NEXTN_HEAD_ROWS");
        const int64_t r = prefix_rows ? std::atoll(prefix_rows) : 0;
        const bool prefix = r > 0 && r < kSpecialFirst && kSpecialFirst < g.n_vocab;
        if (!draft_vocab.empty() && prefix)
            throw std::runtime_error("--mtp-draft-vocab and STRATA_NEXTN_HEAD_ROWS cannot be used together");
        GgufModel model(shards);
        auto d = std::make_unique<Impl>();
        d->allocations.reserve(64);
        d->g = &g;
        d->trunk = &trunk;
        d->head = &head;
        if (!draft_vocab.empty()) {
            if (g.n_vocab != kVocabSize)
                throw std::runtime_error("--mtp-draft-vocab requires the 248320-token Qwen4 vocabulary");
            d->draft_vocab = std::make_unique<DraftVocabulary>(draft_vocab);
        }
        d->prefix = "blk." + std::to_string(g.n_layers) + '.';
        d->shape = {N, HC, g.hc_lr};
        checked(cudaStreamCreateWithFlags(&d->cs, cudaStreamNonBlocking), "creating NextN stream");
        d->scratch = d->alloc(native_q8_1_bytes(N * HC)); // one HC read, separate from the four [e | h] columns
        auto* eh_scratch = d->alloc(native_q8_1_bytes(2 * N, HC));

        const TensorInfo* t_gate = model.find(d->prefix + "ffn_gate_exps.weight");
        const TensorInfo* t_up = model.find(d->prefix + "ffn_up_exps.weight");
        const TensorInfo* t_down = model.find(d->prefix + "ffn_down_exps.weight");
        if (!t_gate || !t_up || !t_down)
            throw std::runtime_error("missing NextN routed expert tensors");
        const int gu_type = (int) t_gate->type, d_type = (int) t_down->type;
        if ((int) t_up->type != gu_type || gu_type == NVFP4 || d_type == NVFP4 ||
            !native_expert_supported(gu_type, d_type, N, FF))
            throw std::runtime_error("unsupported NextN expert storage types (gate=" + std::to_string(gu_type) +
                                     ", up=" + std::to_string(t_up->type) + ", down=" + std::to_string(d_type) + ")");
        d->expert_layout = native_expert_layout(gu_type, d_type, N, FF);
        d->experts = d->alloc(NE * d->expert_layout.bytes);
        d->weights_fingerprint = visit_native_nextn_weights(model, g, [&](const TensorWant& want,
            const std::string& name, const TensorInfo& tensor, const uint8_t* raw, size_t bytes) {
            const auto* t = &tensor;
            if (t->shape.size() == 3) {
                size_t offset = 0, slot_bytes = 0;
                int expected_type = gu_type;
                if (want.name == "ffn_gate_exps.weight") {
                    offset = 0;
                    slot_bytes = d->expert_layout.up_off;
                } else if (want.name == "ffn_up_exps.weight") {
                    offset = d->expert_layout.up_off;
                    slot_bytes = d->expert_layout.down_off - d->expert_layout.up_off;
                } else if (want.name == "ffn_down_exps.weight") {
                    offset = d->expert_layout.down_off;
                    slot_bytes = d->expert_layout.bytes - d->expert_layout.down_off;
                    expected_type = d_type;
                } else throw std::runtime_error("unknown NextN expert tensor " + name);
                if ((int) t->type != expected_type || bytes != (size_t) NE * slot_bytes)
                    throw std::runtime_error("unexpected NextN expert layout: " + name);
                for (int e = 0; e < NE; ++e)
                    d->upload(d->experts + e * d->expert_layout.bytes + offset, raw + e * slot_bytes, slot_bytes);
                return;
            }

            WeightRef ref;
            ref.ne0 = (int64_t) t->shape.front();
            ref.ne1 = t->shape.size() == 2 ? (int64_t) t->shape[1] : 1;
            const bool router = want.name == "ffn_gate_inp.weight" || want.name == "ffn_gate_inp_shexp.weight";
            const bool norm = want.name.ends_with("norm.weight");
            const bool index = want.name.starts_with("indexer.") && want.name.ends_with("proj.weight");
            const int type = (int) t->type;
            const bool quantized = !router && !norm && !index;
            if (router || norm) {
                if (type != F32) throw std::runtime_error("unexpected NextN storage type for " + name);
            } else if (index) {
                if (type != BF16) throw std::runtime_error("unexpected NextN storage type for " + name);
            } else {
                // Decode reads quantized projections through native_mmvq and batched prompt append
                // (Prefill::nextn_prompt) reads them through Gemm::native / dequant_f16 (iq_supported).
                // NVFP4 is excluded because it requires external per-tensor scales.
                if (type == NVFP4 || !native_mmvq_supported(type) || !iq_supported(type))
                    throw std::runtime_error("unsupported NextN projection storage type for " + name);
                if (bytes != native_mmvq_weight_bytes(type, (int) ref.ne0, (int) ref.ne1))
                    throw std::runtime_error("unexpected NextN projection payload size for " + name);
            }
            if (router) {
                // Every F32 coefficient of the model's routers must fit BF16 without any rounding.
                std::vector<uint16_t> exact(bytes / 4);
                for (size_t i = 0; i < exact.size(); ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, raw + i * 4, 4);
                    if (bits & 0xffffu) throw std::runtime_error("router requires rounding: " + name);
                    exact[i] = (uint16_t) (bits >> 16);
                }
                auto* ptr = d->alloc<uint16_t>(exact.size());
                d->upload(ptr, exact.data(), exact.size() * 2);
                ref.kind = WeightKind::Bf16InF32;
                ref.data = ptr;
            } else {
                auto* ptr = d->alloc(bytes);
                d->upload(ptr, raw, bytes);
                if (quantized) {
                    ref.native_type = type;
                    ref.native_data = ptr;
                    ref.native_q8_1 = want.name == "nextn.eh_proj.weight" ? eh_scratch : d->scratch;
                } else {
                    ref.kind = type == F32 ? WeightKind::F32 : WeightKind::Bf16InF32;
                    ref.data = ptr;
                }
            }
            d->table.table_.emplace(name, ref);
        });

        const auto cells = trunk_qsa.max_cells;
        auto* state = d->alloc(qsa_state_bytes(g, cells, false, -1));
        if (!qsa_state_init(g, cells, state, d->state, &trunk_qsa, -1) || d->state.kv_mode != 0 || d->state.kv_elastic >= 0)
            throw std::runtime_error("could not initialize the resident NextN QSA state");
        qsa_state_zero(d->state, g, d->cs);
        checked(cudaMemsetAsync(d->state.idx_block_pos, 0, sizeof(int32_t), d->cs), "resetting NextN index");
        qsa_buffers_init(g, cells, d->alloc(qsa_buffers_bytes(g, cells)), d->qsa);
        moe_buffers_init(g, K, d->alloc(moe_buffers_bytes(g, K)), d->moe);
        gr_workspace_init(d->shape, d->alloc(gr_workspace_bytes(d->shape)), d->gr);
        d->expert_scratch = d->alloc(native_expert_scratch_bytes(K, FF));
        d->routed_q8 = d->alloc(native_q8_1_bytes(N));
        d->previous = d->alloc<float>(HC * N);
        d->residual = d->alloc<float>(HC * N);
        d->embedding = d->alloc<float>(N);
        d->en = d->alloc<float>(N);
        d->hn = d->alloc<float>(HC * N);
        d->pair = d->alloc<float>(HC * 2 * N);
        d->mixed = d->alloc<float>(N);
        d->inject = d->alloc<float>(HC);
        d->block = d->alloc<float>(N);
        d->parts = d->alloc<float>(K * N);
        d->logits = d->alloc<float>((size_t) g.n_vocab);
        // STRATA_NEXTN_HEAD_ROWS=R: scores only IDs below R and the special tail; mask all other logits once.
        if (prefix) {
            d->head_rows = (int) r;
            std::vector<float> fill((size_t) g.n_vocab, -3.0e38f);
            checked(cudaMemcpy(d->logits, fill.data(), fill.size() * sizeof(float), cudaMemcpyHostToDevice),
                    "filling the NextN draft logits");
            std::fprintf(stderr, "native NextN: draft head scores IDs < %d and >= %d (%d of %lld rows)\n", d->head_rows,
                         (int) kSpecialFirst, d->head_rows + (int) (g.n_vocab - kSpecialFirst), (long long) g.n_vocab);
            // STRATA_NEXTN_HEAD_QUANT=q4_k|q5_k|q6_k: a smaller copy of exactly those rows for the drafts (a Q8_0 head
            // reads 2,176 bytes a row, Q6_K 1,680, Q4_K 1,152); 0 or unset: the head itself
            const char* hq = std::getenv("STRATA_NEXTN_HEAD_QUANT");
#ifdef STRATA_NATIVE_EXPERTS
            const int qt = !hq ? -1 : !std::strcmp(hq, "q4_k") ? (int) GGML_TYPE_Q4_K : !std::strcmp(hq, "q5_k") ? (int) GGML_TYPE_Q5_K
                         : !std::strcmp(hq, "q6_k") ? (int) GGML_TYPE_Q6_K : -1;
            if (qt >= 0 && qt != head.type()) {
                const auto* src_tt = ggml_get_type_traits((ggml_type) head.type());
                if (!src_tt || !src_tt->to_float) throw std::runtime_error("NextN draft head: cannot dequantize the head type");
                const int64_t tail = g.n_vocab - kSpecialFirst, rows = d->head_rows + tail;
                const size_t in_row = head.row_bytes(), out_row = ggml_row_size((ggml_type) qt, N);
                std::vector<uint8_t> src((size_t) rows * in_row), dst((size_t) rows * out_row);
                const auto* hw = static_cast<const uint8_t*>(head.weights());
                checked(cudaMemcpy(src.data(), hw, (size_t) d->head_rows * in_row, cudaMemcpyDeviceToHost), "reading the head prefix");
                checked(cudaMemcpy(src.data() + (size_t) d->head_rows * in_row, hw + (size_t) kSpecialFirst * in_row,
                                   (size_t) tail * in_row, cudaMemcpyDeviceToHost), "reading the head tail");
                const unsigned nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
                struct Joiner {
                    std::vector<std::thread> v;
                    ~Joiner() { for (auto& t : v) if (t.joinable()) t.join(); }   // also when a later start throws
                } joiner;
                auto& th = joiner.v;
                for (unsigned w = 0; w < nt; ++w)
                    th.emplace_back([&, w] {
                        std::vector<float> row(N);
                        for (int64_t r = w; r < rows; r += nt) {
                            src_tt->to_float(src.data() + (size_t) r * in_row, row.data(), N);
                            ggml_quantize_chunk((ggml_type) qt, row.data(), dst.data() + (size_t) r * out_row, 0, 1, N, nullptr);
                        }
                    });
                for (auto& t : th) t.join();
                auto* dw = d->alloc(dst.size());
                checked(cudaMemcpy(dw, dst.data(), dst.size(), cudaMemcpyHostToDevice), "uploading the NextN draft head");
                d->dh_weights = static_cast<const uint8_t*>(dw);
                d->dh_type = qt;
                d->dh_row_bytes = out_row;
                std::fprintf(stderr, "native NextN: draft head rows requantized %s -> %s (%.1f MiB)\n",
                             ggml_type_name((ggml_type) head.type()), ggml_type_name((ggml_type) qt), dst.size() / 1048576.0);
            }
#else
            if (hq && std::strcmp(hq, "0") != 0)
                throw std::runtime_error("STRATA_NEXTN_HEAD_QUANT needs a build with STRATA_NATIVE_EXPERTS (ggml)");
#endif
        }
        if (auto* vocab = d->draft_vocab.get()) {
            const size_t bytes = vocab->capacity * head.row_bytes();
            if (vocab->capacity) {
                vocab->device_ids = d->alloc<int32_t>(vocab->capacity);
                vocab->weights = d->alloc(bytes);
            }
            std::fprintf(stderr, "native NextN: ranked draft vocabulary: %zu base IDs including special tokens; "
                                 "full head beyond %zu rows (%.1f MiB compact weights)\n",
                         vocab->base_rows, vocab->capacity, bytes / 1048576.0);
        }
        d->pick = d->alloc<int32_t>(1);
        if (argmax_rows_wanted()) {   // the multi-block greedy pick's partials and counter (zeroed: the counter starts at 0)
            const size_t ab = (size_t) argmax_rows_scratch_bytes(1);
            d->arg_scratch = d->alloc<uint8_t>(ab);
            checked(cudaMemset(d->arg_scratch, 0, ab), "clearing NextN argmax scratch");
        }
        d->nonfinite = d->alloc<uint32_t>(kNonfiniteBlocks);
        d->plan = d->alloc<ExpertPlan>(1);
        checked(cudaMemsetAsync(d->previous, 0, HC * N * 4, d->cs), "resetting NextN hidden state");
        checked(cudaStreamSynchronize(d->cs), "initializing NextN");
        p_ = std::move(d);
        return true;
    } catch (const std::exception& e) { err = std::string("native NextN: ") + e.what(); return false; }
}

bool NativeNextn::reset(std::string& err) {
    auto& d = *p_;
    try {
        qsa_state_zero(d.state, *d.g, d.cs);
        checked(cudaMemsetAsync(d.state.idx_block_pos, 0, sizeof(int32_t), d.cs), "resetting NextN index");
        checked(cudaMemsetAsync(d.previous, 0, HC * N * sizeof(float), d.cs), "resetting NextN hidden state");
        checked(cudaStreamSynchronize(d.cs), "resetting NextN");
        d.pending = false;
        d.frontier = 0;
        if (d.draft_vocab) d.draft_vocab->active = false;
        return true;
    } catch (const std::exception& e) { err = std::string("native NextN: ") + e.what(); return false; }
}

bool NativeNextn::reset_recurrent(std::string& err) {
    auto& d = *p_;
    try {
        qsa_state_zero_recurrent(d.state, *d.g, d.cs);
        checked(cudaMemsetAsync(d.previous, 0, HC * N * sizeof(float), d.cs), "resetting NextN hidden state");
        checked(cudaStreamSynchronize(d.cs), "resetting NextN recurrent");
        d.pending = false;
        d.frontier = 0;
        if (d.draft_vocab) d.draft_vocab->active = false;
        return true;
    } catch (const std::exception& e) { err = std::string("native NextN: ") + e.what(); return false; }
}

void NativeNextn::set_draft_context(const std::vector<int64_t>& tokens) {
    if (p_->draft_vocab) p_->draft_vocab->begin_request(tokens);
}

bool NativeNextn::Impl::enqueue_attention(int32_t token, const float* prev, int64_t pos, const QsaState& kv,
                                          float* out, const float* image, std::string& err) {
    if (image) {
        checked(cudaMemcpyAsync(embedding, image, N * sizeof(float), cudaMemcpyHostToDevice, cs), "staging NextN image row");
    } else if (!embed_row(*trunk, *g, token, embedding, cs, err)) return false;
    native_gr_rms_norm_weighted(embedding, gamma("nextn.enorm.weight"), en, N, 1, g->rms_eps, cs);
    native_gr_rms_norm_weighted(prev, gamma("nextn.hnorm.weight"), hn, N, HC, g->rms_eps, cs);
    native_nextn_pack_pair(en, hn, pair, cs);
    const auto& eh = w("nextn.eh_proj.weight");
    native_quantize_q8_1(pair, eh.native_q8_1, 2 * N, HC, cs);
    native_mmvq(eh.native_type, eh.native_data, eh.native_q8_1, residual, 2 * N, N, HC, cs);
    gr_read_quantized(residual, gamma("hc_attn_norm.weight"), projection("hc_attn_down.weight"),
                      projection("hc_attn_up.weight"), projection("hc_attn_inject.weight"), g->rms_eps,
                      shape, gr, scratch, mixed, inject, cs);
    return qsa_nextn(table, *g, pos, kv, qsa, mixed, out, cs, err, false);
}

bool NativeNextn::append_prompt(const int64_t* tokens, const float* target_rows, const float* const* images,
                               int64_t count, int64_t pos, std::string& err) {
    if (!sealed_at(pos) || !tokens || !target_rows || pos < 0 || count <= 0 || count > p_->state.max_cells - pos ||
        std::any_of(tokens, tokens + count, [&](int64_t id) { return id < 0 || id >= p_->g->n_vocab; })) {
        err = "native NextN: prompt chunk does not match the sealed frontier";
        return false;
    }
    // The per-row fallback; the prompt path's batched append (Prefill::nextn_prompt) is the normal route.
    auto& d = *p_;
    for (int64_t t = 0; t < count; ++t)
        if (!append((int32_t) tokens[t], pos + t, nullptr, err, images ? images[t] : nullptr) ||
            !seal(target_rows + t * HC * N, err)) {
            (void) cudaStreamSynchronize(d.cs);
            d.frontier = -1;
            d.pending = false;
            return false;
        }
    return true;
}

bool NativeNextn::append(int32_t token, int64_t pos, int32_t* proposal, std::string& err, const float* image_row) {
    auto& d = *p_;
    const auto& g = *d.g;
    if (pos < 0 || pos != d.frontier || pos >= d.state.max_cells || d.pending || token < 0 || token >= g.n_vocab) {
        err = "native NextN: append does not match the sealed frontier";
        return false;
    }
    const auto cs = d.cs;
    try {
        // append() consumes only a known anchor or a target-accepted row; rejected guesses never enter the set.
        auto* vocab = d.draft_vocab.get();
        if (vocab) vocab->include(token);
        if (!d.enqueue_attention(token, d.previous, pos, d.state, proposal ? d.block : nullptr, image_row, err))
            return false;
        if (proposal) {
            gr_write(d.residual, d.block, d.inject, d.shape, d.residual, cs);
            gr_read_quantized(d.residual, d.gamma("hc_ffn_norm.weight"), d.projection("hc_ffn_down.weight"),
                              d.projection("hc_ffn_up.weight"), d.projection("hc_ffn_inject.weight"), g.rms_eps,
                              d.shape, d.gr, d.scratch, d.mixed, d.inject, cs);
            if (!moe_route(d.table, g, g.n_layers, K, d.moe, d.mixed, cs, err)) return false;
            native_quantize_q8_1(d.mixed, d.routed_q8, N, 1, cs);
            const auto sh_gate = d.projection("ffn_gate_shexp.weight");
            const auto sh_up = d.projection("ffn_up_shexp.weight");
            const auto sh_down = d.projection("ffn_down_shexp.weight");
            const NativeSharedWeights sw{sh_gate.ggml_type, sh_up.ggml_type, sh_down.ggml_type,
                                         sh_gate.weights, sh_up.weights, sh_down.weights, d.scratch, nullptr};
            f32_to_bf16_bulk(d.mixed, d.moe.x_bf16, N, cs);
            shared_expert_multi(1, d.mixed, d.moe.x_bf16, sw, (const uint16_t*) d.w("ffn_gate_inp_shexp.weight").data,
                                d.moe.sh_scratch, d.moe.sh_scratch + FF, d.moe.sh_scratch + 2 * FF, d.moe.shared,
                                N, FF, cs, d.routed_q8);
            std::array<int32_t, K> ids;
            checked(cudaMemcpyAsync(ids.data(), d.moe.ids, K * 4, cudaMemcpyDeviceToHost, cs), "reading NextN expert IDs");
            checked(cudaStreamSynchronize(cs), "routing NextN experts");
            ExpertPlan& plan = d.plan_host;
            plan.count = K;
            for (int i = 0; i < K; ++i) {
                if (ids[i] < 0 || ids[i] >= NE) throw std::runtime_error("NextN router emitted an invalid expert ID");
                plan.ptr[i] = (unsigned long long) (d.experts + ids[i] * d.expert_layout.bytes);
                plan.starts[i] = plan.dst[i] = i;
            }
            plan.starts[K] = K;
            checked(cudaMemcpyAsync(d.plan, &plan, sizeof plan, cudaMemcpyHostToDevice, cs), "staging NextN expert plan");
            native_expert_grouped(d.expert_layout, d.plan->ptr, d.plan->starts, &d.plan->count, d.plan->dst, d.plan->tok,
                                  K, K, d.routed_q8, d.expert_scratch, d.parts, cs);
            native_moe_combine(d.parts, d.moe.weights, d.moe.shared, d.block, N, K, cs);
            gr_write(d.residual, d.block, d.inject, d.shape, d.residual, cs);
            gr_read_quantized(d.residual, d.gamma("nextn.hc_head_norm.weight"), d.projection("nextn.hc_head_down.weight"),
                              d.projection("nextn.hc_head_up.weight"), {}, g.rms_eps, d.shape, d.gr, d.scratch, d.mixed,
                              nullptr, cs);
            native_quantize_q8_1(d.mixed, d.scratch, N, 1, cs);
            int rows = (int) g.n_vocab;
            const bool compact = vocab && vocab->compact();
            if (compact) {
                vocab->gather(*d.head, cs);
                rows = (int) vocab->row_ids.size();
                native_mmvq(d.head->type(), vocab->weights, d.scratch, d.logits, N, rows, 1, cs);
            } else if (d.head_rows > 0 && d.dh_weights != nullptr) {   // STRATA_NEXTN_HEAD_QUANT: prefix rows, then the tail
                native_mmvq(d.dh_type, d.dh_weights, d.scratch, d.logits, N, d.head_rows, 1, cs);
                native_mmvq(d.dh_type, d.dh_weights + (size_t) d.head_rows * d.dh_row_bytes, d.scratch, d.logits + kSpecialFirst,
                            N, (int) (g.n_vocab - kSpecialFirst), 1, cs);
            } else if (d.head_rows > 0) {
                native_mmvq(d.head->type(), d.head->weights(), d.scratch, d.logits, N, d.head_rows, 1, cs);
                native_mmvq(d.head->type(), (const uint8_t*) d.head->weights() + (size_t) kSpecialFirst * d.head->row_bytes(),
                            d.scratch, d.logits + kSpecialFirst, N, (int) (g.n_vocab - kSpecialFirst), 1, cs);
            } else
                native_mmvq(d.head->type(), d.head->weights(), d.scratch, d.logits, N, (int) g.n_vocab, 1, cs);
            SamplerParams greedy;
            greedy.greedy = true;
            if (d.arg_scratch != nullptr) argmax_rows(d.logits, 1, rows, d.arg_scratch, d.pick, cs);   // the same pick
            else sample_tokens(d.logits, 1, rows, nullptr, 0, greedy, d.pick, cs);
            logits_nonfinite_rows(d.logits, 1, rows, d.nonfinite, cs);
            std::array<uint32_t, kNonfiniteBlocks> flags;
            checked(cudaMemcpyAsync(proposal, d.pick, sizeof(*proposal), cudaMemcpyDeviceToHost, cs), "reading NextN greedy draft");
            checked(cudaMemcpyAsync(flags.data(), d.nonfinite, sizeof flags, cudaMemcpyDeviceToHost, cs), "checking NextN logits");
            // The async expert plan's host storage also remains alive through this fence.
            checked(cudaStreamSynchronize(cs), "finishing NextN proposal");
            if (std::any_of(flags.begin(), flags.end(), [](uint32_t flag) { return flag != 0; }))
                *proposal = -1;   // already appended the anchor; no speculative row to send to the target
            else if (compact)
                *proposal = vocab->row_ids.at((size_t) *proposal);   // sorted rows give ties to the lowest global ID
        } else checked(cudaStreamSynchronize(cs), "appending NextN K/V and index");
        ++d.frontier;
        d.pending = true;
        return true;
    } catch (const std::exception& e) { err = std::string("native NextN: ") + e.what(); return false; }
}

bool NativeNextn::seal(const float* target_residual, std::string& err) {
    auto& d = *p_;
    if (!d.pending || !target_residual) { err = "native NextN: no committed target row to seal"; return false; }
    try {
        checked(cudaMemcpyAsync(d.previous, target_residual, HC * N * 4, cudaMemcpyDeviceToDevice, d.cs), "saving NextN hidden state");
        checked(cudaStreamSynchronize(d.cs), "sealing NextN state");
        d.pending = false;
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}

bool NativeNextn::prompt_begin(int64_t pos, int64_t count, PromptView& view, std::string& err) {
    if (!sealed_at(pos) || count <= 0 || count > p_->state.max_cells - pos) {
        err = "native NextN: prompt chunk does not match the sealed frontier";
        return false;
    }
    auto& d = *p_;
    if (cudaStreamSynchronize(d.cs) != cudaSuccess) {
        err = std::string("native NextN: waiting for the drafter before a prompt batch: ") +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }
    view.table = &d.table;
    view.layer = d.g->n_layers;
    view.state = &d.state;
    view.previous = d.previous;
    d.frontier = -1;   // a failed batch leaves no sealable frontier
    return true;
}

bool NativeNextn::prompt_end(int64_t frontier, void* stream, std::string& err) {
    auto& d = *p_;
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        err = std::string("native NextN: the prompt batch: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    d.frontier = frontier;
    d.pending = false;
    return true;
}

bool NativeNextn::sealed_at(int64_t cells) const {
    return p_ && cells >= 0 && !p_->pending && p_->frontier == cells;
}

const QsaState* NativeNextn::kv_state() const { return p_ ? &p_->state : nullptr; }
const float* NativeNextn::previous_residual() const { return p_ ? p_->previous : nullptr; }

size_t NativeNextn::snapshot_state_bytes() const {
    if (!p_) return 0;
    size_t n = 0;
    for (const auto& part : p_->snapshot_parts()) n += part.second;
    return n;
}

bool NativeNextn::snapshot_state_save(int64_t cells, std::vector<uint8_t>& out, std::string& err) const {
    if (cells <= 0 || !sealed_at(cells)) { err = "native NextN: no sealed state to save"; return false; }
    out.resize(snapshot_state_bytes());
    size_t off = 0;
    try {
        for (const auto& [ptr, bytes] : p_->snapshot_parts()) {
            checked(cudaMemcpy(out.data() + off, ptr, bytes, cudaMemcpyDeviceToHost), "saving NextN running state");
            off += bytes;
        }
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}

bool NativeNextn::snapshot_state_restore(int64_t cells, const std::vector<uint8_t>& input, std::string& err) {
    if (!p_ || cells <= 0 || cells > p_->state.max_cells || input.size() != snapshot_state_bytes()) {
        err = "native NextN: incompatible running state";
        return false;
    }
    size_t off = 0;
    try {
        for (const auto& [ptr, bytes] : p_->snapshot_parts()) {
            checked(cudaMemcpyAsync(ptr, input.data() + off, bytes, cudaMemcpyHostToDevice, p_->cs), "restoring NextN running state");
            off += bytes;
        }
        checked(cudaStreamSynchronize(p_->cs), "finishing NextN restore");
        p_->frontier = cells;
        p_->pending = false;
        if (p_->draft_vocab) p_->draft_vocab->active = false;
        return true;
    } catch (const std::exception& e) {
        (void) cudaStreamSynchronize(p_->cs);   // input is owned by the caller, even on a failed transfer
        err = e.what();
        return false;
    }
}

bool NativeNextn::rewind(int64_t cells, const std::vector<uint8_t>& input, std::string& err) {
    if (!p_ || cells <= 0 || !sealed_at(p_->frontier) || cells > p_->frontier ||
        cells / p_->g->idx_block >= p_->state.idx_pooled_rows) {
        err = "native NextN: rewind requires a resident prefix of the sealed state";
        return false;
    }
    return restore_sealed_state(cells, input, err);
}

bool NativeNextn::restore_sealed_state(int64_t cells, const std::vector<uint8_t>& input, std::string& err) {
    if (!p_ || cells <= 0 || cells > p_->state.max_cells ||
        cells / p_->g->idx_block >= p_->state.idx_pooled_rows) {
        err = "native NextN: restore_sealed_state requires a valid cell count";
        return false;
    }
    if (!snapshot_state_restore(cells, input, err)) return false;
    auto& d = *p_;
    // Ensure the open pooled row at `cells / idx_block` holds the restored dead key.
    const int64_t row = cells / d.g->idx_block;
    const size_t key = (size_t) d.g->idx_key_dim;
    if (cudaMemcpyAsync(d.state.idx_pooled + row * key, d.state.idx_dead, key * sizeof(float),
                        cudaMemcpyDeviceToDevice, d.cs) != cudaSuccess || cudaStreamSynchronize(d.cs) != cudaSuccess) {
        d.frontier = -1;
        err = "native NextN: restoring the open pooled row failed";
        return false;
    }
    return true;
}

} // namespace strata::core
