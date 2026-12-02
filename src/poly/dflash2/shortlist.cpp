#include "shortlist.hpp"
#include "../cpu_experts.hpp"

#include <algorithm>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define STRATA_DFLASH2_VNNI_TARGET "avx512f,avx512bw,avx512vnni,f16c"
#endif

namespace dflash2 {
namespace {

bool better(Candidate a, Candidate b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

struct Heap {
    std::span<Candidate> out;
    int size = 0;

    bool full() const { return size == static_cast<int>(out.size()); }

    void add(Candidate candidate) {
        if (!std::isfinite(candidate.logit)) return;
        if (!full()) {
            out[size++] = candidate;
            if (full()) std::make_heap(out.begin(), out.end(), better);
        } else if (better(candidate, out.front())) {
            std::pop_heap(out.begin(), out.end(), better);
            out.back() = candidate;
            std::push_heap(out.begin(), out.end(), better);
        }
    }

    int finish() {
        if (full()) std::sort_heap(out.begin(), out.end(), better);
        else std::sort(out.begin(), out.begin() + size, better);
        return size;
    }
};

#if defined(STRATA_DFLASH2_VNNI_TARGET)
[[gnu::target("avx512f")]]
int scan16(Heap& heap, const float* logits, int i) {
    for (; i + 16 <= vocab; i += 16) {
        const auto values = _mm512_loadu_ps(logits + i);
        // Later IDs cannot displace an equal score. An older threshold within the
        // current vector can admit extra work, but cannot skip a better candidate.
        unsigned mask = _mm512_cmp_ps_mask(values, _mm512_set1_ps(heap.out.front().logit), _CMP_GT_OQ);
        while (mask) {
            const int id = i + std::countr_zero(mask);
            heap.add({id, logits[id]});
            mask &= mask - 1;
        }
    }
    return i;
}

constexpr int superblocks = hidden / 256;
constexpr int half_lanes = 16;

// Store the two four-code fragments, their sum, and scale for each gfx1103 lane.
struct alignas(64) InputHalf {
    std::array<uint32_t, half_lanes> first, second;
    std::array<float, half_lanes> scale, sum;
};
using Input = std::array<std::array<std::array<InputHalf, 2>, shortlist_proposals>, superblocks>;

uint32_t load32(const uint8_t* src) {
    uint32_t value;
    std::memcpy(&value, src, sizeof(value));
    return value;
}

[[gnu::target(STRATA_DFLASH2_VNNI_TARGET)]]
void prepare(std::span<const uint8_t, shortlist_q8_bytes> bytes, Input& input) {
    constexpr int stride = shortlist_q8_bytes / shortlist_proposals;
    for (int sb = 0; sb < superblocks; ++sb) {
        for (int col = 0; col < shortlist_proposals; ++col) {
            for (int group = 0; group < 8; ++group) {
                const auto* src = bytes.data() + col * stride + (8 * sb + group) * q8_1_block_bytes;
                uint16_t half_scale;
                std::memcpy(&half_scale, src, sizeof(half_scale));
                const float scale = _cvtsh_ss(half_scale);
                auto& half = input[sb][col][group / 4];
                for (int part = 0; part < 4; ++part) {
                    const int lane = (group % 4) * 4 + part;
                    const auto* codes = src + 4 + 8 * part;
                    half.first[lane] = load32(codes);
                    half.second[lane] = load32(codes + 4);
                    half.scale[lane] = scale;
                    int sum = 0;
                    for (int k = 0; k < 8; ++k) sum += std::bit_cast<int8_t>(codes[k]);
                    half.sum[lane] = static_cast<float>(sum);
                }
            }
        }
    }
}

struct WeightHalf {
    __m512i first, second;
    __m512 scale, min;
};

// Gather even/odd dwords separately so each VNNI lane owns the same two
// fragments as the corresponding gfx1103 lane in native_rdna3_q5_head.
template<int Half>
[[gnu::target(STRATA_DFLASH2_VNNI_TARGET), gnu::always_inline]] inline
WeightHalf decode(const uint8_t* block, __m512i high, __m512i scales, __m512i mins, float d, float dmin) {
    const auto nibbles = _mm512_loadu_si512(block + 48 + 64 * Half);
    const auto mask = _mm512_set1_epi8(15);
    const auto bits = _mm512_srlv_epi32(high,
        _mm512_mask_set1_epi32(_mm512_set1_epi32(4 * Half), 0xff00, 4 * Half + 2));
    const auto even = _mm512_or_si512(_mm512_and_si512(nibbles, mask),
        _mm512_slli_epi32(_mm512_and_si512(bits, _mm512_set1_epi8(1)), 4));
    const auto odd = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(nibbles, 4), mask),
        _mm512_slli_epi32(_mm512_and_si512(bits, _mm512_set1_epi8(2)), 3));
    const auto first = _mm512_setr_epi32(0, 2, 4, 6, 16, 18, 20, 22, 8, 10, 12, 14, 24, 26, 28, 30);
    const auto second = _mm512_add_epi32(first, _mm512_set1_epi32(1));
    const auto repeat = _mm512_setr_epi32(4 * Half, 4 * Half, 4 * Half, 4 * Half,
        4 * Half + 1, 4 * Half + 1, 4 * Half + 1, 4 * Half + 1,
        4 * Half + 2, 4 * Half + 2, 4 * Half + 2, 4 * Half + 2,
        4 * Half + 3, 4 * Half + 3, 4 * Half + 3, 4 * Half + 3);
    return {
        _mm512_permutex2var_epi32(even, first, odd), _mm512_permutex2var_epi32(even, second, odd),
        _mm512_mul_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(_mm512_permutexvar_epi32(repeat, scales))),
        _mm512_mul_ps(_mm512_set1_ps(dmin), _mm512_cvtepi32_ps(_mm512_permutexvar_epi32(repeat, mins))),
    };
}

[[gnu::target(STRATA_DFLASH2_VNNI_TARGET), gnu::always_inline]] inline
__m512 accumulate(const WeightHalf& w, const InputHalf& x, __m512 acc) {
    const auto dot = _mm512_dpbusd_epi32(
        _mm512_dpbusd_epi32(_mm512_setzero_si512(), w.first, _mm512_load_si512(x.first.data())),
        w.second, _mm512_load_si512(x.second.data()));
    // The gfx1103 kernel rounds the minimum product, contracts the scale term
    // with subtraction, and issues a second FMA into the per-lane accumulator.
    const auto minimum = _mm512_mul_ps(w.min, _mm512_load_ps(x.sum.data()));
    const auto scaled = _mm512_fmsub_ps(w.scale, _mm512_cvtepi32_ps(dot), minimum);
    return _mm512_fmadd_ps(_mm512_load_ps(x.scale.data()), scaled, acc);
}

[[gnu::target(STRATA_DFLASH2_VNNI_TARGET), gnu::always_inline]] inline
__m512 reduce16(__m512 v) {
    v = _mm512_add_ps(v, _mm512_shuffle_ps(v, v, 0xb1)); // DPP row_xmask:1
    v = _mm512_add_ps(v, _mm512_shuffle_ps(v, v, 0x4e)); // :2
    v = _mm512_add_ps(v, _mm512_shuffle_f32x4(v, v, 0xb1)); // :4
    return _mm512_add_ps(v, _mm512_shuffle_f32x4(v, v, 0x4e)); // :8
}

[[gnu::target(STRATA_DFLASH2_VNNI_TARGET)]]
void project(const uint8_t* weights, const Input& input, std::span<const int32_t> ids,
             std::size_t first, std::size_t last, float* out) {
    const auto mask6 = _mm_set1_epi8(63);
    const auto mask4 = _mm_set1_epi8(15);
    const auto mask_hi = _mm_set1_epi8(0x30);
    for (std::size_t row = first; row < last; ++row) {
        const auto* weight = weights + std::size_t(ids[row]) * shortlist_weight_row_bytes;
        __m512 acc[shortlist_proposals][2]{};
        for (int sb = 0; sb < superblocks; ++sb) {
            const auto* b = weight + sb * q5_k_block_bytes;
            // Eight 6-bit scales and minima in three packed 4-byte words.
            const auto s0 = _mm_cvtsi32_si128(static_cast<int>(load32(b + 4)));
            const auto s1 = _mm_cvtsi32_si128(static_cast<int>(load32(b + 8)));
            const auto s2 = _mm_cvtsi32_si128(static_cast<int>(load32(b + 12)));
            const auto scales = _mm_unpacklo_epi32(_mm_and_si128(s0, mask6),
                _mm_or_si128(_mm_and_si128(s2, mask4), _mm_and_si128(_mm_srli_epi32(s0, 2), mask_hi)));
            const auto mins = _mm_unpacklo_epi32(_mm_and_si128(s1, mask6),
                _mm_or_si128(_mm_and_si128(_mm_srli_epi32(s2, 4), mask4),
                             _mm_and_si128(_mm_srli_epi32(s1, 2), mask_hi)));
            const auto sc = _mm512_cvtepu8_epi32(scales);
            const auto mn = _mm512_cvtepu8_epi32(mins);
            uint16_t dh, mh;
            std::memcpy(&dh, b, sizeof(dh));
            std::memcpy(&mh, b + 2, sizeof(mh));
            const float d = _cvtsh_ss(dh), dmin = _cvtsh_ss(mh);
            const auto high = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16)));
            const auto lo = decode<0>(b, high, sc, mn, d, dmin);
            for (int col = 0; col < shortlist_proposals; ++col) acc[col][0] = accumulate(lo, input[sb][col][0], acc[col][0]);
            const auto hi = decode<1>(b, high, sc, mn, d, dmin);
            for (int col = 0; col < shortlist_proposals; ++col) acc[col][1] = accumulate(hi, input[sb][col][1], acc[col][1]);
        }
        for (int col = 0; col < shortlist_proposals; ++col) {
            const auto lo = _mm512_castps512_ps128(reduce16(acc[col][0]));
            const auto hi = _mm512_castps512_ps128(reduce16(acc[col][1]));
            out[col * ids.size() + row] = _mm_cvtss_f32(_mm_add_ss(lo, hi)); // lane 0 + 16
        }
    }
}
#endif

} // namespace

void Shortlist::note(const float* logits) {
    if (!logits || pending_size_ == static_cast<int>(pending_.size()))
        throw std::logic_error("DFlash2 CPU shortlist: invalid target logit lifetime");
    pending_[pending_size_++] = logits;
}

void Shortlist::flush() {
    for (int r = 0; r < pending_size_; ++r) {
        const float* logits = pending_[r];
        auto& row = archive_[next_];
        Heap heap{row.candidates};
        int i = 0;
        for (; i < vocab && !heap.full(); ++i) heap.add({i, logits[i]});
#if defined(STRATA_DFLASH2_VNNI_TARGET)
        if (heap.full() && __builtin_cpu_supports("avx512f")) i = scan16(heap, logits, i);
#endif
        for (; i < vocab; ++i) heap.add({i, logits[i]});
        row.size = heap.finish();
        next_ = (next_ + 1) % depth;
        size_ = std::min(size_ + 1, depth);
    }
    pending_size_ = 0;
}

std::span<const int32_t> Shortlist::gather() {
    flush();
    std::bitset<vocab> seen;
    int count = 0;
    const auto add = [&](int32_t id) {
        if (id < 0 || id >= vocab || seen[id]) return;
        seen.set(id);
        ids_[count++] = id;
    };
    for (int i = 1; i <= size_; ++i) {
        const auto& row = archive_[(next_ + depth - i) % depth];
        for (int j = 0; j < row.size; ++j) add(row.candidates[j].id);
    }
    for (auto it = history_.rbegin(); it != history_.rend() && count < shortlist_cap; ++it) add(*it);
    return {ids_.data(), static_cast<std::size_t>(count)};
}

bool cpu_shortlist_supported() {
#if defined(STRATA_DFLASH2_VNNI_TARGET)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

bool shortlist_top(const uint8_t* weights, std::span<const uint8_t, shortlist_q8_bytes> bytes,
                   std::span<const int32_t> ids, ShortlistTop& top, strata::poly::Workers* workers, int jobs) {
#if defined(STRATA_DFLASH2_VNNI_TARGET)
    if (ids.size() < top_k || ids.size() > shortlist_cap) return false;
    Input input;
    prepare(bytes, input);
    std::array<float, shortlist_proposals * shortlist_cap> logits;
    jobs = workers ? std::min(jobs, workers->threads()) : 1;
    const auto compute = [&](int job) {
        project(weights, input, ids, ids.size() * job / jobs, ids.size() * (job + 1) / jobs, logits.data());
    };
    if (jobs == 1) compute(0);
    else workers->run(jobs, std::cref(compute));

    for (int col = 0; col < shortlist_proposals; ++col) {
        Heap heap{std::span(top).subspan(col * top_k, top_k)};
        for (std::size_t i = 0; i < ids.size(); ++i) heap.add({ids[i], logits[col * ids.size() + i]});
        if (heap.finish() != top_k) return false;
    }
    return true;
#else
    (void)weights; (void)bytes; (void)ids; (void)top; (void)workers; (void)jobs;
    return false;
#endif
}

} // namespace dflash2
