// include/strata/prefill/moe_mmq.hpp - prompt-speed plan step 2b: the prompt path's experts through llama.cpp's MMQ
// kernels (ggml-cuda mmq.cuh, MIT): the weights stay quantized and the activations are rounded to q8_1, the
// products run on int8 tensor cores.  The dequantize-to-FP16 + cuBLAS path wrote ~10 MB of FP16 per expert and
// multiplied in FP16; this reads the ~1.4-2 MB expert once.  A group of experts is gathered into one buffer
// (`gather_*`, one launch per expert as its blob arrives) and multiplied in one launch per product.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill::mmq {

/// This build has the MMQ path (the ggml sources were available to the build).
bool built();
/// MMQ covers this ggml type (the i-quants and Q2_0 the packs use, Q8_0, NVFP4 unless fp16, and with
/// STRATA_MMQ_KQUANTS the K-quants Q4_K / Q5_K / Q5_1 / Q6_K: Unsloth's UD-Q4_K_XL experts (CUDA), and the dense GGUF
/// projections of the mixed-quant packs through Gemm::native's STRATA_DENSE_MMQ path (HIP). IQ1_M: opt-in
/// STRATA_MMQ_IQ1_M=1 on the pinned gfx1103 q4_lite build.
bool supported(int ggml_type);
/// #420: `supported`, and on every visible GPU llama.cpp's MMQ has a tile for this type and a weight matrix of
/// `w_rows` rows that fits the card's shared memory - the same test its tile choice makes, which aborts the process
/// ("J_best=0") when nothing fits.  false (said once per type) keeps that product on the non-MMQ path.
bool fits(int ggml_type, int64_t w_rows);
/// NVFP4 prompt precision, STRATA_PREFILL_NVFP4: w4a8 (default) - int8 tensor cores, Q8_1 activations, what decode
/// runs at; fp16 - the dequantize + FP16 GEMM path (the reference).
enum class Nvfp4Mode { W4A8, FP16 };
Nvfp4Mode nvfp4_mode();
/// Bytes of one expert's gate+up ([2*n_ff, n_embd]) or down ([n_embd, n_ff]) weights in `ggml_type`.
size_t matrix_bytes(int ggml_type, int64_t rows, int64_t cols);
/// Bytes of `rows` activation rows of `cols` values quantized for MMQ (the row padded to 512 values).
size_t q8_bytes(int64_t rows, int64_t cols);
/// Quantized Q8_1 activation DS layout ID for weight `ggml_type` (two types with the same layout share Q8_1 bytes).
int q8_layout(int ggml_type);

/// Opt-in (STRATA_PHOENIX_SWIGLU_Q8=1): quantize(swiglu(gu)) for split gate/up rows [rows, 2 n_ff] without
/// materializing FP32 H; produces the exact same Q8_1 bytes as swiglu + quantize.  false: not launched.
bool swiglu_quantize(const float* gu, void* xq, int ggml_type, int64_t n_ff, int64_t rows, void* stream);

/// q8_1 activations for MMQ against weights of `ggml_type`: row i of the output is row ids[i] of x (or row i when
/// ids is null); `x` has `ld` floats per row.
void quantize(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld, int64_t rows,
              void* stream);
/// NVFP4 expert tails: GU rows [row0, row0 + nrows) of a group of `n` experts (absolute `bounds`, n + 1 of them,
/// on the device) scaled by their expert's {s_gate, s_up, s_down, 0} (`tails`, 4 floats each, on the device): the
/// gate half by s_gate, the up half by s_up.
void scale_gu_rows(float* gu, int64_t ld, int64_t n_ff, const int32_t* bounds, int n, const float* tails,
                   int64_t row0, int64_t nrows, void* stream);
/// The down product's rows [0, nrows) (`ld` floats each, relative `bounds`) times their expert's s_down - on the FP32
/// output, not folded into up, where the hidden would sit near 1e-5 (FP16-subnormal block scales in q8 formats).
void scale_down_rows(float* d, int64_t ld, const int32_t* bounds, int n, const float* tails, int64_t nrows, void* stream);
/// The rows quantize(x, src, ...) writes for tokens x k_used rows in expert order, written token by token: token t's
/// row of x is quantized once and stored at rows slot[t * k_used + k] (`slot` the inverse of `src`) - the same bytes,
/// a k_used-th of the quantizations (llama.cpp's quantize_scatter_mmq_q8_1_cuda).  STRATA_QUANT_GATHER=1: quantize()
/// over `src`, as before.
void quantize_scatter(const float* x, const int32_t* slot, const int32_t* src, void* xq, int ggml_type, int64_t cols,
                      int64_t ld, int64_t tokens, int k_used, void* stream);

constexpr int kGatherGroupMax = 16;
/// One launch over n experts whose weights lie `expert_bytes` apart from `w`: for expert e, the activation rows
/// [bounds[e], bounds[e+1]) of `xq` (bounds on the device, n+1 entries) times its [w_rows, w_cols] matrix into
/// dst rows of the same indices (`ld_dst` floats apart, via `ids`: dst row = ids[row], an identity table works).
/// `total_rows`: the rows of xq; `max_rows`: the most rows one expert has (the launch grid).
struct Product {
    const void* w = nullptr;
    int type = -1;
    int64_t w_rows = 0, w_cols = 0;
    size_t expert_bytes = 0;
    int n = 0;
    const void* xq = nullptr;
    const int32_t* bounds = nullptr;
    const int32_t* ids = nullptr;
    int64_t total_rows = 0, max_rows = 0;
    float* dst = nullptr;
    int64_t ld_dst = 0;
    /// Original GGUF shards, ordinary gathered routed weights (not aliased roles or dense weights).
    bool original_gguf_group = false;
};

/// A compact-grid routed product (gfx1103 mapped GGUF roles, opt-in STRATA_PHOENIX_MMQ_TILES): one launch per tile
/// width J over a device list of int2 {expert, first row of that expert} tiles, each J rows of the expert's
/// [bounds[e], bounds[e+1]) activation rows (absolute bounds, expert e's weights at w + e * expert_bytes).  Every tile
/// runs llama.cpp's MMQ tile body, so each output element has the bits of the group launches (tiles_supported: all
/// widths share I, the K tile and the SRAM layout, none stream-k).  `w_alt` (may be null): a second matrix whose rows
/// follow w's in the grid and land `alt_dst` floats further along each destination row (gate then up).
struct TileLaunch {
    const void* w = nullptr;
    const void* w_alt = nullptr;
    int64_t alt_dst = 0;
    int type = -1;
    int64_t w_rows = 0, w_cols = 0;
    size_t expert_bytes = 0;
    const void* xq = nullptr;
    const int32_t* bounds = nullptr;
    const int32_t* ids = nullptr;
    int64_t total_rows = 0;
    float* dst = nullptr;
    int64_t ld_dst = 0;
};
bool tiles_supported(int ggml_type, int64_t w_rows);
/// false: J or the type has no tile kernel (nothing launched).
bool run_tiles(const TileLaunch& launch, int J, const void* tiles, int n_tiles, void* stream);
/// Direct-register routed MMQ for experts with 1..4 active rows (`rmax` in {1, 2, 4}) on IQ3_S / IQ3_XXS / IQ4_XS /
/// Q4_K (active by default under STRATA_PHOENIX_MMQ_TILES=1 on gfx1103; STRATA_PHOENIX_MMQ_NARROW_R=0 disables).
/// Preserves exact per-32-val sub-block FP32 FMA order of J=16 MMQ.
bool tiles_narrow_r_supported(int ggml_type, int64_t w_rows);
bool run_tiles_narrow_r(const TileLaunch& launch, int rmax, const void* tiles, int n_tiles, void* stream);
/// Opt-in (STRATA_PHOENIX_Q6K_MUL24=1): dense Q6_K [w_rows, w_cols] times `rows` Q8_1 rows using the narrowest
/// matching J tile (16/32/48/64/96/128) and llama.cpp's WMMA tile with a 24-bit integer scale multiply (exact bits
/// on gfx1103).  false: not launched.
bool run_dense_q6k(const void* w, int64_t w_rows, int64_t w_cols, const void* xq, int64_t rows, float* dst,
                   int64_t ld_dst, void* stream);
/// Opt-in (STRATA_PHOENIX_Q8_NARROW=1): narrow Q8_0 [w_rows <= 16, w_cols] times `rows` Q8_1 rows with the MMQ
/// tile's exact per-output arithmetic on gfx1103 without the 64/128-row fallback tile.  false: not launched.
bool run_q8_narrow(const void* w, int64_t w_rows, int64_t w_cols, const void* xq, int64_t rows, float* dst,
                   int64_t ld_dst, void* stream);
/// Opt-in (STRATA_PHOENIX_HC_WRITE_Q8=1): gr_write_norm_rs (f16img=2) straight into D4 Q8_1 activation blocks for
/// the next half's Q8_0 HC down/inject without writing or reading xn16. The stock mode (no Rb) is exact on gfx1103.
/// In the admitted frontier policy, Rb holds the BF16 residual: store to Rb on bridge-out, restore to R on bridge-in,
/// or update Rb in place when R is null. False means no kernel was launched.
bool gr_write_norm_rs_d4(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm, float eps,
                         float* rs_out, void* xq, int64_t T, int64_t N, int64_t HC, void* stream,
                         uint16_t* Rb = nullptr, bool bridge_in = false);
/// True only for the enabled frontier policy on a supported device.
bool hc_bridge_device();
/// Opt-in (STRATA_PHOENIX_HC_SILU_Q8=1): gr_silu_f16 straight into D4 Q8_1 activation blocks for HC up (Q6_K, K=256)
/// without writing or reading lo16.  Exact bits on gfx1103.  false: not launched.
bool gr_silu_d4(const float* lo, void* xq, int64_t T, int64_t LR, int64_t HC, void* stream);

/// The launch context (llama.cpp's MMQ keeps a small scratch pool for its stream-k fixup).  One per prompt path.
class Context {
public:
    Context();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    void run(const Product& p, void* stream);

private:
    void* ctx_ = nullptr;
};

/// A GGUF-native expert (gate at `gate`, up at `up`, down at `down`, each its GGUF rows) into a group buffer's
/// slot: gate rows then up rows at `gu_dst`, down at `d_dst`.
/// `tail` (16 bytes, may be null) goes to `tail_dst`; `zero_bytes` zeroed right after gu_dst's and d_dst's copies
/// (the MMQ tail after a group's last expert).
void gather_native(const void* gate, const void* up, size_t gu_half_bytes, const void* down, size_t d_bytes,
                   void* gu_dst, void* d_dst, void* stream, const void* tail = nullptr, void* tail_dst = nullptr,
                   size_t zero_bytes = 0);
/// gather_native for an MMQ group's experts [first, n) in ONE launch: expert q's blob (`blob[q]`; gate at +0, up at
/// +up_off, down at +down_off) to gu_dst + q * gu_stride and d_dst + q * d_stride - the same bytes as one gather_native
/// each.  Every pointer, offset and size 16-byte aligned (false otherwise: nothing launched, gather one at a time).
/// NVFP4: `tail_off` (0 = none) is each blob's 16-byte tail, copied to tail_dst + 16 q; `zero_bytes` are zeroed after
/// the last expert's gu and d slots (the MMQ tail).
struct GatherGroup {
    const uint8_t* blob[kGatherGroupMax] = {};
    int first = 0, n = 0;
};
bool gather_native_group(const GatherGroup& g, size_t up_off, size_t gu_half_bytes, size_t down_off, size_t d_bytes,
                         void* gu_dst, size_t gu_stride, void* d_dst, size_t d_stride, void* stream,
                         size_t tail_off = 0, void* tail_dst = nullptr, size_t zero_bytes = 0);
/// A Strata-pack Q2_0 expert blob (codes and fp16 scales in separate planes, gate/up rows interleaved) into GGUF
/// Q2_0 blocks: gate/up [1280, 2560] at `gu_dst` (rows stay interleaved), down [2560, 640] at `d_dst`.  Same values.
void gather_strata_q2(const uint8_t* blob, void* gu_dst, void* d_dst, void* stream);

/// h[r, k] = silu(gate) * up of GU rows [2 n_ff wide]: interleaved (gate 2k, up 2k+1: the Strata pack) or split
/// (gate k, up n_ff + k: GGUF).  FP32 out (the down product's quantizer reads floats).
void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream);
/// swiglu of an NVFP4 group's gate/up rows (split halves) with scale_gu_rows' scales applied as they are read.
void swiglu_scaled(const float* gu, float* h, int64_t rows, int64_t n_ff, const int32_t* bounds, int n,
                   const float* tails, int64_t row0, void* stream);
/// sd[r] = the s_down of row r's expert (group-local bounds): the combine applies it as it reads the row.
void down_row_scales(float* sd, const int32_t* bounds, int n, const float* tails, int64_t nrows, void* stream);

/// dst[i] = i for i < n (the identity row map MMQ's MoE mode writes through).
void iota(int32_t* dst, int64_t n, void* stream);

#if defined(STRATA_RDNA2_EXACT_PREFILL)
/// Private dense HC inject leaf; xq is the direct, contiguous D4 activation image, not routed MMQ.
bool hc_q8_narrow(const void* w, int type, int64_t n, int64_t k, int64_t T, const void* xq, float* dst,
                  int64_t ld, void* stream);

// Native Qwen4 HC up→mix; check readiness before modifying scratch.
bool hc_upmix_rdna2_ready();
void hc_upmix_rdna2(const void* w, const void* q, const float* xn, float* mixed, uint16_t* mixed16,
                    uint16_t* mixed_h, uint16_t* mixed_lo, int T, bool act_f16, void* stream);
#endif

/// y[i] = float(x[i]) for FP16 bits x.
void f16_to_f32(const uint16_t* x, float* y, int64_t n, void* stream);
/// Quantize contiguous FP16 rows [rows, cols] directly into MMQ Q8_1 blocks (bitwise identical to f16_to_f32 + quantize).
void quantize_f16(const uint16_t* x, void* xq, int t, int64_t cols, int64_t rows, void* stream);
#if defined(STRATA_RDNA2_EXACT_PREFILL)
/// Dense-only leaf. Caller has just built the original direct D4 activation image on stream.
/// False means no launch; use the existing pinned dense product.
bool try_dense_q6_dual(const void* w, int type, int64_t n, int64_t k, int64_t t,
                       const void* xq, float* dst, int64_t ld, void* stream);
/// Dense-only leaf. Caller has just built the original direct DS4 activation image on stream.
/// False means no launch; use the existing pinned dense product.
bool try_dense_q5_wide(const void* w, int type, int64_t n, int64_t k, int64_t t,
                       const void* xq, float* dst, int64_t ld, void* stream);
#endif
/// dst = {0, rows} (the bounds of one matrix; dst on the device).
void set_bounds(int32_t* dst, int32_t rows, void* stream);

/// The bytes past a [rows, cols] matrix that its last row's final K tile reads (the largest over-read of any
/// config on any visible GPU): 72 for IQ4_NL and 136 for Q8_0 at 640 columns, 0 for IQ3_S at 2560 (sm_86).  0 without MMQ.
size_t overread_bytes(int ggml_type, int64_t cols);
/// Every launch of `n_experts` experts of [w_rows, *] `ggml_type` weights computes each output tile in one block
/// with no stream-k K split, and every tile width has the same I/K tiles and SRAM layout, on every visible GPU - so an
/// expert's rows get the same bits in any such launch, whatever its group-mates and max_rows (STRATA_MMQ_GROUP_SORT).
/// 160 or 320 tiles per column tile on 82 SMs: yes; 108 or 128 SMs: no (stream-k splits the few-tile launches).
/// matched_role_groups is for the pinned gfx1103 split-role path: it keeps each staged group's max_rows.
bool whole_tiles(int ggml_type, int64_t w_rows, int n_experts, bool matched_role_groups = false);

}  // namespace strata::prefill::mmq
