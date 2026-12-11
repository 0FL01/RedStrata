// include/strata/prefill/gemm.hpp - plan v0.3 P5: the batched projections of prompt processing.
//
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W row-major (the GGUF / pack layout)
// and FP32 outputs.  Weights are BF16 on the device - either already (the pack's BF16 tensors) or dequantized from
// their native GGUF blocks into a reusable scratch (`dequant_bf16`) right before the product - and activations are
// rounded to BF16, which is also what llama.cpp's batched CUDA path does.  Tensor-core GEMM through cuBLAS.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::prefill {

/// STRATA_F16_RANGE: count what the gfx103x FP16 route converts on this device - the BF16 weights to FP16 (slot 0)
/// and the FP16 GEMM outputs widened to FP32 (slot 1): the largest |value| and how many were beyond 65504 or not
/// finite.  gemm_f16_range_read returns them (and resets when asked); false where the route does not exist (CUDA).
void gemm_set_f16_range(bool on);
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset);


class Gemm {
public:
    Gemm() = default;
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    /// `scratch_elems`: BF16 elements of the dequantization scratch (the largest weight dequantized at once).
    bool init(void* stream, int64_t scratch_elems, std::string& err);
    /// The same with caller-owned device buffers (the prompt path borrowing expert-cache slots).
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                       std::string& err);

    /// Y[T, N] (fp32, row stride ldy) = X[T, K] (bf16, row-major) . W[N, K]^T (bf16, row-major).  `beta` = 1 adds.
    void bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
              float beta = 0.0f, int64_t ldx = 0);

    /// Y = X . W^T with both in FP16 (bits).
    void f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
             float beta = 0.0f);

    /// W given as native GGUF blocks of `ggml_type`, dequantized to FP16 in the scratch, X in FP16.  `ldx` (> K) is
    /// X's padded row stride, taken only by STRATA_PF_PAD's path (0 = K).
    /// On an MMQ build a beta = 0 product whose type is covered, whose K is a multiple of 256 values and whose matrix fits
    /// the card's shared memory runs through llama.cpp's int8 MMQ instead (opt-in: STRATA_DENSE_MMQ=1).
    void native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy = 0, float beta = 0.0f, int64_t ldx = 0, bool reuse_xq = false);

    /// Native Qwen4 HC up→mix. Returns false without launching if stock direct MMQ is ineligible.
    bool try_native_hc_up_mix(const uint16_t* X, int ggml_type, const void* W, int64_t T, int64_t N, int64_t K,
                              const float* xn, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, uint16_t* mixed_lo);

    /// Call only for dense HC inject after its down product prepared the matching direct D4 workspace.
    bool try_native_hc_inject_q8(const uint16_t* X, int64_t ldx, int type, const void* W, float* Y, int64_t T,
                                 int64_t N, int64_t K, int64_t ldy);

    /// Resolve the per-instance dense-MMQ backing using the same allocator as the lazy path. Zero means no MMQ.
    int64_t admit_dense_mmq(const uint16_t* X);
    /// Drop cached quantized activation state (call after overwriting an FP16 activation buffer in place).
    void invalidate_mmq_cache() { mmq_last_x_ = nullptr; }
    /// Opt-in (STRATA_PHOENIX_HC_WRITE_Q8=1): gr_write_norm_rs straight into the dense-MMQ D4 workspace for the next
    /// half's Q8_0 HC down/inject (`xn16` is used only as cache key, never written).  false: nothing launched.
    bool try_gr_write_norm_rs_d4(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm,
                                 float eps, float* rs_out, const uint16_t* xn16, int64_t T, int64_t N, int64_t HC,
                                 int next_down_type, int64_t next_down_n, int64_t next_down_k,
                                 int next_inj_type, int64_t next_inj_n, int64_t next_inj_k,
                                uint16_t* Rb = nullptr, bool bridge_in = false);
    // Observe the existing workspace only; never allocate extra memory for this policy.
    bool hc_bridge_ready(const uint16_t* X, int64_t T, const uint16_t* Rb, size_t rb_bytes) const;
    bool hc_bridge_consume_q8(const uint16_t* X, const void* W, float* Y, int64_t T, int64_t N);
    /// Opt-in (STRATA_PHOENIX_HC_SILU_Q8=1): gr_silu_f16 straight into the dense-MMQ D4 workspace for HC up Q6_K
    /// (`lo16` is used only as cache key, never written).  false: nothing launched.
    bool try_gr_silu_d4(const float* lo, const uint16_t* lo16, int64_t T, int64_t LR, int64_t HC, int up_type,
                        int64_t up_n, int64_t up_k);
    /// Call only after the released native HC norm path admits the device and runtime mode.
    bool try_native_hc_norm_d4(const float* R, const float* norm, float eps, float* xn, const uint16_t* xn16,
                               int64_t T, int down_type, const void* down, int64_t down_n, int64_t down_k, float* lo,
                               int inj_type, const void* inj, int64_t inj_n, int64_t inj_k, float* inject);

    /// HIP gfx103x (prompt_f16()): bf16() takes X as the FP16 image the prompt path's kernels write (set_act_f16),
    /// and bf16() / f16() / native() run the GEMM with FP16 out (rocBLAS's tuned kernels there), widened in place in
    /// Y's own rows.  Off (default): every call is what it was.  Set by Prefill::init, together with set_act_f16.
    void set_f16_io(bool on) { f16_io_ = on; }

    /// Caller-owned buffers only: the scratch and workspace moved (the prompt path laid its buffers out again).
    void rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes);

    uint16_t* scratch() const { return scratch_; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }

private:
    void* handle_ = nullptr;
    void* stream_ = nullptr;
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    void* workspace_ = nullptr;
    bool external_ = false;
    void* hipblaslt_state_ = nullptr;
    void* rocblas_state_ = nullptr;   // HIP: the rocBLAS solution table of f16_inplace (STRATA_ROCBLAS_TUNING)
    bool f16_io_ = false;
    /// cuBLAS 12 answers the default FP16 algorithm of a few (N, K) shapes with CUBLAS_STATUS_INTERNAL_ERROR once
    /// another CUDA device in the process has initialized its context (issue #1650, Turing + Pascal).  A fixed
    /// algorithm (ALGO2) survives that state, but is markedly slower for the wide shapes, so only the shapes that
    /// fail move, and they are remembered here ((K << 32) | N, up to kF16AlgoSlots).  CUDA only.
    static constexpr int kF16AlgoSlots = 32;
    int64_t f16_algo_shape_[kF16AlgoSlots] = {};
    int f16_algo_n_ = 0;
    // RDNA2 (gfx103x, HIP): the product as an SGEMM on FP32 copies (tc_w_, tc_x_); false: the native call runs (gemm.cu)
    bool rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                     float beta, bool bf16);
    // RDNA2: FP32 copies of the weight and an activation slice (Gemm::rdna2_sgemm), sized in 2-byte elements.
    uint16_t* tc_w_ = nullptr;
    int64_t tc_w_elems_ = 0;
    uint16_t* tc_x_ = nullptr;
    int64_t tc_x_elems_ = 0;
    bool native_mmq(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                    int64_t ldy, bool reuse_xq = false, bool require_cached_xq = false);
    void* mmq_ctx_ = nullptr;
    void* mmq_buf_ = nullptr;
    int64_t mmq_cap_rows_ = 0;
    const uint16_t* mmq_last_x_ = nullptr;
    int mmq_last_type_ = -1;
    int64_t mmq_last_t_ = 0;
    int64_t mmq_last_k_ = 0;
    bool mmq_failed_ = false;
    /// Y = X . W^T with FP16 out, written into Y's own rows and widened there (no buffer): prompt_f16() only.
    void f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                     int64_t ldx = 0);
};

/// HIP on gfx103x (RDNA2), for the current device: rocBLAS's tuned GEMMs there are FP16 in -> FP16 out only (FP16 or
/// BF16 in -> FP32 out runs ~6x slower), so the prompt path's 16-bit GEMMs run in FP16 (Gemm::set_f16_io,
/// set_act_f16).  Cached per device (a layer split can mix cards).  STRATA_HIP_PROMPT_F16=0/1 overrides.
bool prompt_f16();



}  // namespace strata::prefill
