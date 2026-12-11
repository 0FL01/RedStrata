// include/strata/prefill/moe_fused_iq.hpp - #136: the fused int8 prompt experts (moe_fused.hpp) for the native GGUF
// packs (tools/iq_pack.py: an expert is its raw GGUF slices [gate rows | up rows | down rows], formats per layer in
// expert_layout().fmt), opt-in with the same STRATA_PF_FUSED=1 (NVIDIA sm_80 and newer; sm_75 and HIP: MMQ).
//
// The grouping on the GPU (fused::group), the per-expert pointers (fused::Batch: a cache slot or a ring slot, no
// gather) and the launch shape are the Q2_0 path's.  What differs is the load stage: the i-quant blocks are decoded to
// int8 in shared memory before the mma (codebook and sign lookups, as llama.cpp's MMQ load_tiles does), with the
// block's scale per 32 (or per 16: IQ2_XS, IQ2_S, multiplied at m16n8k16) beside them.  The activations and H are
// int8 per 32 values in their natural order here (quantize_act_native), not the Q2_0 path's permuted one.
//
// Covered: gate/up IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS; down Q2_0, IQ4_NL - every layer of the IQ2_XS,
// IQ3_XXS and IQ3_S packs but not IQ1_M. Other layers keep MMQ where available.
#pragma once

#include "strata/prefill/moe_fused.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels { struct NativeExpertRoles; }

namespace strata::prefill::fused {

struct RoleTile {
    int32_t expert;
    int32_t row0;
    int32_t nrows;
    int32_t pad;
};

/// One layer's native expert geometry (cpu::NativeFmt's fields the kernels read; n_embd and n_ff are the compiled geometry's: 2560 and 640 for Flash-Next).
struct NativeGeom {
    int gu_type = -1, d_type = -1;    ///< ggml types
    size_t gu_row = 0, d_row = 0;     ///< bytes per gate/up row and per down row
    size_t up_off = 0, down_off = 0;  ///< inside the blob
};

/// True when direct-role FP16 WMMA MoE prefill (STRATA_UMA_MOE_WMMA=1, gfx11 HIP) covers (gu_type, d_type).
bool role_wmma_supported(int gu_type, int d_type);

/// Direct GGUF role-pointer FP16 WMMA MoE prefill:
///   - Fused gate + up + SiLU from X_f16 (indexed by src_dev) -> FP16 H (stored in h_buf)
///   - Down from FP16 H -> FP32 dm
/// Reads original mapped GGUF gate/up/down pointers directly from `layer_roles[expert]`.
void experts_role_wmma_f16(const strata::kernels::NativeExpertRoles* layer_roles, const NativeGeom& g,
                           const RoleTile* tiles, int n_tiles, const uint16_t* x_f16, const int32_t* src_dev,
                           void* h_buf, float* dm, int64_t n_embd, int64_t n_ff, void* stream);

/// Phoenix frontier only: the paired K3 path stores Down as contiguous BF16 bits.
/// Both expert dimensions must be K256-aligned; callers must qualify the gfx1103 device.
/// This entry point requires ordinary tiles of at most 64 routed rows.
void experts_role_k3_bf16_dm(const strata::kernels::NativeExpertRoles* layer_roles, const NativeGeom& g,
                             const RoleTile* tiles, int n_tiles, const uint16_t* x_f16, const int32_t* src_dev,
                             void* h_buf, uint16_t* dm, int64_t n_embd, int64_t n_ff, void* stream);

/// Same BF16 output, with tiles bucketed by row count: first n32 tiles up to 32 rows,
/// then n64 tiles with 33–64 rows, then the remaining tiles with 65–128 rows.
/// Bucketing changes only launch order, not each tile's original routed row0.
void experts_role_k3_bf16_span(const strata::kernels::NativeExpertRoles* layer_roles, const NativeGeom& g,
                               const RoleTile* tiles, int n_tiles, int n32, int n64, const uint16_t* x_f16,
                               const int32_t* src_dev, void* h_buf, uint16_t* dm, int64_t n_embd, int64_t n_ff,
                               void* stream);

/// enabled() (STRATA_PF_FUSED=1 on sm_80+), and the kernels cover this gate/up and down pair on this device.
bool native_supported(int gu_type, int d_type);

/// x [rows][cols] FP32 -> `xa` (act_bytes(rows, cols)): int8 per 32 values in natural order, the native kernels' form.
void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);

/// experts() for native blobs: b.blob[e - e0] is the native blob of expert e (gate at 0, up at g.up_off, down at
/// g.down_off; 2-byte aligned).  `xa` from quantize_act_native; H in `ha` (act_bytes(n, n_ff)); down into `dm` at the
/// rows of `group`. The prompt path's buffers use Alloc's 256-byte alignment.
void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream);

}  // namespace strata::prefill::fused
