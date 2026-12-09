// src/prefill/mmq_tiles.cu - see include/strata/prefill/moe_mmq.hpp (mmq::run_tiles).  A compact grid over the
// routed experts' actual column tiles: llama.cpp's own MMQ tile body (mul_mat_q_process_tile, ggml-cuda mmq.cuh, MIT)
// with the block -> (expert, column offset) map read from a list instead of blockIdx.y/z over a group's max_rows.
#include "strata/prefill/moe_mmq.hpp"

#include "common.cuh"
#include "mmq.cuh"

#include <cstdio>
#include <cstdlib>

namespace strata::prefill::mmq {

#if defined(GGML_USE_HIP) && defined(STRATA_PHOENIX_ROLE_MMQ)
namespace {

// The non-stream-k MoE branch of mul_mat_q for one listed tile: expert t.x, its rows [t.y, t.y + J).  blockIdx.x is
// the weight row tile; with `x_alt` the row tiles past `nty` use the second matrix (gate then up), written `alt_dst`
// floats further along each destination row.
template <ggml_type type, int J>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, false), ggml_cuda_mmq_get_occupancy(type, J, false))
__global__ void mmq_tiles_kernel(const char* __restrict__ x, const char* __restrict__ x_alt, int nty, int alt_dst,
                                 const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                                 const int32_t* __restrict__ bounds, float* __restrict__ dst,
                                 const int2* __restrict__ tiles, int blocks_per_ne00, int nrows_x, int stride_row_x,
                                 int ncols_y, int stride_col_dst, int stride_channel_x) {
    if (ggml_cuda_mmq_get_config(type, J, false).type == GGML_TYPE_COUNT) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, false) / warp_size;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, false);
    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);

    const int2 t = tiles[blockIdx.y];
    int it = blockIdx.x;
    const char* xs = x;
    float* ds = dst;
    if (it >= nty) {
        it -= nty;
        xs = x_alt;
        ds = dst + alt_dst;
    }
    const int col_low = bounds[t.x] + t.y;
    const int col_diff = bounds[t.x + 1] - col_low;

    extern __shared__ int ids_dst_shared[];
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
        const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
        if (j0 + nwarps * warp_size > J && j >= J) break;
        ids_dst_shared[j] = ids_dst[col_low + j];
    }
    __syncthreads();

    const int offset_y = col_low * sz;
    const int offset_x = t.x * stride_channel_x + it * I * stride_row_x;
    mul_mat_q_process_tile<type, J, false, false>(xs, offset_x, y + offset_y, ids_dst_shared, ds + it * I, nullptr,
                                                  nullptr, stride_row_x, ncols_y, stride_col_dst,
                                                  nrows_x - it * I - 1, col_diff - 1, 0, blocks_per_ne00);
}

template <ggml_type type, int J>
void launch_tiles(const TileLaunch& L, const int2* tiles, int n, cudaStream_t s) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(type, J, false, cc);
    const int nbytes_shared = (int) mmq_get_nbytes_shared(c, cc);
    CUDA_SET_SHARED_MEMORY_LIMIT((mmq_tiles_kernel<type, J>), nbytes_shared);
    const int nty = (int) (L.w_rows / c.I);
    const int qk = ggml_blck_size(type);
    const dim3 grid((unsigned) (L.w_alt ? 2 * nty : nty), (unsigned) n, 1);
    const dim3 block(32, c.nthreads / 32, 1);
    mmq_tiles_kernel<type, J><<<grid, block, nbytes_shared, s>>>(
        (const char*) L.w, (const char*) L.w_alt, nty, (int) L.alt_dst, (const int*) L.xq, L.ids, L.bounds, L.dst,
        tiles, (int) (L.w_cols / qk), (int) L.w_rows, (int) (L.w_cols / qk), (int) L.total_rows, (int) L.ld_dst,
        (int) (L.expert_bytes / ggml_type_size(type)));
}

template <ggml_type type>
bool launch_type(const TileLaunch& L, int J, const int2* tiles, int n, cudaStream_t s) {
    switch (J) {
        case 16: launch_tiles<type, 16>(L, tiles, n, s); return true;
        case 32: launch_tiles<type, 32>(L, tiles, n, s); return true;
        case 48: launch_tiles<type, 48>(L, tiles, n, s); return true;
        case 64: launch_tiles<type, 64>(L, tiles, n, s); return true;
        case 96: launch_tiles<type, 96>(L, tiles, n, s); return true;
        case 128: launch_tiles<type, 128>(L, tiles, n, s); return true;
        default: return false;
    }
}

}  // namespace

bool tiles_supported(int t, int64_t w_rows) {
    if (w_rows % 128 != 0) return false;
    switch ((ggml_type) t) {
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS:
#if defined(STRATA_MMQ_KQUANTS) && !defined(STRATA_KQ_DSO)
        case GGML_TYPE_Q4_K:
#endif
            break;
        default: return false;
    }
    // Every width keeps I, the K tile and the SRAM layout of J=16 and none is stream-k: a column's bits do not depend
    // on the width of the tile it is computed in (the condition whole_tiles checks for the group launches).
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const ggml_cuda_mmq_config c0 = ggml_cuda_mmq_get_config((ggml_type) t, 16, false, cc);
    if (c0.type == GGML_TYPE_COUNT) return false;
    for (int J : {16, 32, 48, 64, 96, 128}) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, false, cc);
        if (c.type == GGML_TYPE_COUNT || c.stream_k || c.I != c0.I || c.K_vram != c0.K_vram ||
            c.sram_layout != c0.sram_layout || mmq_get_nbytes_shared(c, cc) > ggml_cuda_info().devices[id].smpbo)
            return false;
    }
    return true;
}

bool run_tiles(const TileLaunch& L, int J, const void* tiles, int n, void* stream) {
    if (n <= 0) return true;
    const cudaStream_t s = (cudaStream_t) stream;
    const int2* tl = (const int2*) tiles;
    bool ok = false;
    switch ((ggml_type) L.type) {
        case GGML_TYPE_IQ3_XXS: ok = launch_type<GGML_TYPE_IQ3_XXS>(L, J, tl, n, s); break;
        case GGML_TYPE_IQ3_S: ok = launch_type<GGML_TYPE_IQ3_S>(L, J, tl, n, s); break;
        case GGML_TYPE_IQ4_XS: ok = launch_type<GGML_TYPE_IQ4_XS>(L, J, tl, n, s); break;
#if defined(STRATA_MMQ_KQUANTS) && !defined(STRATA_KQ_DSO)
        case GGML_TYPE_Q4_K: ok = launch_type<GGML_TYPE_Q4_K>(L, J, tl, n, s); break;
#endif
        default: break;
    }
    if (!ok) return false;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill mmq tiles: launch failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#else
bool tiles_supported(int, int64_t) { return false; }
bool run_tiles(const TileLaunch&, int, const void*, int, void*) { return false; }
#endif

}  // namespace strata::prefill::mmq
