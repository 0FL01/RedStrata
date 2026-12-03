// Exact IQ gate/up slot variants vs stock, on real GGUF expert bytes (gfx1103). Includes iq_kernels.cu verbatim.
// usage: iq_variants GGUF OFFSET TYPE NEXP MODE(dev|map) ITERS
#include "../src/src/kernels/cuda/iq_kernels.cu"
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <vector>
#include <random>
#include <algorithm>
#include <cstring>
using namespace strata::kernels;
namespace v {
template<int TY>
__device__ __forceinline__ float call(const uint8_t* row, const block_q8_1* x, int k) {
    using F = Fmt<TY>;
    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
    const auto* xb = x + kbx * (F::qk / 32);
    if constexpr (TY == 16) return vec_dot_iq2_xxs_q8_1<true>(row, xb, kbx, iqs);
    else if constexpr (TY == 17) return vec_dot_iq2_xs_q8_1<true>(row, xb, kbx, iqs);
    else if constexpr (TY == 18) return vec_dot_iq3_xxs_q8_1<true>(row, xb, kbx, iqs);
    else if constexpr (TY == 21) return vec_dot_iq3_s_q8_1<true>(row, xb, kbx, iqs);
    else if constexpr (TY == 22) return vec_dot_iq2_s_q8_1<true>(row, xb, kbx, iqs);
    else return F::dot(row, xb, kbx, iqs);
}
// 72 calls/row = 2 full passes + 8 leftover; 4 rows/wave packs the 4x8 leftovers into one pass.
// Per logical lane the FP32 order is unchanged: ((0 + c[l]) + c[l+32]) + c[l+64]; then the stock XOR tree.
// Exact: the third term of logical lane l is fma'd into its own accumulator, which is moved, not the product.
// Interleave=true: wave w of the block takes rows base + 4*r + w, so the 4 waves move over adjacent rows together.
template<int TY, bool Interleave>
__global__ void __launch_bounds__(128) bal4(MmvqSlots s, size_t rb) {
    const int lane = threadIdx.x, wave = threadIdx.y;
    const int base = blockIdx.x * 16;
    auto rowof = [&](int r) { return Interleave ? base + 4 * r + wave : base + 4 * wave + r; };
    const auto* w = (const uint8_t*) s.w[blockIdx.y];
    const auto* x = (const block_q8_1*) s.x[blockIdx.y];
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint8_t* wr = w + size_t(rowof(r)) * rb;
        acc[r] = 0.0f;
        acc[r] += call<TY>(wr, x, lane);
        acc[r] += call<TY>(wr, x, lane + 32);
    }
    const int mr = lane >> 3, ml = lane & 7;
    float a0 = __shfl(acc[0], ml, 32), a1 = __shfl(acc[1], ml, 32), a2 = __shfl(acc[2], ml, 32), a3 = __shfl(acc[3], ml, 32);
    float mine = mr == 0 ? a0 : mr == 1 ? a1 : mr == 2 ? a2 : a3;
    mine += call<TY>(w + size_t(rowof(mr)) * rb, x, 64 + ml);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float back = __shfl(mine, r * 8 + (lane & 7), 32);
        if (lane < 8) acc[r] = back;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float o = rdna3_slot_sum(acc[r]);
        if (lane == 0) s.y[blockIdx.y][rowof(r)] = o;
    }
}

// Stock order and tree, plus a prologue that issues the wave's whole row (rb bytes) as coalesced dword loads.
template<int TY, int PF>
__global__ void __launch_bounds__(128) pf1(MmvqSlots s, size_t rb, int n_in) {
    const int row = blockIdx.x * 4 + threadIdx.y, lane = threadIdx.x;
    const auto* wr = (const uint8_t*) s.w[blockIdx.y] + size_t(row) * rb;
    const auto* x = (const block_q8_1*) s.x[blockIdx.y];
    unsigned keep = 0;
    if constexpr (PF) {
        const unsigned* w4 = (const unsigned*) wr;
        const int n4 = int(rb / 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int j = lane + 32 * i; if (j < n4) keep ^= w4[j]; }
    }
    float acc = 0.0f;
    for (int k = lane; k < 72; k += 32) acc += call<TY>(wr, x, k);
    const float o = rdna3_slot_sum(acc);
    if (lane == 0) s.y[blockIdx.y][row] = (keep == 0x9e3779b9u) ? o + 1.0f : o;
}


// Exact integer rewrites of the packed-sign helpers without quarter-rate v_mul_lo_u32:
// byte broadcast by v_perm, and 255 * one == (one << 8) - one (mod 2^32).
__device__ __forceinline__ uint32_t unpack_ksigns_fast(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return __builtin_amdgcn_perm(0u, s, 0x00000000u);
}
__device__ __forceinline__ int negate_grid4_fast(int grid, uint32_t bits) {
    const uint32_t one = ((bits & 15u) * 0x00204081u) & 0x01010101u;
    // v_perm selector byte 0x0C gives 0x00 and 0x0D gives 0xFF: the byte mask 255 * one without a multiply
    return (uint32_t(grid) ^ __builtin_amdgcn_perm(0u, 0u, 0x0C0C0C0Cu + one)) + one;
}
// IQ3_XXS diagnostic: Src 0 = global grid (copy of stock), 1 = grid staged in LDS (exact), 2 = no gather (NOT exact).
template<int Src>
__device__ __forceinline__ float dot3r(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs, const uint32_t* lgrid);
template<int Src>
__device__ __forceinline__ float dot3(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs, const uint32_t* lgrid) {
    if constexpr (Src == 7) return dot3r<0>(vbq, bq8_1, kbx, iqs, lgrid);
    const block_iq3_xxs* bq3 = Src == 5 ? (const block_iq3_xxs*) vbq + (kbx & 1) : (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        int2 grid_pos;
        if constexpr (Src == 0 || Src == 3 || Src >= 4) grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        else if constexpr (Src == 1) grid_pos = make_int2(lgrid[q3[l0 + 0]], lgrid[q3[l0 + 1]]);
        else grid_pos = make_int2(q3[l0] * 0x01010101u | 0x04040404u, q3[l0 + 1] * 0x01010101u | 0x04040404u);
        const uint32_t signs = Src == 6 ? unpack_ksigns_fast(aux32 >> (7 * l0 / 2)) : unpack_ksigns(aux32 >> (7 * l0 / 2));
        int grid_l, grid_h, u0;
        if constexpr (Src == 3) {   // the stock statement order, dead vcmpne4 masks included
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            grid_l = true ? negate_grid4(grid_pos.x, signs) : __vsub4(grid_pos.x ^ signs0, signs0);
            u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            grid_h = true ? negate_grid4(grid_pos.y, signs >> 4) : __vsub4(grid_pos.y ^ signs1, signs1);
        } else if constexpr (Src == 6) {
            grid_l = negate_grid4_fast(grid_pos.x, signs);
            u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
            grid_h = negate_grid4_fast(grid_pos.y, signs >> 4);
        } else {
            grid_l = negate_grid4(grid_pos.x, signs);
            u0 = Src == 4 ? (0x01020304 + l0 + iqs) : get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
            grid_h = negate_grid4(grid_pos.y, signs >> 4);
        }
        const int u1 = Src == 4 ? (0x05060708 + l0 + kbx) : get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * (Src == 4 ? 0.5f : __low2float(bq8_1[iqs / 2].ds));
    return d * sumi;
}

template<int Src>
__device__ __forceinline__ float dot3r(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs, const uint32_t* lgrid) {
    return vec_dot_iq3_xxs_q8_1<true>(vbq, bq8_1, kbx, iqs);
}
template<int Src>
__global__ void __launch_bounds__(128) g3(MmvqSlots s, size_t rb) {
    __shared__ uint32_t lgrid[256];
    if constexpr (Src == 1) { const int t = threadIdx.y * 32 + threadIdx.x; lgrid[t] = iq3xxs_grid[t]; lgrid[t + 128] = iq3xxs_grid[t + 128]; __syncthreads(); }
    const int row = blockIdx.x * 4 + threadIdx.y, lane = threadIdx.x;
    const auto* wr = (const uint8_t*) s.w[blockIdx.y] + size_t(row) * rb;
    const auto* x = (const block_q8_1*) s.x[blockIdx.y];
    float acc = 0.0f;
    for (int k = lane; k < 72; k += 32) { const int kbx = k / 8, iqs = 2 * (k % 8); acc += dot3<Src>(wr, x + kbx * 8, kbx, iqs, lgrid); }
    const float o = rdna3_slot_sum(acc);
    if (lane == 0) s.y[blockIdx.y][row] = o;
}

// IQ3_XXS: split loads from math; 4 interleaved rows/wave, x shared across the rows, all weight words hoisted.
struct W3 { int q0, q1; uint32_t aux; float dw; };
struct X3 { int u[8]; float d8; };
__device__ __forceinline__ W3 load_w3(const uint8_t* row, int k) {
    const int kbx = k / 8, iqs = 2 * (k % 8);
    const block_iq3_xxs* b = (const block_iq3_xxs*) row + kbx;
    return W3{get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1), (uint32_t) get_int_b2(b->qs, QK_K / 16 + iqs / 2), __half2float(b->d)};
}
__device__ __forceinline__ X3 load_x3(const block_q8_1* x, int k) {
    const int kbx = k / 8, iqs = 2 * (k % 8);
    const block_q8_1* xb = x + kbx * 8 + iqs / 2;
    X3 r;
#pragma unroll
    for (int j = 0; j < 8; ++j) r.u[j] = get_int_b4(xb->qs, j);
    r.d8 = __low2float(xb->ds);
    return r;
}
__device__ __forceinline__ float math3(const W3& w, const X3& x) {
    const int2 q3_packed = make_int2(w.q0, w.q1);
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(w.aux >> (7 * l0 / 2));
        const int grid_l = negate_grid4(grid_pos.x, signs);
        const int grid_h = negate_grid4(grid_pos.y, signs >> 4);
        sumi = ggml_cuda_dp4a(grid_l, x.u[l0], sumi);
        sumi = ggml_cuda_dp4a(grid_h, x.u[l0 + 1], sumi);
    }
    const int ls = w.aux >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = w.dw * x.d8;
    return d * sumi;
}
__global__ void __launch_bounds__(128) bal4p3(MmvqSlots s, size_t rb) {
    const int lane = threadIdx.x, wave = threadIdx.y, base = blockIdx.x * 16;
    const int mr = lane >> 3, ml = lane & 7;
    const auto* w = (const uint8_t*) s.w[blockIdx.y];
    const auto* x = (const block_q8_1*) s.x[blockIdx.y];
    W3 wa[4], wb[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) { const uint8_t* wr = w + size_t(base + 4 * r + wave) * rb; wa[r] = load_w3(wr, lane); wb[r] = load_w3(wr, lane + 32); }
    const W3 wl = load_w3(w + size_t(base + 4 * mr + wave) * rb, 64 + ml);
    const X3 x0 = load_x3(x, lane), x1 = load_x3(x, lane + 32), x2 = load_x3(x, 64 + ml);
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) { acc[r] = 0.0f; acc[r] += math3(wa[r], x0); acc[r] += math3(wb[r], x1); }
    float a0 = __shfl(acc[0], ml, 32), a1 = __shfl(acc[1], ml, 32), a2 = __shfl(acc[2], ml, 32), a3 = __shfl(acc[3], ml, 32);
    float mine = mr == 0 ? a0 : mr == 1 ? a1 : mr == 2 ? a2 : a3;
    mine += math3(wl, x2);
#pragma unroll
    for (int r = 0; r < 4; ++r) { const float back = __shfl(mine, r * 8 + ml, 32); if (lane < 8) acc[r] = back; }
#pragma unroll
    for (int r = 0; r < 4; ++r) { const float o = rdna3_slot_sum(acc[r]); if (lane == 0) s.y[blockIdx.y][base + 4 * r + wave] = o; }
}

// The faster shell measured for IQ3_XXS, generic over the packed formats: same calls, same order, same tree.
template<int TY>
__global__ void __launch_bounds__(128) gshell(MmvqSlots s, size_t rb) {
    using F = Fmt<TY>;
    const int row = blockIdx.x * 4 + threadIdx.y, lane = threadIdx.x;
    const auto* wr = (const uint8_t*) s.w[blockIdx.y] + size_t(row) * rb;
    const auto* x = (const block_q8_1*) s.x[blockIdx.y];
    float acc = 0.0f;
    for (int k = lane; k < 72; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        if constexpr (TY == 16) acc += vec_dot_iq2_xxs_q8_1<true>(wr, x + kbx * 8, kbx, iqs);
        else if constexpr (TY == 17) acc += vec_dot_iq2_xs_q8_1<true>(wr, x + kbx * 8, kbx, iqs);
        else if constexpr (TY == 18) acc += vec_dot_iq3_xxs_q8_1<true>(wr, x + kbx * 8, kbx, iqs);
        else if constexpr (TY == 21) acc += vec_dot_iq3_s_q8_1<true>(wr, x + kbx * 8, kbx, iqs);
        else if constexpr (TY == 22) acc += vec_dot_iq2_s_q8_1<true>(wr, x + kbx * 8, kbx, iqs);
        else acc += F::dot(wr, x + kbx * 8, kbx, iqs);
    }
    const float o = TY == 19 ? warp_sum(acc) : rdna3_slot_sum(acc);
    if (lane == 0) s.y[blockIdx.y][row] = o;
}
}  // namespace v

#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("err %s line %d\n",hipGetErrorString(e),__LINE__); exit(1);}}while(0)
int main(int argc, char** argv) {
    const char* path = argv[1]; size_t off = strtoull(argv[2], 0, 10); int type = atoi(argv[3]);
    int nexp = atoi(argv[4]); bool map = !strcmp(argv[5], "map"); int iters = atoi(argv[6]);
    const int n_in = 2304, n_out = 2304, count = 8; const bool hot = getenv("HOT");
    size_t rb = iq_row_bytes(type, n_in), eb = rb * n_out, tb = eb * nexp;
    int fd = open(path, O_RDONLY); size_t moff = off & ~size_t(4095), mlen = tb + (off - moff);
    char* m = (char*) mmap(0, mlen, PROT_READ, MAP_SHARED, fd, moff);
    char* base;
    if (map) { CK(hipHostRegister(m, mlen, hipHostRegisterMapped | hipHostRegisterReadOnly)); char* d; CK(hipHostGetDevicePointer((void**)&d, m, 0)); base = d + (off - moff); }
    else { CK(hipMalloc(&base, tb)); CK(hipMemcpy(base, m + (off - moff), tb, hipMemcpyHostToDevice)); }
    hipStream_t st; CK(hipStreamCreate(&st));
    float* xf; CK(hipMalloc(&xf, 4 * n_in * count));
    std::vector<float> hx(n_in * count); std::mt19937 rng(7); std::normal_distribution<float> nd(0, 1); for (auto& q : hx) q = nd(rng);
    CK(hipMemcpy(xf, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    void* xq; CK(hipMalloc(&xq, (size_t) n_in / 32 * 36 * count)); quantize_q8_1_rows(xf, count, n_in, xq, st);
    float *y0, *y1; CK(hipMalloc(&y0, 4 * n_out * count)); CK(hipMalloc(&y1, 4 * n_out * count));
    std::vector<std::vector<int>> picks(iters); std::vector<int> all(nexp); for (int i = 0; i < nexp; i++) all[i] = i;
    for (auto& p : picks) { std::shuffle(all.begin(), all.end(), rng); p.assign(all.begin(), all.begin() + count); if (hot) for (auto& q : p) q = 0; }
    auto mk = [&](int it, float* y) { MmvqSlots s{}; for (int c = 0; c < count; c++) { s.w[c] = base + (size_t) picks[it][c] * eb; s.x[c] = (char*) xq + (size_t) c * n_in / 32 * 36; s.y[c] = y + (size_t) c * n_out; } return s; };
    auto stock = [&](int it, float* y) {
        const dim3 grid(n_out / 4, count), block(32, 4);
        switch (type) {
#define K(T) case T: mmvq_slots_kernel<T, MmvqSlots, true><<<grid, block, 0, st>>>(mk(it, y), rb, n_in, n_out); break;
            K(16) K(17) K(18) K(21) K(22)
#undef K
            case 19: mmvq_slots_kernel<19, MmvqSlots, false><<<grid, block, 0, st>>>(mk(it, y), rb, n_in, n_out); break;
        }
    };
    const bool il = getenv("INTERLEAVE");
    auto bal = [&](int it, float* y) {
        const dim3 grid(n_out / 16, count), block(32, 4);
        switch (type) {
#define K(T) case T: if (il) v::bal4<T, true><<<grid, block, 0, st>>>(mk(it, y), rb); else v::bal4<T, false><<<grid, block, 0, st>>>(mk(it, y), rb); break;
            K(16) K(17) K(18) K(19) K(21) K(22)
#undef K
        }
    };
    // parity
    for (int it = 0; it < 4; ++it) {
        stock(it, y0); bal(it, y1); CK(hipStreamSynchronize(st));
        std::vector<float> a(n_out * count), b(n_out * count);
        CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
        if (memcmp(a.data(), b.data(), a.size() * 4)) { int bad = 0; for (size_t i = 0; i < a.size(); i++) bad += memcmp(&a[i], &b[i], 4) != 0; printf("PARITY FAIL type %d: %d/%zu differ (e.g. %g vs %g)\n", type, bad, a.size(), a[0], b[0]); }
    }
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto timeit = [&](const char* name, auto fn) {
        for (int w = 0; w < 4; w++) { for (int it = 0; it < iters; it++) fn(it, y0); CK(hipStreamSynchronize(st)); }
        CK(hipEventRecord(e0, st)); for (int it = 0; it < iters; it++) fn(it, y0); CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1)); double us = ms * 1000 / iters;
        printf("%-8s il=%d type=%2d %s%s %8.1f us/launch %6.2f GB/s\n", name, (int) il, type, map ? "map" : "dev", hot ? "-hot" : "", us, (double) eb * count / us / 1e3);
    };
    auto pf = [&](int it, float* y) {
        const dim3 grid(n_out / 4, count), block(32, 4);
        switch (type) {
#define K(T) case T: if (getenv("PF")) v::pf1<T, 1><<<grid, block, 0, st>>>(mk(it, y), rb, n_in); else v::pf1<T, 0><<<grid, block, 0, st>>>(mk(it, y), rb, n_in); break;
            K(16) K(17) K(18) K(19) K(21) K(22)
#undef K
        }
    };
    for (int it = 0; it < 2; ++it) { stock(it, y0); pf(it, y1); CK(hipStreamSynchronize(st));
        std::vector<float> a(n_out * count), b(n_out * count);
        CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
        printf("spec72 parity %s\n", memcmp(a.data(), b.data(), a.size() * 4) ? "FAIL" : "ok"); }
    if (getenv("TRIO")) {   // stock vs exact 4-row packing (interleaved) vs loop shell, same launches
        auto b4 = [&](int it, float* y) { const dim3 grid(n_out / 16, count), block(32, 4);
            switch (type) {
#define K(T) case T: v::bal4<T, true><<<grid, block, 0, st>>>(mk(it, y), rb); break;
                K(16) K(17) K(18) K(19) K(21) K(22)
#undef K
            } };
        auto gs = [&](int it, float* y) { const dim3 grid(n_out / 4, count), block(32, 4);
            switch (type) {
#define K(T) case T: v::gshell<T><<<grid, block, 0, st>>>(mk(it, y), rb); break;
                K(16) K(17) K(18) K(19) K(21) K(22)
#undef K
            } };
        for (auto fn : {0, 1}) { stock(0, y0); if (fn) gs(0, y1); else b4(0, y1); CK(hipStreamSynchronize(st)); std::vector<float> a(n_out * count), b(n_out * count);
            CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
            printf("%s parity %s\n", fn ? "gshell" : "bal4", memcmp(a.data(), b.data(), a.size() * 4) ? "FAIL" : "ok"); }
        timeit("stock", stock); timeit("bal4", b4); timeit("gshell", gs); timeit("stock", stock); timeit("bal4", b4); timeit("gshell", gs);
        return 0;
    }
    if (getenv("GSHELL")) {
        auto gs = [&](int it, float* y) { const dim3 grid(n_out / 4, count), block(32, 4);
            switch (type) {
#define K(T) case T: v::gshell<T><<<grid, block, 0, st>>>(mk(it, y), rb); break;
                K(16) K(17) K(18) K(19) K(21) K(22)
#undef K
            } };
        for (int it = 0; it < 2; ++it) { stock(it, y0); gs(it, y1); CK(hipStreamSynchronize(st)); std::vector<float> a(n_out * count), b(n_out * count);
            CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
            printf("gshell parity %s\n", memcmp(a.data(), b.data(), a.size() * 4) ? "FAIL" : "ok"); }
        timeit("stock", stock); timeit("gshell", gs); timeit("stock", stock); timeit("gshell", gs);
        return 0;
    }
    if (type == 18) {
        auto gk = [&](int src) { return [&, src](int it, float* y) { const dim3 grid(n_out / 4, count), block(32, 4);
            if (src == 0) v::g3<0><<<grid, block, 0, st>>>(mk(it, y), rb); else if (src == 3) v::g3<3><<<grid, block, 0, st>>>(mk(it, y), rb); else if (src == 4) v::g3<4><<<grid, block, 0, st>>>(mk(it, y), rb); else if (src == 5) v::g3<5><<<grid, block, 0, st>>>(mk(it, y), rb); else if (src == 6) v::g3<6><<<grid, block, 0, st>>>(mk(it, y), rb); else if (src == 7) v::g3<7><<<grid, block, 0, st>>>(mk(it, y), rb); else if (src == 1) v::g3<1><<<grid, block, 0, st>>>(mk(it, y), rb); else v::g3<2><<<grid, block, 0, st>>>(mk(it, y), rb); }; };
        for (int src : {0, 1, 6, 7}) { stock(0, y0); gk(src)(0, y1); CK(hipStreamSynchronize(st));
            std::vector<float> a(n_out * count), b(n_out * count);
            CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
            printf("g3<%d> parity %s\n", src, memcmp(a.data(), b.data(), a.size() * 4) ? "FAIL" : "ok"); }
        auto bp = [&](int it, float* y) { v::bal4p3<<<dim3(n_out / 16, count), dim3(32, 4), 0, st>>>(mk(it, y), rb); };
        { stock(1, y0); bp(1, y1); CK(hipStreamSynchronize(st)); std::vector<float> a(n_out * count), b(n_out * count);
          CK(hipMemcpy(a.data(), y0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), y1, b.size() * 4, hipMemcpyDeviceToHost));
          printf("bal4p3 parity %s\n", memcmp(a.data(), b.data(), a.size() * 4) ? "FAIL" : "ok"); }
        timeit("stock", stock); timeit("g3glob", gk(0)); timeit("g3vecdot", gk(7)); timeit("stock", stock); timeit("g3glob", gk(0)); timeit("g3vecdot", gk(7));
    } else { timeit("stock", stock); timeit("spec72", pf); timeit("stock", stock); timeit("spec72", pf); }
    return 0;
}
