// Included in inkling_attend.cu. Based on rdna2-rnd/dflash2/multiq/shared.cuh.
// One wave per (query row, KV head), with only raw K/V shared between rows.
template<int Rows, int Groups, int Steps, bool Tiled = false>
__global__ void __launch_bounds__(32 * Rows * Groups, 2)
decode_q8_shared(const float* q, const float* rel, const float* table, KvView k, KvView v,
                 int pos, int chunk, float* part) {
    static_assert(Steps % kAttUnroll == 0);
    constexpr int tile = 4 * Steps, entries = 8 * tile;
    struct Stage { int4 k[entries], v[entries]; float2 scale[entries]; };
    __shared__ Stage stage[Groups];

    if constexpr (Tiled) {
        const int offset = blockIdx.z * Rows;
        q += size_t(offset) * kQuery;
        rel += size_t(offset) * kHeads * kRelative;
        pos += offset;
        part += size_t(offset) * kKv * gridDim.y * kChunkFloats;
    }

    const int wave = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int group = wave / Rows, row = wave % Rows, g = blockIdx.x * Groups + group;
    const int sub = lane & 7, quad = lane >> 3, c = blockIdx.y;
    const int first = c * chunk, last = min(first + chunk, pos + row + 1);
    const int last_any = min(first + chunk, pos + Rows);
    const size_t qh0 = (size_t) row * kHeads + g * kGroup;
    float qr[kGroup][16], rr[kGroup][2];
#pragma unroll
    for (int r = 0; r < kGroup; ++r) {
        const auto* qv = reinterpret_cast<const float4*>(q + (qh0 + r) * kHead + 16 * sub);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 x = qv[j];
            qr[r][4 * j] = x.x; qr[r][4 * j + 1] = x.y;
            qr[r][4 * j + 2] = x.z; qr[r][4 * j + 3] = x.w;
        }
        rr[r][0] = rel[(qh0 + r) * kRelative + 2 * sub];
        rr[r][1] = rel[(qh0 + r) * kRelative + 2 * sub + 1];
    }
    float m[kGroup], l[kGroup], acc[kGroup][16]{};
#pragma unroll
    for (int r = 0; r < kGroup; ++r) m[r] = -INFINITY, l[r] = 0.f;
    const auto* ksc = reinterpret_cast<const __half*>(k.scales);
    const auto* vsc = reinterpret_cast<const __half*>(v.scales);
    for (int block = first; block < last_any; block += tile) {
        // Every wave fills disjoint parts of the common absolute tile.
        for (int j = row * 32 + lane; j < entries; j += Rows * 32) {
            const int i = block + j / 8;
            if (i < last_any) {
                const size_t at = ((size_t)i * kKv + g) * kHead + 16 * (j & 7);
                stage[group].k[j] = *reinterpret_cast<const int4*>(k.data + at);
                stage[group].v[j] = *reinterpret_cast<const int4*>(v.data + at);
                stage[group].scale[j] = make_float2(__half2float(ksc[at / 32]), __half2float(vsc[at / 32]));
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int step = 0; step < Steps; step += kAttUnroll) {
            int4 kw[kAttUnroll], vw[kAttUnroll];
            float2 scale[kAttUnroll];
#pragma unroll
            for (int u = 0; u < kAttUnroll; ++u) {
                const int i = block + 4 * (step + u) + quad;
                if (i < last) {
                    const int j = (4 * (step + u) + quad) * 8 + sub;
                    kw[u] = stage[group].k[j]; vw[u] = stage[group].v[j]; scale[u] = stage[group].scale[j];
                }
            }
#pragma unroll
            for (int u = 0; u < kAttUnroll; ++u) {
                const int i = block + 4 * (step + u) + quad;
                if (i >= last) continue;
                const int delta = pos + row - i;
                const int kwords[4] = {kw[u].x, kw[u].y, kw[u].z, kw[u].w};
                const int vwords[4] = {vw[u].x, vw[u].y, vw[u].z, vw[u].w};
                float sc[kGroup];
#pragma unroll
                for (int r = 0; r < kGroup; ++r) {
                    float d = 0.f;
#pragma unroll
                    for (int x = 0; x < 4; ++x)
#pragma unroll
                        for (int y = 0; y < 4; ++y) d += qr[r][4 * x + y] * (float) (int8_t) (kwords[x] >> (8 * y));
                    sc[r] = d * scale[u].x * 0.08838834764831845f;
                }
                if (delta < kExtent) {
                    const float* tb = table + delta * kRelative + 2 * sub;
                    const float b0 = tb[0], b1 = tb[1];
#pragma unroll
                    for (int r = 0; r < kGroup; ++r) sc[r] += rr[r][0] * b0 + rr[r][1] * b1;
                }
#pragma unroll
                for (int r = 0; r < kGroup; ++r)
#pragma unroll
                    for (int o = 4; o > 0; o >>= 1) sc[r] += __shfl_xor(sc[r], o, 32);
                float value[16];
#pragma unroll
                for (int x = 0; x < 4; ++x)
#pragma unroll
                    for (int y = 0; y < 4; ++y) value[4 * x + y] = (float) (int8_t) (vwords[x] >> (8 * y)) * scale[u].y;
#pragma unroll
                for (int r = 0; r < kGroup; ++r) {
                    const float next = fmaxf(m[r], sc[r]);
                    const float center = next == -INFINITY ? 0.f : next;
                    const float keep = expf(m[r] - center), p = expf(sc[r] - center);
                    m[r] = next;
                    l[r] = l[r] * keep + p;
#pragma unroll
                    for (int j = 0; j < 16; ++j) acc[r][j] = acc[r][j] * keep + p * value[j];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kGroup; ++r) {
        float top = fmaxf(m[r], __shfl_xor(m[r], 8, 32));
        top = fmaxf(top, __shfl_xor(top, 16, 32));
        const float center = top == -INFINITY ? 0.f : top;
        const float f = expf(m[r] - center);
        float sum = l[r] * f;
        sum += __shfl_xor(sum, 8, 32);
        sum += __shfl_xor(sum, 16, 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float a = acc[r][j] * f;
            a += __shfl_xor(a, 8, 32);
            a += __shfl_xor(a, 16, 32);
            acc[r][j] = a;
        }
        m[r] = top; l[r] = sum;
    }
    if (quad != 0) return;
    float* dst = part + (((size_t) row * kKv + g) * gridDim.y + c) * kChunkFloats;
#pragma unroll
    for (int r = 0; r < kGroup; ++r) {
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[r * (kHead + 2) + 2 + 16 * sub + j] = acc[r][j];
        if (sub == 0) {
            dst[r * (kHead + 2)] = m[r];
            dst[r * (kHead + 2) + 1] = l[r];
        }
    }
}
