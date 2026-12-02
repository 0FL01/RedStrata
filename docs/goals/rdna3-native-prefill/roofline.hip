// Native gfx1103 issue rate and large-array UMA bandwidth, not model throughput.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using i4 = int __attribute__((ext_vector_type(4)));
using i8 = int __attribute__((ext_vector_type(8)));
using f16 = _Float16 __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));
void ck(hipError_t e) { if (e != hipSuccess) { std::fprintf(stderr,"%s\n",hipGetErrorString(e)); std::exit(1); } }

template<bool Float>
__global__ void wmma_issue(void* result, int steps, int seed) {
    constexpr int Accum = 4;
    const int lane = threadIdx.x % 16, id = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (Float) {
        f16 a, b;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            a[i] = (_Float16)(float((i*3+lane+(id/32)+seed)%17-8)*0.125f);
            b[i] = (_Float16)(float((i*5+lane+(id/32)+seed)%23-11)*0.125f);
        }
        f8 c[Accum]{};
        for (int i=0; i<steps; ++i) {
            #pragma unroll
            for (int j=0; j<Accum; ++j)
                c[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[j]);
            // Four independently seeded dependency chains, not one repeated expression.
            if (i == 0) for (int j=0; j<Accum; ++j) c[j][j] += float(j+1);
        }
        for (int j=0; j<Accum; ++j) static_cast<f8*>(result)[id*Accum+j]=c[j];
    } else {
        i4 a, b;
        #pragma unroll
        for (int i=0; i<4; ++i) {
            a[i] = 0x01010101*((i*3+lane+id/32+seed)%7+1);
            b[i] = 0x01010101*((i*5+lane+id/32+seed)%11+1);
        }
        i8 c[Accum]{};
        for (int i=0; i<steps; ++i) {
            #pragma unroll
            for (int j=0; j<Accum; ++j)
                c[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,b,c[j],false);
            if (i == 0) for (int j=0; j<Accum; ++j) c[j][j]+=j+1;
        }
        for (int j=0; j<Accum; ++j) static_cast<i8*>(result)[id*Accum+j]=c[j];
    }
}

__global__ void memory_copy(uint4* dst, const uint4* src, size_t n) {
    for (size_t i = blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=blockDim.x*gridDim.x) dst[i] = src[i];
}

int main() {
    constexpr int threads = 128, blocks = 192, steps = 8192;
    constexpr int MiB = 1024*1024;
    constexpr size_t bytes = 128*MiB;
    hipEvent_t a, b;
    ck(hipEventCreate(&a)); ck(hipEventCreate(&b));
    const auto bench = [&](auto fn) {
        for (int i=0; i<3; ++i) fn();
        ck(hipDeviceSynchronize());
        std::vector<float> ms(11);
        for (auto& f: ms) {
            ck(hipEventRecord(a)); fn(); ck(hipEventRecord(b));
            ck(hipEventSynchronize(b)); ck(hipEventElapsedTime(&f,a,b));
        }
        std::sort(ms.begin(),ms.end()); return ms[5];
    };
    void* out = nullptr;
    ck(hipMalloc(&out, size_t(blocks)*threads*4*sizeof(i8)));
    for (int kind=0; kind<2; ++kind) {
        auto t=bench([&] {
            if (kind) wmma_issue<true><<<blocks, threads>>>(out, steps, 13);
            else wmma_issue<false><<<blocks, threads>>>(out, steps, 13);
            ck(hipGetLastError());
        });
        const double ops=double(blocks)*threads/32*steps*4*16*16*16*2;
        std::printf("WMMA %s: %.3f ms, %.3f TOP/s (2 ops/MAC)\n",kind?"F16":"I8",t,ops/(t*1e9));
    }
    ck(hipFree(out));
    uint4 *x, *y, *pin;
    void* device_view;
    ck(hipMalloc(&x,bytes)); ck(hipMalloc(&y,bytes));
    ck(hipHostMalloc(&pin,bytes,hipHostMallocMapped)); ck(hipHostGetDevicePointer(&device_view,pin,0));
    const auto* mapped = static_cast<const uint4*>(device_view);
    ck(hipMemset(x, 0x37, bytes));
    for (size_t i=0; i<bytes/sizeof(uint4); ++i) pin[i] = make_uint4(i, i/2, i/3, i/4);
    for (int mode=0; mode<2; ++mode) {
        const auto* src=mode?mapped:x;
        float t=bench([&] { memory_copy<<<384,256>>>(y,src,bytes/sizeof(uint4)); ck(hipGetLastError()); });
        std::printf("COPY %s: %.3f ms, %.3f GiB/s aggregate (128 MiB read + 128 MiB write)\n",
                    mode?"pinned-mapped-to-device":"device-to-device",t,250./t);
    }
    ck(hipHostFree(pin)); ck(hipFree(y)); ck(hipFree(x));
    ck(hipEventDestroy(a)); ck(hipEventDestroy(b));
}
