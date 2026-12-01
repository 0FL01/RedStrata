#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { hipError_t e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); return 1; } } while (0)

__global__ void transform(const uint32_t* in, uint32_t* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (in[i] ^ 0x9e3779b9u) * 33u + i;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    int device = -1;
    CHECK(hipDeviceGetByPCIBusId(&device, argv[1]));
    CHECK(hipSetDevice(device));
    char bdf[32] = {};
    CHECK(hipDeviceGetPCIBusId(bdf, sizeof(bdf), device));
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, device));
    constexpr unsigned n = 65536;
    constexpr size_t bytes = n * sizeof(uint32_t);
    std::vector<uint32_t> in(n), out(n);
    for (unsigned i = 0; i < n; ++i) in[i] = i * 2654435761u;
    uint32_t *a = nullptr, *b = nullptr, *c = nullptr;
    CHECK(hipMalloc(&a, bytes));
    CHECK(hipMalloc(&b, bytes));
    CHECK(hipMalloc(&c, bytes));
    CHECK(hipMemcpy(a, in.data(), bytes, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(transform, dim3((n + 255) / 256), dim3(256), 0, 0, a, b, n);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(c, b, bytes, hipMemcpyDeviceToDevice));
    CHECK(hipMemcpy(out.data(), c, bytes, hipMemcpyDeviceToHost));
    CHECK(hipDeviceSynchronize());
    for (unsigned i = 0; i < n; ++i) {
        if (out[i] != ((in[i] ^ 0x9e3779b9u) * 33u + i)) {
            std::fprintf(stderr, "GPU result mismatch at %u\n", i);
            return 1;
        }
    }
    CHECK(hipFree(c));
    CHECK(hipFree(b));
    CHECK(hipFree(a));
    std::printf("HIP probe OK: %s %s %u checked uint32 results\n", bdf, props.gcnArchName, n);
    return 0;
}
