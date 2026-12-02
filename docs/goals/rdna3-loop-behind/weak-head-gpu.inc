#include "weak-head.hpp"

namespace strata::poly::weak_head {

// Copy raw GGUF Q5_K rows, including scales, with no reinterpretation of
// quantized values. IDs are sorted so compact ties map to the lowest global ID.
static __global__ void gather(uint4* out, const uint4* in, const int32_t* ids, int words) {
    const int row = blockIdx.x;
    const size_t source = size_t(ids[row]) * words;
    const size_t dest = size_t(row) * words;
    for (int j = threadIdx.x; j < words; j += blockDim.x) out[dest + j] = in[source + j];
}

inline void pack(const Dev& weight, float cap, void* stream) {
    auto& t = *active;
    if (t.buffer) return;
    if (weight.type != GGML_TYPE_Q5_K || weight.n_in != 2304 || weight.n_out != kVocab ||
        !weight.p || reinterpret_cast<uintptr_t>(weight.p) % sizeof(uint4))
        throw std::logic_error("packed weak head requires the native Inkling Q5_K vocabulary");
    const auto time = Clock::now();
    const size_t row = ggml_row_size(GGML_TYPE_Q5_K, weight.n_in);
    if (row != 1584) throw std::logic_error("unexpected weak Q5_K row stride");
    const size_t count = t.ids.size(), packed = row * count;
    t.bytes = packed + kTail + count * (sizeof(int32_t) + sizeof(float));
    t.free_buffer = [](void* p) { return int(cudaFree(p)); };
    ck(cudaMalloc(&t.buffer, t.bytes), "allocate weak head");
    auto* padding = static_cast<uint8_t*>(t.buffer) + packed;
    auto* device_ids = reinterpret_cast<int32_t*>(padding + kTail);
    t.device_scores = reinterpret_cast<float*>(device_ids + count);
    t.cap = cap;
    ck(cudaMemsetAsync(padding, 0, kTail, cs(stream)), "weak head tail padding");
    ck(cudaMemcpyAsync(device_ids, t.ids.data(), count * sizeof(int32_t), cudaMemcpyHostToDevice, cs(stream)),
       "weak head shortlist transfer");
    gather<<<unsigned(count), 128, 0, cs(stream)>>>(static_cast<uint4*>(t.buffer),
        static_cast<const uint4*>(weight.p), device_ids, int(row / sizeof(uint4)));
    ck(cudaGetLastError(), "weak head row gather");
    ck(cudaStreamSynchronize(cs(stream)), "weak head pack fence");
    t.pack_ms = std::chrono::duration<double, std::milli>(Clock::now() - time).count();
}

}  // namespace strata::poly::weak_head
