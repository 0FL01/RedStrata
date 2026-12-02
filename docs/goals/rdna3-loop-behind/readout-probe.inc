#include "readout-format.hpp"
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

namespace strata::poly::readout {

enum class Mode { stock, identity, affine, ridge };
struct Probe {
    Mode mode = Mode::stock;
    int rank = 0, blocks = 3;
    std::vector<float> pending;
    float* params = nullptr;
    std::FILE* tape = nullptr;
    Header header{};
    int64_t next = 0;
    int paired_rows = 0;
    std::vector<float> rows;
};
thread_local Probe probe;

void configure(const char* mode, const char* weights, const char* blocks, const std::string& model) {
    const std::string_view name = mode ? mode : "stock";
    if (name == "stock" || name == "identity") {
        probe.mode = name == "stock" ? Mode::stock : Mode::identity;
        if (weights || blocks) throw std::invalid_argument("readout controls take no weights or block mask");
        return;
    }
    if (name != "affine" && name != "ridge") throw std::invalid_argument("invalid RO_MODE");
    probe.mode = name == "affine" ? Mode::affine : Mode::ridge;
    if (blocks) {
        if (blocks[0] < '1' || blocks[0] > '3' || blocks[1]) throw std::invalid_argument("invalid RO_BLOCKS");
        probe.blocks = blocks[0] - '0';
    }
    if (!weights) throw std::invalid_argument("readout requires RO_PARAMS");
    Header h{};
    std::ifstream input(weights, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(&h), sizeof(h)) || h.magic != param_magic || h.width != width ||
        (h.count != 64 && h.count != 128 && h.count != 256) || (h.batch != 1 && h.batch != 256) || h.reserved ||
        model_identity(model) != std::array{h.model_bytes, h.model_hash})
        throw std::runtime_error("readout parameter header or model fingerprint mismatch");
    probe.rank = h.count;
    probe.pending.resize(size_t(4 + h.count) * features);
    if (!input.read(reinterpret_cast<char*>(probe.pending.data()), probe.pending.size() * sizeof(float)) ||
        input.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("readout parameter size mismatch");
    for (float v : probe.pending) if (!std::isfinite(v)) throw std::runtime_error("nonfinite readout parameter");
    if (probe.mode == Mode::affine) probe.pending.resize(2 * features);
    std::fprintf(stderr, "READOUT %s rank=%d blocks=%d teacher_batch=%u capture_id=%016llx model_id=%016llx\n",
                 mode, probe.rank, probe.blocks, h.batch, (unsigned long long) h.input_hash,
                 (unsigned long long) h.model_hash);
}

void open_capture(const char* path, const Header& h) {
    auto& p = probe;
    p.tape = std::fopen(path, "wbx");
    if (!p.tape || std::fwrite(&h, sizeof(h), 1, p.tape) != 1)
        throw std::runtime_error("cannot create readout capture");
    p.header = h;
    p.rows.resize(size_t(4) * width * h.batch);
}

void capture(int stage, int64_t pos, int n, const float* block, const float* residual, void* stream) {
    auto& p = probe;
    if (pos != p.next || n < 1 || n > int(p.header.batch) || pos + n > p.header.count ||
        (stage == 0 ? p.paired_rows != 0 : p.paired_rows != n))
        throw std::logic_error("unaligned readout capture");
    const size_t count = size_t(n) * width;
    float* dst = p.rows.data() + stage * 2 * count;
    ck(cudaMemcpyAsync(dst, block, count * sizeof(float), cudaMemcpyDeviceToHost, cs(stream)), "readout capture block");
    ck(cudaMemcpyAsync(dst + count, residual, count * sizeof(float), cudaMemcpyDeviceToHost, cs(stream)), "readout capture residual");
    ck(cudaStreamSynchronize(cs(stream)), "readout capture fence");
    if (stage == 0) {
        p.paired_rows = n;
        return;
    }
    for (int row = 0; row < n; ++row)
        for (int plane = 0; plane < 4; ++plane)
            if (std::fwrite(p.rows.data() + plane * count + row * width, sizeof(float), width, p.tape) != width)
                throw std::runtime_error("readout tape write failed");
    p.next += n;
    p.paired_rows = 0;
}

void finish_capture() {
    auto& p = probe;
    if (!p.tape || p.next != p.header.count || p.paired_rows || std::fclose(p.tape))
        throw std::runtime_error("incomplete readout tape");
    p.tape = nullptr;
}

static __global__ void sketch(const float* block, const float* residual, float* z, int rank) {
    const int k = threadIdx.x;
    if (k >= rank) return;
    float sum = 0;
    for (int j = k; j < features; j += rank) {
        const uint32_t hash = uint32_t(j + 1) * 0x9e3779b9u;
        const float x = j < width ? block[j] : residual[j - width];
        sum += ((hash ^ (hash >> 11)) & 0x80000000u) ? -x : x;
    }
    z[k] = sum;
}

static __global__ void predict(float* block, float* residual, const float* slope, const float* bias,
                               const float* weights, const float* z, int rank, int mask) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= features || !(mask & (j < width ? 1 : 2))) return;
    float& x = j < width ? block[j] : residual[j - width];
    float value = fmaf(slope[j], x, bias[j]);
    for (int k = 0; k < rank; ++k) value = fmaf(z[k], weights[k * features + j], value);
    x = value;
}

void apply(float* block, float* residual, void* stream) {
    const auto& p = probe;
    if (p.mode == Mode::identity) return;
    auto* params = p.params;
    if (!params) throw std::logic_error("unloaded readout parameters");
    const bool ridge = p.mode == Mode::ridge;
    float* z = ridge ? params + (4 + p.rank) * features : nullptr;
    if (ridge) sketch<<<1, p.rank, 0, cs(stream)>>>(block, residual, z, p.rank);
    const float* slope = params + (ridge ? 2 * features : 0);
    predict<<<(features + 255) / 256, 256, 0, cs(stream)>>>(block, residual, slope, slope + features,
        ridge ? params + 4 * features : nullptr, z, ridge ? p.rank : 0, p.blocks);
    ck(cudaGetLastError(), "readout projection");
}

}  // namespace strata::poly::readout
