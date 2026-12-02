// CPU model of the fast drain's copy/frontier contract. No HIP allocation.
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>

constexpr int cudaMemcpyDeviceToDevice = 0;
void* cs(void* stream) { return stream; }
void ck(int status, const char*) { assert(status == 0); }
int cudaStreamSynchronize(void*) { return 0; }
int cudaMalloc(void** ptr, size_t bytes) { return (*ptr = std::malloc(bytes)) ? 0 : 1; }
int cudaFree(void* ptr) { std::free(ptr); return 0; }
int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int, void*) {
    std::memcpy(dst, src, bytes);
    return 0;
}

#include "drain-fast.inc"

int main() {
    using namespace strata::poly;
    constexpr int width = 2;
    assert(!lb_drain_fast_begin(8, 3, 10));
    assert(!lb_drain_fast_begin(1, 513, 2048));
    assert(lb_drain_fast_begin(8, 2, 10));
    lb_drain_fast_end(8);  // first output is EOS; no suffix was fed
    assert(lb_drain_fast_begin(8, 2, 10));

    float conv[] = {7.f, 8.f, 9.f};  // last entry belongs to a late visit
    float row[4][width] = {};
    const float* src[] = {row[0], row[1], row[2], row[3]};
    for (int i = 0; i < 2; ++i) {
        for (int p = 0; p < 4; ++p)
            for (int j = 0; j < width; ++j) row[p][j] = p * 10.f + i * width + j;
        fast_drain.record(8 + i, width, 2, nullptr, conv, src);
    }
    lb_drain_fast_rewind(10);
    conv[0] = conv[1] = -1.f;  // checkpoint rewind
    conv[2] = 90.f;            // canonical late replay writes only late conv
    std::array<std::array<float, 2 * width>, 4> saved{};
    float* dst[] = {saved[0].data(), saved[1].data(), saved[2].data(), saved[3].data()};
    fast_drain.restore_rows(8, 1, dst);
    fast_drain.finish_rows();
    assert(conv[0] == -1.f && conv[1] == -1.f);
    bool premature = false;
    try { lb_drain_fast_end(9); } catch (const std::logic_error&) { premature = true; }
    assert(premature);
    for (float*& p : dst) p += width;
    fast_drain.restore_rows(9, 1, dst);
    fast_drain.finish_rows();
    lb_drain_fast_end(10);
    for (int p = 0; p < 4; ++p)
        for (int j = 0; j < 2 * width; ++j) assert(saved[p][j] == p * 10.f + j);
    assert(conv[0] == 7.f && conv[1] == 8.f && conv[2] == 90.f);
    assert(lb_drain_fast_begin(1, 1, 10));
    lb_drain_fast_end(1);
}
