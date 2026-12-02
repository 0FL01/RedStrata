#include "bank-fit.hpp"

#include <cassert>

using strata::poly::bank_fit::Fit;

int main() {
    using strata::poly::bank_fit::source_end;
    constexpr int32_t first[] = {200000, 10, 11, 200001, 12, 200003, 13};
    constexpr int32_t tool[] = {200000, 8, 200003, 13};
    assert(source_end(first, 7) == 3);
    assert(source_end(tool, 4) == 2);
    assert(source_end(first, 3) == 3);

    // Two centered unit vectors ±e0. The analytic slope is 2/(2+lambda).
    constexpr int width = 5;  // test the uneven tail of the dot product
    Fit fit(width);
    fit.reset(2, true);
    std::fill_n(fit.samples(0, 0), 2 * width, 0.f);
    fit.samples(0, 0)[0] = 4.f;
    fit.samples(0, 1)[0] = -9.f;
    for (int j = 0; j < width; ++j) {
        fit.samples(1, 0)[j] = 10.f + j;
        fit.samples(1, 1)[j] = 6.f + j;
        fit.samples(2, 0)[j] = -3.f + j;
        fit.samples(2, 1)[j] = 3.f + j;
    }
    const float gain = 2.f / (2.f + strata::poly::bank_fit::kRidge);
    fit.fit();
    for (float sign : {1.f, -1.f}) {
        std::fill_n(fit.query(), width, 0.f);
        fit.query()[0] = 7.f * sign;
        fit.predict();
        for (int j = 0; j < width; ++j) {
            assert(std::fabs(fit.bank(0)[j] - (8.f + j + 2.f * sign * gain)) < 1.e-5f);
            assert(std::fabs(fit.bank(1)[j] - (j - 3.f * sign * gain)) < 1.e-5f);
        }
    }

    // A cold reset must discard the previous banks. Test mean and degenerate
    // single-sample ridge separately, since a short prompt can have one row.
    for (bool ridge : {false, true}) {
        fit.reset(1, ridge);
        if (ridge) std::fill_n(fit.samples(0, 0), width, 0.f);
        std::fill_n(fit.samples(1, 0), width, 42.f);
        std::fill_n(fit.samples(2, 0), width, -7.f);
        fit.fit();
        std::fill_n(fit.query(), width, 1.f);
        fit.predict();
        for (int j = 0; j < width; ++j) {
            assert(fit.bank(0)[j] == 42.f);
            assert(fit.bank(1)[j] == -7.f);
        }
    }
}
