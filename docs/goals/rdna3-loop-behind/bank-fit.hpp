#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::poly::bank_fit {

constexpr int kMaxRows = 96;
constexpr float kRidge = 0.05f;

// Select source rows before any assistant or tool output, including on cold
// rerenders. These IDs are the pinned Inkling-2-Mini tokenizer's role openers.
inline int source_end(const int32_t* ids, int count) {
    int end = 0;
    while (end < count && ids[end] != 200001 && ids[end] != 200003) ++end;
    return end;
}

// Center unit-length input rows and fit two centered, unnormalized target banks
// with a shared dual ridge solve. The intercept preserves the native bank scale.
// Vectors are also the staging buffers for the private worker's synchronous copies.
class Fit {
public:
    explicit Fit(int width) : width_(width), xmean_(width), query_(width), result_(2 * width) {}

    void reset(int count, bool ridge) {
        if (count < 1 || count > kMaxRows) throw std::invalid_argument("bank-fit sample count");
        count_ = count;
        ridge_ = ridge;
        x_.resize(ridge ? count * width_ : 0);
        y_.resize(2 * count * width_);
        ymean_.resize(2 * width_);
        chol_.resize(ridge ? count * count : 0);
        coeff_.resize(ridge ? count : 0);
        fitted_ = false;
    }

    float* samples(int plane, int first) {
        if (plane == 0) return x_.data() + first * width_;
        return y_.data() + ((plane - 1) * count_ + first) * width_;
    }
    float* query() { return query_.data(); }
    const float* bank(int side) const { return result_.data() + side * width_; }

    void fit() {
        for (int side = 0; side < 2; ++side) {
            auto* values = samples(side + 1, 0);
            auto* mean = ymean_.data() + side * width_;
            if (!center(values, mean, ridge_)) throw std::runtime_error("nonfinite prompt bank");
        }
        if (ridge_) {
            for (int i = 0; i < count_; ++i) normalize(samples(0, i));
            if (!center(x_.data(), xmean_.data(), true)) throw std::runtime_error("nonfinite prompt prelude");
            for (int i = 0; i < count_; ++i) {
                for (int j = 0; j <= i; ++j) {
                    float v = dot(samples(0, i), samples(0, j));
                    for (int k = 0; k < j; ++k) v -= lower(i, k) * lower(j, k);
                    if (i == j) {
                        if (!(v + kRidge > 0) || !std::isfinite(v))
                            throw std::runtime_error("bank-fit ridge factorization failed");
                        lower(i, j) = std::sqrt(v + kRidge);
                    } else lower(i, j) = v / lower(j, j);
                }
            }
        }
        fitted_ = true;
    }

    void predict() {
        if (!fitted_) throw std::logic_error("bank-fit prediction before fit");
        std::copy(ymean_.begin(), ymean_.end(), result_.begin());
        if (!ridge_) return;
        normalize(query_.data());
        for (int j = 0; j < width_; ++j) query_[j] -= xmean_[j];
        for (int i = 0; i < count_; ++i) {
            float v = dot(query_.data(), samples(0, i));
            for (int j = 0; j < i; ++j) v -= lower(i, j) * coeff_[j];
            coeff_[i] = v / lower(i, i);
        }
        for (int i = count_ - 1; i >= 0; --i) {
            float v = coeff_[i];
            for (int j = i + 1; j < count_; ++j) v -= lower(j, i) * coeff_[j];
            coeff_[i] = v / lower(i, i);
        }
        for (int side = 0; side < 2; ++side) {
            auto* out = result_.data() + side * width_;
            for (int i = 0; i < count_; ++i) {
                const auto* target = samples(side + 1, i);
                const float weight = coeff_[i];
                for (int j = 0; j < width_; ++j) out[j] += weight * target[j];
            }
        }
    }

private:
    bool center(float* rows, float* mean, bool subtract) const {
        std::fill_n(mean, width_, 0.0f);
        for (int i = 0; i < count_; ++i)
            for (int j = 0; j < width_; ++j) mean[j] += rows[i * width_ + j];
        for (int j = 0; j < width_; ++j) {
            if (!std::isfinite(mean[j])) return false;
            mean[j] /= count_;
        }
        if (subtract)
            for (int i = 0; i < count_; ++i)
                for (int j = 0; j < width_; ++j) rows[i * width_ + j] -= mean[j];
        return true;
    }

    float dot(const float* a, const float* b) const {
        // Independent chains give a cheap reduction without -ffast-math.
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int j = 0;
        for (; j + 3 < width_; j += 4) {
            s0 += a[j] * b[j];
            s1 += a[j + 1] * b[j + 1];
            s2 += a[j + 2] * b[j + 2];
            s3 += a[j + 3] * b[j + 3];
        }
        float sum = (s0 + s1) + (s2 + s3);
        for (; j < width_; ++j) sum += a[j] * b[j];
        return sum;
    }

    void normalize(float* row) const {
        const float sq = dot(row, row);
        if (!std::isfinite(sq)) throw std::runtime_error("nonfinite prelude norm");
        const float scale = 1.0f / std::sqrt(std::max(sq, 1.e-20f));
        for (int j = 0; j < width_; ++j) row[j] *= scale;
    }

    float& lower(int i, int j) { return chol_[i * count_ + j]; }

    int width_, count_ = 0;
    bool ridge_ = false, fitted_ = false;
    std::vector<float> x_, y_, xmean_, query_, result_, ymean_, chol_, coeff_;
};

}  // namespace strata::poly::bank_fit
