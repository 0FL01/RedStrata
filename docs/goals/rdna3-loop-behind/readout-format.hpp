#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace strata::poly::readout {

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
inline constexpr int width = 2304;
inline constexpr int features = 2 * width;
inline constexpr uint64_t hash_basis = 14695981039346656037ull;

inline uint64_t hash_bytes(const void* ptr, size_t count, uint64_t hash = hash_basis) {
    const auto* data = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < count; ++i) hash = (hash ^ data[i]) * 1099511628211ull;
    return hash;
}

inline std::array<uint64_t, 2> model_identity(const std::filesystem::path& path) {
    const uint64_t bytes = std::filesystem::file_size(path);
    std::array<char, 65536> sample;
    if (bytes < 2 * sample.size()) throw std::invalid_argument("readout model is too small");
    std::ifstream file(path, std::ios::binary);
    if (!file.read(sample.data(), sample.size())) throw std::runtime_error("readout model head");
    const auto head = hash_bytes(sample.data(), sample.size());
    file.seekg(bytes - sample.size());
    if (!file.read(sample.data(), sample.size())) throw std::runtime_error("readout model tail");
    return {bytes, hash_bytes(sample.data(), sample.size(), head)};
}

struct Header {
    std::array<char, 8> magic;
    uint32_t width, count, batch, reserved;
    uint64_t model_bytes, model_hash, input_hash;
};
static_assert(sizeof(Header) == 48);
inline constexpr std::array<char, 8> capture_magic{'L','B','R','C','A','P','0','1'};
inline constexpr std::array<char, 8> param_magic{'L','B','R','M','O','D','0','1'};

}  // namespace strata::poly::readout
