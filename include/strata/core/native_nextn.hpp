#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

struct ModelGeometry;
struct QsaState;
class NativeHead;
class WeightTable;

/// Single-sequence, W2 drafter for the original qwen4exp NextN block. Independent of Flash-Next runtime packs.
/// Each append consumes a known input, with the previous target residual. A rejected candidate is never appended.
class NativeNextn {
public:
#if defined(STRATA_NATIVE_NEXTN)
    static constexpr bool available = true;
    NativeNextn();
    ~NativeNextn();

    bool load(const std::vector<std::string>& shards, const ModelGeometry& geometry, const WeightTable& trunk,
              const NativeHead& head, const QsaState& trunk_qsa, std::string& err);
    /// Append the known token at `pos`. Non-null `proposal` requests the full layer and a greedy output.
    bool append(int32_t token, int64_t pos, int32_t* proposal, std::string& err);
    /// Keep a private copy before the caller overwrites the preceding target row. Required after every append.
    bool seal(const float* target_residual, std::string& err);
    uint64_t bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
#else
    static constexpr bool available = false;
    bool load(const std::vector<std::string>&, const ModelGeometry&, const WeightTable&, const NativeHead&,
              const QsaState&, std::string&) { return false; }
    bool append(int32_t, int64_t, int32_t*, std::string&) { return false; }
    bool seal(const float*, std::string&) { return false; }
    uint64_t bytes() const { return 0; }
#endif
};

} // namespace strata::core
