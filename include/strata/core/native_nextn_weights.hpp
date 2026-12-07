#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/family_layout.hpp"

#include <algorithm>
#include <map>

namespace strata::core {

// Resolve the exact tensor views the native loader consumes, including fused HC row aliases.
// Bind their full payload and layout, not GGUF offsets or paths. No extra file opens or retained bytes.
template<class Visit>
uint64_t visit_native_nextn_weights(const GgufModel& model, const ModelGeometry& g, Visit visit) {
    const std::string prefix = "blk." + std::to_string(g.n_layers) + '.';
    std::map<std::string, std::pair<TensorInfo, size_t>> views;
    for (const char* role : {"hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"}) {
        size_t shard = 0;
        if (const auto* t = model.find(prefix + role, &shard)) {
            if (!model.in_bounds(*t, shard)) throw std::runtime_error("truncated " + t->name);
            for (auto& part : qwen4_split_rows(*t, g)) {
                const std::string name = part.name;
                views.emplace(name, std::make_pair(std::move(part), shard));
            }
        }
    }
    SessionIdentityBuilder h(0x4e4558544e574731ull);   // "NEXTNWG1"
    for (const TensorWant& want : layer_tensors(g, g.n_layers)) {
        const auto name = prefix + want.name;
        size_t shard = 0;
        const TensorInfo* t = model.find(name, &shard);
        if (!t) {
            const auto it = views.find(name);
            if (it != views.end()) { t = &it->second.first; shard = it->second.second; }
        }
        if (!t || !model.in_bounds(*t, shard) || t->shape.size() != want.shape.size() ||
            !std::equal(t->shape.begin(), t->shape.end(), want.shape.begin()))
            throw std::runtime_error("missing or malformed " + name);
        const size_t bytes = tensor_payload_bytes(*t);
        const auto* raw = model.shard(shard).tensor_data(*t);
        h.str("name", name);
        h.u64("type", t->type);
        h.u64("rank", t->shape.size());
        for (const auto dim : t->shape) h.u64("dim", dim);
        h.bytes("weights", raw, bytes);
        visit(want, name, *t, raw, bytes);
    }
    return h.digest();
}

} // namespace strata::core
