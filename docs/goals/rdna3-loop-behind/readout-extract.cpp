// Teacher-forward only. No sampler, draft, evaluation outputs, or persisted state.
#include "engine.hpp"
#include "readout-format.hpp"

#include <algorithm>
#include <charconv>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace strata::poly::readout {
void open_capture(const char*, const Header&);
void finish_capture();
}

using namespace strata::poly;

static std::vector<int32_t> read_ids(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("readout could not open IDs");
    const std::string storage{std::istreambuf_iterator<char>(input), {}};
    std::string_view text = storage;
    const auto separator = [](char c) { return c == ',' || c == ' ' || c == '\n' || c == '\t' || c == '\r'; };
    std::vector<int32_t> ids;
    while (!text.empty()) {
        if (separator(text.front())) { text.remove_prefix(1); continue; }
        int32_t id;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), id);
        if (error != std::errc{} || id < 0 || (end != text.data() + text.size() && !separator(*end)))
            throw std::runtime_error("malformed readout ID tape");
        ids.push_back(id);
        text.remove_prefix(end - text.data());
    }
    return ids;
}

int main(int argc, char** argv) try {
    if (argc != 5) throw std::invalid_argument("readout-extract MODEL IDS CAPTURE [1|256]");
    const auto ids = read_ids(argv[2]);
    const std::string_view batch_flag = argv[4];
    const int batch = batch_flag == "1" ? 1 : batch_flag == "256" ? 256 : 0;
    if (!batch || ids.size() < 4096 || ids.size() > 8192)
        throw std::invalid_argument("capture requires 4096–8192 historical IDs and width 1 or 256");
    const auto [model_bytes, model_hash] = readout::model_identity(argv[1]);
    const readout::Header header{readout::capture_magic, readout::width, uint32_t(ids.size()),
                                 uint32_t(batch), 0, model_bytes, model_hash,
                                 readout::hash_bytes(ids.data(), ids.size() * sizeof(ids[0]))};

    Options o;
    o.model = argv[1]; o.window = 1; o.draft = false; o.max_context = int(ids.size());
    o.prompt_batch = 256; o.threads = 8; o.expert_swaps = 0; o.vram_reserve_mib = 3474;
    o.cpu_share = 0; o.kv_grow = false; o.kv_format = KvFmt::kQ8_0;
    auto engine = Engine::open(o);
    for (int id : ids) if (id >= engine->n_vocab()) throw std::invalid_argument("ID outside model vocabulary");
    readout::open_capture(argv[3], header);
    for (int at = 0; at < int(ids.size()); at += batch) {
        engine->eval(ids.data() + at, std::min(int(ids.size()) - at, batch), false);
        if ((at + batch) % 512 == 0) std::cerr << "readout capture rows=" << at + batch << '\n';
    }
    readout::finish_capture();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "readout-extract: " << e.what() << '\n';
    return 1;
}
