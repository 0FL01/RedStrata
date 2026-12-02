// Research-only, no wrapped SWA slots. Replay the same absolute row three times,
// restoring all conv taps. Each visited KV plane overwrites only the current row;
// the last (canonical) arm commits all 48. No draft, swap, or cached trajectory.
#include "engine.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;
int main(int argc, char** argv) {
    if (argc < 5) throw std::runtime_error("paired MODEL OUT ROWS PROMPT.ids ...");
    Options o;
    o.model = argv[1]; o.window = 1; o.draft = false; o.max_context = 2048;
    o.prompt_batch = 256; o.threads = 8; o.expert_swaps = 0; o.vram_reserve_mib = 3474;
    o.cpu_share = 0; o.kv_grow = false; o.kv_format = KvFmt::kQ8_0;
    auto e = Engine::open(o);
    if (!e->has_swa_delta()) throw std::runtime_error("requires separate convolution snapshot");
    const std::string out = argv[2];
    const int rows = std::stoi(argv[3]);
    for (int a = 4; a < argc; ++a) {
        std::ifstream in(argv[a]);
        std::vector<int32_t> ids;
        for (int32_t id; in >> id;) ids.push_back(id);
        if (!in.eof() || ids.size() < 2 || rows < 1 || ids.size() + rows >= size_t(e->swa_ring_rows()))
            throw std::runtime_error("requires valid whitespace ID tape and no wrap");
        const auto base = out + "/case" + std::to_string(a - 4);
        std::ofstream tape(base + ".f32", std::ios::binary), trace(base + ".ids");
        const char* single = std::getenv("LB_SINGLE");
        const char* forced = std::getenv("LB_FORCE");
        std::ifstream teacher;
        if (forced) teacher.open(std::string(forced) + "/case" + std::to_string(a - 4) + ".ids");
        e->reset(); unsetenv("LB_PROBE_DEPTH"); unsetenv("LB_TRACE_ROUTE");
        if (single) setenv("LB_PROBE_DEPTH", single, 1);
        int at = 0;
        while (at < int(ids.size()) - 1) {
            int n = std::min(int(ids.size()) - 1 - at, e->max_read());
            if (!e->read(ids.data() + at, n)) throw std::runtime_error("read cancelled");
            at += n;
        }
        e->end_read();
        int32_t tok = ids.back();
        std::vector<uint8_t> conv(e->conv_state_bytes());
        std::cerr << "CASE " << a - 4 << '\n';
        for (int i = 0; i < rows; ++i) {
            const auto pos = e->pos();
            if (!single) e->save_conv_state(conv.data());
            for (int d = 1; d <= 3; ++d) {
                if (single && d != std::stoi(single)) continue;
                if (!single && d != 1) e->load_conv_state(conv.data(), pos);
                setenv("LB_PROBE_DEPTH", std::to_string(d).c_str(), 1);
                if (d == 3) setenv("LB_TRACE_ROUTE", "1", 1); else unsetenv("LB_TRACE_ROUTE");
                if (i == 0) e->eval(&tok, 1, true); else e->eval_decode(tok);
                tape.write(reinterpret_cast<const char*>(e->logits()), sizeof(float) * e->n_vocab());
            }
            tok = most_likely(e->logits(), e->n_vocab());
            trace << tok << '\n';
            if (forced && !(teacher >> tok)) throw std::runtime_error("missing forced ID");
            if (tok == 200006) break;
        }
        if (!tape || !trace) throw std::runtime_error("write failed");
        if (std::getenv("LB_STATE")) {
            std::vector<uint8_t> image(e->state_bytes() + e->pos() * e->row_bytes());
            e->save_state(image.data()); e->save_rows(0, e->pos(), image.data() + e->state_bytes());
            if (!std::ofstream(base + ".state", std::ios::binary).write(reinterpret_cast<const char*>(image.data()), image.size()))
                throw std::runtime_error("state write failed");
        }
    }
}
