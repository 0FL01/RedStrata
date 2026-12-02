// Private, single-row Q8 crossover. One full native prefill per length.
#include "engine.hpp"
#include "long-probe.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace strata::poly;
namespace lp = long_probe;
namespace fs = std::filesystem;

constexpr int kVocab = 200058;

struct Snapshot {
    int64_t pos, first, count;
    std::vector<uint8_t> conv, swa;

    explicit Snapshot(Engine& engine)
        : pos(engine.pos()), first(pos - engine.swa_history_rows()), count(pos - first),
          conv(engine.conv_state_bytes()) {
        const auto live = engine.resident_swa_rows();
        if (!engine.has_swa_delta() || conv.empty() || first < live.lo || live.hi != pos ||
            count != 1023 || first <= 0 || engine.swa_row_bytes() != 40 * lp::kv_bytes)
            throw std::runtime_error("full canonical SWA history is unavailable");
        swa.resize(size_t(count) * engine.swa_row_bytes());
        engine.save_conv_state(conv.data());
        engine.save_swa_rows(first, count, swa.data());
    }

    void restore(Engine& engine) const {
        // Global [0,pos) is immutable: all arms write only pos, even when redirected.
        // Restoring this SWA interval undoes any writes to live ring positions.
        engine.load_swa_rows(swa.data(), first, count, first, count, pos);
        engine.load_conv_state(conv.data(), pos);
        const auto live = engine.resident_swa_rows();
        if (engine.pos() != pos || live.lo != first || live.hi != pos)
            throw std::runtime_error("failed to restore canonical probe frontier");
    }
};

struct Result {
    std::unique_ptr<lp::Probe> probe;
    std::vector<float> logits;
};

std::vector<int32_t> read_ids(const fs::path& path, size_t count) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open token tape: " + path.string());
    std::vector<int32_t> ids;
    for (int32_t id; in >> id;) {
        if (id < 0 || id >= kVocab) throw std::runtime_error("token ID out of range: " + path.string());
        ids.push_back(id);
        if (ids.size() > count) throw std::runtime_error("incorrect input length: " + path.string());
    }
    if (!in.eof() || ids.size() != count) throw std::runtime_error("incorrect input length: " + path.string());
    return ids;
}

Result measure(Engine& engine, int64_t pos, int32_t token, int depth, int layer = -1, int mask = 0) {
    if (lp::active || engine.pos() != pos) throw std::logic_error("invalid probe starting state");
    auto probe = std::make_unique<lp::Probe>();
    probe->depth = depth;
    probe->layer = layer;
    probe->mask = mask;
    probe->pos = pos;
    {
        struct Clear { ~Clear() { lp::active = nullptr; } } clear;
        lp::active = probe.get();
        engine.eval_decode(token);
    }
    if (engine.pos() != pos + 1 || probe->redirects != int(mask != 0))
        throw std::runtime_error("probe did not evaluate or redirect exactly as requested");
    for (int visit = 0; visit < lp::visits; ++visit) {
        const bool expected = depth == 3 || visit < 18 || visit >= 42;
        if (probe->tape[visit].seen != expected) throw std::runtime_error("unexpected captured visit set");
    }
    return {std::move(probe), {engine.logits(), engine.logits() + kVocab}};
}

template <typename Buffer>
bool bits(const Buffer& a, const Buffer& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
}

bool same_query(const lp::Visit& a, const lp::Visit& b) {
    return bits(a.q, b.q) && bits(a.gate, b.gate) && bits(a.rel, b.rel) && bits(a.sink, b.sink);
}

bool same_visit(const lp::Visit& a, const lp::Visit& b) {
    return a.seen == b.seen && (!a.seen || (same_query(a, b) && bits(a.current, b.current) &&
                                           bits(a.previous, b.previous) && bits(a.attention, b.attention)));
}

void same_readout(const Result& before, const Result& after, const std::string& name) {
    if (!bits(before.logits, after.logits)) throw std::runtime_error(name + " before/after logits differ");
    for (int visit = 0; visit < lp::visits; ++visit)
        if (!same_visit(before.probe->tape[visit], after.probe->tape[visit]))
            throw std::runtime_error(name + " before/after capture differs at visit " + std::to_string(visit));
}

void check_intervention(const Result& stock, const Result& early, const Result& arm, const std::string& name) {
    const int layer = arm.probe->layer;
    for (int visit = 0; visit < layer; ++visit)
        if (!same_visit(early.probe->tape[visit], arm.probe->tape[visit]))
            throw std::runtime_error(name + " changed upstream visit " + std::to_string(visit));

    const auto& base = early.probe->tape[layer];
    const auto& now = arm.probe->tape[layer];
    const auto& deep = stock.probe->tape[layer + 24];
    if (!same_query(base, now) || !bits(base.current, now.current))
        throw std::runtime_error(name + " changed target Q/relative/gate/sink or its current Q8 K/V");
    constexpr size_t side_bytes = lp::kv_bytes / 2;
    for (int side = 0; side < 2; ++side) {
        const size_t offset = side * side_bytes;
        const auto& expected = arm.probe->mask & (1 << side) ? deep.previous : base.previous;
        if (std::memcmp(now.previous.data() + offset, expected.data() + offset, side_bytes) != 0)
            throw std::runtime_error(name + " previous-position KV does not match expected side " + std::to_string(side));
    }
}

void write(const fs::path& dir, const std::string& name, const Result& result) {
    std::ofstream logits(dir / (name + "-logits.f32"), std::ios::binary);
    std::ofstream attention(dir / (name + "-attention.f32"), std::ios::binary);
    logits.write(reinterpret_cast<const char*>(result.logits.data()), result.logits.size() * sizeof(float));
    std::array<float, lp::query> missing;
    missing.fill(std::numeric_limits<float>::quiet_NaN());
    for (const auto& visit : result.probe->tape) {
        const auto& row = visit.seen ? visit.attention : missing;
        attention.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
    }
    logits.close();
    attention.close();
    if (!logits || !attention) throw std::runtime_error("write failed: " + name);
}

void run(Engine& engine, const fs::path& prompt_path, size_t length, const fs::path& out) {
    const auto ids = read_ids(prompt_path, length);
    if (!fs::create_directory(out)) throw std::runtime_error("probe output already exists: " + out.string());
    engine.reset();
    for (size_t at = 0; at < ids.size() - 1;) {
        const int n = int(std::min(ids.size() - 1 - at, size_t(engine.max_read())));
        if (n <= 0 || !engine.read(ids.data() + at, n)) throw std::runtime_error("prefill failed");
        at += n;
    }
    engine.end_read();
    engine.eval(&ids.back(), 1, true);  // still full native depth; compute the input to the fixed probe row
    if (engine.pos() != int64_t(length)) throw std::runtime_error("unexpected native prefill frontier");
    const auto token = most_likely(engine.logits(), engine.n_vocab());
    const Snapshot history(engine);
    auto stock = measure(engine, history.pos, token, 3);
    write(out, "stock-before", stock);
    history.restore(engine);
    auto early = measure(engine, history.pos, token, 1);
    write(out, "early-before", early);
    for (int visit = 0; visit < 18; ++visit)
        if (!same_visit(stock.probe->tape[visit], early.probe->tape[visit]))
            throw std::runtime_error("pass-1 control differs from stock before coda, visit " + std::to_string(visit));

    for (int layer : lp::layers)
        for (int mask = 1; mask <= 3; ++mask) {
            const auto name = "l" + std::to_string(layer) + "-" + (mask == 1 ? "K" : mask == 2 ? "V" : "KV");
            history.restore(engine);
            auto arm = measure(engine, history.pos, token, 1, layer, mask);
            check_intervention(stock, early, arm, name);
            write(out, name, arm);
        }

    history.restore(engine);
    auto early_after = measure(engine, history.pos, token, 1);
    same_readout(early, early_after, "early");
    write(out, "early-after", early_after);
    history.restore(engine);
    auto stock_after = measure(engine, history.pos, token, 3);
    same_readout(stock, stock_after, "stock");
    write(out, "stock-after", stock_after);

    std::ofstream meta(out / "complete.tsv");
    meta << "position\tinput_id\tvocab\tswa_first\tswa_rows\n"
         << history.pos << '\t' << token << '\t' << engine.n_vocab() << '\t' << history.first << '\t' << history.count << '\n';
    meta.close();
    if (!meta) throw std::runtime_error("failed to write completion receipt");
    std::cerr << "long probe completed at " << history.pos << " with fixed input " << token << '\n';
}
}  // namespace

strata::poly::long_probe::Probe* strata::poly::long_probe::active = nullptr;

int main(int argc, char** argv) try {
    if (argc != 5) throw std::runtime_error("usage: long-probe MODEL.gguf 4096.ids 8192.ids NEW_OUT_DIR");
    constexpr int kMaxPrompt = 8192;
    if (::setenv("STRATA_FREEZE_EXPERTS", "1", 1) != 0) throw std::runtime_error("cannot freeze expert placement");
    Options options;
    options.model = argv[1];
    options.window = 1;
    options.draft = false;
    options.max_context = kMaxPrompt + 1;
    options.prompt_batch = 2048;
    options.threads = 8;
    options.expert_swaps = 0;
    options.vram_reserve_mib = 3474;
    options.cpu_share = 0;
    options.kv_grow = false;
    options.kv_format = KvFmt::kQ8_0;
    const fs::path out(argv[4]);
    if (!fs::create_directory(out)) throw std::runtime_error("expected a new private output directory");
    auto engine = Engine::open(options);
    if (engine->n_vocab() != kVocab || !engine->has_swa_delta() || engine->swa_ring_rows() < 1024)
        throw std::runtime_error("expected dense Q8 Inkling with a complete SWA ring");
    run(*engine, argv[2], 4096, out / "4096");
    run(*engine, argv[3], 8192, out / "8192");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "long probe: " << e.what() << '\n';
    return 1;
}
