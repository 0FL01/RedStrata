// Re-link against the qualified Phoenix objects; never installed as the worker.
#include "engine.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using strata::poly::Engine;
using strata::poly::Options;

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("usage: keep-probe MODEL DFLASH2 TAPE OUT");
        Options o;
        o.model = argv[1];
        o.dflash2_model = argv[2];
        o.max_context = 200000;
        o.prompt_batch = 2048;
        o.threads = 8;
        o.vram_reserve_mib = 3072;
        o.expert_swaps = 0;
        o.cpu_share = 0;
        o.window = 8;
        o.draft = false;
        auto e = Engine::open(o);
        if (e->max_window() != 8 || !e->has_swa_delta()) throw std::runtime_error("expected W8 dense Q8");
        std::vector<int32_t> ids;
        std::ifstream in(argv[3]);
        for (int32_t token; in >> token;) {
            ids.push_back(token);
            if (in.peek() == ',') in.ignore();
        }
        if (ids.size() < 4096) throw std::runtime_error("expected at least 4096 token IDs");
        std::ofstream out(argv[4], std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        const auto record = [&](const void* ptr, size_t n) { out.write(static_cast<const char*>(ptr), n); };
        const auto logits = [&](const float* p) { record(p, size_t(e->n_vocab()) * sizeof(float)); };
        const auto capture = [&] {
            std::vector<uint8_t> state(e->state_bytes());
            e->save_state(state.data());
            return state;
        };

        // Cross the reduced modulus 1031, the uncompressed 3071, then another reduced wrap, with real W8.
        // Keep 1/7/3 rows; feed a different suffix and observe both W1 logits and canonical state.
        for (const auto& test : std::array{std::array{1028, 1}, std::array{3068, 7}, std::array{3090, 3}}) {
            const auto [pos, kept] = test;
            const int64_t start = e->pos();
            if (!e->read(ids.data() + start, pos - start)) throw std::runtime_error("initial read canceled");
            const auto state = capture();
            if (e->verified_width(8) != 8) throw std::runtime_error("real W8 verifier not admitted");
            std::array<int32_t, 8> proposed;
            std::copy_n(ids.data() + pos, 8, proposed.begin());
            for (int i = kept; i < 8; ++i) proposed[i] = (proposed[i] + 1) % e->n_vocab();
            e->verified_window(proposed.data(), 8);
            for (int i = 0; i < 8; ++i) logits(e->logits_of(i));
            e->keep(kept);
            if (e->pos() != pos + kept) throw std::runtime_error("wrong partial-keep position");
            auto kept_state = capture();
            record(kept_state.data(), kept_state.size());
            for (int i = kept; i < 8; ++i) {
                e->eval_decode(ids[pos + i]);
                logits(e->logits());
            }
            auto replaced = capture();
            record(replaced.data(), replaced.size());
            std::vector<uint8_t> global(size_t(e->pos()) * e->row_bytes());
            e->save_rows(0, e->pos(), global.data());
            record(global.data(), global.size());
            e->load_state(state.data(), pos);
            if (capture() != state) throw std::runtime_error("round-trip lost the canonical SWA tail");
            e->verified_window(ids.data() + pos, 8);
            e->keep(8);
            if (capture() != replaced)
                std::cout << "diagnostic: full W8 differs from partial keep + W1 at " << pos << '\n';
            std::cout << "wrap=" << pos << " W8 keep=" << kept << " ring=" << e->swa_ring_rows() << '\n';
        }
        // Cancel between marked prefill chunks; then restore a committed state and replay.
        const int64_t pos = e->pos();
        const auto before_cancel = capture();
        Engine::Mark mark{64, nullptr};
        const std::function<bool(int, int)> stop = [](int, int) { return false; };
        if (e->read(ids.data() + pos, 128, &mark, 1, &stop)) throw std::runtime_error("expected cancellation");
        if (e->pos() != pos + 64) throw std::runtime_error("cancellation missed mark boundary");
        e->load_state(before_cancel.data(), pos);
        if (!e->read(ids.data() + pos, 128, &mark, 1)) throw std::runtime_error("replay canceled");
        e->eval_decode(ids[pos + 128]);
        logits(e->logits());
        const auto replay = capture();
        record(replay.data(), replay.size());
        out.close();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
