#include "weak-head.hpp"
#include <cassert>

using namespace strata::poly::weak_head;

int main() {
    const auto ids = select({4, 9, 9, 200006}, {9, 1, 200, 201}, 256);
    assert(ids.size() == 65 && ids[0] == 1 && ids[1] == 4 && ids[2] == 9);
    assert(std::binary_search(ids.begin(), ids.end(), 200006));
    const float tie[] = {2.f, 4.f, 4.f, 3.f};
    auto best = top2(tie, 4);
    assert(best.pick.token == 1 && best.pick.margin == 0.f && best.second == 2);

    Turn turn;
    turn.mode = Mode::Audit;
    turn.ids = {1, 4};
    turn.scores = {10.f, 5.f};
    turn.full = {0.f, 10.f, 9.f, 1.f, 5.f};
    active = &turn;
    auto p = proposal(nullptr, 5, 3.f);
    assert(p.token == 1 && p.margin == 5.f);
    assert(turn.winner_in == 1 && !turn.top2_in && turn.margin_flip == 1);
    canonical(2, 1);
    assert(!turn.canonical_in && turn.rejects == 1);
    turn.full[2] = 11.f;  // the full winner is missing, but selected bits agree
    assert(proposal(nullptr, 5, 3.f).token == 1 && turn.winner_in == 1);
    turn.full[1] = 9.5f;
    bool mismatch = false;
    try { (void) proposal(nullptr, 5, 3.f); } catch (const std::logic_error&) { mismatch = true; }
    assert(mismatch);
    active = nullptr;
    p = proposal(tie, 4, 3.f);
    assert(p.token == 1 && p.margin == 0.f);
}
