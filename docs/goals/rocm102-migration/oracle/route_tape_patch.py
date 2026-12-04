#!/usr/bin/env python3
"""Private oracle build: record or replay W1 routes so the host never waits for the router.

route_tape_patch.py SRC_DIR  (patches SRC_DIR/src/poly/engine.cpp in place; use on a copy)
ORACLE_RECORD=FILE: after each n==1 route, append (il, ids[n_used], w[n_used]).
ORACLE_REPLAY=FILE: for n==1 visits skip cudaEventSynchronize(ev_) and take ids/w from the tape in order.
Replaying the same prompt reproduces the same routes, so IDs must match the recorded run; the token time is
the ceiling of removing the 48 router round trips (the router kernels still run on the GPU).
"""
import sys, re
p = f"{sys.argv[1]}/src/poly/engine.cpp"
s = open(p).read()
helper = r'''
namespace {
struct OracleTape {
    FILE* f = nullptr; int mode = 0;   // 1 record, 2 replay
    OracleTape() {
        if (const char* r = std::getenv("ORACLE_RECORD")) { f = std::fopen(r, "wb"); mode = 1; }
        else if (const char* q = std::getenv("ORACLE_REPLAY")) { f = std::fopen(q, "rb"); mode = 2; }
        if (mode) std::fprintf(stderr, "strata-poly: ORACLE route tape mode %d\n", mode);
    }
};
OracleTape& oracle_tape() { static OracleTape t; return t; }
}  // namespace
'''
anchor = "// The routed experts of tokens that come a few at a time."
assert anchor in s
s = s.replace(anchor, helper + anchor, 1)
old_sync = '''    Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    stats_.route_wait_ms += ms_since(t0);
    if (expert_join_layers_'''
assert old_sync in s
s = s.replace(old_sync, '''    Clock::time_point t0 = Clock::now();
    const bool oracle_replay = oracle_tape().mode == 2 && n == 1 && !block_pass_;
    if (!oracle_replay) ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    stats_.route_wait_ms += ms_since(t0);
    if (expert_join_layers_''', 1)
old_route = '''            route(il, opt_.cache_bias > 0.f ? biased(L, scores) : scores, tok_ ? tok_[at + t] : -1, ids, w,
                  route_tmp_.data());
'''
assert old_route in s
s = s.replace(old_route, '''            if (oracle_replay) {
                int32_t hil = -1;
                if (std::fread(&hil, 4, 1, oracle_tape().f) != 1 || hil != il ||
                    std::fread(ids, sizeof(int), (size_t) n_used_, oracle_tape().f) != (size_t) n_used_ ||
                    std::fread(w, sizeof(float), (size_t) n_used_, oracle_tape().f) != (size_t) n_used_) {
                    std::fprintf(stderr, "strata-poly: ORACLE tape mismatch at layer %d\\n", il);
                    std::abort();
                }
            } else {
                route(il, opt_.cache_bias > 0.f ? biased(L, scores) : scores, tok_ ? tok_[at + t] : -1, ids, w,
                      route_tmp_.data());
                if (oracle_tape().mode == 1 && n == 1 && !block_pass_) {
                    const int32_t hil = il;
                    std::fwrite(&hil, 4, 1, oracle_tape().f);
                    std::fwrite(ids, sizeof(int), (size_t) n_used_, oracle_tape().f);
                    std::fwrite(w, sizeof(float), (size_t) n_used_, oracle_tape().f);
                    std::fflush(oracle_tape().f);
                }
            }
''', 1)
open(p, "w").write(s)
print("patched", p)
