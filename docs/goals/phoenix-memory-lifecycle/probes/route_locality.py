#!/usr/bin/env python3
"""Temporal locality of mapped (UMA, 'U') expert picks from a route-probe stderr (RT pos visit il R#|U#|C# ...).

route_locality.py STDERR [budget_experts ...]
Per token: picks, mapped picks; distinct mapped (layer, expert) pairs; reuse distance (tokens since the same pair was
last picked); coverage of mapped picks by a hot tier of B pairs: oracle = the B most frequent pairs over the whole run
(an upper bound), LRU = an online least-recently-used tier admitting on each miss (no prior knowledge).
"""
import sys, collections, statistics
rows = []
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("RT "):
        f = line.split()
        rows.append((int(f[1]), int(f[2]), int(f[3]), f[4:]))
budgets = [int(b) for b in sys.argv[2:]] or [32, 64, 128, 256, 512]
tok = collections.defaultdict(lambda: [0, 0])
seq = []   # mapped picks in order: (pos, (il, e))
for pos, visit, il, picks in rows:
    for p in picks:
        tok[pos][0] += 1
        if p[0] == "U":
            tok[pos][1] += 1; seq.append((pos, (il, int(p[1:]))))
n_tok = len(tok); picks = sum(v[0] for v in tok.values()); mapped = sum(v[1] for v in tok.values())
print(f"tokens {n_tok}, picks {picks} ({picks / max(n_tok,1):.0f}/token), mapped {mapped} ({100 * mapped / max(picks,1):.1f}%, {mapped / max(n_tok,1):.1f}/token)")
freq = collections.Counter(k for _, k in seq)
print(f"distinct mapped pairs {len(freq)}; picks per pair: median {statistics.median(freq.values()) if freq else 0}, max {max(freq.values()) if freq else 0}")
last = {}; dist = []
for pos, k in seq:
    if k in last: dist.append(pos - last[k])
    last[k] = pos
if dist:
    q = sorted(dist); print(f"reuse distance (tokens): p25 {q[len(q)//4]} p50 {q[len(q)//2]} p90 {q[len(q)*9//10]}; first-time picks {len(seq) - len(dist)}")
top = [k for k, _ in freq.most_common()]
for B in budgets:
    hot = set(top[:B]); oracle = sum(1 for _, k in seq if k in hot)
    lru = collections.OrderedDict(); hit = 0
    for _, k in seq:
        if k in lru: hit += 1; lru.move_to_end(k)
        else:
            lru[k] = True
            if len(lru) > B: lru.popitem(last=False)
    print(f"  tier {B:4d} pairs: oracle coverage {100 * oracle / max(mapped,1):5.1f}%  LRU hit {100 * hit / max(mapped,1):5.1f}%  admissions(LRU misses) {mapped - hit}")
