#!/usr/bin/env python3
"""Private route capture: patch a copy of engine.cpp so each serial W1 visit prints its 8 picks with class.
usage: route_probe_patch.py SRC_TREE   (edits SRC_TREE/src/poly/engine.cpp in place; never the repo)"""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / 'src/poly/engine.cpp'
s = p.read_text()
marker = '        if (pool_) pool_take(L, il, host, n_host);'
assert s.count(marker) == 1
probe = '''        if (std::getenv("STRATA_PROBE_ROUTES") && n == 1 && !block_pass_ && !exact_window_) {
            std::fprintf(stderr, "RT %lld %d %d", (long long) pos_, moe_visit(), il);
            for (int i = 0; i < n_cached; ++i)
                std::fprintf(stderr, " %c%d", L.slot[cached[i].e] ? 'R' : 'U', cached[i].e);
            for (int i = 0; i < n_host; ++i) std::fprintf(stderr, " C%d", host_e[i]);
            std::fputc('\\n', stderr);
        }
'''
p.write_text(s.replace(marker, probe + marker))
print('patched', p)
