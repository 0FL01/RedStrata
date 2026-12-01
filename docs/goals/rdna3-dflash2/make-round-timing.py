#!/usr/bin/env python3
"""Insert a private timing receipt between existing DFlash2 blocking calls."""

import sys
from pathlib import Path

source, dest = map(Path, sys.argv[1:])
s = source.read_text()


def add(anchor, before="", after=""):
    global s
    assert s.count(anchor) == 1, anchor
    s = s.replace(anchor, before + anchor + after)


add("            using DFSource = dflash2::Policy::Source;\n",
    after='            const bool df_time = std::getenv("DIV_ROUND_TIME") != nullptr;\n')
add("                    engine.verified_window(w, width);\n",
    before="                    const auto verify_start = Clock::now();\n",
    after="                    const double verify_ms = ms_since(verify_start);\n")
add("                    engine.keep(fed);\n",
    before="                    const auto commit_start = Clock::now();\n")
add("                    const int accepted = fed - 1 + (!more || replay);\n",
    after="""                    if (df_time) std::fprintf(stderr,
                        "DFROUND width=%d kept=%d accepted=%d propose_ms=%.4f verify_ms=%.4f commit_ms=%.4f wall_ms=%.4f\\n",
                        width, fed, accepted, proposal_ms, verify_ms, ms_since(commit_start), ms_since(round));
""")
dest.write_text(s)
