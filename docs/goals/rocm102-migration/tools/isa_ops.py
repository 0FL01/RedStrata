#!/usr/bin/env python3
"""Per-opcode counts of one kernel in two all.s dumps, largest differences first. isa_ops.py A.s B.s EXACT_SYMBOL [top]"""
import sys, re, collections
def body(path, name):
    out, cur = [], False
    with open(path) as f:
        for line in f:
            m = re.match(r"^[0-9a-f]+ <(.+)>:", line)
            if m: cur = m.group(1) == name; continue
            if cur and line.startswith("\t"): out.append(line.split()[0])
    return out
a, b = body(sys.argv[1], sys.argv[3]), body(sys.argv[2], sys.argv[3]); top = int(sys.argv[4]) if len(sys.argv) > 4 else 30
ca, cb = collections.Counter(a), collections.Counter(b)
print(f"total {len(a)} -> {len(b)}")
for op in sorted(set(ca) | set(cb), key=lambda o: -abs(cb[o] - ca[o]))[:top]:
    if ca[op] != cb[op]: print(f"  {op:32s} {ca[op]:5d} -> {cb[op]:5d} ({cb[op] - ca[op]:+d})")
