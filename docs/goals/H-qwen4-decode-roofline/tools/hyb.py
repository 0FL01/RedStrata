#!/usr/bin/env python3
"""hyb.py OUTDIR SWAPFILE: link build-102's strata with the .cu.o listed in SWAPFILE taken from the 7.13 build."""
import os, re, subprocess, sys
R = os.path.expanduser('~/.cache/opencode-tmp/opencode/polystrata-runs/H-qwen4-decode-roofline')
B102, B713 = R + '/build-102', R + '/build'
out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True)
swap = set(l.strip() for l in open(sys.argv[2]) if l.strip())
cmds = open(R + '/probes/cmds102.txt').read().splitlines()
link = cmds[-1]
for c in cmds:
    m = re.search(r'ar qc (\S+)\s+(.*?) && /usr/bin/ranlib', c)
    if not m: continue
    lib, objs = m.group(1), m.group(2).split()
    if not any(o in swap for o in objs): continue
    new = [(B713 + '/' + o) if o in swap else (B102 + '/' + o) for o in objs]
    dst = out + '/' + os.path.basename(lib)
    if os.path.exists(dst): os.remove(dst)
    subprocess.run(['ar', 'qc', dst] + new, check=True); subprocess.run(['ranlib', dst], check=True)
    link = re.sub(r'(?<![\w/])' + re.escape(lib) + r'(?![\w])', dst, link)
link = link.replace(' -o strata ', ' -o ' + out + '/strata ')
assert out + '/strata' in link
link = link.lstrip(': &').rstrip('& :')
subprocess.run(link, shell=True, check=True, cwd=B102)
print('linked', out + '/strata', 'swapped', len(swap))
