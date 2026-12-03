"""Run the same trim ABBA with a fixed, bounded anonymous-memory proxy inside guard.sh."""
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys

out,binary,append=map(Path,sys.argv[1:4]); mib=int(sys.argv[4])
trace=sys.argv[5:]==['--trace']
assert len(sys.argv)==5 or trace
flag=os.getenv('PHX_TRIM_FLAG','PHX_TRIM_HEADROOM')
assert flag in ('PHX_TRIM_HEADROOM','STRATA_PHOENIX_TRIM_HEADROOM')
assert 0<=mib<=4096

def available():
    return int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))

before=available()
# Reserve at least the established 6-GiB cache floor plus 12 GiB before model reload.
if before<(mib+6144+12288)*1024:
    raise SystemExit('not enough host headroom for the requested proxy')
out.mkdir()
with mmap.mmap(-1,mib<<20,flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) if mib else open(os.devnull) as proxy:
    if mib:
        for i in range(0,mib<<20,os.sysconf('SC_PAGE_SIZE')):
            proxy[i]=1
    (out/'proxy.json').write_text(json.dumps(dict(mib=mib,before_kib=before,after_kib=available()))+'\n')
    for arm in (('A1','B1') if trace else ('A1','B1','B2','A2')):
        env=dict(os.environ,PHX_TRACE_TRIM='1')
        env.pop(flag,None)
        if arm.startswith('B'):
            env[flag]='1'
        subprocess.run([sys.executable,'-B',str(append),str(out/arm),'64','--widths',
                        '17,17,17' if trace else '17,17,17,17,17,17','--last-outputs','16',
                        *(['--trace'] if trace else ['--memory','--save']),'--bin',str(binary.resolve(strict=True))],
                       env=env,check=True)
