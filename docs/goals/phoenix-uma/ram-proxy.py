"""Run one guarded native leg with a bounded anonymous RAM proxy (not a browser)."""
import json
import mmap
from pathlib import Path
import subprocess
import sys
import threading

mib=int(sys.argv[1]); receipt=Path(sys.argv[2]); assert 0 < mib <= 3072
def kib(p,key):
    return int(next(l for l in Path(p).read_text().splitlines() if l.startswith(key+':')).split()[1])
before=kib('/proc/meminfo','MemAvailable')
assert before >= (12288+6144+mib)*1024, 'insufficient pre-worker headroom for proxy'
with mmap.mmap(-1,mib<<20,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS) as buf:
    def touch():
        for i in range(0,len(buf),mmap.PAGESIZE): buf[i]=1
    touch(); receipt.write_text(json.dumps(dict(mib=mib,before_kib=before,after_kib=kib('/proc/meminfo','MemAvailable'),rss_anon_kib=kib('/proc/self/status','RssAnon'))))
    stop=threading.Event()
    def maintain():
        while not stop.wait(10): touch()
    thread=threading.Thread(target=maintain); thread.start()
    try: subprocess.run(sys.argv[3:],check=True)
    finally: stop.set(); thread.join()
