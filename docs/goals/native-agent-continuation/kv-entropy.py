"""Read-only Q8 LOSSLESS storage screen on three native global KV blocks from a disk SAVE.

No on-GPU codec. Report a zero-order byte entropy bound and a CPU zstd comparator on raw K/V;
neither is a predicted reader speed or a valid change to the quantized values.
"""
from collections import Counter
import math
from pathlib import Path
import struct
import subprocess
import sys

p=Path(sys.argv[1]); nvis=8; code_bytes=1024; scale_bytes=64
with p.open('rb') as f:
    def unpack(fmt):
        n=struct.calcsize('<'+fmt); return struct.unpack('<'+fmt,f.read(n))
    def u64():return unpack('Q')[0]
    magic,version,header,*_=unpack('8sII6Q'); assert (magic,version,header)==(b'STRSESS\x01',1,64)
    geom=unpack('18q'); assert (geom[0],geom[1],geom[8])==(0x494e4b4c494e4732,1,nvis*2*(code_bytes+scale_bytes))
    assert unpack('3q')==(0,24,0)
    total=u64(); f.seek(total*4,1); assert u64()==0
    gdn=u64(); assert gdn==geom[7]; f.seek(gdn,1)
    assert unpack('6Q')==(0,)*6  # four other state vectors, used, checkpoints
    count=u64(); assert count==(total+geom[9]-1)//geom[9]
    for i in range(count):
        fmt,n,*other=unpack('7q'); assert fmt==geom[6] and not any(other)
        length=u64(); assert length==n*geom[8]
        if i not in (0,count//2,count-1):f.seek(length,1)
        else:
            for layer in range(nvis):
                for plane in ('K','V'):
                    x=f.read(n*code_bytes); f.seek(n*scale_bytes,1)
                    h=Counter(x); entropy=sum(-(v/len(x))*math.log2(v/len(x)) for v in h.values())
                    packed=subprocess.check_output(['zstd','-q','-1','-c'],input=x)
                    print(i,layer,plane,n,round(entropy,4),round(len(packed)/len(x),6),sep=',')
        assert unpack('4Q')==(0,)*4
