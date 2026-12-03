"""Exercise the normal eight-mark quota at 64K from one disk SAVE, without another cold 64K read.

A mounted public prompt is followed by synthetic native continuations, an unrelated title and a
branch before its last token. Only the public_end bit differs. Not an HTTP or task-grade test.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from cache import Wire, private_argv, write_json

r=Path(os.environ['R']); src=r/'phoenix-uma-native/deep-64-receipt/A'; base=list(map(int,(src/'64k.ids').read_text().strip().split(','))); assert len(base)==65536
out=Path(sys.argv[1]).resolve(); out.mkdir(); exe=Path(sys.argv[2]).resolve()
suffix=base[-199:]; title=json.loads((r/'phoenix-uma-native/integrated-client-01/E/native-ids.jsonl').read_text().splitlines()[5])
for bit in (0,1):
    d=out/str(bit);d.mkdir(); cmd=private_argv(json.loads(os.environ['PHX_ARGV']),d,768);cmd[0]=str(exe)
    with (d/'stderr').open('w') as err,(d/'wire').open('w') as log,subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1) as proc:
        w=Wire(proc,log,d/'stderr'); data=[]
        try:
            w.until('READY',time.monotonic()); w.send(f'RESTORE {src/"64k/save.sve"}'); done,_,_=w.until('RESTORED',time.monotonic());assert int(done[1])==len(base)
            for n in (33,65,97,129,161,193,195,197,199):
                marks=['public_end=1'] if bit and n==195 else []
                data.append(w.generate(base+suffix[:n],marks,1))
            data.append(w.generate(title['prompt'],title['marks'].split(),1))
            alt=[(suffix[194]+1)%200000]+suffix[-16:]
            data.append(w.generate(base+suffix[:194]+alt,[],16))
            w.send('QUIT'); proc.stdin.close(); assert proc.wait(timeout=45)==0
            write_json(d/'results.json',data)
        finally:
            if proc.poll() is None: proc.terminate()
off,on=(json.loads((out/str(i)/'results.json').read_text()) for i in (0,1)); assert len(off)==len(on)==11
assert all(a['prompt_sha256']==b['prompt_sha256'] for a,b in zip(off,on))
print('reused',off[-1]['reused'],on[-1]['reused'],'ms',off[-1]['ttft_ms'],on[-1]['ttft_ms'])
