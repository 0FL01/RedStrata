"""Separate retained-state witness: all arms begin at the very same 982-row disk tip."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from cache import Wire, digest, private_argv, read_capture, write_json

capture,out=map(Path,sys.argv[1:]); out=out.resolve(); out.mkdir(); tape=read_capture(capture)
for arm in ('make','direct','park'):
    d=out/arm; d.mkdir(); cmd=private_argv(json.loads(os.environ['PHX_ARGV']),d,982)
    with (d/'stderr').open('w') as err,(d/'wire').open('w') as log,subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1) as proc:
        w=Wire(proc,log,d/'stderr'); data={}
        try:
            w.until('READY',time.monotonic())
            if arm=='make':
                row=tape[4]; a=w.generate(row['prompt'],row['marks'],row['done']['generated'])
                assert a['committed_sha256']==digest(row['committed'])
                data['save']=w.save(out/'tip.sve',982)
            else:
                w.send(f'RESTORE {out/"tip.sve"}'); done,_,_=w.until('RESTORED',time.monotonic()); assert int(done[1])==982
                if arm=='park':
                    for i in [5,6]:
                        row=tape[i]; data[str(i)]=w.generate(row['prompt'],row['marks'],row['done']['generated'])
                row=tape[7]; data['return']=w.generate(row['prompt'],row['marks'],1)
                assert data['return']['reused']==982
                data['save']=w.save(d/'one.sve',1012)
            w.send('QUIT'); proc.stdin.close(); assert proc.wait(timeout=45)==0
            write_json(d/'result.json',data)
        finally:
            if proc.poll() is None: proc.terminate()
