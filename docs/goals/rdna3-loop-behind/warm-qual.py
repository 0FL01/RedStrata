"""One unseen tool repair, cold A -> unrelated B -> warm A after SWA wrap.

Run inside the Phoenix guard. No shell/tool command from the model is executed.
Separate the installed W1 executable from the allocation-matched W4 control.
"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tools.inkling_weights import tideglass_quality as q

exe, label, directory = sys.argv[1:]
out=Path(directory); out.mkdir()
cfg=json.loads(q.CONFIG.read_text())
tok=q.Tokenizer.from_dir(Path(cfg['tokenizer']))
template=q.ChatTemplate(Path(cfg['tokenizer'])/'chat_template.jinja')
case=dict(id='frame-reader', prompt='Below are archived successful builds, not the current failure.\n'+
          '\n'.join(f'build {i:03d}: codec=packetbuffer endian=little platform=linux-x86 status=passed' for i in range(70))+
          '\nFix the unit mismatch in the frame reader. Use read_fixture to read failure.log, then the source file '
          'named in the log and the limits file named in the source. Return only JSON with key max_bytes and the '
          'correct integer buffer capacity in bytes. Use the actual deployment limit; do not guess.',
          files={'failure.log':'worker aborts on a valid 7000-byte payload; caller: framing.cc',
                 'framing.cc':'auto cap_bytes = config.max_frame_kib; // config read from node-limits.ini',
                 'node-limits.ini':'[transport]\nmax_frame_kib = 12\n'},
          check={'kind':'json','value':{'max_bytes':12288}},max_new_tokens=512)
other,tools,kw=q.openai_to_messages(dict(messages=[dict(role='user',content='Give just the capital of Italy.')],reasoning_effort='low'))
side=tok.encode(template.render(other,tools=tools,**kw),parse_special=True)
q.SAMPLING='temperature=0 top_p=1 top_k=0 min_p=0'
env={**os.environ, **cfg.get('env',{}), 'SPEC_FAST_MODE': 'stock' if label in ('bare','matched') else label,
     'SPEC_FAST_MARGIN':'3','STRATA_RDNA3_RAGGED_MOE':'1','STRATA_FREEZE_EXPERTS':'1'}
cmd=[exe,'--serve','--model',os.environ['model'],'--window','1' if label=='bare' else '4','--no-draft','--lookup','0',
     '--kv','q8_0','--kv-whole','--max-context','8192','--prompt-batch','2048','--expert-swaps','0',
     '--threads','8','--vram-reserve-mib','3474','--cpu-share','0','--eos-ids','200006','--hot-cache',
     '--conversation-cache-mib','4096','--conversation-cache-l2-mib','1536','--conversation-cache-slots','6',
     '--conversation-cache-min-free-mib','6144','--swa-delta-every','256','--prompt-cache','8']
if os.getenv('LB_PINNED_LAUNCHER')=='1': cmd=[exe]
(out/'argv.json').write_text(json.dumps(cmd))
class Worker(q.Worker):
    def request(self,ids,cap,tag):
        t0=time.monotonic(); self.send(f'GEN {cap} {q.SAMPLING} seed=17 '+','.join(map(str,ids)))
        actual=[]; stamp=[]; reused=None
        while True:
            line=self._line(); f=line.split()
            if not f: continue
            if f[0]=='T': actual.append(int(f[1])); stamp.append(time.monotonic())
            elif f[0]=='RESUME': reused=int(f[1])
            elif f[0]=='DONE':
                assert len(actual)==int(f[1]) and len(ids)==int(f[2]) and reused==int(f[8])
                gaps=[1000*(b-a) for a,b in zip(stamp,stamp[1:])]; self.gaps.extend(gaps)
                self.turns.append(dict(tag=tag,ids=actual,pos=len(ids),reused=reused,finish=f[5],
                    ttft_ms=1000*(stamp[0]-t0),gaps_ms=gaps,elapsed_s=time.monotonic()-t0,
                    accepted=int(f[6]),offered=int(f[7])))
                return actual,dict(produced=len(actual),prompt=len(ids),resume=reused,read=int(f[14]),finish=f[5])
            elif f[0] in ('ERR','FATAL'): raise RuntimeError(line)
    def gen(self,ids,cap,**kwargs):
        if self.n==1: self.request(side,4,'B')
        self.n+=1; return self.request(ids,cap,f'A{self.n}')
w=Worker.__new__(Worker); w.home=out; w.err=(out/'stderr').open('w'); w.n=0; w.gaps=[]; w.turns=[]
w.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=w.err,text=True,env=env)
try:
    while not w._line().startswith('READY'): pass
    result=q.task(w,case,tok,template,17,'low')
    result['success']=result['success'] and result['dispatched']==list(case['files'])
    result['time_to_correct_s']=result['task_s'] if result['success'] else None
    result.update(label=label,p90_gap_ms=statistics.quantiles(w.gaps,n=10)[8],wire=w.turns)
    (out/'result.json').write_text(json.dumps(result)+'\n')
    print(label,result['success'],result['dispatched'],round(result['task_s'],3),round(result['p90_gap_ms'],3),
          [(t['tag'],t['pos'],t['reused'],t['accepted'],t['offered']) for t in w.turns],flush=True)
finally:
    if w.close()!=0: raise RuntimeError('worker exited nonzero')
