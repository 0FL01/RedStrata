#!/usr/bin/env python3
"""Phoenix's bounded, native-stdio greedy worker. Does not stop or replace a service."""
import json
import os
from pathlib import Path
import subprocess
import sys

if sys.argv[1:]: sys.exit('This fixed 8K worker takes native GEN on stdin; no CLI overrides.')
root=Path(__file__).resolve().parent
if subprocess.run(['systemctl','--user','is-active','--quiet','strata.service']).returncode == 0:
    sys.exit('The production model is running; launch this worker only inside the Phoenix GPU guard.')
cfg=json.loads((Path.home()/'.config/strata/inkling2-mini/strata-inkling-2-mini.json').read_bytes())
model=cfg['args'][cfg['args'].index('--model')+1]
if Path(model).name!='Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf': sys.exit('unexpected production model')
env={**os.environ,**cfg['env'],'STRATA_FREEZE_EXPERTS':'1','STRATA_RDNA3_RAGGED_MOE':'1',
     'WEAK_HEAD_VOCAB':str(root/'ranked.ids'),'WEAK_HEAD_ROWS':'4096','WEAK_HEAD_MODE':'packed',
     'LB_FREE_EXTEND':'1','SPEC_FAST_MODE':'all','SPEC_FAST_MARGIN':'3'}
env['LD_LIBRARY_PATH']=':'.join([*cfg.get('lib_dirs',[]),env.get('LD_LIBRARY_PATH','')]).rstrip(':')
os.chdir(cfg['cwd'])
exe=str(root/'worker')
os.execve(exe,[exe,'--serve','--model',model,'--window','4','--lookup','0','--no-draft','--kv','q8_0',
    '--kv-whole','--max-context','8192','--prompt-batch','2048','--expert-swaps','0','--threads','8',
    '--vram-reserve-mib','3474','--cpu-share','0','--eos-ids','200006','--hot-cache',
    '--conversation-cache-mib','4096','--conversation-cache-l2-mib','1536','--conversation-cache-slots','6',
    '--conversation-cache-min-free-mib','6144','--swa-delta-every','256','--prompt-cache','8'],env)
