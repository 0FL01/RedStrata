"""Build real-length tool-history checkpoints from the private valid chat and OpenCode diagnostic attachments.

Run only under the regular GPU guard. No saved state with invented positions. Each finished archive turn is
committed before SAVE; the next depth appends another turn. Control/candidate restore identical files.
"""
import json
from pathlib import Path
import re
import subprocess
import sys

from tools.inkling_weights import tideglass_quality as q

g, elf, model, out = map(Path,sys.argv[1:5]); out.mkdir(); label=sys.argv[5]
r=g.parent; recon=r/'rdna3-uma-recon'; ids=list(map(int,re.findall(r'\d+', (recon/'chat-prefix.ids').read_text())))
tok=q.Tokenizer.from_dir(Path(json.loads(q.CONFIG.read_text())['tokenizer']))
special=lambda s: tok.encode(s,parse_special=True)[0]
user=special('<|message_user|>')
# This pinned RECON history consists of system/tool, user archive, assistant acknowledgement and stop.
assert len(ids)==32159 and ids[100]==user and ids[101]==200004 and ids[32136]==200010
opening=ids[100:102]; closing=ids[32136:]; previous=recon/'chat-prefix.sve'
if label == 'near198k':
    prior=g/'deep-128-receipt/A'; previous=prior/'128k/save.sve'
    ids=list(map(int,(prior/'128k.ids').read_text().split(','))); assert len(ids)==131072
if label in ('64k','128k','near198k'):
    n={'64k':65536,'128k':131072,'near198k':198000}[label]
    archive_source='128k' if label=='64k' else label
    archive=(r/f'rdna3-swa-hot/p3-opencode-{archive_source}-01/opencode/opencode/project/archive.txt').read_text()
    ordinary=tok.encode(archive,parse_special=False); take=n-len(ids)-len(opening)-len(closing)
    assert 0<take<=len(ordinary); prefix=len(ids); ids+=opening+ordinary[:take]+closing
    name=out/f'{label}.ids'; name.write_text(','.join(map(str,ids)))
    dest=out/label
    subprocess.run([sys.executable,'-B',recon/'native-probe.py',elf,model,name,dest,'--context','200000',
        '--restore',previous,'--prefix',str(prefix),'--outputs','1','--save','--sample-ms','500','--engine-extra',
        '--vram-reserve-mib','3474','--cpu-share','0'],check=True)
    s=json.loads((dest/'result.json').read_text()); assert s['save']['pos']==n and s['gen']['fresh']==n-prefix
    previous=dest/'save.sve'; print(label,'committed',s['save']['pos'],'fresh',s['gen']['fresh'],flush=True)
