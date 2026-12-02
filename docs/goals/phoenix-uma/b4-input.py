"""Rebuild the first real C++ task turn; verify against the private graded receipt before reuse."""
import hashlib
import json
from pathlib import Path
import sys

from tools.inkling_weights import tideglass_quality as q

g, out = map(Path, sys.argv[1:]); prep = g/'deep-198-receipt/A'
receipt = json.loads((g/'elastic-deep-grades-03/Helastic/cpp-debug.json').read_bytes())['turns'][0]
prefix = list(map(int,(prep/'near198k.ids').read_text().strip().split(',')))
case, = (c for c in q.DEBUG if c['id']=='cpp-debug')
tokenizer_dir=Path(json.loads(q.CONFIG.read_text())['tokenizer']); tok=q.Tokenizer.from_dir(tokenizer_dir)
template=q.ChatTemplate(tokenizer_dir/'chat_template.jinja')
msgs,tools,kw=q.openai_to_messages(dict(messages=[dict(role='user',content=case['prompt'])],tools=[q.TOOL],reasoning_effort='low'))
turn=tok.encode(template.render(msgs,tools=tools,**kw),parse_special=True)
full=prefix+turn[turn.index(tok.encode('<|message_user|>',parse_special=True)[0]):]
body=','.join(map(str,full)); assert len(prefix)==receipt['cached']==198000 and len(full)==198042
assert hashlib.sha256(body.encode()).hexdigest()==receipt['prompt_ids_sha256']
with out.open('x') as f: f.write(body+'\n')
