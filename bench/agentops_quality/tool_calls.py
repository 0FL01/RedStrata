"""OpenAI declarations and a fixed, bounded dispatcher over one workspace."""

import re

from .sandbox import WORD, run_checks
from .strict import lines, loads


def string(minimum, maximum):
    return {'type':'string','minLength':minimum,'maxLength':maximum}


def integer(minimum, maximum):
    return {'type':'integer','minimum':minimum,'maximum':maximum}


PROPERTIES = {
    'read_file': {'path':string(1,128),'start_line':integer(1,100000),'line_count':integer(1,80)},
    'grep': {'needle':string(1,100),'path_prefix':string(1,128)},
    'edit_file': {'path':string(1,128),'old_text':string(1,8192),'new_text':string(0,8192)},
    'run_tests': {'suite':{'type':'string','enum':['target','public']}},
}
DESCRIPTIONS = {
    'read_file':'Read a UTF-8 file slice with actual line numbers.',
    'grep':'Search for a literal substring in sorted workspace files; use . for the root.',
    'edit_file':'Atomically replace exactly one literal match in a permitted source file.',
    'run_tests':'Run the target regression checks or all public checks.',
}
TOOLS = [{'type':'function','function':{'name':name,'description':DESCRIPTIONS[name],
    'parameters':{'type':'object','properties':props,'required':list(props),'additionalProperties':False}}}
    for name,props in PROPERTIES.items()]


def call_id(call):
    id = call.get('id')
    return id if isinstance(id,str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', id) else None


def validate(call):
    if call.keys() != {'id','type','function'} or call['type'] != 'function' or not call_id(call):
        raise ValueError('invalid_function_call')
    fn = call['function']
    if type(fn) is not dict or fn.keys() != {'name','arguments'} or type(fn['name']) is not str:
        raise ValueError('invalid_function_call')
    name = fn['name']
    if name not in PROPERTIES:
        raise ValueError('unknown_tool')
    if type(fn['arguments']) is not str:
        raise ValueError('invalid_arguments')
    arg = loads(fn['arguments'], 30000)
    props = PROPERTIES[name]
    if type(arg) is not dict or arg.keys() != props.keys():
        raise ValueError('argument_fields')
    for k,v in arg.items():
        s = props[k]
        if s['type'] == 'integer':
            if type(v) is not int or not s['minimum'] <= v <= s['maximum']:
                raise ValueError('argument_integer')
        elif type(v) is not str or '\x00' in v:
            raise ValueError('argument_string')
        elif 'enum' in s:
            if v not in s['enum']:
                raise ValueError('argument_enum')
        else:
            if not s['minLength'] <= len(v.encode('utf-8')) <= s['maxLength']:
                raise ValueError('argument_length')
            if k in ('path','path_prefix') and not (k == 'path_prefix' and v == '.') and not WORD.fullmatch(v):
                raise ValueError('unsafe_path')
    return name,arg


def execute(task, work, name, args, deadline=None):
    try:
        if name == 'read_file':
            rows = lines(work.read(args['path']))
            start = args['start_line'] - 1
            end = min(start + args['line_count'],len(rows))
            chosen, size = [], 0
            for i in range(start, end):
                excerpt = rows[i].rstrip('\n')
                size += len(excerpt.encode())
                if size > 8192:
                    break
                chosen.append({'line':i+1,'text':excerpt})
            return {'ok':True,'lines':chosen,'truncated':start+len(chosen)<len(rows)}
        if name == 'grep':
            if args['path_prefix'] != '.':  # fixture trees are deliberately flat
                raise ValueError('unknown_directory')
            hits = []
            for path, data in work.snapshot().items():
                for i, line in enumerate(lines(data),1):
                    offset = line.find(args['needle'])
                    if offset != -1:
                        if len(hits) == 16:
                            return {'ok':True,'hits':hits,'truncated':True}
                        start = max(0, offset - 40)
                        hits.append({'path':path,'line':i,'excerpt':line[start:start+200].rstrip('\n')})
            return {'ok':True,'hits':hits,'truncated':False}
        if name == 'edit_file':
            if args['old_text'] == args['new_text']:
                raise ValueError('edit_noop')
            work.edit(args['path'],args['old_text'],args['new_text'])
            return {'ok':True}
        if name == 'run_tests':
            checks = tuple(c for c in task.public_tests if args['suite'] == 'public' or c.target)
            result = run_checks(task,work,checks,deadline,diagnostics=True)
            return {'ok':result['exit_status'] == 0, **result}
        raise ValueError('unknown_tool')
    except (ValueError, UnicodeError) as exc:
        return {'ok':False,'error':str(exc)[:160]}
