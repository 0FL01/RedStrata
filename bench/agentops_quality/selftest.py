"""Offline controls: golden and negative oracles, tool rounds, SSE and statistics."""

import io
import time
from math import isclose

from . import corpus, http, score, strict
from .runner import grade_answer, prompt, run_case
from .sandbox import Workspace, probe_isolation, run_checks
from .tasks import CodeTask, expected_answer
from .tool_calls import execute, validate


def need(ok, message):
    if not ok:
        raise ValueError(message)


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise ValueError(f'{fn.__name__} accepted an invalid example')


def code_control(task):
    with Workspace(task.base_files) as work:
        checks = task.public_tests+task.hidden_tests
        result = run_checks(task,work,checks,diagnostics=True)
        failures = [r for r,c in zip(result['checks'],checks) if not r['pass'] and not c.target]
        failures += [r for r,c in zip(result['checks'],checks) if r['pass'] and c.target and c in task.public_tests]
        target = [r for r,c in zip(result['checks'],checks) if c.target and c in task.public_tests]
        need(result['syntax_ok'] and target and not failures and all(r['exit_status'] == 0 for r in target),
             f'base fails the wrong checks (or failed at runtime): {failures or result}')
        patch = strict.fixture_diff(task.base_files,task.reference_patch)
        applied = strict.apply_diff(patch,task.base_files)
        need(strict.exact(applied,task.reference_patch),'reference did not exact-apply')
        for path,text in applied.items():
            work.replace(path,text)
        fixed = run_checks(task,work,checks,diagnostics=True)
        need(fixed['exit_status'] == 0,f'reference repairs failed: {[a for a in fixed["checks"] if not a["pass"]]}')
        # A command that prints PASS in lieu of typed behavior can never satisfy public grading.
        if task.entry.endswith('.py'):
            work.replace(task.entry,'def probe(*args):\n    print("PASS")\n')
            need(run_checks(task,work,task.public_tests)['exit_status'] != 0,'stdout spoof accepted')
        exposed = prompt(task)
        for hidden in task.hidden_tests:
            need(strict.dumps(hidden.id) not in exposed,f'hidden check id present in prompt: {hidden.id}')


def corpus_control(task, encoder):
    built = corpus.build(task,encoder)
    prefix,query,answer,meta = built
    accurate = corpus.offline_count(prefix) if encoder is None else len(encoder(prefix))
    need(accurate == task.depth,'corpus length mismatch')
    bands = [(0.45,0.55),(0.85,0.95)] if task.split == 'dev' else [(0.05,0.15),(0.45,0.55),(0.85,0.95)]
    need(len(answer['evidence']) == len(bands), 'wrong evidence count')
    need(all(a*task.depth <= p <= b*task.depth for (a,b),p in zip(bands,meta['evidence_unit_offsets'])), 'anchor offset mismatch')
    for anchor in answer['evidence']:
        prefix_marker = f'=== {anchor["path"]} (lines '
        start = prefix.index(prefix_marker) + len(prefix_marker)
        low, high = map(int,prefix[start:prefix.index(')',start)].split('-'))
        need(low <= anchor['line'] <= high, 'anchor missing from rendered source span')
        start = prefix.index('\n',start)+1
        evidence_line = prefix[start:].split('\n',anchor['line']-low+1)[anchor['line']-low]
        if anchor['path'] == answer['file']:
            need(task.family_spec.source_marker == evidence_line.strip(),'wrong source anchor')
        elif '/incidents/' in anchor['path']:
            need(evidence_line.startswith('APPROVED ') and evidence_line.endswith(f'={answer["value"]}'),'wrong incident anchor')
        else:
            need('candidate binding' in evidence_line and answer['symbol'] in evidence_line, 'wrong release anchor')
    need(prefix and query and grade_answer(task,strict.dumps(answer),built)['pass'],'golden retrieval rejected')
    need(not grade_answer(task,strict.dumps({**answer,'value':answer['value']+1}),built)['pass'],'decoy value accepted')
    need(not grade_answer(task,strict.dumps({**answer,'evidence':answer['evidence'][::-1]}),built)['pass'],'invalid evidence accepted')


def answer_control(task):
    answer = expected_answer(task)
    # Pin a known value independently of the shape checker and catch oracle drift.
    known = {'json_release_manifest':('required_count',3), 'reason_dep_schedule':('makespan',7),
             'json_alert_routing':('suppressed',['r3','r8']), 'reason_mem_allocator':('free',[[0,16],[32,32]])}
    k,v = known[task.id]
    need(strict.exact(answer[k],v),'trusted answer changed')
    rendered = strict.dumps(answer)
    for invalid in [rendered+'\nPASS','{}',strict.dumps({**answer,'extra':'prose'}),
                    '{'+strict.dumps(k)+':null,'+rendered[1:],strict.dumps({**answer,k:False})]:
        need(not grade_answer(task,invalid)['pass'],'invalid structured answer passed')
    need(grade_answer(task,rendered)['pass'],'golden structured answer rejected')


def _call(id,name,args):
    return {'id':id,'type':'function','function':{'name':name,'arguments':strict.dumps(args)}}


def protocol_control():
    def chunk(delta,stop=None,**extra):
        return {'id':'fixture','choices':[{'index':0,'delta':delta,'finish_reason':stop}],**extra}
    stream = [chunk({'role':'assistant'}),chunk({'tool_calls':[{'index':0,'id':'call0','type':'function',
                'function':{'name':'run_','arguments':'{"suite":'}}]}),
              chunk({'tool_calls':[{'index':0,'function':{'name':'tests','arguments':'"target"}'}}]}),
              chunk({},'tool_calls',timings={'draft_n':10,'draft_n_accepted':6},usage={'completion_tokens':11})]
    tape = b': ping\n\n' + b''.join(b'data: '+strict.dumps(c).encode()+b'\n\n' for c in stream)
    now = time.monotonic()
    r = http.consume(io.BytesIO(tape+b'data: [DONE]\n\n'),now,now+2)
    need(r['message']['tool_calls'] == [_call('call0','run_tests',{'suite':'target'})] and r['ttft_ms'] is not None
         and r['first_visible_ms'] is None,'stream reconstruction failed')
    rejects(http.consume,io.BytesIO(tape),now,now+2)
    rejects(http.consume,io.BytesIO(b'data: {"id":"a","id":"b"}\n\n'),now,now+2)
    rejects(strict.loads,'{"x":NaN}')
    rejects(strict.loads,'{"x":1e9999}')
    rejects(strict.apply_diff,'```diff\n--- a/a.py\n+++ b/a.py\n```\n',{'a.py':'a\n'})
    rejects(strict.apply_diff,'--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-b\n+c\n',{'a.py':'a\n'})
    rejects(strict.apply_diff,'--- a/../a.py\n+++ b/../a.py\n@@ -1 +1 @@\n-a\n+c\n',{'a.py':'a\n'})
    rejects(validate,_call('a','read_file',{'path':'/etc/passwd','start_line':1,'line_count':2}))
    rejects(validate,_call('a','read_file',{'path':'a.py','start_line':True,'line_count':2}))
    rejects(validate,_call('a','run_tests',{'suite':'target','command':'true'}))
    rejects(validate,_call('a','shell',{}))


def loop_control(task):
    path, source = next(iter(task.reference_patch.items()))
    target = lambda id:_call(id,'run_tests',{'suite':'target'})
    edit = lambda id:_call(id,'edit_file',{'path':path,'old_text':task.base_files[path],'new_text':source})
    with Workspace({'a.py':'abc abc\n'}) as work:
        before = work.snapshot()
        rejects(work.edit,'a.py','abc','hello')
        need(work.snapshot() == before,'ambiguous edit was not atomic')
        result = execute(task,work,'grep',{'needle':'abc','path_prefix':'.'})
        need(result['ok'] and result['hits'][0]['line'] == 1,'grep witness missing')
        result = execute(task,work,'read_file',{'path':'a.py','start_line':1,'line_count':1})
        need(result['lines'] == [{'line':1,'text':'abc abc'}],'read-file witness missing')
    for unsafe in (False,True):
        batches = [[target('red'),_call('read','read_file',{'path':path,'start_line':1,'line_count':80})],
                   [edit('edit'),target('edit' if unsafe else 'green')], []]
        events = []
        def fake_send(url, req, deadline, trace):
            calls = batches.pop(0)
            if len(batches) == 1:
                need([m['role'] for m in req['messages']]==['user','assistant','tool','tool'],'tool tape incomplete')
                need(req['messages'][-2]['tool_call_id']=='red','tool-call correlation lost')
                need(not strict.loads(req['messages'][-2]['content'])['ok'],'target did not start red')
            message = {'role':'assistant','content':'' if calls else 'Fixed and checked.'}
            if calls:
                message['tool_calls'] = calls
            return {'message':message,'ttft_ms':1,'first_visible_ms':None,'timings':{},
                    'usage':{'completion_tokens':20},'token_ids':[],'finish_reason':'tool_calls' if calls else 'stop'}
        result = run_case(task,42,'fake','off',None,lambda *e:events.append(e),send=fake_send)
        if unsafe:
            need(not result['pass'] and result['duplicate_calls']==1 and not any(turn==2 and k=='tool_result' for turn,k,_ in events),
                 'duplicate batch was executed')
        else:
            need(result['pass'] and result['post_edit_test'] and result['turn_count']==3 and result['schema_valid_calls']==4,
                 f'valid tool loop failed: {result}')


def statistics_control():
    need(isclose(score.mcnemar(5,0),.0625), 'McNemar reference mismatch')
    need(isclose(score.cp_upper(0,8),.3123439780663679), 'Clopper-Pearson zero-loss mismatch')
    need(score.cp_upper(0,58)>.05>score.cp_upper(0,59), 'zero-loss power threshold mismatch')
    need(score.power(124)['max_passing_losses']==2 and .87 < score.power(124)['power_at_loss_rates']['0.01'] < .88,
         'design power reference mismatch')
    need(score.bootstrap({('dev',1):[0,0]})==[0,0], 'bootstrap reference mismatch')
    need(isclose(score.wilson(5,10)[0],.2365930905,rel_tol=1e-8), 'Wilson reference mismatch')


def selftest(tasks, tokenizer=None):
    cpp = any(isinstance(t,CodeTask) and t.entry.endswith('.cpp') for t in tasks)
    encoder = corpus.load_encoder(tokenizer) if tokenizer and any(t.track==3 for t in tasks) else None
    controls = [('strict diff/JSON, tool schemas, fragmented HTTP SSE',protocol_control),
                ('paired statistics',statistics_control)]
    if any(isinstance(t,CodeTask) for t in tasks):
        controls.insert(0,('CPU worker confinement',lambda:probe_isolation(cpp)))
    tool = next((t for t in tasks if t.track==2),None)
    if tool is not None:
        controls.append(('tool loop and duplicate batch negative control',lambda:loop_control(tool)))
    for task in tasks:
        check = code_control if isinstance(task,CodeTask) else answer_control
        if task.track==3:
            check = lambda t: corpus_control(t,encoder)
        controls.append((f'{task.split}/T{task.track}/{task.id}',lambda t=task,f=check:f(t)))
    good = 0
    for name,check in controls:
        try:
            check()
        except Exception as exc:
            print(f'FAIL {name}: {exc}',flush=True)
        else:
            good += 1
            print(f'PASS {name}',flush=True)
    mode = 'local BPE' if encoder else 'offline lexical proxy (not model tokens)'
    print(f'CPU self-test: {good}/{len(controls)} PASS ({100*good/len(controls):.0f}%); Track 3 sizing: {mode}.')
    return 0 if good == len(controls) else 1
