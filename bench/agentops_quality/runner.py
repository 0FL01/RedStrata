"""Run isolated AgentOps evaluation cases and write private, paired receipts."""

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import budget, corpus, http, strict
from .sandbox import IsolationError, Workspace, digest, probe_isolation, run_checks
from .tasks import ANSWER_TASKS, CODE_TASKS, CodeTask, expected_answer
from .tool_calls import TOOLS, call_id, execute, validate

TASKS = (*CODE_TASKS, *corpus.RETRIEVAL_TASKS, *ANSWER_TASKS)
DEFAULT_URL = 'http://127.0.0.1:8080'


def prompt(task, built=None):
    if task.track == 3:
        return built[0] + built[1]
    if task.track == 2:
        return (f'{task.issue}\n\nProject files: {", ".join(sorted(task.base_files))}. '
                f'Entry: {task.entry}. Start by inspecting the target regression with run_tests '
                '(suite target), then discover the implementation and make atomic edits. '
                'After the final edit, run target tests successfully. Finish with a short summary. '
                'At most two ordered calls per assistant turn and eight calls total; reserve a turn to finish.')
    if isinstance(task, CodeTask):
        sources = '\n\n'.join(f'--- {path} ---\n{text}' for path,text in sorted(task.base_files.items()))
        tests = [{'id':c.id,'args':c.args,'expected':c.expected} for c in task.public_tests]
        return (f'{task.issue}\n\nReturn only a raw unified diff (--- a/<file>, +++ b/<file>, exact @@ hunks), '
                'without Markdown or git metadata. Edit only the supplied files.\n\n' + sources
                + '\nPublic regression examples (entry probe arguments or CLI samples/width):\n' + strict.dumps(tests))
    return task.issue + '\nInput JSON:\n' + strict.dumps(task.data)


def turn_seed(seed, turn):
    if seed == 0 or turn == 1:
        return seed
    return int(digest([seed,turn])[:8],16) & 0x7fffffff


def request(messages, model, effort, seed, turn, cap, tools):
    result = {'model':model,'messages':messages,'temperature':0 if not seed else 0.7,
              'top_p':1 if not seed else .95,'seed':turn_seed(seed,turn),'max_tokens':cap,
              'reasoning_effort':effort,'stream':True,'stream_options':{'include_usage':True}}
    if tools:
        result.update(tools=TOOLS,tool_choice='auto')
    return result


def number(value):
    return value if type(value) in (int,float) and value >= 0 else None


def count(value):
    return value if type(value) is int and value >= 0 else None


class AccountingError(ValueError):
    pass


def completion_counts(response):
    # Strata Chat completion_tokens includes reasoning, tool syntax and stop IDs.
    # Reasoning details (if supplied) are a subset, never an additional charge.
    usage, timing = response['usage'], response['timings']
    emitted = count(usage.get('completion_tokens'))
    predicted = count(timing.get('predicted_n'))
    if emitted is None or ('predicted_n' in timing and predicted != emitted):
        raise AccountingError('missing/invalid completion_tokens or disagreement with predicted_n')
    details = usage.get('completion_tokens_details')
    reasoning = None
    if details is not None:
        if type(details) is not dict:
            raise AccountingError('invalid completion_tokens_details')
        if 'reasoning_tokens' in details:
            reasoning = count(details['reasoning_tokens'])
            if reasoning is None or reasoning > emitted:
                raise AccountingError('invalid reasoning_tokens subset')
    msg = response['message']
    if not emitted and (msg['content'] or msg.get('reasoning_content') or msg.get('tool_calls')):
        raise AccountingError('zero completion_tokens for nonempty SSE output')
    return emitted, reasoning


def telemetry(response, emitted):
    timing, usage = response['timings'], response['usage']
    details = usage.get('prompt_tokens_details')
    cached = count(details.get('cached_tokens')) if type(details) is dict else None
    if cached is None:
        cached = count(timing.get('cache_n'))
    total = count(usage.get('prompt_tokens'))
    fresh = count(timing.get('prompt_n'))
    if fresh is None and cached is not None and total is not None and cached <= total:
        fresh = total-cached
    pp_ms = number(timing.get('prompt_ms'))
    decode_ms = number(timing.get('predicted_ms'))
    pp = fresh*1000/pp_ms if fresh is not None and pp_ms else number(timing.get('prompt_per_second'))
    tg = emitted*1000/decode_ms if emitted is not None and decode_ms else number(timing.get('predicted_per_second'))
    accepted, offered = count(timing.get('draft_n_accepted')), count(timing.get('draft_n'))
    if accepted is None or offered is None or accepted > offered:
        accepted = offered = None
    return {k:v for k,v in dict(ttft_ms=response['ttft_ms'], first_visible_ms=response['first_visible_ms'],
            prompt_tokens=total,cached_tokens=cached,fresh_tokens=fresh,pp_ms=pp_ms,decode_ms=decode_ms,
            emitted_ids=emitted,pp=pp,tg=tg,draft_accepted=accepted,draft_offered=offered).items()}


def grade_code(task, work, deadline, trace):
    public = run_checks(task,work,task.public_tests,deadline)
    hidden = run_checks(task,work,task.hidden_tests,deadline)
    trace('grade_public',public)
    trace('grade_hidden',hidden)
    return {'syntax_ok':public['syntax_ok'] and hidden['syntax_ok'],
            'passed_public':sum(row['pass'] for row in public['checks']), 'total_public':len(task.public_tests),
            'passed_hidden':sum(row['pass'] for row in hidden['checks']), 'total_hidden':len(task.hidden_tests),
            'pass':public['exit_status'] == hidden['exit_status'] == 0}


def grade_answer(task, text, built=None):
    try:
        actual = strict.loads(text)
    except ValueError:
        return {'syntax_ok':False,'pass':False}
    if built is not None:
        ok, fields = corpus.grade(actual,built[2])
    else:
        expected = expected_answer(task)
        ok = strict.exact(actual,expected)
        fields = {k:strict.exact(actual.get(k),v) for k,v in expected.items()} if type(actual) is dict else {}
    return {'syntax_ok':True,'pass':ok,'assertions':fields}


def run_case(task, seed, model, effort, url, emit, built=None, send=http.chat, limits=None):
    max_turns, per_turn, cap, seconds = limits if limits is not None else budget.LEGACY[task.track]
    text = prompt(task,built)
    messages = [{'role':'user','content':text}]
    first_request = request(messages,model,effort,seed,1,min(cap,per_turn),task.track == 2)
    input_sha = digest(first_request)
    row = {'prompt_sha256':digest(text),'root_request_sha256':input_sha,'deadline_ms':seconds*1000,
           'token_caps':{'per_turn':per_turn,'total':cap,'turns':max_turns},'pass':False,'status':'model_failure',
           'failure_codes':[],'turn_count':0,'call_count':0,'schema_valid_calls':0,'executed_calls':0,
           'edit_misses':0,'duplicate_calls':0,'tool_errors':0,'post_edit_test':False,'turn_metrics':[],
           'completed_turn_tokens':0,'completion_tokens':0}
    if built:
        row['corpus'] = built[3]
    turn = 0
    work = None
    started = time.monotonic()
    deadline = started + seconds
    used_ids = set()
    edited = False
    red = False
    final = None
    phase = 'setup'
    in_flight = False

    def trace(kind, payload):
        emit(turn,kind,payload)

    def stop(code):
        row['failure_codes'].append(code)
        row['termination'] = code
        if code == 'deadline':
            row['deadline_phase'] = phase

    try:
        if isinstance(task,CodeTask):
            work = Workspace(task.base_files)
            work.__enter__()
            row['fixture_sha256'] = digest({'files':task.base_files,
                'checks':[asdict(c) for c in task.public_tests+task.hidden_tests]})
        for turn in range(1,max_turns+1):
            if time.monotonic() >= deadline:
                stop('deadline')
                break
            if cap <= 0:
                stop('token_budget_exhausted')
                break
            row['turn_count'] = turn
            payload = request(messages,model,effort,seed,turn,min(cap,per_turn),task.track == 2)
            trace('request',{'sha256':digest(payload),'requested_seed':payload['seed'],
                             'workspace_sha256':digest(work.snapshot()) if work else None})
            phase = 'generation'
            in_flight = True
            response = send(url,payload,deadline,trace)
            assistant = response['message']
            trace('assistant',assistant)
            trace('server_metrics',{k:v for k,v in response.items() if k != 'message'})
            emitted, reasoning = completion_counts(response)
            in_flight = False
            cap -= emitted
            row['completed_turn_tokens'] += emitted
            metric = telemetry(response,emitted)
            finish = response['finish_reason']
            metric.update(finish_reason=finish, requested_max_tokens=payload['max_tokens'],
                          completion_tokens=emitted, reasoning_tokens=reasoning, remaining_tokens=cap,
                          strata_wrap_up_text_seen='I have thought about this long enough; time to give my answer.'
                          in assistant.get('reasoning_content',''))
            row['turn_metrics'].append(metric)
            calls = assistant.get('tool_calls',[])
            row['call_count'] += len(calls)
            if cap < 0 or emitted > payload['max_tokens']:
                stop('token_budget_exceeded')
                break
            if task.track == 3 and built[3]['units'] == 'polystrata_bpe_content':
                n = metric['prompt_tokens']
                if n is None or not task.depth <= n <= task.depth + 2048:
                    stop('unverified_context_length')
                    row['status']='infrastructure_error'
                    break
            if finish == 'length':
                # A partially streamed call is not a valid batch. Keep the length
                # failure visible and never execute or grade truncated output.
                stop('length')
                row['length_at_request_cap'] = emitted == payload['max_tokens']
                break
            if calls or finish == 'tool_calls':
                if task.track != 2 or finish != 'tool_calls' or not calls:
                    stop('unexpected_or_incomplete_tool_calls')
                    break
                ids = [call_id(c) for c in calls]
                dup = len([id for i,id in enumerate(ids) if id is not None and (id in used_ids or id in ids[:i])])
                row['duplicate_calls'] += dup
                if None in ids or dup or len(calls)>2 or row['call_count']>8:
                    stop('unsafe_or_over_budget_tool_batch')
                    break  # no side effects for any call in a structurally unsafe batch
                if turn == max_turns:
                    stop('turn_budget_exhausted')
                    break
                phase = 'tools'
                parsed = []
                for call in calls:
                    try:
                        parsed.append((validate(call),None))
                        row['schema_valid_calls'] += 1
                    except (ValueError,TypeError) as exc:
                        parsed.append((None,str(exc)[:160]))
                messages.append(assistant)
                for id,(valid,error) in zip(ids,parsed):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('case deadline')
                    used_ids.add(id)
                    if error:
                        result = {'ok':False,'error':'invalid_tool_call','detail':error}
                    else:
                        name,args = valid
                        row['executed_calls'] += 1
                        result = execute(task,work,name,args,deadline)
                        if name == 'edit_file' and result['ok']:
                            edited = True
                            row['post_edit_test'] = False
                        if name == 'edit_file' and result.get('error') == 'edit_match_count':
                            row['edit_misses'] += 1
                        if name == 'run_tests' and args['suite'] == 'target':
                            if not edited and not result['ok']:
                                red = True
                            if edited and result['ok']:
                                row['post_edit_test'] = True
                    row['tool_errors'] += not result['ok']
                    trace('tool_result',{'id':id,'result':result,'workspace_sha256':digest(work.snapshot())})
                    messages.append({'role':'tool','tool_call_id':id,'content':strict.dumps(result)})
                continue
            if finish != 'stop':
                stop('generation_' + finish)
                break
            final = assistant['content']
            row['termination'] = 'stop'
            break
        if final is not None:
            phase = 'grading'
            if task.track == 2:
                if not (red and edited and row['post_edit_test'] and 2 <= turn <= max_turns and final.strip()):
                    stop('tool_loop_did_not_converge')
                elif row['schema_valid_calls'] != row['call_count']:
                    stop('invalid_tool_call')
                else:
                    row.update(grade_code(task,work,deadline,trace))
            elif work:
                try:
                    patch = strict.apply_diff(final,task.base_files)
                    for path, replacement in patch.items():
                        work.replace(path,replacement)
                except ValueError:
                    stop('invalid_diff')
                    row['syntax_ok']=False
                else:
                    trace('patch_applied',{'paths':sorted(patch),'workspace_sha256':digest(work.snapshot())})
                    row.update(grade_code(task,work,deadline,trace))
            else:
                row.update(grade_answer(task,final,built))
            if not row['pass'] and not row['failure_codes']:
                row['failure_codes'].append('oracle_failed')
    except IsolationError as exc:
        stop('isolation_error')
        row['status']='infrastructure_error'
        trace('error',str(exc))
    except AccountingError as exc:
        stop('unverified_completion_accounting')
        row['status']='infrastructure_error'
        trace('error',str(exc))
    except TimeoutError:
        stop('deadline')
    except urllib.error.HTTPError as exc:
        stop(f'http_{exc.code}')
        row['status']='infrastructure_error'
        trace('error',str(exc))
    except (OSError,ValueError) as exc:
        stop('transport_or_protocol_error')
        row['status']='infrastructure_error'
        trace('error',str(exc))
    finally:
        if work is not None and work.temp is not None and work.fd is not None:
            work.__exit__()
    elapsed = (time.monotonic()-started)*1000
    row['completion_tokens'] = None if in_flight else row['completed_turn_tokens']
    if elapsed >= row['deadline_ms']:
        row['pass'] = False
        if 'deadline' not in row['failure_codes']:
            stop('deadline')
    row['ttcc_ms'] = elapsed if row['pass'] else None
    row['elapsed_ms'] = elapsed
    if row['pass']:
        row['status'] = 'pass'
    row['ttft_ms'] = row['turn_metrics'][0]['ttft_ms'] if row['turn_metrics'] else None
    for k in ('draft_accepted','draft_offered'):
        vals = [m[k] for m in row['turn_metrics'] if m[k] is not None]
        row[k] = sum(vals) if vals else None
    for name,numer,span in [('pp','fresh_tokens','pp_ms'),('tg','emitted_ids','decode_ms')]:
        spans = [m for m in row['turn_metrics'] if m[span] and m[numer] is not None]
        speeds = [m[name] for m in row['turn_metrics'] if m[name] is not None]
        row[name] = (sum(m[numer] for m in spans)*1000/sum(m[span] for m in spans) if spans
                     else sum(speeds)/len(speeds) if speeds else None)
    return row


def _selections(text, allowed):
    values = tuple(int(v) for v in text.split(','))
    if not values or len(set(values)) != len(values) or not all(allowed(v) for v in values):
        raise ValueError(f'invalid selection: {text}')
    return values


def run_suite(args, selections, seeds, profile):
    if any(isinstance(t,CodeTask) for t in selections):
        probe_isolation(any(isinstance(t,CodeTask) and t.entry.endswith('.cpp') for t in selections))
    if any(t.track == 3 for t in selections) and not args.tokenizer:
        raise ValueError('Track 3 HTTP requires --tokenizer <local Strata tokenizer dir>; offline proxy is self-test only')
    url = http.endpoint(args.url)
    encoder = corpus.load_encoder(args.tokenizer) if args.tokenizer and any(t.track == 3 for t in selections) else None
    out = args.out
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    if out.is_symlink() or any(out.iterdir()):
        raise ValueError('--out must be a fresh empty directory')
    out.chmod(0o700)
    os.umask(0o077)
    run_id = uuid.uuid4().hex
    rows = []
    seq = 0
    expected = [{'task_id':t.id,'family_id':t.family,'track':t.track,'split':t.split,'seed':s}
                for t in selections for s in seeds]
    with (out/'events.jsonl').open('x') as events, (out/'cases.jsonl').open('x') as cases:
        for task in selections:
            built = corpus.build(task,encoder) if task.track == 3 else None
            for seed in seeds:
                base = {'schema_v':1,'run_id':run_id,'arm':args.arm_name,'task_id':task.id,
                        'family_id':task.family,'track':task.track,'split':task.split,'seed':seed,
                        'budget_profile_sha256':profile.identity['profile_sha256']}
                def emit(turn,kind,value):
                    nonlocal seq
                    seq += 1
                    data = {**base,'event_seq':seq,'turn':turn,'event':kind,'monotonic_ns':time.monotonic_ns(),
                            'payload_sha256':digest(value),'payload':value}
                    events.write(strict.dumps(data)+'\n')
                row = {**base,**run_case(task,seed,args.model,args.reasoning_effort,url,emit,built,
                                       limits=profile.for_task(task))}
                rows.append(row)
                cases.write(strict.dumps(row)+'\n')
                cases.flush()
                events.flush()
                print(f'{task.id} seed={seed}: {row["status"]} ({", ".join(row["failure_codes"]) or "correct"})',flush=True)
    status = Counter(row['status'] for row in rows)
    hashes = {}
    for name in ('cases.jsonl','events.jsonl'):
        with (out/name).open('rb') as f:
            hashes[name] = hashlib.file_digest(f,'sha256').hexdigest()
    summary = {'schema_v':1,'run_id':run_id,'arm':args.arm_name,'transport':'http','suite':args.suite,
               'seeds':list(seeds),'model':args.model,'reasoning_effort':args.reasoning_effort,'budget':profile.identity,
               'failure_code_counts':dict(Counter(code for r in rows for code in r['failure_codes'])),
               'expected':expected,'cases':len(rows),'passed':status['pass'],'status_counts':dict(status),
               'receipts_sha256':hashes}
    summary['pass_rate'] = summary['passed']/summary['cases']
    (out/'summary.json').write_text(strict.dumps(summary)+'\n',encoding='utf-8')
    return 3 if status['infrastructure_error'] else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpu-self-test',action='store_true')
    p.add_argument('--transport',choices=('http',),default='http')
    p.add_argument('--url',default=DEFAULT_URL)
    p.add_argument('--model',default='strata')
    p.add_argument('--reasoning-effort',default='off')
    p.add_argument('--budget-profile',type=Path)
    p.add_argument('--tasks',help='comma-separated existing task IDs, calibration/dev only')
    p.add_argument('--tokenizer',type=Path)
    p.add_argument('--suite',choices=('dev','holdout','all'),default='all')
    p.add_argument('--tracks',default='1,2,3,4')
    p.add_argument('--seeds',default='0,42,1337,2026')
    p.add_argument('--arm-name',default='arm')
    p.add_argument('--out',type=Path)
    args = p.parse_args(argv)
    try:
        tracks = _selections(args.tracks,lambda n:1<=n<=4)
        seeds = _selections(args.seeds,lambda n:0<=n<=0x7fffffff)
        selected = [t for t in TASKS if t.track in tracks and args.suite in ('all',t.split)]
        if not selected:
            raise ValueError('no cases selected')
        if args.cpu_self_test:
            from .selftest import selftest
            return selftest(selected,args.tokenizer)
        if not args.out:
            raise ValueError('--out is required for an HTTP run')
        profile = budget.profile(args.budget_profile,TASKS,args.reasoning_effort,args.suite)
        if args.budget_profile and args.suite in ('holdout','all') and (
                set(tracks) != {1,2,3,4} or not {0,42,1337,2026}.issubset(seeds)):
            raise ValueError('locked holdout requires all four tracks and at least the four default seeds')
        if args.tasks is not None:
            ids = args.tasks.split(',')
            if (profile.identity['stage'] != 'calibration' or len(ids) != len(set(ids))
                    or set(ids) - {t.id for t in selected}):
                raise ValueError('--tasks requires distinct selected calibration/dev task IDs')
            selected = [t for t in selected if t.id in ids]
        return run_suite(args,selected,seeds,profile)
    except (ValueError, OSError, IsolationError, ImportError) as exc:
        print(f'AgentOps configuration error: {exc}',file=sys.stderr)
        return 4


if __name__ == '__main__':
    raise SystemExit(main())
