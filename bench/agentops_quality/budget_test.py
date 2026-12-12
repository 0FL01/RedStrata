"""CPU-only controls for high-effort budgeting, receipts, and censoring."""

import argparse
import io
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from . import budget, http, runner, score, strict
from .selftest import _call
from .tasks import ANSWER_TASKS, CODE_TASKS, expected_answer


PROFILE = Path(__file__).with_name('c7-high-calibration-v1.json')
ANSWER = ANSWER_TASKS[0]
TOOL = next(t for t in CODE_TASKS if t.track == 2)


def response(text='', *, tokens=7, reasoning=None, finish='stop', calls=(), timing=None):
    usage = {} if tokens is None else {'completion_tokens':tokens}
    if reasoning is not None:
        usage['completion_tokens_details'] = {'reasoning_tokens':reasoning}
    msg = {'role':'assistant','content':text}
    if calls:
        msg['tool_calls'] = list(calls)
    if reasoning:
        msg['reasoning_content'] = 'think'
    return {'message':msg,'ttft_ms':1,'first_visible_ms':None,'timings':timing or {},
            'usage':usage,'token_ids':[5],'finish_reason':finish}


def run(task, send, limits=(1, 100, 100, 10)):
    return runner.run_case(task,0,'fake','high',None,lambda *_:None,send=send,limits=limits)


class LimitsTest(unittest.TestCase):
    def test_profile(self):
        cut = budget.profile(PROFILE,runner.TASKS,'high','dev')
        self.assertEqual(cut.for_task(TOOL),(6,1536,6144,300))
        for path,effort,suite in [(None,'high','dev'), (PROFILE,'off','dev'), (PROFILE,'high','holdout')]:
            with self.assertRaises(ValueError):
                budget.profile(path,runner.TASKS,effort,suite)
        raw = strict.loads(PROFILE.read_text())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'profile.json'
            holdout_id = next(t.id for t in runner.TASKS if t.split == 'holdout')
            for k,v in [('corpus_sha256','changed'),('dev_tasks',{holdout_id:raw['tracks']['1']}),
                        ('tracks',{**raw['tracks'],'1':{**raw['tracks']['1'],'total':4095}})]:
                path.write_text(strict.dumps({**raw,k:v}))
                with self.assertRaises(ValueError):
                    budget.profile(path,runner.TASKS,'high','dev')
            altered = {**raw,'dev_tasks':{ANSWER.id:{**raw['tracks']['4'],'seconds':256}}}
            path.write_text(strict.dumps(altered))
            other = budget.profile(path,runner.TASKS,'high','dev')
            self.assertNotEqual(cut.identity,other.identity)
            self.assertEqual(other.for_task(ANSWER)[-1],256)
            path.write_text(strict.dumps({**altered,'id':'cpu-locked-example','stage':'locked'}))
            self.assertEqual(runner.main(['--reasoning-effort','high','--suite','holdout','--tracks','1',
                                          '--budget-profile',str(path),'--out',str(Path(d)/'out')]),4)

    def test_xhigh_requires_its_own_profile(self):
        for path in (None, PROFILE):
            with self.assertRaises(ValueError):
                budget.profile(path, runner.TASKS, 'xhigh', 'dev')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'profile.json'
            raw = strict.loads(PROFILE.read_text())
            path.write_text(strict.dumps({**raw, 'reasoning_effort':'xhigh'}))
            profile = budget.profile(path, runner.TASKS, 'xhigh', 'dev')
            self.assertEqual(profile.for_task(TOOL), (6,1536,6144,300))
            self.assertNotEqual(profile.identity, budget.profile(PROFILE, runner.TASKS, 'high', 'dev').identity)
            with self.assertRaises(ValueError):
                budget.profile(path, runner.TASKS, 'high', 'dev')
            with self.assertRaises(ValueError):
                budget.profile(path, runner.TASKS, 'xhigh', 'holdout')

    def test_exact_answer_and_reasoning_subset_charged_once(self):
        text = strict.dumps(expected_answer(ANSWER))
        full = run(ANSWER,lambda *_:response(text,tokens=100,reasoning=82,timing={'predicted_n':100}))
        self.assertTrue(full['pass'])  # stop at budget is legal
        self.assertEqual(full['completion_tokens'],100)
        self.assertEqual(full['turn_metrics'][0]['reasoning_tokens'],82)
        self.assertEqual(full['turn_metrics'][0]['remaining_tokens'],0)
        self.assertIsNotNone(full['ttcc_ms'])
        cut = run(ANSWER,lambda *_:response(text,tokens=100,reasoning=82,finish='length'))
        self.assertFalse(cut['pass'])  # parseable tail must not bypass finish_reason
        self.assertEqual(cut['failure_codes'],['length'])
        self.assertTrue(cut['length_at_request_cap'])
        self.assertIsNone(cut['ttcc_ms'])
        short_cut = run(ANSWER,lambda *_:response(text,tokens=90,reasoning=82,finish='length'))
        self.assertFalse(short_cut['length_at_request_cap'])
        over = run(ANSWER,lambda *_:response(text,tokens=101,reasoning=82))
        self.assertEqual(over['failure_codes'],['token_budget_exceeded'])
        self.assertEqual(over['completion_tokens'],101)

    def test_c7_sse_separates_reasoning_but_charges_the_whole_turn(self):
        def send(*_):
            text = strict.dumps(expected_answer(ANSWER))
            packets = [({'reasoning_content':'analysis'},None,{}), ({'content':text},None,{}),
                       ({},'stop',{'usage':{'completion_tokens':97,'prompt_tokens':200,'total_tokens':297},
                                   'timings':{'predicted_n':97}})]
            now = time.monotonic()
            tape = b''.join(b'data: ' + strict.dumps({'id':'fake','choices':[
                {'index':0,'delta':delta,'finish_reason':finish}],**extra}).encode()+b'\n\n'
                for delta,finish,extra in packets) + b'data: [DONE]\n\n'
            return http.consume(io.BytesIO(tape),now,now+1)
        r = run(ANSWER,send)
        self.assertTrue(r['pass'])
        self.assertEqual(r['completion_tokens'],97)
        self.assertIsNone(r['turn_metrics'][0]['reasoning_tokens'])  # C7 Chat has no breakdown

    def test_missing_and_conflicting_accounting_rejected(self):
        for kw in [{'tokens':None},{'tokens':True},{'tokens':0}, {'reasoning':8},
                   {'timing':{'predicted_n':8}}]:
            r = run(ANSWER,lambda *_:response('{}',**kw))
            self.assertEqual(r['status'],'infrastructure_error')
            self.assertEqual(r['failure_codes'],['unverified_completion_accounting'])
            self.assertIsNone(r['completion_tokens'])
            self.assertEqual(r['completed_turn_tokens'],0)

    def test_tool_charge_length_and_timeout(self):
        limits = (3,100,150,10)
        first = _call('x','read_file',{'path':'memo.py','start_line':1,'line_count':1})
        second = _call('y','read_file',{'path':'memo.py','start_line':1,'line_count':1})
        requests = []
        def send(_,payload,*_rest):
            requests.append(payload['max_tokens'])
            return (response(tokens=90,reasoning=67,finish='tool_calls',calls=[first]) if len(requests)==1
                    else response(tokens=60,reasoning=43,finish='length',calls=[second]))
        r = run(TOOL,send,limits)
        self.assertEqual(requests,[100,60])
        self.assertEqual(r['completion_tokens'],150)
        self.assertEqual(r['executed_calls'],1)
        self.assertEqual(r['failure_codes'],['length'])
        requests.clear()
        def timeout(_,payload,*_rest):
            if requests:
                raise TimeoutError('deadline')
            return send(_,payload)
        r = run(TOOL,timeout,limits)
        self.assertEqual(r['failure_codes'],['deadline'])
        self.assertEqual(r['deadline_phase'],'generation')
        self.assertIsNone(r['completion_tokens'])
        self.assertEqual(r['completed_turn_tokens'],90)
        calls = iter((first,second))
        r = run(TOOL,lambda *_:response(tokens=90,finish='tool_calls',calls=[next(calls)]),(2,100,200,10))
        self.assertEqual(r['failure_codes'],['turn_budget_exhausted'])
        self.assertEqual(r['executed_calls'],1)
        calls = iter((first,second))
        r = run(TOOL,lambda *_:response(tokens=100,finish='tool_calls',calls=[next(calls)]),(3,100,200,10))
        self.assertEqual(r['failure_codes'],['token_budget_exhausted'])
        self.assertEqual(r['executed_calls'],2)

    def test_wrapped_http_and_grading_deadline(self):
        with patch.object(http.urllib.request.OpenerDirector,'open',side_effect=urllib.error.URLError(TimeoutError())):
            with self.assertRaises(TimeoutError):
                http.chat('http://127.0.0.1:8080',{},time.monotonic()+1,lambda *_:None)
        with patch.object(runner,'grade_answer',side_effect=TimeoutError('grade deadline')):
            r = run(ANSWER,lambda *_:response('{}'))
        self.assertEqual(r['failure_codes'],['deadline'])
        self.assertEqual(r['deadline_phase'],'grading')
        self.assertEqual(r['completion_tokens'],7)

    def test_score_budget_identity_and_no_disappearing_budget_misses(self):
        cur = budget.profile(PROFILE,runner.TASKS,'high','dev')
        locked = budget.Budget({**cur.identity,'stage':'locked'},cur.tracks,cur.tasks)
        with tempfile.TemporaryDirectory() as d, patch.object(runner.http,'endpoint',return_value=None):
            d = Path(d)
            for arm,profile in [('c7',locked), ('other',locked),
                                ('mismatch',budget.Budget({**locked.identity,'profile_sha256':'mismatch'},
                                                          locked.tracks,locked.tasks)), ('pilot',cur), ('pilot-repeat',cur)]:
                args = argparse.Namespace(url=None,tokenizer=None,out=d/arm,model='fake',reasoning_effort='high',
                                          arm_name=arm,suite='dev')
                case = runner.run_case
                def fake(*a, **kw):
                    return case(*a, **kw, send=lambda *_:response('{}',finish='length',tokens=4096)
                                if a[1] == 0 else response('{}',tokens=None))
                with patch.object(runner,'run_case',side_effect=fake):
                    self.assertEqual(runner.run_suite(args,[ANSWER],[0,42],profile),3)
            s,rows = score.load_receipt(d/'c7')
            self.assertEqual(s['budget'],locked.identity)
            self.assertEqual(s['failure_code_counts']['length'],1)
            diagnostic = budget.diagnostics(s,rows)
            self.assertEqual(diagnostic['scheduled'],2)
            self.assertEqual(diagnostic['cases'][0]['actual_total_tokens'],4096)
            self.assertIsNone(diagnostic['cases'][1]['actual_total_tokens'])
            self.assertEqual(score.main(['--baseline',str(d/'c7'),'--candidate',str(d/'mismatch')]),4)
            self.assertEqual(score.main(['--baseline',str(d/'pilot'),'--candidate',str(d/'pilot-repeat')]),4)
            self.assertEqual(score.main(['--baseline',str(d/'c7'),'--candidate',str(d/'c7')]),4)
            with self.assertRaisesRegex(ValueError, 'ordered schedules'):
                score.compare(rows, dict(reversed(list(rows.items()))))
            path = d/'score.json'
            self.assertEqual(score.main(['--baseline',str(d/'c7'),'--candidate',str(d/'other'),'--out',str(path)]),3)
            rep = strict.loads(path.read_text())
            self.assertEqual(rep['status'],'INCONCLUSIVE')
            self.assertEqual(rep['paired_cases'],0)  # family-wide statistics are explicitly incomplete
            self.assertEqual(rep['all_scheduled_outcomes']['baseline']['scheduled'],2)
            self.assertEqual(rep['all_scheduled_outcomes']['baseline']['budget_failure_counts']['length'],1)


    def test_ttcc_on_common_successes_keeps_the_same_denominator(self):
        def case(ms):
            return {'pass':ms is not None, 'ttcc_ms':ms, 'deadline_ms':500, 'track':1,
                    'ttft_ms':None, 'pp':None, 'tg':None, 'call_count':0, 'schema_valid_calls':0,
                    'draft_accepted':None, 'draft_offered':None}
        separate = [(case(400),case(None)), (case(None),case(10))]
        empty = score.summarize_metrics(separate)['common_success_ttcc_ms']
        self.assertTrue(all(v['n']==0 and v['mean'] is None for v in empty.values()))
        metrics = score.summarize_metrics(separate + [(case(30),case(50)), (case(70),case(80))])
        common = metrics['common_success_ttcc_ms']
        self.assertEqual(common['baseline'],score.dist([30,70]))
        self.assertEqual(common['candidate'],score.dist([50,80]))
        self.assertEqual(common['paired_candidate_minus_baseline'],score.dist([20,10]))
        self.assertEqual(metrics['ttcc_ms']['baseline']['n'],3)
        self.assertEqual(metrics['deadline_capped_ttcc_ms']['candidate'],score.dist([500,10,50,80]))

    def test_validate_locked_holdout_bank_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'profile.json'
            raw = strict.loads(PROFILE.read_text())
            raw.update(id='synthetic-locked',stage='locked')
            path.write_text(strict.dumps(raw))
            profile = budget.profile(path,runner.TASKS,'high','holdout')
            seeds = [0,42,1337,2026]
            summary = dict(budget=profile.identity,suite='holdout',reasoning_effort='high',seeds=seeds)
            rows = {}
            for t in runner.TASKS:
                if t.split != 'holdout':
                    continue
                turns, per_turn, total, seconds = profile.for_task(t)
                for seed in seeds:
                    rows[t.id,t.family,t.track,t.split,seed] = dict(deadline_ms=seconds*1000,
                        token_caps=dict(per_turn=per_turn,total=total,turns=turns))
            score.validate_locked_holdout(summary,rows,path)
            with self.assertRaisesRegex(ValueError,'--locked-profile'):
                score.validate_locked_holdout(summary,rows,None)
            with self.assertRaisesRegex(ValueError,'full bank'):
                score.validate_locked_holdout(summary,dict(list(rows.items())[:-1]),path)
            with self.assertRaisesRegex(ValueError,'four default seeds'):
                score.validate_locked_holdout({**summary,'seeds':[0,42]},rows,path)
            next(iter(rows.values()))['deadline_ms'] -= 1
            with self.assertRaisesRegex(ValueError,'case limit differs'):
                score.validate_locked_holdout(summary,rows,path)

    def test_paired_retrieval_prompt_lengths(self):
        k = ('source','family',3,'holdout',0)
        common = dict(track=3,split='holdout',family_id='family',status='pass')
        a = {k:{**common,'turn_metrics':[{'prompt_tokens':32798}]}}
        b = {k:{**common,'turn_metrics':[{'prompt_tokens':32799}]}}
        with self.assertRaisesRegex(ValueError,'observed retrieval prompt lengths'):
            score.compare(a,b)


if __name__ == '__main__':
    unittest.main()
