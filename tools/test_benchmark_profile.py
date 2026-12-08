"""CPU-only evidence for comparison admission; the archived IDs remain real, timings are not rerun."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_profile as P
import strata_bench as B

FIXTURES = Path(__file__).with_name('fixtures')


def fixture(name='synthetic'):
    return json.loads((FIXTURES / f'matched_profile_{name}.json').read_text())


class ComparisonTests(unittest.TestCase):
    def test_archived_four_arms_are_two_observational_strata(self):
        x = fixture('archive')
        result = P.compare_receipts(x['contract'], x['arms'])
        self.assertFalse(result['pooled_allowed'])
        groups = {g['route']: g for g in result['strata']}
        self.assertEqual(set(groups), {'mapped', 'cpu_vram'})
        self.assertEqual(set(groups['mapped']['arms']), {'A1', 'B1'})
        self.assertEqual(set(groups['cpu_vram']['arms']), {'A2', 'B2'})
        self.assertEqual(groups['mapped']['output_ids'], 206)
        self.assertEqual(groups['cpu_vram']['output_ids'], 169)
        for g in groups.values():
            self.assertTrue(g['token_ids_equal'])
            self.assertTrue(g['counters_equal'])
            self.assertFalse(g['matched'])  # Missing identities in 2026 audit cannot be invented later.
            self.assertIn('single comparison', g['qualification'])
        self.assertIn('not established', result['numerical_parity'])

    def test_complete_matched_fixture_and_separate_timing_domains(self):
        x = fixture()
        self.assertTrue(P.admit_candidate(x['contract'], x['arms'][1]['profile'])['allowed'])
        result = P.compare_receipts(x['contract'], x['arms'])
        self.assertTrue(result['pooled_allowed'])
        self.assertEqual(set(result['strata'][0]['metrics']), set(P.TIMINGS))
        self.assertEqual(result['strata'][0]['metrics']['startup_ms']['control']['median'], 1000)
        self.assertIn('not established', result['numerical_parity'])

    def test_fallback_is_valid_when_both_profiles_match(self):
        x = fixture()
        for p in [x['contract']['baseline_profile'], *[a['profile'] for a in x['arms']]]:
            p['admission'].update(route='cpu_vram', outcome='budget_refused', reason='page_budget',
                                  admitted_layers=0, admitted_role_triples=0, admitted_rows=0)
        self.assertTrue(P.compare_receipts(x['contract'], x['arms'])['pooled_allowed'])

    def test_unexpected_resolved_conditions_partition_and_fail_preflight(self):
        mutations = {'model_identity':{'sha256':'8'*64}, 'nextn_identity':{'enabled':False},
                     'capacity':{'ram_limit_bytes':1024}, 'expert_cache':{'slots':31},
                     'prefill_chunk':512, 'power_policy':{'profile':'changed'},
                     'admission':{'route':'cpu_vram','outcome':'budget_refused','reason':'page_budget',
                                  'admitted_layers':0,'admitted_role_triples':0,'admitted_rows':0}}
        for field, value in mutations.items():
            with self.subTest(field=field):
                x = fixture(); x['arms'][1]['profile'][field] = value
                self.assertFalse(P.admit_candidate(x['contract'], x['arms'][1]['profile'])['allowed'])
                r = P.compare_receipts(x['contract'], x['arms'])
                self.assertFalse(r['pooled_allowed']); self.assertEqual(len(r['strata']), 2)

    def test_identically_incomplete_or_invalid_profiles_cannot_pass(self):
        invalid = [(key, value) for key in P.PROFILE_FIELDS if key != 'admission'
                   for value in ({}, [], '', 'unknown')]
        invalid += [('model_identity', {'sha256':'unknown'}), ('hardware', {'device':'not recorded'}),
                    ('capacity', {'ram_limit_bytes':-1}), ('capacity', {'ram_limit_bytes':float('inf')}),
                    ('capacity', {'ram_limit_bytes':'4096'}), ('expert_cache', {'slots':-1}),
                    ('expert_cache', {'slots':True}), ('expert_cache', {'mode':'enabled'}),
                    ('prefill_chunk',0), ('prefill_chunk',1.5), ('prefill_chunk',True)]
        for field,value in invalid:
            with self.subTest(field=field,value=value):
                x=fixture()
                for p in [x['contract']['baseline_profile'], *[a['profile'] for a in x['arms']]]:
                    p[field]=copy.deepcopy(value)
                self.assertFalse(P.compare_receipts(x['contract'],x['arms'])['pooled_allowed'])
                self.assertFalse(P.admit_candidate(x['contract'],x['arms'][1]['profile'])['allowed'])

    def test_source_patch_declares_two_elfs_and_sources(self):
        x = fixture(); c = x['contract']; a,b = x['arms']
        b['profile']['elf_sha256']='7'*64; b['profile']['source_sha']='2'*40
        c['treatment'].update(kind='source_patch', control_elf_sha256=a['profile']['elf_sha256'],
            candidate_elf_sha256=b['profile']['elf_sha256'], control_source_sha=a['profile']['source_sha'],
            candidate_source_sha=b['profile']['source_sha'], source_delta='remove unreachable CUDA adapter')
        self.assertTrue(P.compare_receipts(c, x['arms'])['pooled_allowed'])
        for mutate in ('compiler', 'source_delta', 'wrong_elf'):
            y=copy.deepcopy(x)
            if mutate=='compiler': y['arms'][1]['profile']['compiler']=None
            elif mutate=='source_delta': y['contract']['treatment'].pop('source_delta')
            else: y['arms'][1]['profile']['elf_sha256']='6'*64
            self.assertFalse(P.compare_receipts(y['contract'],y['arms'])['pooled_allowed'])

    def test_replay_rejects_input_id_counter_state_drift_and_missing_ids(self):
        for field,value in [('input_sha256','8'*64),('ids',[11,22,34]),('ids',None),
                            ('counters',{}),('state',{'sha256':'0'*64})]:
            with self.subTest(field=field,value=value):
                x=fixture();x['arms'][1]['requests'][0][field]=value
                self.assertFalse(P.compare_receipts(x['contract'],x['arms'])['pooled_allowed'])
        x=fixture();x['arms'][1]['requests'][0]['counters']['reused']=4
        self.assertFalse(P.compare_receipts(x['contract'],x['arms'])['pooled_allowed'])

    def test_autonomous_task_grades_outcome_without_equal_trajectories(self):
        x=fixture(); d={'kind':'autonomous_task','task_sha256':'1'*64,
            'tools_data_sha256':'2'*64,'outcome_rubric_sha256':'3'*64}
        x['contract']['design']=d
        for a in x['arms']: a['design']=d; a['graded_outcome']={'passed':3,'total':4}
        x['arms'][1]['requests'][0]['input_sha256']='4'*64
        x['arms'][1]['requests'][0]['ids']=[44,55]
        r=P.compare_receipts(x['contract'],x['arms'])
        self.assertTrue(r['pooled_allowed']);self.assertIsNone(r['strata'][0]['token_ids_equal'])
        x['arms'][1].pop('graded_outcome')
        self.assertFalse(P.compare_receipts(x['contract'],x['arms'])['pooled_allowed'])
        x['contract']['design']['kind']='scripted_conversation'
        self.assertFalse(P.compare_receipts(x['contract'],x['arms'])['pooled_allowed'])

    def test_treatment_cannot_hide_placement_or_duplicate_arms(self):
        x=fixture();x['contract']['treatment']['changes'][0]['path']=['admission','route']
        self.assertFalse(P.compare_receipts(x['contract'],x['arms'])['pooled_allowed'])
        x=fixture();x['arms'].append(copy.deepcopy(x['arms'][0]))
        self.assertFalse(P.compare_receipts(x['contract'],x['arms'])['pooled_allowed'])

    def test_b01_registration_is_not_final_dispatch(self):
        x=fixture();r=copy.deepcopy(x['arms'][0]['profile']['admission'])
        r.update(schema_version=1,scope='registration',requested_bytes=1000,effective_bytes=800,
                 available_bytes=900,reserve_bytes=100,required_page_bytes=400,registration_us=123)
        lines=['strata: gguf_gpu_admission '+json.dumps(r)]
        parsed=P.admission_from_logs(lines)
        self.assertEqual(parsed['final_route'],'unknown')
        x['arms'][0]['profile']['admission']=parsed
        self.assertIn('final expert admission is unknown',P.profile_errors(x['arms'][0]['profile'],x['contract']))
        lines.append('strata: prompt experts use Q8_1 MMQ on registered GGUF roles')
        self.assertEqual(P.admission_from_logs(lines)['final_route'],'mapped')
        lines.append('strata: direct GGUF role fallback to CPU/VRAM: row alignment')
        parsed=P.admission_from_logs(lines)
        self.assertEqual(parsed['final_route'],'cpu_vram');self.assertEqual(parsed['fallback_reason'],'row alignment')
        self.assertEqual(parsed['effective_bytes'],800)
        lines.append('strata: gguf_gpu_admission '+json.dumps(r))
        self.assertEqual(P.admission_from_logs(lines)['final_route'],'unknown')
        lines.append('strata: prompt experts use Q8_1 MMQ on registered GGUF roles')
        self.assertEqual(P.admission_from_logs(lines)['final_route'],'mapped')
        mapped=P.admission_from_logs(lines)
        lines.append('strata serve: direct GGUF role fallback to CPU/VRAM for the image request')
        self.assertEqual(P.admission_from_logs(lines)['final_route'],'cpu_vram')
        self.assertNotEqual(P.admission_from_logs(lines),mapped)
        before=P.admission_from_logs(lines)
        lines.extend(['strata verify: layers [0, 40) have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows',
                      'strata verify: layers [0, 40) are 100% VRAM resident again: the zero-doorbell graph'])
        after=P.admission_from_logs(lines)
        self.assertEqual(after['final_route'],'cpu_vram')
        self.assertNotEqual(before,after)  # A transient placement change is still an observed change.

    def test_preflight_failure_happens_before_server_or_requests(self):
        x=fixture();x['arms'][1]['profile']['expert_cache']['slots']=31
        with tempfile.TemporaryDirectory() as d:
            c=Path(d)/'contract.json';p=Path(d)/'profile.json'
            c.write_text(json.dumps(x['contract']));p.write_text(json.dumps(x['arms'][1]['profile']))
            with mock.patch.object(B,'start_server') as start, mock.patch.object(B.Suite,'run') as run, \
                    mock.patch.object(B,'is_strata') as network, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(B.main(['--comparison-contract',str(c),'--execution-profile',str(p)]),2)
                start.assert_not_called();run.assert_not_called();network.assert_not_called()

    def test_receipt_must_be_bound_to_displayed_result_metrics(self):
        x=fixture(); old={'results':{'chat':None,'prompts':{},'agent':None,'clients':None},'machine':{}}
        new=copy.deepcopy(old);new['comparison_contract']=x['contract']
        for result,arm in zip((old,new),x['arms']):
            result['comparison_receipt']=arm;arm['results_sha256']=P.digest(result['results'])
        self.assertTrue(B.comparison_admission(old,new)['pooled_allowed'])
        new['results']['unexpected_metric']=99
        self.assertFalse(B.comparison_admission(old,new)['pooled_allowed'])

    def test_live_gate_uses_existing_lock_and_existing_guard(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'shared.lock';p.touch()
            args=argparse.Namespace(gpu_lock=str(p),guard_output=str(Path(d)/'guard'))
            with mock.patch.object(B.subprocess,'call',return_value=0) as run:
                self.assertEqual(B.guarded_comparison(args,['--quiet']),0)
                cmd=run.call_args.args[0]
                self.assertIn(str(B.ROOT/'rdna2-rnd/scripts/run_guarded.py'),cmd)
                self.assertIn('--_under-gpu-guard',cmd)
            args.gpu_lock=str(Path(d)/'typo')
            with mock.patch.object(B.subprocess,'call') as run, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(B.guarded_comparison(args,[]),2);run.assert_not_called()
                self.assertFalse(Path(args.gpu_lock).exists())

if __name__=='__main__': unittest.main()
