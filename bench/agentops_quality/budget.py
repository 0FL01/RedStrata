"""Versioned AgentOps limits and a baseline-dev budget diagnostics CLI."""

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

from .sandbox import digest
from .strict import dumps, loads

PROFILE_EFFORTS = ('high', 'xhigh')
ACCOUNTING = 'strata-chat-completion-tokens-v1'
LIMITS = ('turns', 'per_turn', 'total', 'seconds')
LEGACY = {1:(1, 960, 960, 120), 2:(6, 384, 1600, 180), 3:(1, 256, 256, 1200), 4:(1, 640, 640, 100)}
BANK_FILES = ('budget.py', 'corpus.py', 'http.py', 'runner.py', 'sandbox.py', 'strict.py', 'tasks.py', 'tool_calls.py')
CENSORING = ('length', 'deadline', 'token_budget_exhausted', 'turn_budget_exhausted')


def corpus_fingerprint():
    root = Path(__file__).resolve().parent
    return digest({name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in BANK_FILES})


def limits(raw, track):
    if (type(raw) is not dict or set(raw) != set(LIMITS)
            or any(type(raw[k]) is not int or raw[k] <= 0 for k in LIMITS)):
        raise ValueError(f'Track {track}: invalid limits; expected positive integer {LIMITS}')
    turns, per_turn, total, seconds = (raw[k] for k in LIMITS)
    if not per_turn <= total <= turns * per_turn or (track != 2 and turns != 1) or (track == 2 and not 2 <= turns <= 9):
        raise ValueError(f'Track {track}: inconsistent limits')
    return turns, per_turn, total, seconds


@dataclass(frozen=True)
class Budget:
    identity: dict
    tracks: dict
    tasks: dict

    def for_task(self, task):
        return self.tasks.get(task.id, self.tracks[task.track])


def profile(path, tasks, effort, suite):
    fingerprint = corpus_fingerprint()
    if path is None:
        if effort.strip().casefold() in PROFILE_EFFORTS:
            raise ValueError('high and xhigh require --budget-profile; legacy caps are not calibrated for them')
        return Budget({'id':'legacy-v1','stage':'legacy','profile_sha256':digest(LEGACY),
                       'corpus_sha256':fingerprint,'accounting':ACCOUNTING}, LEGACY, {})
    raw = loads(path.read_text(encoding='utf-8'))
    if (type(raw) is not dict or set(raw) != {'schema_v','id','stage','reasoning_effort','corpus_sha256','tracks','dev_tasks'}
            or type(raw['schema_v']) is not int or raw['schema_v'] != 1
            or type(raw['id']) is not str or not raw['id'].strip()
            or raw['stage'] not in ('calibration','locked')
            or effort not in PROFILE_EFFORTS or raw['reasoning_effort'] != effort):
        raise ValueError('invalid budget profile (schema 1); effort must match --reasoning-effort high or xhigh')
    if raw['corpus_sha256'] != fingerprint:
        raise ValueError('budget profile corpus fingerprint does not match this runner and grading bank')
    if raw['stage'] == 'calibration' and suite != 'dev':
        raise ValueError('only a locked profile can run the holdout; calibrate on C7 dev only')
    if type(raw['tracks']) is not dict or set(raw['tracks']) != {'1','2','3','4'} or type(raw['dev_tasks']) is not dict:
        raise ValueError('budget profile must specify all four track defaults and a dev_tasks map')
    dev = {task.id:task.track for task in tasks if task.split == 'dev'}
    if raw['dev_tasks'].keys() - dev.keys():
        raise ValueError('per-task budget overrides are allowed for existing dev tasks only')
    return Budget({'id':raw['id'],'stage':raw['stage'],'profile_sha256':digest(raw),
                   'corpus_sha256':fingerprint,'accounting':ACCOUNTING},
                  {int(k):limits(v,int(k)) for k,v in raw['tracks'].items()},
                  {k:limits(v,dev[k]) for k,v in raw['dev_tasks'].items()})


def diagnostics(summary, rows):
    if (summary['suite'] != 'dev' or summary['reasoning_effort'] not in PROFILE_EFFORTS
            or summary.get('budget',{}).get('accounting') != ACCOUNTING):
        raise ValueError('budget diagnostics require a dev high or xhigh receipt with verified token accounting')
    return {'receipt_run_id':summary['run_id'],'arm':summary['arm'],'budget':summary['budget'],
            'scheduled':summary['cases'],'passed':summary['passed'],'cases':[
        {'task_id':r['task_id'],'seed':r['seed'],'track':r['track'],'pass':r['pass'],'status':r['status'],
         'termination':r.get('termination'),'failure_codes':r['failure_codes'],'ttcc_ms':r['ttcc_ms'],
         'length_at_request_cap':r.get('length_at_request_cap'),
         'elapsed_ms':r['elapsed_ms'],'deadline_ms':r['deadline_ms'],'deadline_phase':r.get('deadline_phase'),
         'actual_total_tokens':r['completion_tokens'],'completed_turn_tokens':r['completed_turn_tokens'],
         'turn_count':r['turn_count'],'token_caps':r['token_caps'],
         'turns':[{k:m[k] for k in ('requested_max_tokens','completion_tokens','reasoning_tokens','finish_reason',
                                       'strata_wrap_up_text_seen')}
                  for m in r['turn_metrics']]}
        for _,r in sorted(rows.items())]}


def main(argv=None):
    from .score import load_receipt
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fingerprint',action='store_true')
    mode.add_argument('--report',type=Path,metavar='C7_DEV_RECEIPT')
    args = p.parse_args(argv)
    try:
        print(corpus_fingerprint() if args.fingerprint else dumps(diagnostics(*load_receipt(args.report))))
        return 0
    except (OSError,ValueError,TypeError,KeyError,AttributeError) as exc:
        print(f'AgentOps budget error: {exc}',file=sys.stderr)
        return 4


if __name__ == '__main__':
    raise SystemExit(main())
