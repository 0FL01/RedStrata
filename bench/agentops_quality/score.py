"""Compare two complete, matched AgentOps receipts without a server or model."""

import argparse
import hashlib
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .budget import CENSORING
from .strict import dumps, loads

KEYS = ('task_id','family_id','track','split','seed')
METRICS = ('ttcc_ms','ttft_ms','pp','tg')
BOOTSTRAP = 10_000


def key(row):
    if (type(row) is not dict or any(type(row.get(k)) is not str or not row[k] for k in ('task_id','family_id'))
            or type(row.get('track')) is not int or row['track'] not in (1,2,3,4)
            or row.get('split') not in ('dev','holdout') or type(row.get('seed')) is not int or row['seed'] < 0):
        raise ValueError('invalid case identity')
    return tuple(row[k] for k in KEYS)


def load_receipt(directory):
    summary = loads((directory/'summary.json').read_text(encoding='utf-8'), 4 << 20)
    if summary['schema_v'] != 1 or not summary['run_id'] or not summary['arm']:
        raise ValueError(f'{directory}: invalid summary')
    for name in ('cases.jsonl','events.jsonl'):
        with (directory/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != summary['receipts_sha256'][name]:
                raise ValueError(f'{directory}: checksum mismatch for {name}')
    manifest = [key(row) for row in summary['expected']]
    suite = summary['suite']
    if (suite not in ('dev','holdout','all') or not manifest or len(set(manifest)) != len(manifest)
            or any(suite not in ('all', k[3]) for k in manifest)):
        raise ValueError(f'{directory}: invalid suite or manifest')
    budget = summary.get('budget')
    if budget is not None and (type(budget) is not dict or set(budget) != {
            'id','stage','profile_sha256','corpus_sha256','accounting'}
            or any(type(v) is not str or not v for v in budget.values())
            or budget['stage'] not in ('legacy','calibration','locked')):
        raise ValueError(f'{directory}: invalid budget identity')
    rows = {}
    with (directory/'cases.jsonl').open(encoding='utf-8') as f:
        for raw in f:
            row = loads(raw)
            k = key(row)
            if k in rows or row['run_id'] != summary['run_id'] or row['arm'] != summary['arm'] or row['schema_v'] != 1:
                raise ValueError(f'{directory}: duplicate or foreign case {k}')
            if row.get('budget_profile_sha256') != (budget and budget['profile_sha256']):
                raise ValueError(f'{directory}: case budget identity mismatch {k}')
            if (type(row['pass']) is not bool or row['status'] not in ('pass','model_failure','infrastructure_error')
                    or row['pass'] != (row['status'] == 'pass') or not row['root_request_sha256']):
                raise ValueError(f'{directory}: invalid outcome {k}')
            for name in ('call_count','schema_valid_calls','deadline_ms'):
                if type(row[name]) is not int or row[name] < 0:
                    raise ValueError(f'{directory}: invalid counter {name}')
            if row['schema_valid_calls'] > row['call_count'] or row['deadline_ms'] == 0:
                raise ValueError(f'{directory}: impossible case counters')
            for name in ('draft_accepted','draft_offered'):
                if row[name] is not None and (type(row[name]) is not int or row[name] < 0):
                    raise ValueError(f'{directory}: invalid draft counts')
            if ((row['draft_accepted'] is None) != (row['draft_offered'] is None) or
                    (row['draft_accepted'] is not None and row['draft_accepted'] > row['draft_offered'])):
                raise ValueError(f'{directory}: impossible draft counts')
            for name in METRICS:
                if row[name] is not None and (type(row[name]) not in (int,float) or row[name] < 0):
                    raise ValueError(f'{directory}: invalid metric {name}')
            if row['pass'] != (row['ttcc_ms'] is not None) or (row['pass'] and row['ttcc_ms'] > row['deadline_ms']):
                raise ValueError(f'{directory}: invalid TTCC')
            rows[k] = row
    if list(rows) != manifest or summary['cases'] != len(rows) or summary['passed'] != sum(r['pass'] for r in rows.values()):
        raise ValueError(f'{directory}: receipts do not cover the declared schedule')
    return summary,rows


def binom_cdf(k,n,p):
    if k < 0:
        return 0.0
    if k >= n or p == 0:
        return 1.0
    if p == 1:
        return 0.0
    logs = [math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)+i*math.log(p)+(n-i)*math.log1p(-p)
            for i in range(k+1)]
    m = max(logs)
    return min(1.0, math.exp(m)*sum(math.exp(v-m) for v in logs))


def mcnemar(base_only, cand_only):
    n = base_only+cand_only
    return 1.0 if n == 0 else min(1.0,2*binom_cdf(min(base_only,cand_only),n,.5))


def wilson(k,n):
    if not n:
        return None
    z = 1.959963984540054
    p = k/n
    den = 1+z*z/n
    center = (p+z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,center-half),min(1.,center+half)]


def cp_upper(k,n,alpha=.05):
    if not n:
        return None
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(alpha)/n)
    lo,hi = 0.,1.
    for _ in range(60):
        m = (lo+hi)/2
        if binom_cdf(k,n,m) > alpha:
            lo = m
        else:
            hi = m
    return (lo+hi)/2


def power(n,margin=.05,alpha=.05):
    """Conditional design power under iid family losses at declared alternatives."""
    lo, hi = -1,n
    while hi-lo>1:
        m = (lo+hi)//2
        if binom_cdf(m,n,margin) < alpha:
            lo = m
        else:
            hi = m
    return {'families':n,'max_passing_losses':lo,'margin':margin,
            'type_i_at_margin':binom_cdf(lo,n,margin),
            'power_at_loss_rates':{str(p):binom_cdf(lo,n,p) for p in (0.,.01,.025)}}


def percentile(data,p):
    j = (len(data)-1)*p
    lo = int(j)
    return data[lo]+(data[min(lo+1,len(data)-1)]-data[lo])*(j-lo)


def bootstrap(strata):
    """Each resample retains the family and all of its paired seeds/depths."""
    groups = [strata[k] for k in sorted(strata) if strata[k]]
    n = sum(map(len,groups))
    if not n:
        return None
    rng = random.Random(2026)
    out = sorted(sum(values[rng.randrange(len(values))] for values in groups for _ in values)/n
                 for _ in range(BOOTSTRAP))
    return [percentile(out,.025),percentile(out,.975)]


def discordance(pairs):
    counts = dict(both_pass=0,base_only=0,cand_only=0,both_fail=0)
    for a,b in pairs:
        counts['both_pass' if a and b else 'base_only' if a else 'cand_only' if b else 'both_fail'] += 1
    n = sum(counts.values())
    a,b = counts['both_pass']+counts['base_only'], counts['both_pass']+counts['cand_only']
    return {**counts,'n':n,'mcnemar_exact_two_sided_p':mcnemar(counts['base_only'],counts['cand_only']) if n else None,
            'baseline_rate':a/n if n else None,'candidate_rate':b/n if n else None,
            'baseline_wilson_95':wilson(a,n),'candidate_wilson_95':wilson(b,n)}


def dist(values):
    values = sorted(values)
    return {'n':len(values),'mean':statistics.fmean(values) if values else None,
            'median':statistics.median(values) if values else None,'p95':percentile(values,.95) if values else None}


def summarize_metrics(pairs):
    result = {}
    for name in (*METRICS,'deadline_capped_ttcc_ms'):
        vals = [tuple((r['ttcc_ms'] if r['pass'] else r['deadline_ms']) if name == 'deadline_capped_ttcc_ms'
                      else r[name] for r in pair) for pair in pairs]
        matched = [(a,b) for a,b in vals if a is not None and b is not None]
        result[name] = {'baseline':dist([a for a,_ in vals if a is not None]),
                        'candidate':dist([b for _,b in vals if b is not None]),
                        'paired_candidate_minus_baseline':dist([b-a for a,b in matched])}
        if name == 'ttcc_ms':
            # A different set of solved cases can reverse the apparent speedup.
            result['common_success_ttcc_ms'] = {
                'baseline':dist([a for a,_ in matched]),
                'candidate':dist([b for _,b in matched]),
                'paired_candidate_minus_baseline':result[name]['paired_candidate_minus_baseline']}
    for idx,arm in enumerate(('baseline','candidate')):
        rows = [p[idx] for p in pairs]
        valid = sum(r['schema_valid_calls'] for r in rows)
        called = sum(r['call_count'] for r in rows)
        tool_rows = [r for r in rows if r['track'] == 2]
        accepted = sum(r['draft_accepted'] or 0 for r in rows)
        offered = sum(r['draft_offered'] or 0 for r in rows)
        result[arm] = {'tool_schema':{'valid':valid,'calls':called,'rate':valid/called if called else None,
                                     'all_valid_nonempty_cases':sum(r['call_count']>0 and r['call_count']==r['schema_valid_calls'] for r in tool_rows),
                                     'tool_cases':len(tool_rows)},
                       'w2':{'accepted':accepted,'offered':offered,'rate':accepted/offered if offered else None,
                             'reporting_cases':sum(r['draft_offered'] is not None for r in rows)}}
    return result


def compare(base,cand):
    if list(base) != list(cand):
        raise ValueError('baseline/candidate ordered schedules differ')
    families = defaultdict(list)
    invalid = []
    for k in sorted(base):
        a,b = base[k],cand[k]
        if any(a.get(name) != b.get(name) for name in ('root_request_sha256','fixture_sha256','corpus','deadline_ms','token_caps','budget_profile_sha256')):
            raise ValueError(f'mismatched fixture, sampling, or case budget: {k}')
        if a['track'] == 3:
            n_a, n_b = (next((m.get('prompt_tokens') for m in r.get('turn_metrics', ())), None) for r in (a,b))
            if n_a is not None and n_b is not None and n_a != n_b:
                raise ValueError(f'different observed retrieval prompt lengths: {k}')
        families[(a['split'],a['track'],a['family_id'])].append((a,b))
        if 'infrastructure_error' in (a['status'],b['status']):
            invalid.append(dict(zip(KEYS,k)))
    complete = {k:p for k,p in families.items() if not any(r['status']=='infrastructure_error' for pair in p for r in pair)}
    n = len(complete)
    averages, strata = [],defaultdict(list)
    losses = 0
    for (split,track,family), pairs in sorted(complete.items()):
        a,b = (statistics.fmean(r[i]['pass'] for r in pairs) for i in range(2))
        lost = any(x['pass'] and not y['pass'] for x,y in pairs)
        losses += lost
        strata[(split,track)].append(b-a)
        averages.append({'split':split,'track':track,'family_id':family,'cases':len(pairs),
                         'baseline_rate':a,'candidate_rate':b,'delta':b-a,'any_loss':lost})
    seeds = sorted({item[-1] for item in base})
    by_seed = {}
    for seed in seeds:
        groups = defaultdict(list)
        all_values = []
        for (split,track,_), pairs in sorted(complete.items()):
            selected = [(a['pass'],b['pass']) for a,b in pairs if a['seed']==seed]
            if selected:
                values = tuple(all(item[i] for item in selected) for i in range(2))
                groups[(split,track)].append(values)
                all_values.append(values)
        by_seed[str(seed)] = {'overall':discordance(all_values), 'by_stratum':{
            f'{split}/track{track}':discordance(values) for (split,track),values in groups.items()}}
    pairs = [p for family in complete.values() for p in family]
    scheduled = [p for family in families.values() for p in family]
    outcomes = {}
    for i,arm in enumerate(('baseline','candidate')):
        rows = [p[i] for p in scheduled]
        failures = Counter(c for r in rows for c in r['failure_codes'])
        outcomes[arm] = {'scheduled':len(rows),'passed':sum(r['pass'] for r in rows),
                         'status_counts':dict(Counter(r['status'] for r in rows)),
                         'failure_code_counts':dict(failures),
                         'budget_failure_counts':{k:failures[k] if k != 'length' else
                             failures[k]+failures['generation_length'] for k in CENSORING}}
    return {'status':'INCONCLUSIVE' if invalid or n < len(families) else 'DESCRIPTIVE',
            'note':'Curated bank: descriptive only. No powered release, lifecycle, or hardware-equivalence claim.',
            'paired_cases':len(pairs),'all_scheduled_outcomes':outcomes,'incomplete_cases':invalid,'scheduled_families':len(families),'families':n,
            'per_family':averages,'baseline_family_weighted_rate':statistics.fmean(r['baseline_rate'] for r in averages) if n else None,
            'candidate_family_weighted_rate':statistics.fmean(r['candidate_rate'] for r in averages) if n else None,
            'family_weighted_delta':statistics.fmean(r['delta'] for r in averages) if n else None,
            'paired_bootstrap':{'resamples':BOOTSTRAP,'strata':{f'{s}/track{t}':len(v) for (s,t),v in strata.items()},'ci95':bootstrap(strata)},
            'seed_summary_all_depths_required':by_seed,'greedy':by_seed.get('0'),
            'loss_bound_hypothetical_iid':{'losses':losses,'upper_95':cp_upper(losses,n),**power(n)},
            'metrics':summarize_metrics(pairs), 'metrics_by_track':{
                str(track):summarize_metrics([p for p in pairs if p[0]['track']==track])
                for track in sorted({p[0]['track'] for p in pairs})}}


def validate_locked_holdout(summary, rows, path):
    from . import budget
    from .runner import TASKS

    if path is None:
        raise ValueError('locked holdout scoring requires --locked-profile')
    suite = summary['suite']
    effort = summary['reasoning_effort']
    seeds = summary['seeds']
    if (type(seeds) is not list or any(type(s) is not int or not 0 <= s <= 0x7fffffff for s in seeds)
            or len(set(seeds)) != len(seeds) or not {0, 42, 1337, 2026}.issubset(seeds)):
        raise ValueError('locked holdout requires the four default seeds')
    frozen = budget.profile(path, TASKS, effort, suite)
    if frozen.identity['stage'] != 'locked' or frozen.identity != summary.get('budget'):
        raise ValueError('receipt does not match the locked profile and current bank')
    tasks = [t for t in TASKS if suite in ('all', t.split)]
    if list(rows) != [(t.id, t.family, t.track, t.split, s) for t in tasks for s in seeds]:
        raise ValueError('locked holdout schedule does not match the full bank')
    for t in tasks:
        turns, per_turn, total, seconds = frozen.for_task(t)
        for seed in seeds:
            row = rows[t.id, t.family, t.track, t.split, seed]
            if row['deadline_ms'] != seconds*1000 or row['token_caps'] != {
                    'per_turn': per_turn, 'total': total, 'turns': turns}:
                raise ValueError(f'locked holdout case limit differs: {t.id} seed={seed}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--candidate',required=True,type=Path)
    p.add_argument('--locked-profile',type=Path,help='frozen budget file for locked holdout scoring')
    p.add_argument('--out',type=Path,help='write report to this new JSON file instead of stdout')
    args = p.parse_args(argv)
    try:
        a,base = load_receipt(args.baseline)
        b,cand = load_receipt(args.candidate)
        if a['run_id'] == b['run_id']:
            raise ValueError('baseline and candidate must be different runs')
        if a['suite'] != b['suite']:
            raise ValueError('baseline/candidate suites differ')
        if a.get('budget') != b.get('budget') or a['reasoning_effort'] != b['reasoning_effort']:
            raise ValueError('baseline/candidate budget identity or reasoning effort differs')
        stage = (a.get('budget') or {}).get('stage')
        if stage == 'calibration':
            raise ValueError('calibration profiles are for single-arm C7 dev diagnostics, not paired scoring')
        if stage == 'locked' and a['suite'] in ('holdout','all'):
            validate_locked_holdout(a, base, args.locked_profile)
            validate_locked_holdout(b, cand, args.locked_profile)
        report = compare(base,cand)
        report['budget'] = a.get('budget')
        report['reasoning_effort'] = a['reasoning_effort']
        report['baseline'],report['candidate'] = a['arm'],b['arm']
        report['receipt_run_ids'] = [a['run_id'],b['run_id']]
        text = dumps(report)
        if args.out:
            with args.out.open('x',encoding='utf-8') as f:
                f.write(text+'\n')
        else:
            print(text)
        return 3 if report['status']=='INCONCLUSIVE' else 0
    except (OSError,ValueError,TypeError,KeyError,AttributeError) as exc:
        print(f'AgentOps receipt error: {exc}',file=sys.stderr)
        return 4


if __name__ == '__main__':
    raise SystemExit(main())
