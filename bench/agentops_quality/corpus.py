"""Deterministic, revision-pinned code/log retrieval cases with auditable anchors."""

import random
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .sandbox import digest
from .strict import exact

ROOT = Path(__file__).resolve().parents[2]
SOURCE_REV = '3aee725a86d43008e4e30c86965787fb7e635336'
DEPTHS = (32768, 131072, 196608)
_LEXEMES = re.compile(r'[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s]', re.ASCII)


@dataclass(frozen=True)
class Family:
    id: str
    split: str
    source: str
    source_marker: str
    symbol: str
    project_prefixes: tuple[str, ...]
    tools_bucket: int
    records: tuple[tuple, ...]


FAMILIES = (
    Family('fern_batch_profile', 'dev', 'tools/strata_tokenizer.py', 'class PromptEncoder:', 'PromptEncoder',
           ('include/strata/ngram/', 'src/ngram/', 'include/strata/prefill/', 'src/prefill/'), 0,
           (('Aster-14','prefix_keep',4,7,'ci-playback'),)),
    Family('coastline_plan_archive', 'holdout', 'include/strata/plan/plan.hpp', 'struct Geometry {', 'Geometry',
           ('include/strata/plan/', 'src/plan/', 'include/strata/poly/', 'src/poly/'), 1,
           (('Coast-61','scratch_pages',48,64,'staging-west'),
            ('Coast-75','expert_scratch_pages',80,72,'preview-north'),
            ('Coast-93','closing_reserve_pages',12,24,'recovery-lane'))),
    Family('moraine_reader_rollout', 'holdout', 'tools/gguf_reader.py', 'class GGUFFile:', 'GGUFFile',
           ('include/strata/artifact/', 'src/artifact/', 'include/strata/kernels/', 'src/kernels/'), 2,
           (('Moraine-19','metadata_retry_limit',2,5,'inventory-check'),
            ('Moraine-31','short_read_retry',1,3,'catalog-replay'),
            ('Moraine-42','shard_retry_budget',9,6,'repair-queue'))),
)


@dataclass(frozen=True)
class RetrievalTask:
    family_spec: Family
    depth: int
    track: int = 3

    @property
    def family(self):
        return self.family_spec.id

    @property
    def split(self):
        return self.family_spec.split

    @property
    def id(self):
        return f'{self.family}_{self.depth}'


RETRIEVAL_TASKS = tuple(RetrievalTask(f, d) for f in FAMILIES for d in (DEPTHS if f.split == 'holdout' else DEPTHS[:1]))


def _git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], timeout=20)


@lru_cache(maxsize=1)
def inventory():
    listing = _git('ls-tree','-r','-z',SOURCE_REV,'--','include/','src/','tools/')
    return tuple(path.decode() for row in listing.split(b'\0') if row
                 for meta, _, path in [row.partition(b'\t')]
                 if meta.startswith(b'100') and path.endswith((b'.hpp', b'.cuh', b'.cpp', b'.cu', b'.py', b'.h', b'.hip')))


@lru_cache(maxsize=256)
def source(path):
    return _git('show', f'{SOURCE_REV}:{path}').decode('utf-8', errors='strict')


def _block(path, start, rows):
    # Use real source coordinates without perturbing the tokenizer with line-number prefixes.
    return f'\n=== {path} (lines {start}-{start + len(rows) - 1}) ===\n' + '\n'.join(rows) + '\n'


def offline_count(text):
    return len(_LEXEMES.findall(text))


def load_encoder(directory):
    """Optional reuse of the installed PolyStrata BPE; no downloads or installs."""
    import sys
    sys.path.insert(0, str(ROOT / 'tools'))
    try:
        from strata_tokenizer import Tokenizer
        tok = Tokenizer.from_dir(directory)
    finally:
        sys.path.pop(0)
    return tok.encode


def _padding(family, seed):
    rng = random.Random(seed)
    candidates = [p for p in inventory() if p != family.source and (
        p.startswith(family.project_prefixes) or
        (p.startswith('tools/') and '/' not in p[6:] and
         int(digest(p)[:8], 16) % 3 == family.tools_bucket and p not in {f.source for f in FAMILIES}))]
    rng.shuffle(candidates)
    for path in candidates:
        try:
            rows = source(path).splitlines()
        except UnicodeDecodeError:
            continue
        for i in range(0, len(rows), 120):
            chunk = rows[i:i+120]
            if chunk:
                yield path, i+1, chunk


def build(task, encode=None):
    family = task.family_spec
    revision, key, old, approved, scope = family.records[DEPTHS.index(task.depth)]
    count = offline_count if encode is None else lambda text: len(encode(text))
    rng = random.Random(task.id)
    padding = iter(_padding(family, rng.randrange(2**30)))
    code = source(family.source).splitlines()
    line = next(i for i, row in enumerate(code, 1) if row.strip() == family.source_marker)
    release = f'archive/{family.id}/release/{revision}.log'
    config = f'archive/{family.id}/config/{scope}.conf'
    incident = f'archive/{family.id}/incidents/{revision}-final.log'
    # These are fictional rollout records, not claims about repository defaults.
    release_data = [f'revision={revision} channel=review scope={scope}',
                    f'previous_epoch fallback {key}={old} (superseded)',
                    f'candidate binding {key} -> {family.source}::{family.symbol}; confirm effective value in release closeout',
                    'QA: compile-only controller rehearsal completed']
    config_data = ['[nightly-simulation]', f'{key}={approved + 19}', f'[{scope}]', f'{key}={old}',
                   'status=retained for pre-approval reproduction only']
    incident_data = [f'ticket={revision}/closeout scope={scope}',
                     f'replay discarded the initial proposal {key}={old}',
                     f'APPROVED {revision} {scope}: {key}={approved}',
                     'check: unchanged scopes continue to inherit their published settings']
    a = max(0, line-5)
    c = _block(family.source, a+1, code[a:line+9])
    release_block = _block(release, 1, release_data)
    config_block = _block(config, 1, config_data)
    incident_block = _block(incident, 1, incident_data)
    buffer = []
    est = 0
    evidence = []
    positions = []

    def add(text):
        nonlocal est
        buffer.append(text)
        est += count(text)

    def fill(goal):
        while est < goal:
            path, start, rows = next(padding)
            if est + count(_block(path,start,rows)) > goal:
                rows = next((rows[:n] for n in range(len(rows),0,-1)
                             if est + count(_block(path,start,rows[:n])) <= goal), [])
                if rows:
                    add(_block(path,start,rows))
                break
            add(_block(path,start,rows))

    placements = [(0.10, release_block, {'path':release,'line':3}),
                  (0.50, c, {'path':family.source,'line':line}),
                  (0.90, incident_block, {'path':incident,'line':3})]
    if task.split == 'dev':
        placements[0] = (0.10, release_block, None)
    for fraction, block, anchor in placements:
        fill(task.depth * fraction)
        if anchor:
            positions.append(est)
            evidence.append(anchor)
        add(block)
        if fraction < 0.9:
            prefix = f'archive/{family.id}/ci/{revision}-{int(fraction*100)}.log'
            add(_block(prefix, 1, [f'check smoke scope={scope}', f'default observed: {key}={old}',
                                  'state: stale snapshot, do not approve']))
        if fraction == 0.50:
            add(config_block)

    fill(task.depth - 1024)
    # Size the tail against the whole encoded text (boundary merges aren't additive).
    # Use only real source lines, with a final excerpt, not repeated counting filler.
    while True:
        path, start, rows = next(padding)
        # Track how much real text is available at the boundary, then cut only that excerpt.
        full = ''.join(buffer)
        section = _block(path, start, rows)
        full_n = count(full + section)
        if full_n < task.depth:
            buffer.append(section)
            continue
        lo, hi = 0, len(section)
        measurements = {}
        while lo <= hi:
            mid = (lo + hi) // 2
            n = measurements[mid] = count(full + section[:mid])
            if n == task.depth:
                break
            if n < task.depth:
                lo = mid + 1
            else:
                hi = mid - 1
        else:
            for i in range(max(0, lo-20), min(len(section), lo+20)+1):
                n = measurements[i] = count(full + section[:i])
                if n == task.depth:
                    break
            else:
                n = -1
            mid = i
        if n != task.depth:
            raise ValueError(f'could not size {task.id} to {task.depth} units')
        prefix = full + section[:mid]
        break
    answer = {'file':family.source,'symbol':family.symbol,'value':approved,'evidence':evidence}
    query = (f'\n\nFor revision {revision} in scope {scope}, find the source owner and final approved setting '
             f'of {key}. The issue is the value in effect for that scope, not the initial proposal. '
             'Return only JSON: {"file":string,"symbol":string,"value":integer,'
             f'"evidence":[{{"path":string,"line":integer}}]}}. Provide exactly {len(evidence)} '
             'evidence pointers in corpus order: the owning source declaration and approved setting line'
             + (', also including the release binding before the source declaration.' if len(evidence) == 3 else '.'))
    metadata = {'depth':task.depth, 'units':'polystrata_bpe_content' if encode else 'offline_lexical_proxy',
                'source_revision':SOURCE_REV, 'license':'MIT', 'prefix_sha256':digest(prefix),
                'evidence_unit_offsets':positions}
    if not all(path in prefix and text in prefix for path,text in (
        (family.source, family.source_marker),(incident,incident_data[2]),(release,release_data[2]))):
        raise ValueError('missing verified anchor')
    return prefix, query, answer, metadata


def grade(actual, expected):
    if type(actual) is not dict:
        return False, {}
    fields = {k:exact(actual.get(k),expected[k]) for k in ('file','symbol','value')}
    raw = actual.get('evidence')
    fields['evidence'] = exact(raw, expected['evidence'])
    return actual.keys() == expected.keys() and all(fields.values()), fields
