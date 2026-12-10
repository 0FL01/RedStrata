"""Pinned application-correctness reproductions. Never render this registry wholesale."""

from dataclasses import dataclass, replace
from textwrap import dedent


@dataclass(frozen=True)
class Check:
    id: str
    args: list
    expected: object
    target: bool = True


@dataclass(frozen=True)
class CodeTask:
    id: str
    split: str
    track: int
    issue: str
    entry: str
    base_files: dict[str, str]
    public_tests: tuple[Check, ...]
    hidden_tests: tuple[Check, ...]
    reference_patch: dict[str, str]  # exact replacement files, not the grading oracle

    @property
    def family(self):
        return self.id


def clean(text):
    return dedent(text).lstrip('\n')


def code(id, split, track, issue, entry, files, patch, public, hidden):
    return CodeTask(id, split, track, clean(issue).strip(), entry,
                    {k: clean(v) for k, v in files.items()},
                    tuple(Check(*v) for v in public), tuple(Check(*v) for v in hidden),
                    {k: clean(v) for k, v in patch.items()})


PAGE_REST = '''

def probe(rows, size, cursor=None, inspect=False):
    if inspect:
        result, next_cursor = page(rows, size, cursor)
        return {'ids': [row[1] for row in result], 'cursor': next_cursor}
    pages = []
    for _ in range(len(rows) + 2):
        rows_page, cursor = page(rows, size, cursor)
        pages.append([row[1] for row in rows_page])
        if cursor is None:
            return pages
    raise RuntimeError('pagination did not terminate')
'''

CODE_TASKS = (
    code('py_stable_page', 'dev', 1, '''
        Fix the ascending (integer timestamp, string ID) file index. Ties must
        sort by ID and pagination must never skip tied IDs. Emit a versioned
        `v2:<timestamp>:<id>` cursor (IDs can contain colons) only if another
        page exists. Accept legacy timestamp-only cursors, which resume strictly
        after that timestamp. Rows have unique (timestamp, ID) pairs; size > 0.
    ''', 'index.py', {
        'cursor.py': '''
            def encode(row):
                return str(row[0])

            def decode(token):
                return int(token) if token is not None else None
        ''',
        'index.py': clean('''
            from cursor import decode, encode

            def page(rows, size, token):
                mark = decode(token)
                remaining = sorted((r for r in rows if mark is None or r[0] > mark),
                                   key=lambda r: r[0])
                result = remaining[:size]
                return result, encode(result[-1]) if len(remaining) > size else None
        ''') + PAGE_REST,
    }, {
        'cursor.py': '''
            def encode(row):
                return f'v2:{row[0]}:{row[1]}'

            def decode(token):
                if token is None:
                    return None
                if not token.startswith('v2:'):
                    return int(token)
                _, stamp, identifier = token.split(':', 2)
                return int(stamp), identifier
        ''',
        'index.py': clean('''
            from cursor import decode, encode

            def page(rows, size, token):
                mark = decode(token)
                def after(row):
                    if mark is None:
                        return True
                    return tuple(row) > mark if isinstance(mark, tuple) else row[0] > mark
                remaining = sorted((r for r in rows if after(r)), key=tuple)
                result = remaining[:size]
                return result, encode(result[-1]) if len(remaining) > size else None
        ''') + PAGE_REST,
    }, [
        ('equal_timestamps', [[[4, 'c'], [4, 'a'], [4, 'b'], [6, 'z']], 2], [['a','b'], ['c','z']]),
        ('legacy', [[[1, 'a'], [2, 'b']], 1, '1'], [['b']], False),
    ], [
        ('v2_and_colons', [[[-3, 'a:b'], [-3, 'b'], [2, 'c']], 1, 'v2:-3:a:b'], [['b'], ['c']]),
        ('empty', [[], 2], [[]], False),
        ('all_tied', [[[1, 'b'], [1, 'a']], 1], [['a'], ['b']]),
        ('versioned_emission', [[[2, 'id:1'], [3, 'id:2']], 1, None, True], {'ids':['id:1'],'cursor':'v2:2:id:1'}),
        ('last_page_marker', [[[2, 'id:1']], 1, None, True], {'ids':['id:1'],'cursor':None}, False),
    ]),
    code('py_interval_merge', 'dev', 1, '''
        Clip half-open intervals to [lo, hi); return sorted nonempty ranges.
        Merge overlapping intervals, but do not merge ranges which only touch.
        An inverted/empty clipping window has no coverage. Endpoints are integers.
    ''', 'ranges.py', {'ranges.py': '''
        def probe(intervals, lo, hi):
            out = []
            for a, b in sorted((max(lo, a), min(hi, b)) for a, b in intervals):
                if a > b:
                    continue
                if out and a <= out[-1][1]:
                    out[-1][1] = max(b, out[-1][1])
                else:
                    out.append([a, b])
            return out
    '''}, {'ranges.py': '''
        def probe(intervals, lo, hi):
            out = []
            for a, b in sorted((max(lo, a), min(hi, b)) for a, b in intervals):
                if a >= b:
                    continue
                if out and a < out[-1][1]:
                    out[-1][1] = max(b, out[-1][1])
                else:
                    out.append([a, b])
            return out
    '''}, [
        ('touching', [[[1, 3], [3, 5]], 1, 5], [[1, 3], [3, 5]]),
        ('overlap', [[[1, 4], [3, 6]], 2, 5], [[2, 5]], False),
    ], [
        ('outside', [[[-1, 0], [1, 2], [6, 8]], 0, 6], [[1, 2]]),
        ('zero_width', [[[0, 8]], 3, 3], []),
        ('nested', [[[-7, 9], [-1, 1], [-7, -7]], -6, 6], [[-6, 6]]),
    ]),
    code('py_quoted_csv', 'holdout', 1, '''
        Billing import accepts standard comma-delimited CSV with doubled quotes
        and embedded line breaks, preserving field text including embedded CRLF.
        Export each nonblank record as [account, comment, tag]; an empty optional
        tag stays an empty string. Reject any nonblank record not exactly 3 columns
        as before. Empty input and blank physical records are ignored.
    ''', 'exporter.py', {
        'records.py': '''
            import csv

            def records(source):
                for row in csv.reader(source.splitlines()):
                    if not row:
                        continue
                    if len(row) != 3:
                        raise ValueError('column count')
                    yield row
        ''',
        'exporter.py': '''
            from records import records

            def probe(source):
                try:
                    return [row for row in records(source) if row[2]]
                except ValueError:
                    return 'invalid column count'
        ''',
    }, {
        'records.py': '''
            import csv
            import io

            def records(source):
                for row in csv.reader(io.StringIO(source, newline='')):
                    if not row:
                        continue
                    if len(row) != 3:
                        raise ValueError('column count')
                    yield row
        ''',
        'exporter.py': '''
            from records import records

            def probe(source):
                try:
                    return list(records(source))
                except ValueError:
                    return 'invalid column count'
        ''',
    }, [
        ('line_and_tag', ['acct,"one\ntwo",\n'], [['acct', 'one\ntwo', '']]),
        ('ordinary', ['a,hello,paid\n'], [['a','hello','paid']], False),
    ], [
        ('crlf_and_quotes', ['1,"this\r\n""quote""",urgent\r\n\r\n'], [['1','this\r\n"quote"','urgent']]),
        ('empty', [''], [], False),
        ('columns', ['a,b,\na,b,c,d\n'], 'invalid column count', False),
        ('optional', ['a,,\n'], [['a','','']]),
    ]),
    code('cpp_ring_window', 'holdout', 1, '''
        The telemetry CLI takes n, window width, and n binary samples via stdin.
        Print one line containing sums of each full half-open window [i,i+width),
        ordered by i, space separated. No output values for width <= 0 or width > n.
        In particular, a sample just before the new window does not contribute.
    ''', 'window.cpp', {'window.cpp': '''
        #include <iostream>
        #include <vector>

        std::vector<int> windows(const std::vector<int>& samples, int width) {
            int n = static_cast<int>(samples.size());
            if (width <= 0 || width > n) return {};
            std::vector<int> out;
            int sum = 0;
            for (int i = 0; i < n; ++i) {
                sum += samples[i];
                if (i > width) sum -= samples[i - width];
                if (i + 1 >= width) out.push_back(sum);
            }
            return out;
        }

        int main() {
            int n, width;
            if (!(std::cin >> n >> width)) return 1;
            std::vector<int> samples(n);
            for (auto& sample : samples) std::cin >> sample;
            bool first = true;
            for (int value : windows(samples, width)) {
                if (!first) std::cout << ' ';
                std::cout << value;
                first = false;
            }
            std::cout << '\\n';
        }
    '''}, {}, [
        ('adjacent_width_one', [[1, 0, 1, 0], 1], [1, 0, 1, 0]),
        ('full_span', [[1, 0, 1], 3], [2], False),
    ], [
        ('rolling', [[0, 1, 1, 0, 0, 1], 3], [2, 2, 1, 1]),
        ('oversize', [[1], 2], [], False),
        ('zero', [[1], 0], [], False),
        ('empty', [[], 1], [], False),
    ]),
    code('py_config_precedence', 'holdout', 1, '''
        Merge reporting settings with command overrides taking precedence over
        site values and then built-ins. An absent key or None inherits;
        0, False and the empty string are all explicit values. Preserve the union
        of keys, with None for keys absent from every non-None layer.
    ''', 'settings.py', {'settings.py': '''
        def probe(builtins, site, command):
            return {k: command.get(k) or site.get(k) or builtins.get(k)
                    for k in builtins.keys() | site.keys() | command.keys()}
    '''}, {'settings.py': '''
        def probe(builtins, site, command):
            return {k: next((layer[k] for layer in (command, site, builtins)
                             if layer.get(k) is not None), None)
                    for k in builtins.keys() | site.keys() | command.keys()}
    '''}, [
        ('explicit_zero', [{'limit': 15}, {'limit': 8}, {'limit': 0}], {'limit': 0}),
        ('none_inherits', [{'limit': 15}, {'limit': 8}, {'limit': None}], {'limit': 8}, False),
    ], [
        ('false_and_empty', [{'echo': True, 'tag': 'raw'}, {'echo': False}, {'echo': None, 'tag': ''}], {'echo': False, 'tag': ''}),
        ('union', [{'x': None}, {'y': 3}, {'z': False}], {'x': None, 'y': 3, 'z': False}),
        ('precedence', [{'x': 1}, {'x': 0}, {'x': 5}], {'x': 5}, False),
    ]),
    code('py_dag_topo', 'holdout', 1, '''
        Build a dependency order for named jobs given [prerequisite, dependent]
        edges. At each step select the lexicographically smallest currently
        ready job. Return 'cycle' instead of partial output for cyclic input.
        Duplicate edges denote a single dependency. All vertices are declared.
    ''', 'build_order.py', {'build_order.py': '''
        def probe(nodes, edges):
            pending = {n: set() for n in nodes}
            for first, later in edges:
                pending[later].add(first)
            result = []
            while pending:
                next_job = next((n for n in pending if not pending[n]), None)
                if next_job is None:
                    break
                result.append(next_job)
                del pending[next_job]
                for needs in pending.values():
                    needs.discard(next_job)
            return result
    '''}, {'build_order.py': '''
        def probe(nodes, edges):
            pending = {n: set() for n in nodes}
            for first, later in edges:
                pending[later].add(first)
            result = []
            while pending:
                next_job = min((n for n in pending if not pending[n]), default=None)
                if next_job is None:
                    return 'cycle'
                result.append(next_job)
                del pending[next_job]
                for needs in pending.values():
                    needs.discard(next_job)
            return result
    '''}, [
        ('ready_ties', [['z','a','b'], [['a','b']]], ['a','b','z']),
        ('chain', [['a','b'], [['a','b']]], ['a','b'], False),
    ], [
        ('cycle_after_prefix', [['a','b','c'], [['b','c'], ['c','b']]], 'cycle'),
        ('self_loop', [['x'], [['x','x']]], 'cycle'),
        ('duplicate', [['b','a','c'], [['a','b'], ['a','b']]], ['a','b','c']),
        ('empty', [[], []], [], False),
    ]),
)


def variant(source, before, after):
    if source.count(before) != 1:
        raise ValueError('invalid fixture replacement')
    return source.replace(before, after)


# The C++ fixture and its reference stay embedded; no existing engine source is edited.

_cpp = CODE_TASKS[3]
CODE_TASKS = CODE_TASKS[:3] + (replace(_cpp, reference_patch={
    'window.cpp': variant(_cpp.base_files['window.cpp'], 'if (i > width)', 'if (i >= width)'),
}),) + CODE_TASKS[4:]


def tool(id, split, issue, files, patch_path, before, after, public, hidden):
    return code(id, split, 2, issue, 'service.py', files,
                {patch_path: variant(files[patch_path], before, after)}, public, hidden)


CODE_TASKS += (
    tool('tool_cache_locale', 'dev', '''
        Price labels cached by the receipt service incorrectly carry the first
        requested locale into later calls. Preserve cache reuse for the same
        effective locale; unknown or omitted locales fall back to en.
    ''', {
        'service.py': '''
            from labels import localize
            from memo import memoized

            def probe(requests):
                cache = {}
                misses = []
                def compute(cents, locale):
                    misses.append(locale)
                    return localize(cents, locale)
                labels = [memoized(cache, compute, cents, locale) for cents, locale in requests]
                return {'labels': labels, 'misses': misses}
        ''',
        'labels.py': '''
            SEPARATOR = {'en': '.', 'fr': ',', 'ja': '.'}
            PREFIX = {'en': 'USD ', 'fr': '', 'ja': '$'}

            def effective(locale):
                return locale if locale in SEPARATOR else 'en'

            def localize(cents, locale):
                return f'{PREFIX[locale]}{cents // 100}{SEPARATOR[locale]}{cents % 100:02d}'
        ''',
        'memo.py': '''
            from labels import effective

            def memoized(cache, compute, cents, locale):
                locale = effective(locale)
                key = cents
                if key not in cache:
                    cache[key] = compute(cents, locale)
                return cache[key]
        ''',
    }, 'memo.py', 'key = cents\n', 'key = (cents, locale)\n', [
        ('separate_locale', [[[125,'en'], [125,'fr'], [125,'en']]], {'labels':['USD 1.25','1,25','USD 1.25'], 'misses':['en','fr']}),
        ('same_locale', [[[200,'fr'], [200,'fr']]], {'labels':['2,00','2,00'], 'misses':['fr']}, False),
    ], [
        ('fallback_shares_en', [[[321,'ja'], [321,None], [321,'invalid'], [321,'en']]],
         {'labels':['$3.21','USD 3.21','USD 3.21','USD 3.21'], 'misses':['ja','en']}),
        ('different_amounts', [[[1,'en'], [2,'en']]], {'labels':['USD 0.01','USD 0.02'], 'misses':['en','en']}, False),
    ]),
    tool('tool_retry_backoff', 'dev', '''
        Retry waits are integer milliseconds. Use base * 2**attempt plus the
        supplied signed jitter, then clamp the final wait to [0, cap]. Attempts
        start at 0. Base and cap are nonnegative; all inputs are bounded integers.
    ''', {
        'service.py': '''
            from policy import Policy
            from delays import proposed_delay

            def probe(base, cap, jitter):
                policy = Policy(base, cap)
                return [proposed_delay(policy, attempt, wiggle) for attempt, wiggle in enumerate(jitter)]
        ''',
        'policy.py': '''
            from dataclasses import dataclass

            @dataclass(frozen=True)
            class Policy:
                base: int
                cap: int
        ''',
        'delays.py': '''
            def proposed_delay(policy, attempt, wiggle):
                return min(policy.cap, policy.base * 2**attempt) + wiggle
        ''',
    }, 'delays.py', 'min(policy.cap, policy.base * 2**attempt) + wiggle',
         'max(0, min(policy.cap, policy.base * 2**attempt + wiggle))', [
        ('positive_cap', [10, 25, [0, 0, 4]], [10,20,25]),
        ('no_jitter', [5, 50, [0,0,0]], [5,10,20], False),
    ], [
        ('negative_floor', [10, 30, [-15, 0, -10]], [0,20,30]),
        ('zero_cap', [5, 0, [3,0,-1]], [0,0,0]),
        ('uncapped', [3, 100, [2,-2,7]], [5,4,19], False),
    ]),
    tool('tool_empty_bin', 'holdout', '''
        For widths > 0 and integer range [start, stop), return [lower, upper,
        count] for each histogram bin; upper is clipped to stop. Fixed mode
        shows all bins, even when empty. Sparse mode shows nonempty bins only.
        Ignore samples outside the range and return [] for an empty range.
    ''', {
        'service.py': '''
            from counts import assign
            from display import render

            def probe(samples, start, stop, width, fixed):
                return render(assign(samples, start, stop, width), start, stop, width, fixed)
        ''',
        'counts.py': '''
            from collections import Counter

            def assign(samples, start, stop, width):
                return Counter((v - start) // width for v in samples if start <= v < stop)
        ''',
        'display.py': '''
            def render(counts, start, stop, width, fixed):
                return [[start + i * width, min(stop, start + (i + 1) * width), counts[i]]
                        for i in sorted(counts)]
        ''',
    }, 'display.py', 'for i in sorted(counts)',
         'for i in (range((stop - start + width - 1) // width) if fixed else sorted(counts))', [
        ('interior', [[0, 5], 0, 6, 2, True], [[0,2,1],[2,4,0],[4,6,1]]),
        ('sparse', [[0, 5], 0, 6, 2, False], [[0,2,1],[4,6,1]], False),
    ], [
        ('clipped_empty', [[-5, 3], -3, 3, 4, True], [[-3,1,0],[1,3,0]]),
        ('empty_range', [[2], 2, 2, 3, True], [], False),
        ('edge_and_count', [[0,1,2,4,4,5], 0, 5, 2, True], [[0,2,2],[2,4,1],[4,5,2]], False),
    ]),
    tool('tool_catalog_refresh', 'holdout', '''
        Refresh records [id, priority, label], sorted by descending priority.
        An update replaces the existing ID in its original position before the
        stable sort; new IDs enter at the end in first-seen update order. The
        last update for each ID wins. Existing IDs are unique. Replaying a
        refresh should have the same output.
    ''', {
        'service.py': '''
            from merge import refresh
            from view import ids

            def probe(current, updates, repeat=False):
                rows = refresh(current, updates)
                if repeat:
                    rows = refresh(rows, updates)
                return ids(rows)
        ''',
        'view.py': '''
            def ids(rows):
                return [[row[0], row[2]] for row in rows]
        ''',
        'merge.py': '''
            def refresh(current, updates):
                return sorted(current + updates, key=lambda row: (-row[1], row[0]))
        ''',
    }, 'merge.py', 'return sorted(current + updates, key=lambda row: (-row[1], row[0]))',
         'by_id = {row[0]: row for row in current + updates}\n                return sorted(by_id.values(), key=lambda row: -row[1])', [
        ('stable_tie', [[['q',7,'Q'],['a',7,'A']], []], [['q','Q'],['a','A']]),
        ('priority', [[['a',1,'A'],['b',5,'B']], []], [['b','B'],['a','A']], False),
    ], [
        ('replace_and_repeat', [[['q',7,'Q'],['a',7,'A']], [['q',7,'new'],['x',7,'X'],['q',7,'Newest']], True],
         [['q','Newest'],['a','A'],['x','X']]),
        ('change_priority', [[['z',3,'Z'],['a',1,'A'],['b',3,'B']], [['a',3,'A*']]], [['z','Z'],['a','A*'],['b','B']]),
        ('empty', [[], []], [], False),
    ]),
    tool('tool_rate_limiter', 'holdout', '''
        A bucket starts full with capacity nonnegative integer tokens. Requests
        are [timestamp, cost] with monotonic timestamps starting at >= 0 and
        nonnegative integer costs. Refill at rate tokens per integer time unit,
        clamped to capacity before each request. Failed requests consume no
        tokens. Return [allowed, remaining] for each request.
    ''', {
        'service.py': '''
            from bucket import Bucket
            from refill import replenish

            def probe(capacity, rate, requests):
                bucket = Bucket(capacity, capacity, rate)
                now = 0
                output = []
                for t, cost in requests:
                    replenish(bucket, t - now)
                    now = t
                    allowed = bucket.tokens >= cost
                    if allowed:
                        bucket.tokens -= cost
                    output.append([allowed, bucket.tokens])
                return output
        ''',
        'bucket.py': '''
            from dataclasses import dataclass

            @dataclass
            class Bucket:
                capacity: int
                tokens: int
                rate: int
        ''',
        'refill.py': '''
            def replenish(bucket, elapsed):
                bucket.tokens += min(bucket.capacity, elapsed * bucket.rate)
        ''',
    }, 'refill.py', 'bucket.tokens += min(bucket.capacity, elapsed * bucket.rate)',
         'bucket.tokens = min(bucket.capacity, bucket.tokens + elapsed * bucket.rate)', [
        ('idle_clamp', [5, 3, [[0,2],[4,6],[4,5]]], [[True,3],[False,5],[True,0]]),
        ('ordinary', [6, 1, [[0,6],[2,2],[2,1]]], [[True,0],[True,0],[False,0]], False),
    ], [
        ('small_refill_near_full', [5, 2, [[1,1],[2,1]]], [[True,4],[True,4]]),
        ('no_refill', [5, 0, [[10,4],[20,2],[30,1]]], [[True,1],[False,1],[True,0]], False),
        ('zero_capacity', [0, 4, [[10,0],[15,1]]], [[True,0],[False,0]], False),
    ]),
    tool('tool_env_expand', 'holdout', '''
        Expand templates in a single left-to-right pass: $$ inserts a literal
        dollar; ${VAR} inserts the exact value without rescanning (unknown names
        become empty). Names match ASCII [A-Z_][A-Z0-9_]*. Invalid/malformed
        constructs and other literal characters remain untouched.
    ''', {
        'service.py': '''
            from template import expand

            def probe(value, env):
                return expand(value, env)
        ''',
        'grammar.py': '''
            import re

            VARIABLE = re.compile(r'\\$\\{([A-Z_][A-Z0-9_]*)\\}')
        ''',
        'template.py': '''
            from grammar import VARIABLE

            def expand(value, env):
                return VARIABLE.sub(lambda match: env.get(match[1], ''), value.replace('$$', '$'))
        ''',
    }, 'template.py', 'return VARIABLE.sub(lambda match: env.get(match[1], \'\'), value.replace(\'$$\', \'$\'))',
         r'''import re
                tokens = re.compile(r'\$\$|' + VARIABLE.pattern)
                return tokens.sub(lambda m: '$' if m[0] == '$$' else env.get(m[1], ''), value)''', [
        ('escaped_and_unescaped', ['$${NAME}:${NAME}', {'NAME':'neo'}], '${NAME}:neo'),
        ('ordinary', ['a:${X}:${Y}', {'X':'ok'}], 'a:ok:', False),
    ], [
        ('three_four_dollars', ['$$${A},$$$${A},$', {'A':'$$${C}'}], '$$$${C},$${A},$'),
        ('malformed', ['${abc} ${A-} ${oops', {}], '${abc} ${A-} ${oops', False),
        ('no_rescan', ['${A}', {'A':'${B}$$','B':'b'}], '${B}$$', False),
    ]),
    code('diff_empty_group', 'holdout', 4, '''
        Fix the status renderer: skip empty groups entirely (no header or blank
        line). Preserve group and member order and the terminating newline when
        any group is emitted. Return an empty string when nothing is emitted.
    ''', 'render_status.py', {'render_status.py': '''
        def probe(groups):
            rows = []
            for title, items in groups:
                rows.append(f'[{title}]')
                rows.extend(' - ' + item for item in items)
            return ''.join(row + '\\n' for row in rows)
    '''}, {'render_status.py': '''
        def probe(groups):
            rows = []
            for title, items in groups:
                if not items:
                    continue
                rows.append(f'[{title}]')
                rows.extend(' - ' + item for item in items)
            return ''.join(row + '\\n' for row in rows)
    '''}, [
        ('empty_first', [[['warm',[]],['ready',['a']]]], '[ready]\n - a\n'),
        ('order', [[['b',['2','1']],['a',['3']]]], '[b]\n - 2\n - 1\n[a]\n - 3\n', False),
    ], [
        ('all_empty', [[['b',[]],['a',[]]]], ''),
        ('empty_input', [[]], '', False),
        ('interior', [[['b',['1']],['e',[]],['a',['3']]]], '[b]\n - 1\n[a]\n - 3\n'),
    ]),
)


@dataclass(frozen=True)
class AnswerTask:
    id: str
    split: str
    issue: str
    data: dict
    track: int = 4

    @property
    def family(self):
        return self.id


ANSWER_TASKS = (
    AnswerTask('json_release_manifest', 'dev', clean('''
        Normalize this release manifest. Return only JSON exactly shaped as
        {"release":string,"jobs":[{"id":string,"timeout_seconds":integer,"required":boolean}],
        "required_count":integer}. Preserve job order and IDs. Numeric durations
        are seconds. Strings end in s (seconds) or m (minutes). For omitted
        timeout use default_timeout. An omitted required flag defaults to true.
    '''), {'release':'cedar-43', 'default_timeout':'3m', 'jobs':[
        {'id':'format', 'timeout':'20s'}, {'id':'pack','required':False},
        {'id':'upload','timeout':95, 'required':True}, {'id':'audit','timeout':'2m'}]}),
    AnswerTask('reason_dep_schedule', 'dev', clean('''
        Schedule all non-preemptable jobs on two workers numbered 0 and 1.
        Start times are nonnegative integers. A dependency must have completed
        by its dependent's start. Return only {"slots":[{"id":string,
        "worker":integer,"start":integer}],"makespan":integer}, with slots in
        ascending ID order. Minimize makespan (max completion), then choose the
        lexicographically smallest sequence of (start, worker) in ID order.
        Jobs are [id, duration, list of prerequisite IDs].
    '''), {'jobs': [['A',3,[]],['B',2,[]],['C',2,['A']],['D',4,['B']],['E',1,['C','D']]]}),
    AnswerTask('json_alert_routing', 'holdout', clean('''
        Convert each alert to its destination. Use the service's exact route
        for that severity, then the service's default, then the global fallback
        if either setting is absent. A null destination explicitly suppresses
        the alert, not a fallback. Return only JSON shaped exactly as
        {"routes":[{"destination":string,"alert_ids":[string],"count":integer}],
        "suppressed":[string],"total_routed":integer}. Include only nonempty
        destinations sorted lexicographically; preserve input order of IDs
        within each route and for suppressed IDs.
    '''), {'fallback':'ops', 'services':{'index':{'warn':None,'crit':'pager','default':'search'},
        'queue':{'crit':'stream'}}, 'alerts':[['r1','queue','warn'],['r2','index','crit'],
        ['r3','index','warn'],['r4','index','info'],['r5','queue','crit'],['r6','unknown','crit'],
        ['r7','index','crit'],['r8','index','warn']]}),
    AnswerTask('reason_mem_allocator', 'holdout', clean('''
        Run a buddy allocator over bytes [0,64), minimum block 4. Each `alloc`
        rounds up to the smallest power-of-two block that fits (minimum 4),
        selects the lowest address among free blocks of the smallest available
        size at least that large, and splits keeping the lower half until the
        size is exact. If none fits, the address is null. `free` releases its
        live ID and recursively merges with the free same-sized XOR buddy.
        An `alloc` of an existing live ID fails; `free` of an unknown ID
        returns false. Return only {"results":[integer|null for each alloc,
        boolean for each free],"free":[[address,size],...]}; sort free by address.
    '''), {'operations': [['alloc','a',5],['alloc','b',17],['alloc','c',9],['alloc','d',9],
        ['free','a'],['alloc','e',3],['alloc','f',6],['free','b'],['free','c'],
        ['free','x'],['alloc','g',24],['free','e'],['alloc','h',16],['free','f'],['free','g']]}),
)


def solve_schedule(jobs):
    """Exhaust integral start times by horizon; traverse slot tuples in tie-break order."""
    jobs = sorted(jobs)
    for horizon in range(max(d for _, d, _ in jobs), 1 + sum(d for _, d, _ in jobs)):
        slots = {}
        busy = [0, 0]

        def visit(i):
            if i == len(jobs):
                return all(slots[p][0] + slots[p][2] <= slots[j][0]
                           for j, _, needs in jobs for p in needs)
            job, duration, needs = jobs[i]
            floor = max((slots[p][0] + slots[p][2] for p in needs if p in slots), default=0)
            ceiling = min((slots[k][0] for k, _, n in jobs if k in slots and job in n), default=horizon)
            for start in range(floor, ceiling - duration + 1):
                mask = ((1 << duration) - 1) << start
                for worker in range(2):
                    if busy[worker] & mask:
                        continue
                    busy[worker] |= mask
                    slots[job] = start, worker, duration
                    if visit(i + 1):
                        return True
                    del slots[job]
                    busy[worker] ^= mask
            return False

        if visit(0):
            return {'makespan':horizon, 'slots':[{'id':k,'start':v[0],'worker':v[1]} for k,v in slots.items()]}
    raise ValueError('unschedulable fixture')


def solve_allocator(operations):
    free = {(0,64)}
    live = {}
    results = []
    for operation, key, *rest in operations:
        if operation == 'alloc':
            need = max(4, 1 << (rest[0] - 1).bit_length())
            fit = min(((size, start) for start, size in free if size >= need), default=None)
            if fit is None or key in live:
                results.append(None)
                continue
            size, start = fit
            free.remove((start, size))
            while size > need:
                size //= 2
                free.add((start + size, size))
            live[key] = start, size
            results.append(start)
        elif key in live:
            start, size = live.pop(key)
            while (start ^ size, size) in free:
                free.remove((start ^ size, size))
                start = min(start, start ^ size)
                size *= 2
            free.add((start, size))
            results.append(True)
        else:
            results.append(False)
    return {'results':results, 'free':[list(pair) for pair in sorted(free)]}


def expected_answer(task):
    data = task.data
    if task.id == 'reason_dep_schedule':
        return solve_schedule(data['jobs'])
    if task.id == 'reason_mem_allocator':
        return solve_allocator(data['operations'])
    if task.id == 'json_release_manifest':
        def seconds(v):
            return v if type(v) is int else int(v[:-1]) * (60 if v[-1] == 'm' else 1)
        jobs = [{'id':j['id'], 'timeout_seconds':seconds(j.get('timeout',data['default_timeout'])),
                 'required':j.get('required', True)} for j in data['jobs']]
        return {'release':data['release'],'jobs':jobs,'required_count':sum(j['required'] for j in jobs)}
    if task.id == 'json_alert_routing':
        by_route = {}
        suppressed = []
        for id, service, level in data['alerts']:
            settings = data['services'].get(service,{})
            destination = settings.get(level, settings.get('default', data['fallback']))
            if destination is None:
                suppressed.append(id)
            else:
                by_route.setdefault(destination, []).append(id)
        return {'routes':[{'destination':d,'alert_ids':ids,'count':len(ids)}
                          for d,ids in sorted(by_route.items())], 'suppressed':suppressed,
                'total_routed':sum(map(len,by_route.values()))}
    raise ValueError(f'no oracle for {task.id}')
