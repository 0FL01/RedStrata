"""Small strict subset: duplicate-free typed JSON and exact same-file unified diffs."""

import json
import re
from difflib import unified_diff


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('duplicate JSON key')
        out[key] = value
    return out


def _bad_constant(value):
    raise ValueError(f'non-JSON constant: {value}')


def loads(text, limit=65536):
    if len(text) > limit:
        raise ValueError('JSON input exceeds limit')
    def finite(value):
        import math
        number = float(value)
        if not math.isfinite(number):
            _bad_constant(value)
        return number
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_bad_constant, parse_float=finite)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError('invalid JSON') from exc


def dumps(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False)


def exact(actual, expected):
    """Type-sensitive recursive equality, including true != 1 and 1.0 != 1."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(exact(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(exact(a, b) for a, b in zip(actual, expected))
    return actual == expected


def lines(text):
    """Split physical LF lines only, preserving CR and Unicode line separators."""
    parts = text.split('\n')
    return [s + '\n' for s in parts[:-1]] + (parts[-1:] if parts[-1] else [])


HUNK = re.compile(r'@@ -(\d{1,5})(?:,(\d{1,5}))? \+(\d{1,5})(?:,(\d{1,5}))? @@[^\n]*\n')


def apply_diff(text, files):
    """Dry apply a raw diff with no fuzz/offset, renames, deletes, or new files."""
    if not text or len(text) > 65536 or '\r' in text or '\x00' in text or not text.endswith('\n'):
        raise ValueError('expected bounded LF-terminated unified diff')
    rows = lines(text)
    changed, i = {}, 0
    while i < len(rows):
        if not rows[i].startswith('--- a/'):
            raise ValueError('expected --- a/<path>')
        path = rows[i][6:-1]
        if path not in files or path in changed or i + 1 >= len(rows) or rows[i+1] != f'+++ b/{path}\n':
            raise ValueError('diff file not allowed or duplicate')
        i += 2
        original, output, pos = lines(files[path]), [], 0
        seen = False
        while i < len(rows) and (h := HUNK.fullmatch(rows[i])):
            a, ac, b, bc = (int(s) if s is not None else 1 for s in h.groups())
            old = a - bool(ac)
            new = b - bool(bc)
            if not pos <= old <= len(original) or new != len(output) + old - pos:
                raise ValueError('diff hunk offset/order mismatch')
            output.extend(original[pos:old])
            pos = old
            i += 1
            seen = True
            while ac or bc:
                if i >= len(rows) or rows[i][0] not in ' +-':
                    raise ValueError('invalid or incomplete hunk')
                op, value = rows[i][0], rows[i][1:]
                i += 1
                if i < len(rows) and rows[i] == '\\ No newline at end of file\n':
                    value = value[:-1]
                    i += 1
                if op != '+':
                    if ac <= 0 or pos >= len(original) or original[pos] != value:
                        raise ValueError('diff context/deletion mismatch')
                    pos += 1
                    ac -= 1
                if op != '-':
                    if bc <= 0:
                        raise ValueError('diff insertion count mismatch')
                    output.append(value)
                    bc -= 1
        output.extend(original[pos:])
        if not seen or any(not row.endswith('\n') for row in output[:-1]):
            raise ValueError('missing hunks or invalid end-of-file marker')
        changed[path] = ''.join(output)
        if changed[path] == files[path]:
            raise ValueError('empty change')
    return changed


def fixture_diff(files, patch):
    return ''.join(line for path, replacement in sorted(patch.items()) for line in unified_diff(
        lines(files[path]), lines(replacement), f'a/{path}', f'b/{path}'))
