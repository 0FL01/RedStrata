"""Freeze a bounded weak-head vocabulary from one independent 65,536-ID tape."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('history', type=Path)
    ap.add_argument('output', type=Path, help='new private directory')
    args = ap.parse_args()
    source = args.history.read_bytes()
    values = re.findall(rb'[^,\s]+', source)
    if len(values) != 65536 or not all(v.isdigit() for v in values):
        ap.error('expected 65,536 whitespace/comma separated historical token IDs')
    counts = Counter(map(int, values))
    if min(counts) < 0 or max(counts) >= 200058:
        ap.error('not a valid Inkling 2 token tape')
    ordered = sorted((i for i in counts if i < 199998), key=lambda i: (-counts[i], i))[:8192]
    if not ordered:
        ap.error('no text IDs in history')
    vocab = ('\n'.join(map(str, ordered)) + '\n').encode()
    os.umask(0o077)
    args.output.mkdir()
    (args.output / 'ranked.ids').write_bytes(vocab)
    (args.output / 'vocab.json').write_text(json.dumps({
        'source': str(args.history.resolve()), 'source_sha256': hashlib.sha256(source).hexdigest(),
        'vocab_sha256': hashlib.sha256(vocab).hexdigest(), 'tokens': len(values), 'unique': len(counts),
        'ranked_rows': len(ordered), 'ranked_source_hits': sum(counts[i] for i in ordered),
        'policy': 'descending source frequency, then increasing ID; controls reserved at runtime',
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
