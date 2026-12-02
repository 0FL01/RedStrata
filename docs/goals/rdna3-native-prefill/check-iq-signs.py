#!/usr/bin/env python3
"""Check packed negation against per-byte signed grids from the selected ggml pin."""

from pathlib import Path
import re
import sys


def main():
    text = Path(sys.argv[1]).read_text()
    for table in ('iq2xxs_grid', 'iq2xs_grid', 'iq2s_grid', 'iq3xxs_grid', 'iq3s_grid'):
        header = rf'GGML_TABLE_BEGIN\(uint(32|64)_t, {table}, (\d+)\)'
        m = re.search(header + r'(.*?)GGML_TABLE_END\(\)', text, re.S)
        assert m is not None, table
        bits, entries = map(int, m.groups()[:2])
        values = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m[3])]
        assert len(values) == entries, table
        for value in values:
            for half in range(bits // 32):
                grid = (value >> (32 * half)) & 0xFFFFFFFF
                lanes = [(grid >> (8 * i)) & 255 for i in range(4)]
                assert all(0 < x < 128 for x in lanes), (table, lanes)
                for signs in range(16):
                    one = (signs * 0x00204081) & 0x01010101
                    packed = ((grid ^ (one * 255)) + one) & 0xFFFFFFFF
                    ref = sum(((-x if signs & (1 << i) else x) & 255) << (8 * i) for i, x in enumerate(lanes))
                    assert packed == ref, (table, grid, signs)
        print(f'{table}: {entries * (bits // 32) * 16} packed words match')


if __name__ == '__main__':
    main()
