"""CPU screen for zero-order coding and low-rank Q5_K GDN projections. Not a quality metric."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools'))
from gguf_reader import GGUFFile


def entropy(count):
    p = count[count > 0] / count.sum()
    return -(p * np.log2(p)).sum()


def codes(blocks):
    lo = blocks[:, 48:].reshape(-1, 4, 32)
    hi = blocks[:, 16:48].reshape(-1, 1, 1, 32)
    shift = np.arange(8, dtype='u1').reshape(1, 4, 2, 1)
    return (np.stack((lo & 15, lo >> 4), axis=2) | (((hi >> shift) & 1) << 4)).reshape(-1, 8, 32)


def weights(blocks, q, shape):
    # Four pairs of scale/min in the low six bits, then four in split 4+2 bit fields.
    a, b, c = np.split(blocks[:, 4:16], 3, axis=1)
    scale = np.hstack((a & 63, (c & 15) | ((a >> 6) << 4)))
    minimum = np.hstack((b & 63, (c >> 4) | ((b >> 6) << 4)))
    d = blocks[:, :4].copy().view('<f2').astype('f')
    w = q * (scale * d[:, 0:1])[:, :, None] - (minimum * d[:, 1:2])[:, :, None]
    return w.reshape(shape)


def ranks(w):
    n, k = w.shape
    gram = w @ w.T if n < k else w.T @ w
    ev = np.linalg.eigvalsh(gram.astype('d'))[::-1]
    if not np.isfinite(ev).all() or ev[-1] < -1e-4 or ev.sum() <= 0:
        raise ValueError('bad Gram matrix')
    cumulative = ev.cumsum() / ev.sum()
    rank = int(n * k * .75 / (n + k))
    return rank, round(float(cumulative[rank - 1]), 5), (np.searchsorted(cumulative, [.90, .99, .999]) + 1).tolist()


def screen(path):
    gguf = GGUFFile(path)
    hist, headers = np.zeros(32, 'i8'), np.zeros(256, 'i8')
    raw = count = 0
    for t in gguf.tensors:
        if not t.name.endswith(('.attn_qkv_gate.weight', '.ssm_out.weight')):
            continue
        if t.type_id != 13 or t.elements % 256:
            raise ValueError(f'not Q5_K: {t.name}')
        blocks = np.memmap(path, mode='r', offset=gguf.data_start + t.offset, shape=(t.elements // 256, 176), dtype='u1')
        q = codes(blocks)
        hist += np.bincount(q.ravel(), minlength=32)
        headers += np.bincount(blocks[:, :16].ravel(), minlength=256)
        count += 1
        raw += blocks.size
        if int(t.name.split('.')[1]) in (0, 16, 36):
            print(t.name, 'r75, energy, ranks90/99/99.9:', ranks(weights(blocks, q, t.shape[::-1])))
    if count != 60:
        raise ValueError(f'expected 60 original GDN tensors, got {count}')
    size = int((hist.sum() * entropy(hist) + headers.sum() * entropy(headers)) / 8)
    print('raw bytes', raw, 'code and header bits', entropy(hist), entropy(headers), 'ideal bytes', size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first_shard', type=Path)
    screen(parser.parse_args().first_shard)
