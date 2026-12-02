"""Fit an affine + sketched ridge P1→P3 readout from a private teacher tape."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct

# Set before importing NumPy. Captures/fit are separate from timed inference.
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '4'
os.environ['OMP_DYNAMIC'] = 'FALSE'

import numpy as np


HEADER = struct.Struct('<8s4I3Q')
WIDTH, DIM, ROW_GROUP = 2304, 4608, 256
HASH_BASIS = 14695981039346656037


def small_hash(data, value=HASH_BASIS):
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return value


def model_identity(model):
    size = model.stat().st_size
    if size < 131072:
        raise ValueError('model is too small')
    with model.open('rb') as f:
        head = small_hash(f.read(65536))
        f.seek(-65536, os.SEEK_END)
        return size, small_hash(f.read(65536), head)


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def load_capture(path, ids, model):
    with path.open('rb') as f:
        magic, width, count, batch, reserved, size, model_hash, input_hash = HEADER.unpack(f.read(HEADER.size))
    if (magic != b'LBRCAP01' or width != WIDTH or not 4096 <= count <= 8192 or batch not in (1, 256) or reserved or
            path.stat().st_size != HEADER.size + count * 4 * WIDTH * 4):
        raise ValueError('invalid or incomplete readout capture')
    tokens = re.findall(rb'[^,\s]+', ids.read_bytes())
    if len(tokens) != count or any(not t.isdigit() or int(t) >= 2**31 for t in tokens):
        raise ValueError('invalid source ID tape')
    if small_hash(np.asarray([int(x) for x in tokens], dtype='<i4').tobytes()) != input_hash:
        raise ValueError('source ID tape does not match capture')
    if model_identity(model) != (size, model_hash):
        raise ValueError('model does not match capture')
    rows = np.memmap(path, dtype='<f4', mode='r', offset=HEADER.size, shape=(count, 2 * DIM))
    return rows, (batch, size, model_hash, input_hash)


def sketch(x, rank):
    index = np.arange(1, DIM + 1, dtype=np.uint32)
    h = index * np.uint32(0x9e3779b9)
    signs = np.where((h ^ (h >> 11)) & 0x80000000, -1.0, 1.0).astype(np.float32)
    # Same ordered float32 adds as the HIP sketch kernel.
    z = np.zeros((len(x), rank), dtype=np.float32)
    for start in range(0, DIM, rank):
        z += x[:, start:start + rank] * signs[start:start + rank]
    return z


def row_groups(rows):
    for at in range(0, len(rows), ROW_GROUP):
        part = rows[at:at + ROW_GROUP]
        if not np.isfinite(part).all():
            raise ValueError(f'nonfinite teacher activations at local row {at}')
        yield part[:, :DIM], part[:, DIM:]


def moments(x, y):
    n = len(x)
    mx, my = x.mean(axis=0, dtype=np.float64), y.mean(axis=0, dtype=np.float64)
    var = np.einsum('ij,ij->j', x, x, dtype=np.float64) / n - mx * mx
    cov = np.einsum('ij,ij->j', x, y, dtype=np.float64) / n - mx * my
    prior = .05 * max(float(np.median(var)), 1.e-8)
    slope = np.clip((cov + prior) / (np.maximum(var, 0) + prior), -3, 3).astype(np.float32)
    return slope, (my - slope * mx).astype(np.float32)


def raw_models(rows, rank, ridge):
    x, y = rows[:, :DIM], rows[:, DIM:]
    slope, bias = moments(x, y)
    z = sketch(x, rank)
    mean = z.mean(axis=0, dtype=np.float64).astype(np.float32)
    z -= mean
    scale = np.maximum(np.sqrt(np.einsum('ij,ij->j', z, z, dtype=np.float64) / len(z)), 1.e-6).astype(np.float32)
    z /= scale
    rhs = np.zeros((rank, DIM), dtype=np.float64)
    at = 0
    for x, y in row_groups(rows):
        residual = y - (x * slope + bias)
        rhs += z[at:at + len(x)].T @ residual
        at += len(x)
    gram = z.T @ z / len(z) + ridge * np.eye(rank)
    matrix = (np.linalg.solve(gram, rhs / len(z)) / scale[:, None]).astype(np.float32)
    return (slope, bias, None), (slope, bias - mean @ matrix, matrix)


def predict(model, x, z):
    slope, bias, matrix = model
    result = x * slope + bias
    if matrix is not None:
        result += z @ matrix
    return result


def report(rows, rank, models):
    # Two components, each with squared error, sums of squares and row cosine.
    sums = {name: np.zeros((2, 4), dtype=np.float64) for name in models}
    for x, y in row_groups(rows):
        z = sketch(x, rank)
        for name, model in models.items():
            pred = x if model is None else predict(model, x, z)
            for block in (0, 1):
                part = slice(block * WIDTH, (block + 1) * WIDTH)
                p, t = pred[:, part], y[:, part]
                err = p - t
                pp = np.einsum('ij,ij->i', p, p, dtype=np.float64)
                tt = np.einsum('ij,ij->i', t, t, dtype=np.float64)
                pt = np.einsum('ij,ij->i', p, t, dtype=np.float64)
                sums[name][block] += (np.einsum('ij,ij->', err, err, dtype=np.float64), pp.sum(), tt.sum(),
                                      (pt / np.maximum(np.sqrt(pp * tt), 1.e-20)).sum())
    out = {}
    for name, arr in sums.items():
        out[name] = {
            'mse': float(arr[:, 0].sum() / (len(rows) * DIM)),
            'blocks': [dict(mse=float(err / (len(rows) * WIDTH)), rms_ratio=float(np.sqrt(pp / max(tt, 1.e-20))),
                            mean_row_cosine=float(cos / len(rows))) for err, pp, tt, cos in arr],
        }
    return out


def calibrate(model, stats):
    gain = [float(np.clip(1 / max(b['rms_ratio'], 1.e-20), .8, 1.25)) for b in stats['blocks']]
    scale = np.repeat(np.asarray(gain, dtype=np.float32), WIDTH)
    slope, bias, matrix = model
    return (slope * scale, bias * scale, None if matrix is None else matrix * scale), gain


def component_ablations(stats):
    for block in (0, 1):
        chosen = [stats['identity']['blocks'][i] if i != block else stats['ridge']['blocks'][i] for i in (0, 1)]
        stats[f'ridge_block_{block + 1}'] = dict(blocks=chosen, mse=sum(v['mse'] for v in chosen) / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'ids', 'model', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--rank', type=int, choices=(64, 128, 256), default=128)
    parser.add_argument('--ridge', type=float, default=.10)
    a = parser.parse_args()
    if not 0 < a.ridge <= 10:
        parser.error('ridge must be in (0, 10]')
    rows, (batch, size, model_hash, input_hash) = load_capture(a.capture, a.ids, a.model)
    split = 3 * len(rows) // 4
    train, test = rows[:split - 128], rows[split:]
    affine_raw, ridge_raw = raw_models(train, a.rank, a.ridge)
    raw_metrics = report(train, a.rank, {'affine': affine_raw, 'ridge': ridge_raw})
    affine, affine_gain = calibrate(affine_raw, raw_metrics['affine'])
    ridge, ridge_gain = calibrate(ridge_raw, raw_metrics['ridge'])
    models = dict(identity=None, affine_uncalibrated=affine_raw, ridge_uncalibrated=ridge_raw,
                  affine=affine, ridge=ridge)
    holdout = report(test, a.rank, models)
    component_ablations(holdout)
    if not all(np.isfinite(v).all() for v in (*affine[:2], *ridge)):
        raise ValueError('nonfinite trained weights')

    os.umask(0o077)
    a.out.mkdir()
    params = a.out / 'params.bin'
    with params.open('xb') as f:
        f.write(HEADER.pack(b'LBRMOD01', WIDTH, a.rank, batch, 0, size, model_hash, input_hash))
        for v in (*affine[:2], *ridge):
            f.write(np.asarray(v, dtype='<f4', order='C').tobytes())
    receipt = dict(format='LBRMOD01', rank=a.rank, ridge=a.ridge, capture_batch=batch,
                   training=[0, len(train)], guard_gap=[len(train), split], heldout=[split, len(rows)],
                   model_bytes=size, model_sample_fnv=f'{model_hash:016x}', input_ids_fnv=f'{input_hash:016x}',
                   capture_sha256=sha(a.capture), input_sha256=sha(a.ids), param_sha256=sha(params),
                   fitter_sha256=sha(Path(__file__)), cpu_blas_threads=4,
                   norm_gain=dict(affine=affine_gain, ridge=ridge_gain), train_raw=raw_metrics, holdout=holdout)
    (a.out / 'fit.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(json.dumps({name: row['mse'] for name, row in holdout.items()}, sort_keys=True))


if __name__ == '__main__':
    main()
