"""Read exact FP32 readouts. Units are nats, KL is full || early; no trimming to top-k."""
import json
import sys
from pathlib import Path
import numpy as np

base = Path(sys.argv[1])
cases = []
for path in sorted(base.glob('case*.ids')):
    ids = np.loadtxt(path, dtype=int, ndmin=1)
    x = np.fromfile(path.with_suffix('.f32'), dtype=np.float32).reshape(len(ids), 3, -1).astype(np.float64)
    assert np.isfinite(x).all() and np.array_equal(x[:, 2].argmax(axis=1), ids)
    lp = x - x.max(axis=-1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(axis=-1, keepdims=True))
    p = np.exp(lp)
    rows = np.arange(len(ids))
    metrics = []
    for d in range(3):
        pred = p[:, d].argmax(axis=-1)
        agree = pred == ids
        conf = p[rows, d, pred]
        different = rows[~agree]
        metrics.append(dict(depth=d+1, correct=int(agree.sum()), first_diff=int(different[0]) if len(different) else None,
            entropy=float((-p[:, d]*lp[:, d]).sum(axis=1).mean()), kl=float((p[:, 2]*(lp[:, 2]-lp[:, d])).sum(axis=1).mean()),
            confidence_90=[int(np.sum(agree & (conf >= .9))), int(np.sum(conf >= .9))]))
    cases.append(dict(case=path.stem, rows=len(ids), vocab=x.shape[-1], depth=metrics))
assert cases
print(json.dumps(cases, indent=2))
