#!/usr/bin/env python3
"""CPU encoder for the original Qwen4-35B-A3B F16 mmproj. Writes the engine's SVE1 records."""

import argparse
import math
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile


class Projector:
    # Qwen4's vision tower inherits the Qwen3-VL patch order, learned position interpolation and axial RoPE.
    # Its blocks use tanh GELU; the final patch merger uses the erf form.
    n, heads, ff, layers, patch, merge, out = 1152, 16, 4304, 27, 16, 2, 2048

    def __init__(self, path):
        gguf = GGUFFile(path)
        meta = gguf.metadata
        expected = {
            "general.architecture": "clip", "clip.projector_type": "qwen3vl_merger",
            "clip.vision.embedding_length": self.n, "clip.vision.attention.head_count": self.heads,
            "clip.vision.feed_forward_length": self.ff, "clip.vision.block_count": self.layers,
            "clip.vision.patch_size": self.patch, "clip.vision.spatial_merge_size": self.merge,
            "clip.vision.projection_dim": self.out, "clip.use_gelu": True,
            "clip.vision.image_mean": [0.5] * 3, "clip.vision.image_std": [0.5] * 3,
            "clip.vision.is_deepstack_layers": [False] * self.layers,
        }
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(f"unsupported Qwen4 projector: {key} = {meta.get(key)!r}")
        self.eps = np.float32(meta["clip.vision.attention.layer_norm_epsilon"])
        if not math.isclose(self.eps, 1e-6, rel_tol=1e-6):
            raise ValueError("unsupported layer norm epsilon")
        # Map once, widen one FP16 weight at a time for FP32 BLAS. The original weights never change.
        self.data = np.memmap(path, dtype="u1", mode="r")
        self.weights = {}
        info = {t.name: t for t in gguf.tensors}

        def take(name, dims, f16=False):
            t = info.get(name)
            dtype = "<f2" if f16 else "<f4"
            if t is None or t.type_id != (1 if f16 else 0) or tuple(t.shape) != dims:
                raise ValueError(f"missing or malformed projector tensor {name}")
            off = gguf.data_start + t.offset
            size = math.prod(dims) * (2 if f16 else 4)
            if off < gguf.data_start or off + size > self.data.size:
                raise ValueError(f"truncated projector tensor {name}")
            self.weights[name] = np.ndarray(dims[::-1], dtype=dtype, buffer=self.data, offset=off)

        for name in ("v.patch_embd.weight", "v.patch_embd.weight.1"):
            take(name, (self.patch, self.patch, 3, self.n), True)
        take("v.patch_embd.bias", (self.n,))
        take("v.position_embd.weight", (self.n, 48 * 48))
        for b in range(self.layers):
            pre = f"v.blk.{b}."
            for norm in ("ln1", "ln2"):
                take(pre + norm + ".weight", (self.n,))
                take(pre + norm + ".bias", (self.n,))
            for role, ni, no in (("attn_qkv", self.n, 3 * self.n), ("attn_out", self.n, self.n),
                                 ("ffn_up", self.n, self.ff), ("ffn_down", self.ff, self.n)):
                take(pre + role + ".weight", (ni, no), True)
                take(pre + role + ".bias", (no,))
        group = self.merge**2 * self.n
        take("v.post_ln.weight", (self.n,))
        take("v.post_ln.bias", (self.n,))
        take("mm.0.weight", (group, group), True)
        take("mm.0.bias", (group,))
        take("mm.2.weight", (group, self.out), True)
        take("mm.2.bias", (self.out,))

    def linear(self, x, name):
        return x @ self.weights[name + ".weight"].astype(np.float32).T + self.weights[name + ".bias"]

    def norm(self, x, name):
        y = x - x.mean(axis=-1, keepdims=True)
        y /= np.sqrt((y * y).mean(axis=-1, keepdims=True) + self.eps)
        return y * self.weights[name + ".weight"] + self.weights[name + ".bias"]

    def encode(self, image, min_tokens, max_tokens):
        h, w = resize_shape(image.height, image.width, self.patch * self.merge, min_tokens, max_tokens)
        pixels = np.asarray(image.resize((w, h), Image.Resampling.BICUBIC), np.float32) * np.float32(2 / 255) - 1
        gh, gw = h // self.patch, w // self.patch
        p, m = self.patch, self.merge
        ny, nx = gh // m, gw // m
        # The four adjacent patch rows of a merged token are consecutive: (y0,x0), (y0,x1), (y1,x0), (y1,x1).
        def group(a):
            return a.reshape(ny, m, nx, m, *a.shape[2:]).swapaxes(1, 2).reshape(gh * gw, *a.shape[2:])

        patches = pixels.reshape(gh, p, gw, p, 3).transpose(0, 2, 4, 1, 3)
        patches = group(patches).reshape(gh * gw, 3 * p * p)
        stem = self.weights["v.patch_embd.weight"].astype(np.float32).reshape(self.n, -1)
        # A still image is repeated to make the two temporal samples of its patch.
        stem += self.weights["v.patch_embd.weight.1"].astype(np.float32).reshape(self.n, -1)
        x = patches @ stem.T + self.weights["v.patch_embd.bias"]
        py, px = group(np.moveaxis(np.indices((gh, gw)), 0, -1)).T

        # Bilinear, align_corners=True, on the original learned 48×48 grid.
        fy = np.linspace(0, 47, gh, dtype=np.float32)[py]
        fx = np.linspace(0, 47, gw, dtype=np.float32)[px]
        iy, ix = fy.astype(np.int32), fx.astype(np.int32)
        dy, dx = (fy - iy).astype(np.float32), (fx - ix).astype(np.float32)
        pos = self.weights["v.position_embd.weight"].reshape(48, 48, self.n)
        for wy, sy in ((1 - dy, iy), (dy, np.minimum(iy + 1, 47))):
            for wx, sx in ((1 - dx, ix), (dx, np.minimum(ix + 1, 47))):
                x += pos[sy, sx] * (wy * wx)[:, None]

        d = self.n // self.heads
        freq = np.float32(10000) ** (-np.arange(d // 4, dtype=np.float32) * (4 / d))
        phase = np.concatenate((py[:, None] * freq, px[:, None] * freq), axis=1).astype(np.float32)
        cos, sin = np.cos(phase)[:, None], np.sin(phase)[:, None]
        for i in range(self.layers):
            name = f"v.blk.{i}."
            qkv = self.linear(self.norm(x, name + "ln1"), name + "attn_qkv").reshape(gh * gw, 3, self.heads, d)
            for t in (0, 1):
                lo, hi = np.split(qkv[:, t], 2, axis=-1)
                rot_lo = lo * cos - hi * sin
                hi[:] = hi * cos + lo * sin
                lo[:] = rot_lo
            y = np.empty((gh * gw, self.heads, d), dtype=np.float32)
            # Query tiles bound temporary scores even at the configured maximum image size.
            for head in range(self.heads):
                q, k, v = (np.ascontiguousarray(qkv[:, t, head]) for t in range(3))
                for start in range(0, len(x), 256):
                    s = slice(start, start + 256)
                    score = (q[s] @ k.T) * np.float32(d**-0.5)
                    score -= score.max(axis=1, keepdims=True)
                    np.exp(score, out=score)
                    score /= score.sum(axis=1, keepdims=True)
                    y[s, head] = score @ v
            x += self.linear(y.reshape(-1, self.n), name + "attn_out")
            up = self.linear(self.norm(x, name + "ln2"), name + "ffn_up")
            act = 0.5 * up * (1 + np.tanh(np.float32(math.sqrt(2 / math.pi)) * (up + 0.044715 * up**3)))
            x += self.linear(act, name + "ffn_down")

        x = self.norm(x, "v.post_ln").reshape(nx * ny, -1)
        x = self.linear(x, "mm.0")
        erf = np.fromiter((math.erf(v) for v in (x * np.float32(2**-0.5)).flat), dtype=np.float32, count=x.size)
        y = self.linear(0.5 * x * (1 + erf.reshape(x.shape)), "mm.2")
        if not np.isfinite(y).all():
            raise ValueError("projector returned nonfinite rows")
        return nx, ny, y.astype("<f4", copy=False)


def resize_shape(h, w, factor, min_tokens, max_tokens):
    if h <= 0 or w <= 0 or max(h, w) > 200 * min(h, w):
        raise ValueError("unsupported image aspect ratio")
    # Scaled height in grid cells is sqrt(h * tokens / w); use integer comparisons
    # so a square grid exactly on the requested area does not round up a cell.
    def scaled(a, b, tokens, up):
        n = a * tokens
        v = math.isqrt(n // b)
        return max(1, v + (up and v * v * b < n))

    y, x = round(h / factor), round(w / factor)
    if y * x > max_tokens:
        y, x = scaled(h, w, max_tokens, False), scaled(w, h, max_tokens, False)
    elif y * x < min_tokens:
        y, x = scaled(h, w, min_tokens, True), scaled(w, h, min_tokens, True)
    if not (min_tokens <= y * x <= max_tokens):
        # A caller's narrow interval can exclude the usual rounding. Choose the closest
        # aspect ratio within its cap, then prefer the area nearest the unrestricted grid.
        def choices():
            for gy in range(1, max_tokens + 1):
                lo, hi = (min_tokens + gy - 1) // gy, max_tokens // gy
                if lo <= hi:
                    gx = min(hi, max(lo, round(gy * w / h)))
                    yield abs(math.log(gy * w / (gx * h))), abs(gy * gx - y * x), gy, gx

        _, _, y, x = min(choices())
    return y * factor, x * factor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--min-tokens", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=300)
    a = parser.parse_args()
    if not (a.threads > 0 and 1 <= a.min_tokens <= a.max_tokens <= 16384):
        parser.error("invalid threads or image token bounds")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = str(a.threads)
    global np, Image
    import numpy as np
    from PIL import Image, ImageOps

    model = GGUFFile(a.model).metadata
    if (model.get("general.architecture"), model.get("qwen4exp.embedding_length"),
            model.get("qwen4exp.ple.image_token_id")) != ("qwen4exp", Projector.out, 248056):
        parser.error("use the Qwen4-35B-A3B metadata shard as --model")
    encoder = Projector(a.mmproj)
    print("READY", flush=True)
    for line in sys.stdin:
        fields = line.split()
        if fields == ["QUIT"]:
            break
        try:
            if len(fields) != 3 or fields[0] != "ENC":
                raise ValueError("expected ENC <image> <output> or QUIT")
            with Image.open(fields[1]) as im:
                nx, ny, rows = encoder.encode(ImageOps.exif_transpose(im).convert("RGB"), a.min_tokens, a.max_tokens)
            with open(fields[2], "wb") as out:
                out.write(struct.pack("<4s4i", b"SVE1", nx * ny, nx, ny, Projector.out))
                rows.tofile(out)
            print(f"OK {nx * ny}", flush=True)
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            print("ERR " + " ".join(str(e).splitlines()), flush=True)


if __name__ == "__main__":
    main()
