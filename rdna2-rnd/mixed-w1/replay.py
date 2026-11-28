#!/usr/bin/env python3
"""Resolve real GGUF tensor metadata and invoke the standalone replay (or inspect without HIP)."""
import argparse
import json
import os
from pathlib import Path
import sys


def tensor(reader, name, suffix, kind, shape):
    matches = sorted((t for t in reader.tensors if (t.name == name if name else t.name.endswith(suffix))),
                     key=lambda t: t.name)
    for t in matches:
        if t.tensor_type == kind and tuple(t.shape) == shape:
            return t
    found = ', '.join(f"{t.name} {t.tensor_type.name} {tuple(map(int, t.shape))}" for t in matches[:4])
    raise ValueError(f"{name or suffix}: expected {kind.name} {shape}; found {found or 'no matching name'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-py", type=Path, default=Path(__file__).resolve().parents[2] / 'third_party/llama.cpp/gguf-py')
    parser.add_argument("--binary", type=Path, help="path to the mixed-w1-replay HIP target")
    parser.add_argument("--model", type=Path, required=True, help="GGUF file containing joined gate/up")
    parser.add_argument("--down-model", type=Path, help="GGUF shard containing down, if different")
    parser.add_argument("--gu-tensor", help="exact NVFP4 GGUF tensor name (default: first matching joined gate/up)")
    parser.add_argument("--down-tensor", help="exact IQ4_NL GGUF tensor name (default: first matching down)")
    parser.add_argument("--gu-q8", type=Path, help="optional binary Q8_1 trace: one input row per record")
    parser.add_argument("--down-q8", type=Path, help="optional binary Q8_1 trace: eight inputs per record")
    parser.add_argument("--routes", type=Path, help="optional binary route trace: eight int32 IDs per record")
    parser.add_argument("--iterations", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--smoke-only", action="store_true", help="run parity over all dispatches without event timing")
    parser.add_argument("--inspect", action="store_true", help="validate and print tensor metadata without running HIP")
    args = parser.parse_args()
    if not args.inspect and not args.binary:
        parser.error("--binary is required unless inspecting")
    if args.iterations < 16 or args.warmup < 1 or args.repeats < 1 or not 0 <= args.seed < 2**32:
        parser.error("need iterations >= 16, positive warmup/repeats and a uint32 seed")
    if not (args.gguf_py / "gguf/__init__.py").is_file():
        parser.error("--gguf-py must contain the gguf Python package")

    sys.path.insert(0, str(args.gguf_py.resolve()))
    from gguf import GGUFEndian, GGMLQuantizationType, GGUFReader

    gu_file = args.model.resolve()
    down_file = (args.down_model or args.model).resolve()
    gu_reader = GGUFReader(gu_file)
    down_reader = gu_reader if down_file == gu_file else GGUFReader(down_file)
    if any(r.endianess != GGUFEndian.LITTLE for r in (gu_reader, down_reader)):
        parser.error("native GPU weight loading requires little-endian GGUF")
    try:
        gu = tensor(gu_reader, args.gu_tensor, "ffn_gate_up_exps.weight", GGMLQuantizationType.NVFP4, (2304, 2304, 128))
        down = tensor(down_reader, args.down_tensor, "ffn_down_exps.weight", GGMLQuantizationType.IQ4_NL, (1152, 2304, 128))
    except ValueError as e:
        parser.error(str(e))

    for path, t, expected_bytes in ((gu_file, gu, 2304 * 2304 * 128 // 64 * 36),
                                    (down_file, down, 1152 * 2304 * 128 // 32 * 18)):
        if t.n_bytes != expected_bytes or t.data_offset + t.n_bytes > path.stat().st_size:
            parser.error(f"{t.name}: unexpected native block size or truncated tensor")
        print(json.dumps(dict(file=str(path), tensor=t.name, type=t.tensor_type.name, shape=list(map(int, t.shape)),
                              offset=int(t.data_offset), bytes=int(t.n_bytes))), flush=True)
    if args.inspect:
        return

    binary = args.binary.resolve(strict=True)
    cmd = [str(binary), str(gu_file), str(gu.data_offset), str(down_file), str(down.data_offset),
           str(args.iterations), str(args.warmup), str(args.repeats), str(args.seed)]
    cmd += [str(path.resolve(strict=True)) if path else "" for path in (args.gu_q8, args.down_q8, args.routes)]
    cmd.append("smoke" if args.smoke_only else "bench")
    os.execv(binary, cmd)


if __name__ == "__main__":
    main()
