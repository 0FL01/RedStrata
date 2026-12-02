#!/usr/bin/env python3
"""Apply the whole-file extension to scratch copies of P2 and the pinned ggml headers."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile


def copy_checked(source: Path, destination: Path, expected: str) -> None:
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"wrong source revision: {source}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p2", type=Path, help="original private P2 directory")
    parser.add_argument("strata", type=Path, help="matching PolyStrata source tree (for the original mmq.cu)")
    parser.add_argument("llama", type=Path, help="llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d")
    parser.add_argument("output", type=Path, help="new scratch directory for the five patched files")
    args = parser.parse_args()
    p2, strata, llama, output = (path.resolve() for path in (args.p2, args.strata, args.llama, args.output))
    if output.exists() or any(output.is_relative_to(path) for path in (p2, strata, llama)):
        parser.error("output must be a new directory outside the input trees")
    cuda = llama / "ggml/src/ggml-cuda"
    inputs = {
        "poly/engine.cpp": (p2 / "generated/engine.cpp", "074fdaf7b15916448bfb9e783a9d1d2b2d9e9af6d987d3e97c987dc89a2b404a"),
        "poly/engine.hpp": (p2 / "base/engine.hpp", "d39ec3c753398cf2044da42352ee09501cb32509c183d1c287b14fe673c9fa20"),
        "poly/mmq.cu": (strata / "src/poly/mmq.cu", "066baae958250ee6c05060ad7fb97bc8b4d593e0b46f660a538439d631ebaf41"),
        "ggml-cuda/mmq.cuh": (cuda / "mmq.cuh", "50db23f5055af6e28c142fcb4c7fb16c51f7137184ebf8c0ca113ed88906851b"),
        "ggml-cuda/mmq-load-tiles.cuh": (cuda / "mmq-load-tiles.cuh", "f1adb201fa40087e294c40887e62f583f6a7adf40ddca542a735774742e0ae2c"),
    }
    pinned_geometry = {
        cuda / "mmq-config-rdna3.cuh": "a1ac4f4fa799f2fb200ead23f3403bb0f729d41109b8967c6d76216768aae0cf",
        cuda / "quantize.cu": "71cd7baab62ee1f457d23ae648c381d18b9b1327ec34832f31463b14b81895b3",
        cuda.parent / "ggml-common.h": "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c",
    }
    for path, digest in pinned_geometry.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"wrong source revision: {path}")

    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        scratch = Path(temp)
        for path, (source, digest) in inputs.items():
            copy_checked(source, scratch / path, digest)
        patch = Path(__file__).with_name("full.patch").resolve()
        subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)],
                       cwd=scratch, check=True)
        output.mkdir()
        for path in inputs:
            target = output / path
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes((scratch / path).read_bytes())
    print(output)


if __name__ == "__main__":
    main()
