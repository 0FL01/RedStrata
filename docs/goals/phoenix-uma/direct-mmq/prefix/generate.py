#!/usr/bin/env python3
"""Generate the private Phoenix UMA pilot's engine.cpp without changing the source tree."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile


BASE_ENGINE = "4df21ea3f7503fc6f1fb36dbdadde040ddf7cbfd6544288c9b00424dc3c63e2a"
BASE_HEADER = "d39ec3c753398cf2044da42352ee09501cb32509c183d1c287b14fe673c9fa20"
GGML_FILES = {
    "ggml-common.h": "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c",
    "ggml-cuda/mmq.cuh": "50db23f5055af6e28c142fcb4c7fb16c51f7137184ebf8c0ca113ed88906851b",
    "ggml-cuda/mmq-config-rdna3.cuh": "a1ac4f4fa799f2fb200ead23f3403bb0f729d41109b8967c6d76216768aae0cf",
    "ggml-cuda/mmq-load-tiles.cuh": "f1adb201fa40087e294c40887e62f583f6a7adf40ddca542a735774742e0ae2c",
    "ggml-cuda/quantize.cu": "71cd7baab62ee1f457d23ae648c381d18b9b1327ec34832f31463b14b81895b3",
    "ggml-cuda/vecdotq.cuh": "a7fd4281ad9f0a6d9373c776325411d2522e0b62ffae2c16e91e667a1af251fe",
}


def checked_contents(path: Path, expected: str) -> bytes:
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != expected:
        raise SystemExit(f"{path}: expected SHA-256 {expected}, got {digest}")
    return contents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="PolyStrata source tree with the P1 lifecycle")
    parser.add_argument("ggml", type=Path, help="llama.cpp tree passed to STRATA_GGML_DIR")
    parser.add_argument("output", type=Path, help="new engine.cpp path outside the source tree")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.is_relative_to(source):
        parser.error("output must be outside the input source tree")
    if output.exists():
        parser.error(f"output already exists: {output}")
    engine = checked_contents(source / "src/poly/engine.cpp", BASE_ENGINE)
    checked_contents(source / "src/poly/engine.hpp", BASE_HEADER)
    for path, digest in GGML_FILES.items():
        checked_contents(args.ggml / "ggml/src" / path, digest)

    overlay = Path(__file__).with_name("engine.patch").resolve()
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp)
        scratch_engine = directory / "src/poly/engine.cpp"
        scratch_engine.parent.mkdir(parents=True)
        scratch_engine.write_bytes(engine)
        subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(overlay)],
                       cwd=directory, check=True)
        with output.open("xb") as stream:
            stream.write(scratch_engine.read_bytes())
    print(output)


if __name__ == "__main__":
    main()
