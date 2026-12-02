# File-backed MMQ — private Phoenix experiment

These are source overlays, **not installed engine flags**. Apply only to a private source/build tree.
The host baseline is `7253b4db38af1547171422a8fcd574add8a9b5b6`; the kernel overlay is for
llama.cpp `3cf03257f219afbe7334045ff7c6a06ac68c627d`. Both generators check source hashes.
Actual builds, binaries and traces are under Phoenix `polystrata-runs/phoenix-uma-native/{p2,p2-full}`.

- `prefix`: register the GGUF instead of creating a resident arena, keep separate returned addresses
  and projection strides, group affine channels in file order. Prove a finite readable tail in the
  same down tensor; stage the final expert and unsupported layouts. No loader changes. `PHOENIX_UMA_PREFILL=staged`
  has identical W1 backing but the regular prefill implementation. `1` enables the prefix pilot.
- `whole`: also qualify IQ1_S and bound the final K load in the gfx1103 IQ4_NL and Q2_0 loaders
  **before** forming an out-of-range weight address. Preserve both dot steps. Use cached per-layer
  eligibility. `prefix`/`1` on this ELF compare the previous coverage/full coverage with the same
  bounded kernel; `0` leaves the resident policy unchanged but still uses the rebuilt kernels.
  Only `--window 1`, GPU experts, no draft/verifier, pools, locks or swaps. The measured
  GSQ-RCO-IQ3_S has a 2304-wide gate/up, K=1152 down, 24 layers and 128 experts per layer.

## Rebuild on Phoenix

From a checkout with the baseline commit and these scripts, set `work` to a **new** private run
directory under `polystrata-runs/`. Set `gg` to the pristine `STRATA_GGML_DIR` from the D2 build.
Source `polystrata-runs/rdna3-780m/paths.sh`. Do not modify the shared ggml dependency.

```bash
set -eu
tools=$PWD/docs/goals/phoenix-uma/direct-mmq
mkdir -p "$work"/{source,kit/base,kit/generated}
git archive 7253b4db | tar -xf - -C "$work/source"
cp --reflink=always "$work/source/src/poly/engine.hpp" "$work/kit/base/"
python3 "$tools/prefix/generate.py" "$work/source" "$gg" "$work/kit/generated/engine.cpp"
python3 "$tools/whole/generate.py" "$work/kit" "$work/source" "$gg" "$work/overlay"
cp -a --reflink=always "$gg" "$work/llama"
cp "$work/overlay/poly/"* "$work/source/src/poly/"
cp "$work/overlay/ggml-cuda/"* "$work/llama/ggml/src/ggml-cuda/"
# Keep the prior five packed-sign IQ kernels in this private build. Only the two SHA-pinned
# headers the generator just changed get new fingerprints, not a bypass for arbitrary ggml.
python3 - "$work" "$gg" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
w,g=map(Path,sys.argv[1:]); cm=w/'source/cmake/poly_mmq_iq_signs.cmake'; s=cm.read_text()
for name in ('mmq.cuh','mmq-load-tiles.cuh'):
    rel=Path('ggml/src/ggml-cuda')/name; old=sha256((g/rel).read_bytes()).hexdigest()
    assert s.count(old)==1; s=s.replace(old,sha256((w/'llama'/rel).read_bytes()).hexdigest())
cm.write_text(s)
PY
cmake -S "$work/source" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1103 -DCMAKE_HIP_COMPILER="$rocm/llvm/bin/clang++" \
  -DCMAKE_PREFIX_PATH="$rocm" -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_GGML_DIR="$work/llama"
grep -q STRATA_POLY_MMQ_IQ_SIGNS=1 "$work/build/build.ninja"
cmake --build "$work/build" --target strata-poly -j3
```

For `prefix` only: stop after its generation, copy `kit/generated/engine.cpp` to
`source/src/poly/` and use the **unchanged** `gg` dependency. For [the W1 hot tier](../hot-tier.py),
use the built `whole` tree as its first argument. Run the GPU only under the goal's shared lock
and guard. See [measurements and limitations](../../2026-12-02-phoenix-native-uma.md).
