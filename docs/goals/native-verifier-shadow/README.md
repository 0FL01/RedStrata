# Rebuild the native lab only

These patches are for a private single-worker HIP build. Do not apply them to the production worker. No weights, expert count profiles, token tapes or saved sessions are checked in. The [goal](../2026-12-03-native-verifier-shadow.md) describes the actual results; [Polaris tape](POLARIS_TAPE.md) explains how to reproduce the inputs.

From the repo root, on this host (existing ROCm wheel SDK and vendored GGML):

```bash
set -e
ROOT=$PWD
H=$ROOT/docs/goals/native-verifier-shadow
RUN=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
R=$RUN/native-verifier-repeat
umask 077
mkdir "$R"
git archive 79b18012 CMakeLists.txt cmake src include tests third_party tools bench rdna2-rnd | tar -xf - -C "$R"
cp "$H/oracle.inc" "$R/src/poly/lab_oracle.inc"
for p in round-lease shadow-bank wide-lookup; do
    patch -d "$R" -p1 --fuzz=0 < "$H/$p.patch"
done
# Optional: add sign shadows and then paired NVFP4 gate/up (LAB_PAIR=1).
# cp "$H"/sign-{host,device}.inc "$R/src/poly/"
# patch -d "$R" -p1 --fuzz=0 < "$H/sign-bank.patch"
# patch -d "$R" -p1 --fuzz=0 < "$H/paired-gate.patch"
SDK=$ROOT/.venv/lib/python3.13/site-packages/_rocm_sdk_devel
LIB=$ROOT/.venv/lib/python3.13/site-packages/_rocm_sdk_libraries_gfx103X_all
cmake -S "$R" -B "$R/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1031 -DGPU_TARGETS=gfx1031 \
  -DCMAKE_HIP_COMPILER="$SDK/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$SDK" \
  -DCMAKE_HIP_FLAGS="--rocm-path=$SDK --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode" \
  -DCMAKE_PREFIX_PATH="$SDK;$LIB" -DSTRATA_GGML_DIR="$ROOT/third_party/llama.cpp"
cmake --build "$R/build" --target strata-poly -j5

T=$RUN/native-verifier-shadow-p3/diagnostic/k4-mixed/schedule.json
for arm in serial lease policy wide; do
    mode=$arm
    envs=()
    if [ "$arm" = wide ]; then mode=policy; envs=(LAB_SLOTS=1); fi
    python rdna2-rnd/scripts/run_guarded.py --output "$R/g-$arm" -- \
      timeout -k 8 130 env "${envs[@]}" python -B "$H/run_oracle.py" \
      "$R/build/strata-poly" "$T" code "$mode" "$R/$arm" --cap 5300
done
```

Copy the production configuration only if necessary; the oracle runner writes into a private directory and copies the original profile before any worker starts. `LAB_TRACE=1` is diagnostic (host rows by physical layer, visit and anchor position), not a timing arm. `LAB_DONOR` selects a read-only GGUF for gate/up shadow weights. `LAB_SIGN=1` uses both signed packs from the target; `LAB_SIGN=gu` keeps original down. Set `LAB_TIER_MIB` with these. The chosen cap is **reduced** by that bank's allocation. `LAB_SHARE` caps the normalized router share for a shadow. `LAB_FREE_COLD=1` intentionally drops every host contribution and is only a negative quality / rest-of-execution cost control.

For rollback, run `policy --freeze --save --logits` with `LAB_SLOTS=1`, first with the actual tape, then add `--poison-rejected` in a fresh output directory. Compare SHA-256 of both `committed.save` files and of both `committed.logits` files. This is a fixed-width, fixed-placement causality check; it does not compare the oracle to ordinary W1. `--prepend INPUT_CSV 989` with the code case takes the first partial W3 past the 1028-row SWA boundary (35 original prompt IDs).

`summarize_rounds.py` rejects padded or truncated oracle tapes for the full paid-cost table. It joins answer-level donor draft time, not measured HIP drafter time. Only `compare.py` without the oracle can measure free-running model outputs.
