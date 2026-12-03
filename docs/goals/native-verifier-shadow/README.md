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

## Free-running Release check

Use the normal HIP Release target, **without** the patches above. In a private copy of the native worker config, set `exe` to the new `strata-poly` and append:

```text
--draft-model /path/to/dspark-Inkling-2-Mini-Q8_0-F16-head.gguf
--window 7 --draft-max 6 --lookup 0 --ram-experts-mib -1
```

Keep the configured dense Q8 growing context (200000), reserve (2048 MiB), prompt batch (2048), CPU threads (8), and live swaps (64). The matched experiment used `STRATA_INKLING_EXPERT_KV_MIB=5300` in both arms. Leave the production `STRATA_INKLING_DECODE=1`, `STRATA_INKLING_MIXED_W1=1`, `STRATA_INKLING_FIT_STAGE=1`, `STRATA_INKLING_DECODE_STAGE=1`, `STRATA_INKLING_COMPACT_SWA=1`, and the tested `STRATA_INKLING_COLD_SKIP=share=0.12,visits=0-47`. Toggle only `STRATA_INKLING_DSPARK_LEASE=1` for the lease. Do not copy a running service's credentials into receipts. The scripts use private expert profiles.

- Run `docs/goals/polaris-draft-kit/compare.py R prod NAME --config CFG` for the mixed short prompt set; add `--structured` on a fresh worker for the 20-record conversion.
- Run `grade_native.py CFG OUT 2k-logic-04 2k-py-05 devops-debug billing-repair` for full outcomes (no generated commands executed).
- Run `lease_session.py CFG OUT PREFIX_CSV MIXED_TAPE --case logic --restart-check` to round-trip the committed DSpark session after a partially accepted continuation across SWA wrap, then compare the same W1 continuation and its saved state under frozen placement. A different adaptive W1/Wn schedule can produce a different committed state even from the same input IDs.

Run all paths one at a time under `rdna2-rnd/scripts/run_guarded.py`. The leasing policy is not the same target as W1: verify your workload before enabling it in a serving config.
