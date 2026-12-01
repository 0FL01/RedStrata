# Radeon 780M DFlash2 verifier witness

This adapter is a private HIP diagnostic build of the real W1/K1 sampler loop. It reuses the repository's
existing `rdna2-rnd/dflash2/divergence` captures; it is not the draft engine to deploy. It admits the scratch
gfx110x and raw Q5_K combination and restricts DVT1 captures to two absolute positions. Raw tapes stay local.

On `phoenix-nxm`, use the TheRock 7.13 environment and the same gfx1103 Release CMake setup as Phase 2.
Let `$run` be the separate host run `~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-dflash2-followup`.
Copy Phase 2 code `04bd7658` into `$run/source`; never apply an overlay to a working or production source
tree. Run the snippet from a checkout containing this README and its scripts.

```sh
d="$PWD/docs/goals/rdna3-dflash2"
python3 -B "$d/make-live-probe.py" "$run/source" "$run/overlay"
cp -a "$run/overlay/." "$run/source/"
# Configure $run/gfx1103 against $run/source if it does not exist.
cmake --build "$run/gfx1103" --target strata-poly -j 8
bash "$d/run-probe.sh" run1
DIV_KEEP_RDNA3_Q6=1 bash "$d/run-probe.sh" q6-w1-tree
DIV_KEEP_RDNA3_Q6=1 DIV_KEEP_Q80_SEGMENTS=1 bash "$d/run-probe.sh" q6-q80-w1-tree
python3 "$d/compare-probe.py" "$run/source" "$run/q6-q80-w1-tree"
```

The run script intentionally stops and restores the local `strata` service around GPU work. It uses the
Phase 2 pinned 4096-ID prompt, Q4_K-mixed draft, identical placement and the previously checked eight-token
continuation. `compare-probe.py` requires NumPy, verifies that the analyzed input and placement match and
prints only error statistics. Tops at the first two outputs are equal in the source logs. Do not compare
traced rates, and don't infer correctness from the forced output IDs.

## Batched arithmetic and grouped slots

From the diagnostic build above, with the original `src/kernels/cuda/{native_mmvq,iq_kernels}.cu` still
untouched, extract `pilot-p5/src/kernels/cuda/iq_kernels.cu` from the Phase 2 host evidence archive. Then:

```sh
tar --zstd -xOf "$run/../rdna3-phase2/evidence.tar.zst" \
  pilot-p5/src/kernels/cuda/iq_kernels.cu > "$run/iq-kernels-phase2-pilot.cu"
python3 -B "$d/make-speed-pilot.py" "$run/source" "$run/overlay" \
  "$run/iq-kernels-phase2-pilot.cu" "$run/speed-overlay"
cp -a "$run/speed-overlay/." "$run/source/"
cmake --build "$run/gfx1103" --target strata-poly -j 8
DIV_KEEP_RDNA3_Q6=1 DIV_KEEP_Q80_SEGMENTS=1 DIV_Q80_BATCH=1 \
  bash "$d/run-probe.sh" batched-q6-q80-exact
python3 "$d/compare-probe.py" "$run/source" "$run/batched-q6-q80-exact"
```

`STRATA_PILOT_IQ_GROUPS=1` enables the ragged grouping arm. It is not needed to compare the attention
arithmetic. The perf runs do not set `DIV_TAPE`; they use real draft proposals rather than the forced IDs.

After the speed build, reproduce the real-weight Q8_0 leaf using the same TheRock environment and serialized
GPU access (`$rocm` is the SDK root and `$model` the target GSQ-RCO-IQ3_S GGUF):

```sh
cd "$run/gfx1103"
c="$rocm/llvm/bin/clang++"
"$c" --offload-arch=gfx1103 -std=c++20 -O3 -I"$run/source/include" -x hip \
  -c "$d/q80-check.hip" -o q80-check.o
"$c" --offload-arch=gfx1103 --hip-link q80-check.o libstrata_kernels.a libstrata_core.a -latomic -o q80-check
./q80-check "$model"
```

`make-round-timing.py "$run/overlay/src/poly/main.cpp" "$run/source/src/poly/main.cpp"` adds the diagnostic
`DIV_ROUND_TIME=1` receipt after rebuilding the private binary. It reports separately the synchronous draft
proposal, target verified window, and state commit. Do not enable this logger in throughput comparisons.
