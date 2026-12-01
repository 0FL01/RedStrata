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
