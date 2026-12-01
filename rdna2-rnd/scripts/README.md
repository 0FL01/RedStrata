# Recovery-aware AMD GPU guard

All RDNA2/RDNA3 benchmark harnesses use the same policy, whether they import
`Guard` or invoke the CLI:

```sh
python3 rdna2-rnd/scripts/run_guarded.py --output NEW_PRIVATE_DIR -- COMMAND
```

The old `--warn-amdgpu-faults` and `--accept-faults-before` options have been
removed. Historical reports may still show the original commands as receipts;
omit those options when repeating an experiment. Continue to serialize GPU
experiments with the existing shared GPU lock. Keep graphs enabled.

The guard selects the single AMD DRM GPU, or the PCI device explicitly selected
with `POLYSTRATA_GPU_BDF` when there is more than one. It reads kernel and user
journals using current-boot cursors and samples the selected card's free VRAM.
The existing 1536 MiB safety floor is unchanged.

- Historical user memory faults, same-device/ring successful recoveries and
  mode resets within a completed suspend/resume require a fresh HIP health probe.
- Unmatched, unresolved or failed resets and kernel-context faults block admission.
- During admission and the probe, new faults block admission. During a run,
  isolated user memory diagnostics warn; fresh timeout, reset, hang, OOM,
  suspend, desktop GPU failure, missing journal samples, or low VRAM stop the run.
- A successful probe allocates GPU buffers, transfers data, launches a kernel,
  synchronizes, copies the output back and verifies 65,536 results. It is bounded
  by a 30-second execution timeout; compilation is bounded by 60 seconds.
  This is a small correctness check, not exhaustive GPU/VRAM validation.
- The probe uses the repository ROCm wheel SDK or the installed hipcc. Set
  `POLYSTRATA_HIPCC` to select another compatible HIP compiler if needed.
  Compiled probe and console deduplication state are cached in the private
  runtime directory when available; no cached health result bypasses a fresh probe.

Each run retains `guard.json` (policy, boot ID, device, probe status and cursors),
`incidents.json` (historical recovery evidence), `warnings.json`, the incremental
kernel and desktop journal receipts, VRAM samples and `stop-reasons.json`.
The historical summary is announced once for a given boot/device/incident set.
Missing recovery evidence, journal errors or a failed probe do not silently
become warnings. If the GPU cannot be certified, investigate rather than suppress
the diagnostics.

Offline regression tests:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s rdna2-rnd/scripts -p 'test_run_guarded.py'
```
