# P5: learn the inputs to the native coda

This substitutes the two **current** pre-coda vectors after pass 1:
`depth_[2]` (first core block) and `r_` (second core block). The teacher
is the same pair on the same tokens immediately after pass 3. Native
embedding and prelude vectors remain on the stack. The cold worker runs
full native prompt prefill and first prediction, then in W1 decode goes
from pass 1 through the learned transform to ordinary visits 42–47. There
is no deferred pass or speculative/exact target claim. Pass-1 and coda
histories advance on the generated path; the skipped histories in visits
18–41 are never read during decode or exposed through a cache/session.

## Build, extract, fit

Copy `readout-*` beside `run.sh` in the private Phoenix work directory.
`readout-build.py` reuses the already built gfx1103 Ninja objects and compile
commands; it builds `readout-extract` and `cold-worker` without a `build.py`
change. With `r` set to the private `polystrata-runs` root, from the
`rdna3-loop-behind` working directory:

```bash
umask 077
source "$r/rdna3-780m/paths.sh"
release=$r/rdna3-swa-hot/public-end-clean-01
ids=$r/redstrata-recon/prompt-4096.ids
"$py" -B src/readout-build.py "$release/build" readout-bin-01
bash src/run.sh readout-capture-01 bash -ec '
  exec ./readout-bin-01/readout-extract "$model" "$1" "$out/teacher.f32" 1
' capture "$ids"
"$py" -B src/readout-fit.py readout-capture-01/teacher.f32 "$ids" "$model" readout-fit-01
sha256sum readout-bin-01/{readout-extract,cold-worker} > readout-fit-01/elf.sha256
```

Use the historical tape only, never prompts or sampled outputs from the
graded fixtures. The extractor runs full native visits, with no LM head or
sampling; it captures both vectors at entry to visit **18** before the
restart, and at entry to visit **42** before the coda. The last argument
`1` visits one known input at a time for the closest match to decode
arithmetic. `256` is a quicker screen with batched teacher arithmetic;
its results are separate. A 4,096/8,192-ID capture is 144/288 MiB, plus a
48-byte header. An alternate historical 8K tape is
`$r/rdna3-exact-engine/prompt-8192.ids`; check provenance before choosing
it. Captures/weights stay private. Neither input tape is a suite or an
independent distribution test.

## Model, diagnostics, and controls

Train on the first 75% of rows minus a 128-row gap; score on the last
25%. The trainer first estimates per-channel affine maps, with slope
regularization toward identity, then fits their joint residual with a
64/128/256-feature fixed signed sketch of both pass-1 vectors (128 and
ridge λ=.10 by default). Sketch centering/scaling are folded into the
weights and intercept. A separate bounded scale for each **output** block
matches teacher RMS on training rows only. BLAS is capped at four CPU
threads. The same signed accumulation order is used for the HIP sketch;
the HIP output kernel uses fused multiply-add, so NumPy diagnostics are
not a byte-parity oracle. Ridge adds two ordered kernels, reads ~2.32 MiB
of parameters at rank 128, and has no per-token host transfers. Parameters
are checked and uploaded once on first use; include that charge in TTFT.

`fit.json` reports held-out MSE against identity, affine, calibrated and
uncalibrated ridge, and ridge replacing just one block. It records per-block
MSE, RMS ratio, mean row cosine, sample ranges, hyperparameters, gains and
the input/capture/parameter/trainer SHA-256s. The capture header binds the
ordered numeric ID tape to the model's file size and FNV-1a of its first and
last 64 KiB. Fit validates both; the worker rejects a different sampled
model, bad format, bad shape, wrong size or nonfinite parameters. The
sampled fingerprint is an applicability check rather than a full GGUF
hash. Record the runtime/teacher ELF and, if available, the pinned GGUF
SHA-256 outside timing. The fit is specific to the Phoenix Inkling model,
logical visits, precision and tested source profile.

After freezing the learned parameters, run the same guarded cold fixtures,
placement and generation limits in each arm. The existing
`tasks.py grade OUT ./readout-bin-01/cold-worker "$model" 3` adds
`--prompt-cache 0` by executable name. Start a fresh worker per arm:

| Policy | Environment |
|---|---|
| Full native depth | `RO_MODE=stock`; unset `RO_PARAMS` and `RO_BLOCKS` |
| P1→coda, unmodified | `RO_MODE=identity`; unset params and mask |
| Diagonal affine only | `RO_MODE=affine RO_PARAMS=/private/path/params.bin` |
| Sketch + affine both blocks | `RO_MODE=ridge RO_PARAMS=/private/path/params.bin RO_BLOCKS=3` |
| Sketch + affine, one block | same, `RO_BLOCKS=1` for `depth_[2]`, `2` for `r_` |

Require matching `READOUT placement` and the same first greedy predictor on
the same input before attributing differences to the experiment. Report
natural stops/caps, ordered tool actions and grades, wall to grade, TTFT
and decode cadence. Keep the 7-task screen and any holdout tasks separate
from fitting; no model selection on their outputs. Lower hidden MSE is a
screening result, not a quality guarantee: the teacher's coda history was
native, whereas the runtime coda accumulates its own approximate history.

The probe requires frozen single-card gfx1103, W1, dense Q8 KV,
`--kv-whole`, no drafts/lookup, no CPU prefetch or cold-skip, and text only.
It resets on every `GEN`, rejects alternate cache/session commands and
does not export state. Nothing here changes the regular worker.
