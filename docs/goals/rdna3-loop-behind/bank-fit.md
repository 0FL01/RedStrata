# Prompt-fitted input banks for the pass-3 fold

This changes only the two substitute banks in cold `LB_FOLD=5` decode. Full
prefill, including the first predictor, still uses all native visits. After
visit 29 has published the pass-2 `depth_[2]`/`r_` pair and before the residual
restart, save a bounded slice of `(prelude, bank0, bank1)` from the same rows.
The first assistant or tool role opener bounds the slice even on tool returns;
keep at most the preceding 96 rows. No generated row, tool-result row, or
target answer is collected. Native prefill still reads the entire request.

- `LB_BANK_FIT=ridge`: normalize each prelude to unit L2, center the inputs
  and raw targets, and solve one dual ridge system with fixed λ=.05. Fit at
  the last prompt capture, then predict the two pass-2 messages from each
  current prelude. This is an approximate decode policy.
- `LB_BANK_FIT=mean`: use the corresponding raw prompt bank means, one upload
  per cold turn. This screens the intercept without a per-token fit solve or
  prelude readback. `LB_BANK_FIT=0` or unset is the original zero-bank fold;
  `LB_FOLD=7` with the fit unset is the existing raw-prelude control.

## Private build hook

Load the helpers next to `fold.inc` in the private build driver:

```python
from runpy import run_path
bank_fit = run_path(str(here / 'bank-fit.py'))
```

For the **cold fold** target only, apply `bank_fit['inkling_overlay'](text)`
after `fold.inc` insertion and other Inkling patches, and apply
`bank_fit['cold_overlay'](text)` after the cold protocol guards and reset
have been added to `main.cpp`, before writing or compiling each private
source. Relink as `cold-worker` to use the existing grade launch flags.
The standalone script also accepts `INKLING_WITH_FOLD.cu COLD_MAIN.cpp NEW_DIR`
and writes the two transformed sources there. Keep `bank-fit.inc` and
`bank-fit.hpp` beside the script. It checks all insertion anchors and does
not edit its inputs. This hook is incompatible with replay/drain, diagonal,
and speculative workers.

Run the same cold-worker fixture with `LB_FOLD=5` and fit unset, `mean`, and
`ridge` under the same frozen placement; add unmodified `LB_FOLD=0` and raw
prelude `LB_FOLD=7` controls. Check the first emitted ID/placement before
attributing later changes to the fit. Compare natural grades, caps, ordered
tool calls, task wall, first-token time and decode cadence. The first token
is the full-prefill predictor; `rows` in the fit receipt counts only fed
decode rows. On a common forced continuation, compare logits or picks before
comparing natural trajectories. A successful cold tool turn rebuilds the fit
from its own native prompt, without keeping any fit or state from the last GEN.

## Cost receipt

`LB bank-fit …` in stderr records the selected absolute range, capture block
count and wall time, fit time, live query readback time, CPU prediction and
bank upload time. Fenced copy timings include any already queued GPU work;
use end-to-end A/B for incremental wall cost. The maximum prompt transfers
are 2.53 MiB for ridge and 1.69 MiB for mean. Ridge adds 9 KiB D2H and 18 KiB
H2D for each fed decode row, with a stream fence after each direction. Both
copies are fenced before their host storage can be reused or freed. The
CPU buffers total about 2.62 MiB (ridge) or 1.74 MiB (mean) at 96 rows, plus
allocator overhead; there is no new GPU allocation. First-pass timings
should account for both prompt fit cost and these decode transfers.

CPU check: compile `bank-fit-test.cpp` with `c++ -std=c++20 -O3` and run the
result. It checks analytic ridge predictions, the mean control, request
reset, and assistant/tool cutoffs.
