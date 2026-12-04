# P5: exact long QSA scoring on Wave32

The deployed 198K baseline spent **5.0%** of its GPU phase timeline in QSA selection; this includes
score and TopK, not QSA attention. GCNStrata `2dcd45be` extends its existing exact thread scorer by
live-block count, not reserved capacity. That dispatch idea transfers; the gfx906 target does not.
RedStrata already has a four-lanes-per-query exact kernel for Wave32. On gfx103x its old public
`STRATA_SCORES_THREAD=1` gate never selects it.

## Synthetic geometry discriminator, RX 6700 XT

Call RedStrata's existing warp scorer and four-lanes-per-query kernel directly, then run the same TopK
on both. T=256, QSA indexer 4×128, pooling ratio 4, reserved 50,002 blocks, synthetic FP32 activations
and actual valid widths from `qsa_step_fill`. Compare live score bytes including the dead row, and
the valid selected cell IDs. This was not a model-quality or E2E run.

| Live blocks | Warp / threaded score ms | Common TopK ms | Identical score entries | Different TopK rows |
|---:|---:|---:|---:|---:|
| 4,097 | 0.735 / 0.264 | 0.207 | 1,040,640 | 0/256 |
| 8,193 | 1.488 / 0.506 | 0.223 | 2,089,216 | 0/256 |
| 16,385 | 2.972 / 0.867 | 0.384 | 4,186,368 | 0/256 |
| 32,769 | 5.943 / 1.577 | 0.601 | 8,380,672 | 0/256 |
| 49,501 | 9.001 / 2.400 | 0.874 | 12,664,064 | 0/256 |

Mean of two timings per mode; each timing eight repeated calls after warmup. `run/prefill-p5-qsa/micro.log`.
The next step is explicit RDNA2 opt-in using `STRATA_SCORES_THREAD=1` with **256 queries and ≥4,097
live blocks**, preserving the normal warp path below the measured extent and all other architectures'
behavior. Compare real selected cells and greedy IDs under the same retained weights/placement. Do not
turn on the FP32 tiled scoreboard's different reduction or change TopK in the same experiment.
