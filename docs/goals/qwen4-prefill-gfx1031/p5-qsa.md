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

## Original model activation replay and serving

Four actual first-QSA-layer captures from a 17,409-ID prompt on gfx1031 confirm exact scores and
selection at **4,161/4,225/4,289/4,353** live blocks (T256): all **4,326,144** valid FP32 score
entries and all **1,024** selections match. Warp score **0.744–0.778 ms**, thread **0.264–0.265 ms**;
same TopK **0.220–0.232 ms**. Timed replay is separate from the prompt that captured the rows.

In a 32K native-service comparison, trace confirms the first threaded dispatch at 4,097 live blocks.
Last-512 selection dumps of QSA layer 0 (including warm append and image tool return) were byte exact.
The three output tapes (36/18/2 IDs), finish, prefix hits and native acceptance counts are identical.
The selection bucket dropped **1.312→0.844 s**; total PP **270.23→269.33 tok/s** and TTFT
**121.308→121.712 s** (both arms capture selections), so no 32K wall gain is claimed. Follow up without
capture overhead where QSA is a larger share, keeping the 512-row compute path. Evidence:
`run/prefill-qualification/{guard-32k-screen,screen/32k*}` and `run/prefill-p5-qsa/tape/`.

**TopK leaf after the scorer win.** On the same synthetic T256 receipt, all four stock TopK
dispatch settings give matching ID hashes. Lowering `STRATA_TOPK_REG_MIN_BLOCKS` helps at 4,097
live blocks only (**0.210→0.176 ms**); at 8,193 and larger it is already effectively the same path.
Disabling the wide TopK path costs **0.600→1.038 ms** at 32,769 and **0.840→2.308 ms** at 49,501
blocks; the old reference path is slower still. Keep the current thresholds. These are isolated
synthetic selector timings, not full-context engine tests. `run/prefill-p5-qsa/topk-*.log`.
