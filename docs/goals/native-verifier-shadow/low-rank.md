# P2: shared output bases and expert-private residuals

**Do not port the tested basis or clustering scheme.** On real held-out Ablit49 routes, the shared rank-128 basis plus rank-32 expert residual used 39.5% of the original down bytes but produced **88.0% median / 92.1% p90** relative expert-output error. At the same byte budget an independent rank-85 basis did slightly better (**87.4% / 91.7%**). Clustering did not close the gap, and a basis fit directly from weight covariance also had **89.3% median** error at that budget. This is one physical layer and one chronological prefill split, with the original gate/up and router held fixed.

## Alignment and controls

- `W_e` is the down matrix `[2304 residual, 1152 hidden]`. Compare experts only on their common residual-output coordinates. Each expert keeps its own hidden ordering, SiTU activation `h_e`, and coefficient matrix `U W_e` for an orthonormal row basis `U`. With a hidden permutation, permute both `W_e` columns and `h_e` identically; the expert output and `W_e W_eᵀ` are invariant. The first expert's actual held-out outputs after such a permutation differed by **4.12e-7 relative L2** in FP32. We neither compare raw down columns across experts nor match gate/up channels by channel number.
- Fit on outputs in the first 1,024 capture rows, choose the eight experts by route frequency in that half, and take at most 128 uniformly spaced routed inputs per expert. Test independently on the next 1,024 capture rows with at most 96 real routed inputs per expert. This leaves **1,024 train / 709 held-out expert uses**. Experts: 58, 83, 125, 46, 18, 74, 126, 105, all physical L0. Recomputed biased routing reproduced all 2,048 ordered top-eight lists. For the FP32 matrix control, dequantize actual GGUF values, apply the NVFP4 scale before SiTU, then use unmodified down. These are expert-function results; the engine's CPU/GPU Q8 rounding and sampled logits were not replayed.
- Fit output PCA to `router_share × y_e`, or use a rank-plus-16 randomized range of `Σ W_e W_eᵀ` followed by a projected eigensolve (no activation fit). Fit private residual modes in the complement of the shared space and retain private coefficients. Round both bases and coefficients through FP16, then run the factors on held-out `h_e`. Fit each independent control with comparable down payload bytes.
- The cluster criterion is pairwise cosine between the **training output covariance matrices** of the experts (Frobenius inner product). Their median similarity was **0.0090** (range **0.0023–0.0332**). The best balanced partition on this metric was `{58,18,74,126}` / `{83,125,46,105}`, found by enumerating the 35 two-way splits. It is not a token cluster or a raw-weight comparison.

## Measured byte/error tradeoff

The original down is **1,492,992 B/expert** (IQ4_NL); unchanged gate/up adds **2,985,984 B/expert** (NVFP4). Shared FP16 basis bytes are amortized over their actual eight- or four-expert group. Figures exclude alignment, indexes and scratch. Percent errors are `||trial−reference||₂ / ||reference||₂`. Weighted aggregate uses router shares squared in both numerator and denominator; it is aggregated over the individual contributions, not over the summed MoE output.

| FP16 factorization | Down B/expert | Whole expert bytes vs original | Train weighted error | Held-out weighted error | Held-out p50 / p90 |
|---|---:|---:|---:|---:|---:|
| Routed, one shared rank 64 | 184,320 | 70.8% | 50.0% | 84.0% | 95.1 / 97.4% |
| Routed, one shared rank 128 | 368,640 | 74.9% | 38.6% | 80.3% | 91.6 / 95.0% |
| Routed, two shared rank 128 + private rank 16 | 552,960 | 79.0% | 21.2% | 76.7% | 88.4 / 92.6% |
| Routed, one shared rank 128 + private rank 32 | 589,824 | 79.8% | 20.9% | 76.3% | 88.0 / 92.1% |
| Routed, independent rank 85 | 587,520 | 79.8% | 8.8% | 76.0% | 87.4 / 91.7% |
| Weights, one shared rank 128 + private rank 32 | 589,824 | 79.8% | 87.8% | 88.3% | 89.3 / 91.4% |
| Weights, one shared rank 256 | 737,280 | 83.1% | 87.1% | 87.6% | 88.6 / 90.4% |
| Routed, one shared rank 256 | 737,280 | 83.1% | 24.9% | 74.9% | 86.0 / 90.7% |
| Routed, independent rank 106 | 732,672 | 83.0% | 3.9% | 74.3% | 85.2 / 90.1% |

The fitted activation subspace mostly recovered training energy, and its held-out error returned close to omission. The weight-based fit did not just overfit a trajectory: it failed both halves. At a 20.2% whole-expert saving, the rank-128+32 design reduces down multiply-adds from 2.65 M to 0.55 M, but still needs both factor stages, original gate/up and mixed-batch integration. No latency or GPU gain is inferred. A revisit would need materially different evidence (e.g. broader prefill/decode calibration that moves held-out error, or a representation that keeps activation-dependent directions with a cheap admission signal), rather than another width sweep on this fixture.

## Reproduce

[`low-rank.py`](low-rank.py) uses one BLAS thread, the existing capture and read-only slices of a single GGUF. Only one expert's dequantized down matrix is held during the per-expert scoring pass. No model copy is written. On the 5700X this run took **2.52 s wall**, **2.15 s user**, **231.4 MiB peak RSS**, on one low-priority pinned core with the guard idle. Raw result `result-weights.json` and timing `cpu-receipt-weights.txt` are under `~/.cache/opencode-tmp/opencode/polystrata-runs/shadow-dec03/low-rank/`.

```bash
umask 077
D=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
R=$D/shadow-dec03/low-rank-repeat
A=$D/native-nvfp4.RBrq6D/dispatch-on
T=$HOME/.lmstudio/models/unsloth/Inkling-2-Mini/Tideglass-OrcaRouter-Inkling-2-Mini-UD-IQ4_XS-Ablit49.gguf
mkdir "$R"
nice -n 19 taskset -c 6 g++ -shared -Wl,--whole-archive build-poly-hip/ggml/src/libggml-base.a \
  -Wl,--no-whole-archive -lm -pthread -ldl -o "$R/libggml-shadow.so"
/usr/bin/time -v nice -n 19 ionice -c3 taskset -c 6 \
  python -B docs/goals/native-verifier-shadow/low-rank.py "$T" "$A" "$R/libggml-shadow.so" \
  > "$R/result-weights.json" 2> "$R/cpu-receipt-weights.txt"
```
