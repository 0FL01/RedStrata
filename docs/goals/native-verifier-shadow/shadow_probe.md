# P2: CPU shadow-expert screen on Ablit49

## Decision

Do not build an all-cold shadow bank on the current GPU budget. The strongest quality control so far is target-derived **Q3_K gate/up with the original down matrix**. It is a candidate for substituting one weak, otherwise CPU-bound contribution from a small bank. It does not establish exact verifier parity, whole-model quality, or a GPU latency gain. A useful next comparison is preserving the current CPU join versus actually crossing it at the **same VRAM cap** while counting the lost original slots.

## Weights, fixture and numerical result

The named target has **13,689.00 MiB** of routed matrices; the GSQ-RCO-IQ3_S-Ablit49 donor has **9,780.75 MiB**. Both have 24 physical layers, 128 experts/layer, joined gate/up `[2304,2304,128]`, down `[1152,2304,128]`, SiTU betas 4/25, and top eight. All 24 donor down payload hashes match the target manifest; 22 sampled experts also compared equal on the actual original bytes. Down is IQ4_NL (17 layers) or Q5_1 (seven) in both files. Donor savings are in gate/up (IQ1_S, IQ2 variants and IQ3 variants); some router/backbone bytes differ too. A separate **unmodified** GSQ parent uses Q2_0 down in physical layers 0, 1, 3. It is a measured control, not the named Ablit49 donor.

`native-nvfp4.RBrq6D/dispatch-on` captured the target's real 2,048-row prefill input **after FFN norm** at physical layer 0. Recomputed sigmoid plus router bias reproduces all 2,048 ordered top-eight lists. For two complete routes (0-based capture rows 127 and 1537), recompute weights from the eight unbiased sigmoid scores and scale them to sum eight. For per-expert error use those 16 distinct routed experts, up to 10 inputs per expert that really picked it: **141** pairs. Six later-layer experts use **24** input-shape controls borrowing layer-0 inputs; they do not have true later-layer activations. Dot products use vendored ggml CPU block arithmetic and its quantized activations; SiTU follows `cpu_experts.cpp`. Apply the target's `ffn_gate_up_exps.scale` before SiTU, and bake it into target-derived Q3_K and Q2_0. There are no model logits in this replay.

Relative L2 error is `||trial − target||₂ / ||target||₂`, measured against the target's own CPU expert. The three pairs at right report the two complete routes individually. In the weakest-only column the other seven contributions are original; the actual CPU/GPU membership does not determine the selection in this diagnostic.

| Approximation | Full bank payload MiB | L0 expert output p50 / p90 | Later shape controls p50 / p90 | All eight changed | Weakest only |
|---|---:|---:|---:|---:|---:|
| Q3_K gate/up, exact down | 11,481.75 | 14.66 / 18.37% | 20.13 / 21.04% | 10.24 / 9.90% | **2.24 / 1.59%** |
| Named Ablit49 donor | 9,780.75 | 31.02 / 45.23% | 35.76 / 48.06% | 22.69 / 25.20% | 4.47 / 3.93% |
| Donor gate/up, original GSQ down | — | 47.61 / 59.45% | 38.10 / 58.54% | 34.42 / 43.43% | 6.69 / 5.00% |
| Q3_K gate/up, fitted Q2_0 down | 8,869.50 | 36.51 / 39.31% | 40.06 / 41.99% | 29.23 / 28.90% | 5.91 / 3.21% |
| Donor gate/up, fitted Q2_0 down | 7,168.50 | 44.94 / 54.94% | 50.20 / 57.46% | 36.23 / 37.04% | 6.94 / 4.58% |
| Fitted Q2_0 throughout | 6,561.00 | 49.55 / 54.53% | 57.29 / 59.17% | 42.06 / 43.97% | 8.34 / 4.46% |
| Keep 27 of 36 channel blocks | 10,266.75 | 46.22 / 58.80% | 49.06 / 52.71% | 41.35 / 38.53% | 6.57 / 3.76% |
| Keep 18 of 36 channel blocks | 6,844.50 | 68.97 / 78.25% | 67.88 / 74.21% | 69.26 / 64.48% | 9.78 / 5.66% |
| Drop weakest (7.06% / 6.14% router share) | — | — | — | — | 16.21 / 8.21% |

The fitted Q2_0 encoder tries both scale signs and estimates the FP16 scale for the native `{-1,0,1,2}` codes by least squares. Q2_0 down on its own, with identical gate/up, yields **34.09/35.64%** L0 output error. Q3_K gate/up alone was **12.18%/12.99%** median gate/up error; SiTU turned that into **15.39%** median activation error. Both findings favor spending bits on down instead of maximizing nominal shadow slots. These local errors are not quality thresholds; frozen serial trajectories at multiple lengths and actual 200,058-way logits are needed before a serving trial.

Channel pruning copies original gate/up rows and original 32-channel down blocks without any requantization. Rank each block by the sum of `||gate row||² × ||up row||² × ||down column||²` over its channels, independent of the activation fixture. At layer 0, keeping half costs exactly the same bytes as fitting Q2_0 everywhere, saves CPU work but makes a larger error. Keeping three quarters costs more bytes than the named donor and still loses on the real inputs. This rejects the tested static norm score; it is not a test of input-dependent pruning or trained low rank.

## Latency and possible reuse

One Ryzen 7 5700X physical core, pinned, low priority. Times are medians of nine calls per cell in one run, from activation quantization through gate/up, SiTU, down activation quantization and down result. Weight bytes already in process memory; evicted cases `clflush` the weight cache lines **before** timing. The W4 comparison processes four distinct inputs to the *same* expert; grouped reuses the address across rows and requires bit-identical output to four independent CPU calls. No CPU pool, GPU overlap, disk, H2D, weighted sum or full verifier included.

| Weight format | L0 expert 5: evicted W1 / W4 serial / W4 grouped (µs) | L11 expert 64: evicted W1 / W4 serial / W4 grouped (µs) |
|---|---:|---:|
| Target | 431 / 1,699 / 1,684 | 458 / 1,796 / 1,820 |
| Named donor | 478 / 1,867 / 1,893 | 654 / 2,543 / 2,538 |
| Q3_K gate/up, exact down | **330 / 1,289 / 1,260** | **355 / 1,391 / 1,410** |
| Fitted Q2_0 throughout | 1,115 / 4,466 / 4,501 | 1,123 / 4,464 / 4,495 |
| Keep 18 of 36 channel blocks | 217 / 874 / 876 | 243 / 924 / 922 |

Q3_K gate/up with exact down improved these evicted single-core calls by **22–23%**; the named donor and fitted Q2_0 were slower. Same-address grouping made no reliable CPU gain at width four. Historical [W1 route tapes](../../../rdna2-rnd/dflash2/reuse/README.md#evidence) put repeat payload ceilings around **6.5–15.1%** on CPU for W2/W4 in mixed 64K and **9.6–19.7%** on 64K code. The local prefill trace gives **11.08% / 24.46% / 39.43%** duplicated L0 expert picks within adjacent W2/W4/W8 windows, assuming perfect sharing. Those percentages quantify reads potentially shared; each input still needs both products, its SiTU and a down product. Across loop passes a single persistent slot serves all three visits to the physical layer. Store one representation per `(physical layer, expert)`; 11 other physical layers intervene before its next pass. At a hypothetical all-GPU eight picks per visit, even all-Q2 logical weight traffic across those 11 visits is ~188 MiB, beyond the card's 96 MiB Infinity Cache. This is a working-set calculation, not measured cross-pass cache reuse. It gives no reason to share expert outputs across visits.

Holding L0's observed 35 permanent slots fixed in the prefill capture, rank the remaining experts by frequency on rows 0–1023 and test on rows 1024–2047. There are **4,321 nonpermanent picks and 991 rows with ≥2**. A shadow set of 1/2/4/8/16 covers **238/365/491/780/1,227** of those picks, and takes **25/62/80/103/141** rows below two nonpermanent picks. Those nonpermanent experts can be staged or run on CPU in this prefill fixture: this is held-out placement coverage before evicting any hot slot, not a forecast of the decode join. The [cold-skip trace](../2026-11-28-cold-expert-skip.md#measurements-so-far-rx-6700-xt-gfx1031-ryzen-7-5700x-8-threads-rocm-713-ablit49-q8-kv) found 2.68–2.71 ms/token of remaining exposed CPU wait after skipping. A shadow replacing what production already skips has no CPU savings by itself.

A same-byte, serial-policy **simulation on those prefill routes** sold the eight least-used L0 originals based on the training half. Rebuying eight new originals reduced **3,344 → 3,253** remaining picks and **885 → 786** multi-miss rows after applying the production skip rule. Buying nine Q3_K shadow slots instead, and allowing one additional weak executed expert per originally multi-miss row, produced **3,613** remaining picks and **864** multi-miss rows, with **310** actual replacements. The 1/2/4/16-slot trades also lost to same-byte exact rebalancing on both counts. This comparison charges sold hot slots; it does not establish a decode result or refute a different admission signal.

## VRAM and next test

- The RX 6700 XT exposes **12,272 MiB** total. Read-only sysfs snapshots had **1,721–1,754 MiB** already used, leaving an estimated **8,470–8,503 MiB (8.27–8.30 GiB)** for the worker after the production 2,048 MiB reserve. Desktop and runtime load move this budget. The [worker census](../2026-11-28-unified-vram-arena.md#where-the-12-gib-goes) measured 1,142.69 MiB dense weights, 3.66 MiB recurrent, 85 MiB SWA, 1,033 MiB old scratch and 628 MiB old stage, before growing global KV and expert mappings. The [near-cap experiment](../../../rdna2-rnd/dflash2/venture-v2/README.md#full-history-compact-kv) mapped **3,320 MiB** of global dense Q8 at 199,069 rows; the newer scratch/stage saved well under 1 GiB. Even the full 6,561 MiB Q2 shadow plus 1,143 MiB dense and 3,320 MiB global requires **11,024 MiB** before exact hot weights, SWA, stage or runtime. At the archived short-context 5,460 MiB combined expert+KV budget, even full Q2 bodies alone exceed the arena cap.
- At fixed placement budget, a **128 MiB** Q3_K+exact-down shadow tier buys **32–35** raw slots at 3.60–3.92 MiB each, but gives up about **26–31** target slots (four sizes in the census), before allocation grain and descriptors. Treat it as a precision substitution experiment. Borrowing stage bytes is not free: the lease already does work, and staging/packing must reclaim or fence views across prefill, KV growth and restore. For simulations charge both directions and use actual sizes/maps. In a separate remaining-budget comparison, describe any spare bytes explicitly rather than calling it same placement.
- **Next concrete experiment:** capture W1 activation, route weights, actual resident mask, physical visit and CPU/GPU completion markers on short mixed and one restored 64K suffix. Fit a small, static Q3_K gate/up + exact-down bank to **prior** high-exposed-cost co-misses, and replay later windows under one 128 MiB cap in two controls: all original vs traded originals plus shadow. On the RX 6700 XT time the complete GU→SiTU→down W1/W4 leaf with original HIP Q8_1 and the real repeated experts; Q3_K has native MMVQ, but there is no measured fast shadow dispatch here. Start engine tests with one shadowed, currently **executed** weak cold expert per multi-miss visit, keeping CPU fallback for unserved/important rows; compare against the production skip rule and a same-map trace. Count offloads that actually shorten the join after extra original misses and compare full teacher-forced logits, greedy IDs and held-out task timing before considering a rollout. No replay if same-cap holdout cannot buy back the extra misses. Full donor weights are just a measured design comparison.

## Reproduce (CPU only)

From the repo root, with the existing Release CPU archives in `build-poly-hip/ggml/src/`. The command does not load HIP. The sample reads only 22 expert slices from the GGUFs, one activation capture, plus their small headers and manifests; it writes no model copy.

```bash
umask 077
D=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
R=$D/shadow-dec03/repeat
M=$HOME/.lmstudio/models/unsloth/Inkling-2-Mini
P=$M/Tideglass-OrcaRouter-Inkling-2-Mini
T=$P-UD-IQ4_XS-Ablit49.gguf
L=$P-GSQ-RCO-IQ3_S-Ablit49.gguf
G=$M/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
A=$D/native-nvfp4.RBrq6D/dispatch-on
H=docs/goals/native-verifier-shadow
mkdir "$R"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 taskset -c 6 \
  python -B "$H/shadow_probe.py" "$T" "$L" "$G" "$A" "$R" > "$R/inventory.json"
nice -n 19 taskset -c 6 g++ -O3 -march=znver3 -std=c++20 -ffp-contract=off -Wall -Wextra \
  -Iinclude -Ithird_party/llama.cpp/ggml/include "$H/shadow_probe.cpp" \
  build-poly-hip/ggml/src/libggml-cpu.a build-poly-hip/ggml/src/libggml-base.a \
  -fopenmp -pthread -ldl -o "$R/shadow_probe"
/usr/bin/time -v env OMP_NUM_THREADS=1 nice -n 19 ionice -c3 taskset -c 6 \
  "$R/shadow_probe" "$T" "$L" "$G" "$A/activation.bin" "$R/plan.tsv" \
  > "$R/result.csv" 2> "$R/cpu-receipt.txt"
```

CSV tags: `error,layer,expert,capture_row,arm,bytes,gate,up,situ,out`; `route,capture_row,arm,weakest_share,all_eight_error,weakest_only_error,skip_error`; `latency,layer,expert,arm,evicted,width,serial_us,grouped_us`; `pack,layer,expert,q2_gu_plus_down_ms,q3_gu_ms`. Fractions are rounded to seven decimal places. Q3_K gate/up packing is about **41.5 ms/expert** on this core (offline; no dequantization or I/O in the Q3 timer), and Q2_0 packing about **150 ms/expert**. Do not recode on every miss; even a 35-expert bank needs ~1.45 core-seconds of Q3_K conversion alone. The verified replay used **10.12 s wall**, one low-priority core, peak RSS **58.4 MiB**.

Inputs: target `0b71de415cbed971e9648c5dff3958bbf0e484ef2a8a7b60dc0ec3eddf3f6c1a`, donor `bdc1ea3f2dea0617dcfc16bee4722c9811123778ce80fd8ad597b0e35a096068` (manifest identities, not rehashed full files). Captured activation `cfdb56584b4582cb56903f6481ff884f230c77d603c5036a758e801b6be8f77c`, route IDs `222c001dd4fdefafe62591398f5d6a66a74c76b517110d273b651dcdae30ad72` (checked). Raw receipts are under `$D/shadow-dec03/verified/`.
