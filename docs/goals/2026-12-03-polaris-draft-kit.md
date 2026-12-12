# Polaris Draft Kit on RX 6700 XT

Status: complete for this investigation. **Retained:** a separate [seeded, structured-output worker](polaris-draft-kit/README.md#run-a-local-lab-server) on the RX 6700 XT. At 5900 MiB, from a freshly loaded worker, the same correct 323 output IDs took **5.87–5.97 s vs 7.33 s** on production. Two natural chat conversions also won in both request orders. **Not retained as a general backend:** mixed greedy, ordinary sampled text and long-context review still favour installed PolyStrata. No production config or weight change.

Rates below measure decode after the first ID unless stated otherwise. The reference is the installed HIP worker, not a rebuild of `main`; the speculation control is the same Vulkan target/cache without the kit. Both learned exits and backend sampling were enabled in the full kit. Free generations and task outcomes are separate from synthetic verifier ceilings.

## Working hypothesis map

1. Establish the three rates with short identical prompts, separate temperature 0 and 1. Save generated IDs, elapsed decode time, cache settings and tool outcomes. The donor's 36.5 → 55.3 is **not** a baseline on this host: different quant, CPU, GPU and placement.
2. Cost per emitted token = elapsed round time / committed tokens. Separate the reduced Markov projection (24K core + dynamic families), exit's avoided verification rows and sampled acceptance. Do not equate proposed or accepted tokens with rate. At T=1, test the sampler's assumptions, not seed-by-seed identity.
3. If verifier/cold misses dominate, inspect CPU/GPU split, spare-cache fills, hit rate and CPU threads before porting the drafter. If launch/sync dominates, compare repeated weight reads and multi-row kernels. Change one variable under the same memory budget. [Earlier DSpark findings](ledger/speculation.md#h-dspark-shortlist--a-cheap-head-does-not-repair-verifier-or-proposal-quality) are not full-kit results.
4. Repeat a promising setting in reverse order with code, JSON, tool calls, reasoning and longer prompts. Integrate and reprofile only a confirmed improvement; keep deployed config and weights intact during screening.

Private build, inputs and receipts: `~/.cache/opencode-tmp/opencode/polystrata-runs/polaris-20261203/`. Separate Vulkan donor build (the measured hot-spare path); native PolyStrata stays HIP. The installed service was inactive at entry. GPU experiments serial, via `rdna2-rnd/scripts/run_guarded.py`.

## First live comparison

RX 6700 XT / Ryzen 7 5700X, same unmodified Ablit49 IQ4_XS, same production-template prompt IDs and seed 42. PolyStrata used `strata-poly-dacc440e`, production args/env, private expert profile copy, 200K capacity, Q8 KV and its normal 12% cold-skip policy. Both Polaris arms used F16 KV, 4K capacity, six CPU threads, 4600 MiB hot spare, v5 predictor + start, mmap, `--no-op-offload`, and backend sampling; only the kit arm loaded the drafter. Thus plain → kit measures speculation on this fork; production → kit compares different service policies, not identical arithmetic. No standalone DSpark run. Short token-capped trajectories, one leg each, after first ID, via pipe / localhost SSE. Prompt tokens: 35/31/101/43/26. `effort=none` does not force the model to skip thinking.

| Request | Production tok/s | Polaris plain | Polaris kit | Kit accepted/proposed | Kit p90 gap, ms |
|---|---:|---:|---:|---:|---:|
| Python merge, 96 IDs | 39.69 | 20.19 | 22.72 | 56/76 | 102.8 |
| JSON colours, 64 | 44.35 | 20.34 | 32.51 | 42/51 | 109.3 |
| `lookup(37)`, 53 | 43.51 | 18.91 | 29.83 | 38/44 | 132.8 |
| Probability, high effort, 128 | 45.99 | 22.79 | 34.71 | 83/120 | 90.3 |
| Stable sort, temp 1, 96 | 39.72 | 21.60 | 25.24 | 49/86 | 98.1 |

Temps otherwise zero. Plain and kit matched every greedy ID for JSON, tool and reasoning; first differed on code at output **6** (1-based). All three produced the same 53-ID tool call. Production vs kit first differed at 27 (code), 62 (JSON), 43 (reasoning). Token-capped thinking is not a passed task grade. Sampled comparison is not a parity test. Receipts `prod-a`, `plain-c`, `kit-c`: each `*.json` contains input, output IDs, text and timings.

Replayed with the repository runner in reverse order, kit → plain → production. Four greedy requests, **337 post-first-ID steps** per arm: production **43.37 / 48.45**, Polaris plain **20.90 / 20.17**, full kit **29.25 / 30.90 ID/s** (first / repeat). Each value is total steps divided by total gap time, not an average of prompt rates. On repeat, all greedy IDs matched each donor arm's first run. Production's own live-placement A/A first differed at 80, 63 and 51 on code, JSON and reasoning respectively; the tool call matched. The direction of both speed comparisons did not reverse.

**Why it wins against plain and loses to production:** the kit committed 2.67 tokens/verification pass on average across 160 passes. A pass cost 93.60 ms, of which 86.05 ms was `process`, 4.24 draft, 2.05 sync, 0.93 head, 0.01 rollback (host spans). Even a free draft wouldn't close the measured gap. The target's own compute span grew from 60.21 ms for two rows to 97.54 ms for five or more. Hot-spare hit rate for ubatches ≤32 was 78.67%; swaps averaged 12.04 MiB/input token and cache updates 0.154 ms/input token. The next comparison changes the verifier's placement and split scheduling, not its dictionary.

**What failed to fit:** at `-b 512 -ub 512` with op offload, the guard stopped kit startup at 1101 MiB free (4800 MiB cache). Reducing the cache to 3100 alone still stopped at 1130 MiB: the target had reserved a 7101.61 MiB compute buffer. `--no-op-offload` brought that buffer to 201.66 MiB and the kit ran with 4600 MiB cache, minimum sampled free 3239 MiB. No guard relaxation. These are capacity stops, not evidence of a fresh GPU fault.

## Binary and kit

`R=~/.cache/opencode-tmp/opencode/polystrata-runs/polaris-20261203`. `R/polaris` is `Lanilen/llama.cpp` at `943f1de7d73fa5b165ed24d6e2c6f3d9591ea406`. This tip makes the cache-release settle heuristic opt-in; it isn't a new drafter. Build on this host:

```sh
cmake -S "$R/polaris" -B "$R/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_WEBUI=OFF
cmake --build "$R/build" --target llama-server -j8
```

`$R/build/bin/llama-server`, SHA-256 `74ef7c2e06e242b51994105f60eea06ec4de71f7d32ae49929a067c3995f55f5` (keep the shared libraries next to it). Six kit files passed the published `SHA256SUMS` at HF revision `24624387fc5c8944dd6293d4cf929c390831efb7`. The local old-format 402 MB draft was not used. Mainline `dspark-Inkling-2-Mini-Q8_0.gguf` SHA-256 `3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0`.

The live log confirms 24,576 fixed rows + 2,048 individual slots + 32 blocks of 256 family slots, 80.4 MiB on Vulkan0. Output and Markov W2 rows are copied into slot space; target verification is full-vocabulary. The 1,024 families split into 1,223 loadable units. Each exit loaded 300 trees / 33 features, threshold 0.5. At temp 1 the log explicitly selected sampled drafts and rejection sampling. The deployed config, weights and production binary were not modified.

Relevant donor history: `c52c9eaf` introduced the drafting dictionary and greedy exit; `ce098958` selected sampled drafting with backend sampling and a sampled stop. `9849dc44` gave small verification batches a larger dense-attention-bias cap than large prefills. `4f723bc`, documented at `943f1de7`, made the hot-spare release wait's settle heuristic opt-in. The author's 4070 Ti numbers used UD-Q4_K_XL, F16 KV and an 8000 MiB hot spare on a minimal desktop; they weren't measured on Ablit49 or against the installed HIP worker.

## Verifier experiments

- 5650 MiB cache, 6 threads, K≤4: code / reasoning / sampled **26.32 / 39.19 / 30.94**. Same prompts and every output ID with the donor's graphics queue, transfer queue, 2000 µs spin wait and 100M FLOPs/submit: **29.03 / 42.72 / 32.51**. Eight threads with scheduler counters: **29.78 / 41.64 / 31.65**, no general win. These are short screens, not a deployment comparison. Turning on a switch bundle doesn't identify which switch earned the gain.
- At 8 threads, a group of 22 verifier graphs averaged 48.78 ms across 146 splits (48 overlapped); Vulkan input preparation **22.71**, Vulkan compute submission **13.94**, CPU compute **10.97** ms. A separate instrumented 8-graph group (`sync-detail`) traced **27.67 ms** to 94 destination-reuse synchronizations, only **0.054 ms** to synchronous payload copies. The destination fence waits for earlier GPU work: deleting it is neither a 27 ms saving nor safe. The CPU's NVFP4 missed weights were read at about **34 GB/s** according to ggml op accounting.
- Prototype Vulkan ID-NVFP4 shader: word loads, nibble arithmetic and direct UE4M3 conversion instead of two shared tables. Reproduced the unmodified SPIR-V before substituting three variants. CPU prototype: two rows share AVX2 weight unpack; **10,960** FP32 words matched in the CPU check. Both preserved the two greedy sequences on the queue screen. GPU shader **27.61 / 37.82 / 30.60**, CPU pair **30.26 / 39.06 / 30.13**, combined **20.89 / 28.18 / 21.83**. Singles did not reliably close the service gap. Live paired timings vary; do not infer an additive cost or a kernel-only slowdown from them.
- Static VRAM pin of all experts in core layers 6, 7, 12, 13 (12 visits), reducing the hot spare to 3450 MiB: **19.84 / 32.14 / 20.83**. Separate GPU-visible system-memory experiment (Vulkan storage buffers in non-device-local host-cached memory) used the same 5550 MiB hot spare in all three legs: those four layers in GTT **20.09 / 23.50 / 18.97**; all 12 non-core layers in GTT **19.15 / 24.80 / 22.23**; no GTT override **28.95 / 43.80 / 28.32**. GTT held 2187 / 6824 MiB respectively. Hit rates of 86.9 / 92.5% count only the *remaining* cached layers; they aren't whole-model hit rates. Moving a whole layer's experts away from the CPU doesn't make its PCIe reads free.

### Check the answer as well as the stream

`*-final1`: natural stops with higher caps on Python and probability; explicit assistant text prefix for non-tool effort-none answers. Production / plain / kit on completed Python: **36.43 / 20.21 / 27.63** tok/s. All used `heapq.merge` and kept duplicates; both Vulkan paths added Markdown fences. All three produced the requested tool call. Kit completed the high-effort probability answer (`3/5`) in **7.36 s**, versus production still generating explanation at its 512-ID cap in **11.24 s**. This shorter correct trajectory is not faster per ID. The 64-ID JSON cap truncated both production and kit; plain finished with empty arrays. On a 2,861-ID GGUF reader review, production / plain / kit decode **41.18 / 20.66 / 26.77**, TTFT **3.64 / 49.28 / 47.47 s**. The batch/placement workaround for decoding isn't a production prefill replacement.

### Sampled exit qualification

Both published 2,000-row exit fixtures passed. This checks the trees, **not** rejection sampling correctness. In donor `common/speculative.cpp::read_block`, `row[0]` (the drawn ID) affects the keep/stop decision, but the verifier receives the original `q`, not its distribution conditioned on keeping the token. E.g. if `p=q=(2/3,1/3)` and the exit keeps A only, the emitted probability of A is `2/3+(1/3)(2/3)=8/9`, not `2/3`. The real sampled model can cross its 0.5 threshold when only the token-kind features change. This counterexample is not an estimate of bias on our five prompts.

`exit-opt`: use `row[2]` (top candidate after the graph sorts the logits) **only for the exit features**. For positions that survive the exit, the verifier receives the original draw and `q`; the number of proposals changes. This removes that one draw-dependent decision, not a proof of end-to-end equivalence. Stable sort, 192 IDs, T=1: donor **25.00** tok/s, 98/181; modified **27.16**, 95/164. Different sample paths, one pair. No production rollout on that basis.

### Can we remove the CPU splits altogether?

`static5000` / `static6200`: bind one Vulkan sparse storage buffer per original expert tensor. Whole 64 KiB pages go to VRAM for experts ranked by the existing production profile; the rest go to host-cached non-device-local memory. Same weights, GPU executes both classes; no helper threads computing experts, predictor or live swaps. This is not memory compression. The target prefill/generation reserve reported **2 splits instead of 146**. First attempt left the v5 predictor enabled with no eligible cache groups: a CPU SIGSEGV in `llama_moe_predictor::predict`, no GPU fault. The experiment removed the inapplicable dynamic cache and predictor from that arm entirely.

| Actual hot / cold expert MiB | Code | Reasoning | Sampled | Min free VRAM MiB |
|---|---:|---:|---:|---:|
| 4997 / 8693 | 22.42 | 21.94 | 19.02 | 3165 |
| 6201 / 7490 | 25.90 | 24.93 | 21.66 | 1988 |

ID/s; every generated ID matched between these two placements, including the fixed seed. On reasoning the target `process` span fell from 58.98 to 50.69 ms and the following sync from 70.57 to 62.77 ms. The two-split round still cost **116.83 ms** for 2.93 IDs. These data reject this static backing policy, not all forms of prefetch. With normal dynamic hot spare at 5550 MiB, disabling CPU/GPU overlap lost on all three cases (**22.82 / 35.26 / 23.56**). Pinning the CPU expert storage with `--load-mode none` and 128 MiB staging gave **28.37 / 43.15 / 28.65**, close to mmap **28.95 / 43.80 / 28.32**. Neither addresses the whole target round.

### Change how many rows the verifier pays for

Two held-out JSON requests, a five-record conversion and a three-colour palette, both completed and parsed on every arm. Exact same output IDs on the five-record conversion across production and the kit widths (see receipts `width*`). At 5550 MiB, corrected sampled exit, 6 threads and tuned queues:

| Decode ID/s | Production | K≤2 | K≤4 | K≤6 | K≤4, both exit thresholds 0.3 |
|---|---:|---:|---:|---:|---:|
| Python | 43.50 | 25.17 | 27.09 | 19.20 | 24.84 |
| Tool call | 44.43 | 25.25 | 37.44 | 25.30 | 35.42 |
| Stable sort, T=1 | 42.73 | 26.04 | 28.06 | 28.89 | 27.28 |
| Five records | 44.52 | 32.69 | 42.30 | 42.00 | 36.82 |
| Palette | 47.22 | 25.32 | 28.37 | 28.04 | 25.88 |

The closest case was the 83-ID record conversion. The full request took **2.49 s** in production vs **3.09 s** at K≤4. Don't select that arm based on the speed of a few accepted bursts.

### Two cuts to verifier synchronization

1. **CPU-result join.** Record the already-finished `ffn_moe_down_host` result into the Vulkan compute queue in ≤64 KiB `vkCmdUpdateBuffer` chunks, with transfer/compute barriers. Copying at record time decouples the CPU buffer lifetime. All other transfers keep their original synchronization. Target example: 40 equal-shaped graphs, 146 splits, **94 → 46 destination waits**, 48 updates; actual compute-splits span **45.82 → 39.32 ms**. At 5550 MiB, F16 KV, measured off→on (code/logic/sample) **29.06→33.09 / 45.08→48.97 / 28.63→31.99 ID/s**. Reverse-order uninstrumented confirmation, off→on **30.44→32.74 / 44.90→48.68 / 28.84→32.47**. Same IDs on the first paired run. This helps the Vulkan donor, not the native HIP worker.
2. **Immutable scales.** The host weight overrides put 128 per-expert FP32 scales alongside each corresponding host matrix. The device side of the hot-spare graph gathered those same values from fresh copies every visit. Mirror 20 immutable tensors once (**10,240 bytes**); retain the originals for the CPU path. On a five-row graph the remaining **46 → 2** destination waits no longer included 44 scale copies. Same-day 6000 MiB, Q8 KV, with the join already on, off→on code **33.72→36.40**, logic **48.43→51.06**, sampled **36.62→36.53**, five-record prompt **51.70→54.40**, palette **44.72→46.28**. All five ID streams matched. These are isolated donor comparisons: the 196-ID record trajectory was still writing when capped; do not compare it to the finished 83-ID conversion above.

**Released-prompt correctness trap.** Using `-b 1024 -ub 1024` with op offload restored shrank the large target reserve to 740 MiB and the 2861-ID review TTFT to **8.07 s**. But `LLAMA_OFFLOAD_PREFETCH=1 LLAMA_LOOP_EXPS_COPY_MIN=513` also runs slot prefetch on the initial released **101-ID** tool prompt, below the threshold for giving reused loop weights distinct aliases. It returned 64 copies of ID 0 (`!`), and the chat endpoint returned no tool call. Same failure forcing release at 32. Two independent fixes to this configuration: use aliases on *every* released pass (`LLAMA_LOOP_EXPS_COPY_MIN=1`), or turn off the slot prefetch. Held prompts with `--no-op-offload` never needed that workaround: both Q8 and F16 returned a parsed `lookup({"key":37})` plus valid `{"ok":true,"count":7}` on `/v1/chat/completions`. Do not count punctuation loops as decode performance.

### Would just moving the draft to HIP solve it?

Native target-only probe, no draft weights loaded; same Ablit49, code and logic input IDs, fixed 1214 physical expert slots, 5400 MiB arena. Feed the *same fixed W1 trajectory* in groups and record the actual target picks separately. Perfect proposals, keep every row, no draft time, no live swaps/cold-skip. Measured full-width ceiling (not a Kit rate):

| Target | Fixed W1 ID/s | W2 | W3 | W4 | W5 |
|---|---:|---:|---:|---:|---:|
| Code | 31.78 | 42.61 | 51.00 | 55.55 | 59.39 |
| Reasoning | 30.97 | 41.98 | 48.53 | 53.20 | 57.04 |

On code the W2–W4 actual argmaxes first differed from fixed W1 at ID **85**, W5 at **70**; on reasoning all four widths first differed at **51**. Forced emissions matching W1 do not repair that. W3 already cost **58.82 / 61.82 ms** per full group. A native port has to pay for all verified rows, including rejected ones, and establish live placement and arithmetic against its own W1. This is not evidence that installing the dictionary alone gets 59 ID/s. Private receipt `native-oracle/series-9_3phx26/summary.json`.

A cross-engine **estimate**, not a port: replay the measured Polaris `(width, kept)` counts against those native mean window costs. Code: 21/12/5/4 rounds of W2/3/4/5, 95 committed positions. Logic: 6/11/8/18 rounds, 126 positions. Even charging *zero* for proposals, this gives **39.78 / 40.06 ID/s**; adding the measured 3.49 / 3.54 ms donor draft spans gives **37.48 / 38.21**. This assumes unchanged acceptance, despite different target histories, and no placement repair. Do not start a drop-in HIP port on an assumption that all the measured W5 ceiling is realizable.

## Standalone build vs production

Fresh Release binaries, not overlays. Same four greedy prompts as the first screen, then the separate T=1 prompt. Series order A / B / B / A, new worker each time. A = installed production; B = patched Vulkan, 6000 MiB hot spare with v5 predictor, K≤4, Q8 KV. Receipts `standalone-prod1`, `standalone-lab1`, `standalone-lab2b`, `standalone-prod2`. An unused port probe hit TCP TIME_WAIT before the second B; that attempt never started an engine and isn't a throughput sample.

| Decode ID/s | Production A1 / A2 | Patched B1 / B2 |
|---|---:|---:|
| Four greedy, weighted by gap time | 49.00 / 48.70 | 43.68 / 45.29 |
| Code | 48.51 / 47.56 | 35.67 / 36.92 |
| JSON colours | 51.49 / 51.16 | 46.60 / 47.97 |
| `lookup` | 46.14 / 46.75 | 42.90 / 46.40 |
| Reasoning | 49.45 / 49.25 | 51.06 / 52.18 |
| Sample, T=1 | 49.01 / 49.67 | 36.86 / 36.53 |

Both B runs returned identical streams, all five cases. A1 vs B1 first differs at 27 / 62 / none / 51 / 26. The first three greedy differences for production's own A1/A2 are 61 / 62 / 51 on code/JSON/reasoning. A stream matching on `lookup` does not qualify every tool call. B1's per-request target processing spans were 47–80 ms/round vs 3–5 ms for drafting (rounded). On the instrumented five-row graph after both fence changes: 68.71 ms scheduler wall; CPU split compute **29.03 ms**, waiting for Vulkan inputs **23.44 ms**; Vulkan destination reuse **0.18 ms**. Another destination-fence optimization is not the next bottleneck.

**8K input / released cache.** Same saved 8192 input IDs, 128 generated, Q8 KV, 12K donor slot, 5300 MiB cache. On production: **8.16 s TTFT, 44.91 ID/s**. Giving aliases to all passes (`COPY_MIN=1`) fixes the corrupt prefills but breaks hot-spare lookup on the repeated layers at decode: its weight bindings are keyed by the original pointers. That arm produced 122 splits, **19.50 s / 13.10 ID/s**. The fourth [donor patch](polaris-draft-kit/0004-loop-weight-alias.patch) chooses aliases by whether the resizable hot spare actually serves that layer and batch, not by guessing a token threshold. With `POLARIS_PHASE_ALIAS=1`, **146 splits, 18.86 s / 26.16 ID/s**, not a production win. First difference between these two Vulkan trajectories at output 26; neither 128-ID excerpt review was a completed answer. Immediately after that prefill the 83-ID record conversion was exact on all three: **39.90 / 21.46 / 43.08 ID/s**, **2.84 / 5.95 / 3.37 s** to finish. Both donor configurations also returned the correct function arguments and JSON via real `/v1/chat/completions`. Receipts `depth-prod`, `depth-kit`, `phase-deep`.

**A workload where the kit does win.** Convert twenty supplied ID/colour pairs to an ordered array of two-field JSON objects. Greedy, explicit assistant text prefix, no grammar, 500-token ceiling, natural stop at **323 IDs**. All 20 objects and all 323 output IDs matched across the four runs below. In this series, each worker first handled code, a tool call, sampling and the shorter five-record conversion. Times include prompt processing; they exclude worker startup. Disabling the *expert predictor* does not remove any part of the Draft Kit; the cache still uses observed routes.

| Arm | Five records: ID/s / full s | Twenty records: ID/s / full s |
|---|---:|---:|
| Production | 45.08 / 2.47 | 52.56 / 6.79 |
| Patched, 6000 MiB, predictor | 48.24 / 2.72 | 67.79 / 6.34 |
| Patched, 6500 MiB, predictor | 49.13 / 2.66 | 70.09 / 6.02 |
| Patched, 6500 MiB, route history only | 58.44 / 2.16 | 80.14 / 5.02 |

In both 6500 MiB arms the long answer got **4.82 tokens/round**. With history only, mean target time fell **62.95 → 55.61 ms**, first ID **1.43 → 1.00 s**. But disabling the predictor *hurt* that same series' code/tool/sampled rates: **31.27 → 25.63 / 45.16 → 35.48 / 33.16 → 30.71**. Keep this as a separate structured workload, not a general policy. Receipts `outcome-{standard,high,history,prod}`.

Reordered, shorter sequence: fresh worker, five-record request **first**, twenty-record request **second**. Production → K≤4 → K≤6 → K≤7 (asked for 8, clamped to 7) → production. On the first request production won time-to-correct **2.59 / 2.64 s** vs **4.69 / 4.76 / 5.07 s**. On the second request production **54.08 / 54.31 ID/s, 6.62 / 6.61 s** vs **79.64 / 85.69 / 82.17 ID/s, 4.86 / 4.62 / 4.74 s**, respectively. Same prompt and all output IDs on every arm. K≤6 accepted **274/278**, committed 6.59 positions per 76.69 ms round; time between tokens was burstier (p90 **70.89** vs production **18.67 ms**). The 85.69 is not a cold-start or general-chat rate. Receipts `structured-{prod1,k4,k6,k8,prod2}`.

K≤5 landed between 4 and 6 (**83.25 ID/s, 4.72 s** on the long conversion). To see if an existing expert profile could remove the poor first-request latency, seed the donor cache at K≤6: first the installed native counts ranked descending, then the **donor's own** saved slot list from a separate five-record + palette session. First-request latency to the first token remained **3.16 / 3.15 s** vs **3.05 s** unseeded. Long conversion with native seed **86.66 ID/s / 4.66 s**, donor seed **88.24 / 4.48 s**, same 323 IDs. The latter is a single best, domain-warm result; the general launcher must not rely on these private lists. Donor `--moe-cache-hot` can read them; neither was written into the production profile.

A background full rebalance took **6.84 s** on the first five records instead of 4.76 s; on the following 20 it tied (4.62 s). Lowering / raising the upload budget from 10 to 2 / 24 MiB per token gave **4.76 / 4.70 s** for the long conversion; same IDs, no reason to adopt either. Cold, with no preceding requests, the checked-in runner gave **53.04 → 73.61 ID/s** (production → 6500 MiB structured kit) but **7.10 → 9.22 s** to the correct 323-ID answer: TTFT **1.03 → 4.84 s**. Do not equate steady-state decode with a win on the first request.

### Does this survive the normal chat API?

Yes **on the second request**, not reliably the first. Fresh workers, ordinary `/v1/chat/completions`, same JSON request on both servers: no continuation, grammar, stop injection or text cleanup. `reasoning_effort=none`, T=0, 1024-token cap; both engines still generated reasoning. Strictly grade every field and the order, require natural stop. Flip both worker and request order. The installed vision sidecar references a missing `Inkling-2-Mini-Q4_0.gguf`; disabled **only vision** in the private text test config rather than editing the production install. The private worker used the production target, engine, sampling settings and a private copy of the expert profile.

| Request position | Correct answer, wall s: production / structured K≤6 | First content, s: production / structured |
|---|---:|---:|
| 20 records first | 17.18 / 17.19 | 11.10 / 13.73 |
| Held-out 16 records second | 14.33 / 11.41 | 9.42 / 8.51 |
| Held-out first | 14.99 / 16.63 | 10.11 / 13.66 |
| 20 records second | 16.34 / 12.50 | 10.28 / 8.88 |

All eight requests validated. Visible content byte-identical across engines; on 20 records even the reasoning text matched (814 generated tokens on both). On the held-out list reasoning differed, 700 vs 699 generated. The API does not expose a production ID tape; the exact-ID comparison above is separate. Startup is excluded. Production served the first nonempty SSE text after 0.68–1.34 s and Polaris after 1.42–6.18 s. Use a persistent worker, not a process per conversion. Receipts `api-prod-a`, `api-polaris-c`, `api-polaris-d`, `api-prod-d`.

Morning desktop: **6500 MiB** cache hit the guard at **1307 MiB free** during chat, vs 1789 MiB minimum in the overnight direct run. Retried at **5900 MiB**, minimum 1753 and 1779 MiB on the two completed natural-API series; that is the structured launcher's default. Do not turn down the guard. The other profile (`lab`) retains the predictor and K≤4 at 6000 MiB. Both use a separate loopback server and leave production alone.

### Fix the first request rather than hiding it

The resize policy started the **132-token first prompt** with the expert banks released. With op offload disabled its large graph had 98 splits and could not use the GPU hot spare. For this short-input workload, keep the banks allocated and split the prompt into ubatches of at most 32 (the non-resizing donor's hot-spare limit). This lets the GPU use its resident experts **on the first ubatch**. Read the installed PolyStrata layer/expert/count file and rank the *physical* experts once at startup. No conversion of GGUF weights, changes to scores or learned predictor. Later swaps still use the donor's normal route history.

| First 20-record conversion; all 323 output IDs identical | TTFT, s | Decode ID/s | Time to correct, s |
|---|---:|---:|---:|
| Production HIP | 1.16 | 52.18 | 7.33 |
| 5900 MiB K≤6, original resize | 4.81 | 69.35 | 9.46 |
| Fixed banks, `-ub 32`, no seed | 4.03 | 75.03 | 8.33 |
| Fixed banks, `-ub 32`, native counts | 1.75 | 78.15 | **5.87** |
| Release + op offload + phase aliases | 3.36 | 52.82 | 9.45 |

With/without the seed the 49 verify rounds each yielded 6.59 positions. Target `process` **81.51 → 78.11 ms/round**; the bigger difference was prompt latency. The hot-spare small-ubatch hit rate for the two-request session rose **78.43 → 87.72%**, uploads fell **11,323 → 5,751 MiB**. The checked-in `--structured --seed-profile` repeat finished in **5.97 s**, 76.59 ID/s, TTFT 1.77 s. Receipts `cold-{resize,fixed,seed,release,prod}`, `direct-seed`. Times start at request submission on a loaded but not yet used worker.

**Same natural API, same two orders, seeded worker.** All four answers passed the strict JSON checks. Against the production rows above: twenty first **17.18 → 10.58 s**, held-out second **14.33 → 10.85 s**; held-out first **14.99 → 11.99 s**, twenty second **16.34 → 12.17 s**. First nonempty SSE text after 1.52–2.24 s. The first 20-record response emitted **611** tokens vs production's **814**, with identical visible JSON; that 6.60 s win is not a same-trajectory decode speedup. The other order used 814 on both arms. Loading the seeded worker to health took **3.95–4.01 s**, vs 2.01–2.26 s for production text-only. Receipts `api-seed-e/f`. This is a separate **opt-in** recipe for short structured requests, not a 200K server.

Could the seed replace production on mixed traffic? With fixed banks and **6300 MiB**, K≤4: four greedy requests **46.03 ID/s** with the v5 predictor, **42.67** without it, same-session production **48.29**. Sampled case **36.29 / 37.13 / 49.55** respectively. Tool and reasoning ID streams matched production for both candidates; first differing code and JSON IDs were 37 and 62. At K≤6 the extra cache also didn't consistently beat 5900 on the natural API: twenty first **12.20 s** (806 generated), held-out second **10.52 s** (700 generated); minimum 1789 MiB free. Retain the 5900 MiB opt-in rather than spending the extra desktop headroom. Receipts `wide-{mixed,history,pr}`, `api-seed-wide`.

The seeded worker still passed a real `lookup({"key":37})` plus the two-field JSON chat request after a **2861-token** file review. But that review's TTFT was **27.72 s** vs production **3.55 s**, and decode **30.59 vs 44.48 ID/s**. First different review ID at position 10; the 96-ID cap is not a completion grade. On the direct tool prompt TTFT was 1.71 vs 1.14 s; first different ID 16, same requested call. Do not select this short-input profile as a general code-review or interactive tool worker. Receipts `seeded-context-kit`, `seeded-context-prod`.

Pinning six CPU expert threads to physical cores 0–5 did not help. Before / pinned / after on the same K≤6 seeded worker: 20 records **74.16 / 70.87 / 75.36 ID/s**, reasoning **52.43 / 51.77 / 53.17**. All four output ID streams (also code and sampling) matched. Keep the system's thread placement.

At the installed sampling settings (T=1, top-p=1, top-k=0; seed 42), both services also returned exactly the required JSON to both natural chat requests. Twenty records first: production **11.45 s**, seeded worker **11.25 s**, 513 vs 594 generated IDs. Held-out second: **13.45 → 10.57 s**, 652 vs 623 IDs. One seed, different trajectories, **not** evidence of distributional equivalence or a reproducible 0.20 s first-request win. Receipts `api-temp1-prod`, `api-temp1-polaris`.

**Last width prototype, not shipped.** Start greedy requests at K≤4, widen after two fully accepted 4/4 rounds, narrow again if fewer than five are accepted. Use only past accepted prefixes. The path was live: 10 entries, 10 exits, 56 rounds actually verified more than four proposals. Same overlay fixed K6 vs adaptive: code **21.77 → 24.14 ID/s**, 20 records **71.26 → 74.45**, same IDs. The latter is inside the fixed K6 spread (74.16 and 75.36 in earlier controls). Reasoning **52.86 → 21.96**, first changed ID 80 compared with the earlier fixed control. Fixed K4 itself measured 12.20 then 49.65 on that case; the slow leg's target span increased sharply mid-answer, with no guard fault. The timing instability is not proof of a policy defect, but there is no repeatable advantage to justify another shipping switch. Sampled requests do not use this controller; do not credit it for differences in those samples. Receipts `adaptive-1/0`, `cap-four{,-repeat}`.

**Decision:** keep fixed K6 plus native-count seeding available for short, structured workloads, not as the production default. To reopen a general HIP port, first demonstrate a faster native target **on the actual mix of widths and accepted prefixes**, including live placement and rollback. For long input, first beat native TTFT at comparable decode and task outcome. Another dictionary or cap sweep without cheaper verification does not clear either bar. These are measured decisions on one gfx1031, not a global upper bound or an RDNA3 result. Standalone build and receipts retained; redundant overlay ELFs/objects and per-worker compiler caches removed. The run was deduplicated after benchmarks stopped.

### Replay

The [binary build and opt-in server recipes](polaris-draft-kit/README.md) include all four source patches. The actual host build is `$R/lab-build/bin/llama-server`, not the upstream control under `build/`. The private package `$R/polaris-gfx1031-lab.tar.zst` contains its exact ELFs, SONAME links, licenses and SHA-256 manifest, no weights or profiles. If extracting elsewhere on this host, set `LD_LIBRARY_PATH` to the extracted `bin` directory (build-tree RUNPATH is absolute). Extraction, every ELF hash, and relocated `ldd -r` were checked. Not a portable static Linux release.

From the engine checkout, with `$R` and the kit as above, production service inactive, run **one arm at a time**. Use fresh output names on a repeat. The [runner](polaris-draft-kit/compare.py) copies the expert profile, binds only to localhost, saves the actual input/output IDs and separates the first-token latency. It does not install a server.

```sh
for arm in prod plain kit; do
  python rdna2-rnd/scripts/run_guarded.py --output "$R/guard-example-$arm" -- \
    timeout --kill-after=12s 200s .venv/bin/python -B docs/goals/polaris-draft-kit/compare.py \
    "$R" "$arm" "example-$arm" || break
done
```

## Исходный запрос

Нужно провести R&D Polaris Draft Kit для Inkling-2-Mini, цель — выжать максимум decode t/s на нашем железе относительно текущего production PolyStrata.

Исходные материалы:
- https://huggingface.co/Lanilen/Inkling-2-Mini-Draft-Kit
- https://github.com/Lanilen/llama.cpp/tree/polaris
- https://github.com/Lanilen/llama.cpp/blob/polaris/docs/inkling2-mini.md

Веса:
`/home/stfu/.lmstudio/models/unsloth/Inkling-2-Mini/Tideglass-OrcaRouter-Inkling-2-Mini-UD-IQ4_XS-Ablit49.gguf`

Engine:
`/home/stfu/ai/agent-frameworks/PolyStrata`

Production config:
`~/.config/strata/inkling2-mini/strata-inkling-2-mini.json`

Железо: RX 6700 XT 12 GiB (gfx1031), Ryzen 7 5700X, 32 GiB RAM.

Автор Polaris Draft Kit получил на RTX 4070 Ti 12 GB с CPU-offload экспертов 36.5 → 55.3 t/s, нужно исследовать откуда берётся профит и попробовать выжать ещё больше на нашем железе.

**Действуем агрессивно, риски приняты. Минимум бюрократии, максимум эмпирического R&D.**

Изучи последние коммиты Polaris, Draft Kit, dynamic vocabulary, dictionary families, learned draft exit, sampled speculative decoding, Markov head, verifier и MoE hot-spare cache.

Используй до двух параллельных сабагентов @general на независимые векторы исследования и ревью.

Во время RECON уже пиши временные скрипты, микробенчмарки и прототипы. Не нужно сначала долго писать план, а потом начинать работу. Планирование происходит вместе с экспериментами.

Собери Polaris в отдельном каталоге, бери сразу Draft Kit со всеми его оптимизациями. Дефолтный DSpark отдельно не тестируем, он уже показал свою бесполезность на нашем железе. Если Draft Kit использует его веса как основу, используем их только в составе оптимизированного pipeline.

Сравниваем:
- Текущий production PolyStrata.
- Polaris без speculation.
- Polaris + Draft Kit.

Если что-то не запускается, несовместимо, не компилируется или работает медленно — выясняй почему, профилируй, прототипируй, чини. Несовместимость это вектор для исследования, а не причина закончить работу.

Начинай с коротких бенчмарков, после подтверждения профита углубляйся. Проверяй код, JSON, tool calls, reasoning, разные контексты и sampling.

Если профита нет, копай на низком уровне: draft latency, verification latency, acceptance, rollback, LM head, CPU/GPU synchronization, memory bandwidth, expert placement, kernel launches.

Нужны измерения, а не предположения. Если гипотеза не подтвердилась, выясняй почему и сразу пробуй следующую.

Если bottleneck в verifier, оптимизируй verifier. Если в LM head, работай с ним. Если мешает expert placement, исследуй его. Не ограничивай себя исходной реализацией Polaris, свободно комбинируй подходы.

По Парето выбирай самые перспективные векторы. Не обязательно переносить всю архитектуру Polaris в PolyStrata, если несколько её решений дают основной профит.

Разрешены агрессивные архитектурные изменения, экспериментальные kernels, изменения execution graph, memory layout, scheduling, speculative pipeline. Не бойся ломать экспериментальные сборки, но сохраняй возможность отката. Основные веса не перезаписывай.

Старый amdgpu gfxhub page fault в текущем boot игнорируй, это известная проблема ROCm, GPU использовать разрешено. Новые реальные сбои исследуй и устраняй. GPU-бенчмарки запускай последовательно.

Создай документ с целью в `docs/goals/`, скопируй туда мой запрос и карту гипотез. Помни что документ с целью это глина, её можно мять как угодно по ходу работ, в эту глину пиши удачи/неудачи, измерения и новые векторы. Не превращай документ в бюрократический отчёт.

Переходи от RECON к реализации цели. План работ это GPS навигатор, а не рельсы (глиномес).

Работай автономно длинными циклами:

профилирование -> гипотеза -> временный прототип/бенчмарк -> измерение -> анализ -> рефлексия -> следующий эксперимент.

Если профит воспроизводимо получен, интегрируй, проверь E2E, коммит и пуш в main. Далее это становится baseline для последующих правок (закрепляем результат и идём дальше).

После существенных изменений перепрофилируй бинарник, bottleneck может переместиться.

Не зацикливайся на одном направлении, не устраивай бесконечные проверки ради проверок. Не трать время на формальности, которые не помогают получить профит. Проверяй корректность на уровне, достаточном чтобы отличить реальное ускорение от деградации качества.

Цель не просто +10% или +25%, это промежуточные ориентиры. Цель — выжать максимум доступного перфоманса.

Продолжай исследование и реализацию пока остаются перспективные проверяемые гипотезы. В финале покажи измеренные результаты, неудачные подходы, оставшиеся ограничения и сборку бинарника.

Используй максимум двух сабагентов @general одновременно, в том числе для ревью.

Cleanup мусора после RECON и экспериментов.

Приступай.
