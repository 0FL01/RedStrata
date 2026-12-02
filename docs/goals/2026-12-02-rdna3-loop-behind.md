# Inkling native loop-behind on Phoenix

Status: active. Start: `bdaccdb8`, 2026-12-02. [Request](rdna3-loop-behind/request.md).

## Contract and initial plan

Work on the first unresolved experimental question; change direction on evidence. Record negatives as well as wins. 30 tok/s is a research landmark, not a release gate.

| Outcome | Acceptance / evidence | State |
|---|---|---|
| P1, recurrent computation | Real GSQ-RCO-IQ3_S on gfx1103; early coda on pass 1/2 vs stock, distinguish immediate logits from causal history, routing and effects on graded tasks/time. | in progress |
| P2/P3, deferred depth | Price W2/W3 on observed routes; test causal fill, drain, when a completed KV becomes visible, and whether separate K and V substitutions actually preserve useful predictions. Independent KV first; a skip alone is not a pipeline. | pending |
| P4/P5, execution and selection | Reprofile the working pipeline, choose shared weight/grouped expert or adaptive execution experiments from costs and quality. | pending |
| Release and handoff | Guarded, same-day E2E and greedy ID comparison; qualify a winning configuration before deploying it on phoenix-nxm. Commit and push reproducible evidence, ledger and qualified implementation; identify the final ELF, quality, cumulative speed and outstanding bottlenecks. | pending |

Envelope: private diagnostics, Inkling HIP paths/benchmark harness and existing Phoenix service. No Qwen, no default change based only on a leaf timing, no shared production caches for an altered model. Keep raw logits, snapshots and build products under the profiling host's private run root. At most two general agents, with independent review. GPU work uses the common guard, shared lock and restores the service.

Initial route: (1) compare three native readouts on identical token, position, convolution and prior KV; (2) compare forced and free continuations with independent histories; (3) use the measured routing multiplicities and readout quality to choose between a diagonal runner, historical K/V crossover or exact verification; (4) reprofile and qualify on real tasks before changing the service. This is the initial plan, not a claim that the parallel schedule is exact.

## Starting checkpoint

Phoenix runs the `48b48d298a16-gfx1103` worker. The previous [exact width tests](rdna3-exact-engine/experiments.md) measured consecutive verifier tokens, not different passes. The [LoopCD prototype](2026-11-29-native-adaptive-loopcd.md) measured an independent one-pass reference on RDNA2. Neither establishes early-coda quality or diagonal route overlap on Phoenix. First falsifier: do the first and second pass, with the *full* coda, recover the full model's greedy decision on the same history?

## P1 — what the next token actually used

Phoenix run root `~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-loop-behind`. Gfx1103/TheRock 7.13/private Release using `rdna3-swa-hot/public-end-clean-01/build` objects, **not** the installed worker. Dense Q8_0, fixed 2048 context, batch 256, CPU share/swaps 0, reserve 3474 MiB, W1, no draft, 2896 resident + 176 GPU-mapped experts in the natural pilot. This is short-context inference. Every GPU run is guarded.

The paired driver cuts at logical 18/30 **before** bank publication and residual restart. Coda reads the whole current residual/depth stack. No controller is bypassed inside a pass. It restores all convolution taps before each arm, makes only current-position KV writes and commits the canonical arm last. For the three short no-wrap prompts, `history-02` matched every FP32 depth-3 logit, all 140 IDs, and the complete final native state + live global KV bytes against a separately linked stock implementation with **no** shadow or rollback. The natural stock GEN also matched the initial 48/48/44 IDs. This does not qualify SWA wrap, resumable sessions, or changed policies.

| low-effort fixture | rows | top-1 matches on stock history, pass 1 / 2 | mean entropy 1 / 2 / 3 (nats) | KL(full ∥ early) 1 / 2 | top-1 matches on own forced history 1 / 2 |
|---|---:|---:|---:|---:|---:|
| shelf inclusion/exclusion | 48 | 38 / 38 | .631 / .459 / .182 | .750 / .553 | 34 / 34 |
| Python integer ceiling expression | 48 | 37 / 33 | .781 / .663 / .139 | .585 / .857 | 37 / 32 |
| linked C++ debug, first tool request | 44 | 42 / 38 | .108 / .204 / .034 | .105 / .405 | 33 / 32 |

`paired-01` recorded logits/route trace; `history-02` repeated with the native prompt-final predictor, then fed each fixed-depth model the stock IDs. Giving pass 1 its own history changed the actual pick vs its stock-history readout on **10/7/9** rows; pass 2 on **8/11/7**. The prelude and completed core passes cannot read the coda: on identical tokens the shortened graph changes the coda's historical KV/conv, not its weights. These two arms do not separate the three history components. Confidence is a candidate for *verification*: on stock history, p ≥ .9 covered 78/140 pass-1 rows, all agreeing, and 79/140 pass-2 rows, 77 agreeing. The tool syntax is unusually predictable. This is neither a held-out threshold nor permission to commit shallow picks as exact.

`grades-01`, untraced natural greedy (192 tokens per turn, NOT a full-budget suite): stock solved **3/3** in **4.62/11.25/12.61 s**, with 68/192/166 generated and 60/171/74 reasoning IDs; actual tool sequence `test.log → batch.cc`, then the correct condition. Both fixed-depth alternatives capped on the first turn on **all three**, no correct completion and no dispatched tool. The shelf request's generation loop alone took 3392.5 ms/68 stock, 7268.4 ms/192 depth 2, 4837.4 ms/192 depth 1. Faster wrong streams are not task speedups. First greedy difference on canonical history (zero-based): depth 1 **5/5/2**, depth 2 **3/3/2**. Do not deploy plain truncation.

**Next decision:** full native prompt (including its first readout), then a true oldest-first decode wavefront. Test independent history as the negative control: a deferred pass with private KV and no return path to today's coda is dead to the readout. Compare shared K only, V only and both with the same per-visit conv state. Price mixed-pass MoE only against its *own* sequential LB policy. A cold queue drops pending rows at EOS; keeping a prefix would require drain or checkpointing pending banks and their epochs.

### Reproduction

Copy the scripts in `rdna3-loop-behind/` to `$run/src` on Phoenix, source `../rdna3-780m/paths.sh`, set `PYTHONPATH` to the release `source` tree and run from `$run`:

```bash
python src/build.py ../rdna3-swa-hot/public-end-clean-01/build build
"$py" src/tasks.py render inputs
bash src/run.sh history bash -ec '
  mkdir "$out"/{stock,paired,own1,own2}
  LB_SINGLE=3 LB_STATE=1 build/stock-probe "$model" "$out/stock" 48 inputs/{0,1,2}.ids
  LB_STATE=1 build/paired "$model" "$out/paired" 48 inputs/{0,1,2}.ids
  for i in 0 1 2; do cmp "$out/stock/case$i.state" "$out/paired/case$i.state"; done
  for d in 1 2; do LB_SINGLE=$d LB_FORCE="$out/stock" build/paired "$model" "$out/own$d" 48 inputs/{0,1,2}.ids; done'
"$py" src/scores.py history/paired
bash src/run.sh grades bash -ec 'for d in 3 2 1; do "$py" src/tasks.py grade "$out/d$d" "$PWD/build/depth-worker" "$model" $d; done'
```
