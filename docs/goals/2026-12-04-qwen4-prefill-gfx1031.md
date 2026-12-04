# Goal: Qwen4 UD-IQ3_S prefill on Phoenix RX 6700 XT

Status: complete

Source: [operator request](qwen4-prefill-gfx1031/request.md)

Last updated: 2026-12-04

## Objective

Improve actual Qwen4 prefill and time to a correct agent response on RX 6700 XT, then deploy the qualified
build to the existing Phoenix user service. The [bring-up](2026-12-04-qwen4-gfx1031.md) is closed in
`bc33e5d3`; the starting production binary is `6a5bbf49` with native W2 and 200,000 cells.

## Required outcomes

| Outcome | Acceptance and primary evidence | Status |
|---|---|---|
| R1: Reproduce and localize the original bottlenecks (source: P1–P5 and profiling request) | Profile actual routed shapes and real quantized weights, identify which dispatch and fallback ran, and use GPU microbenchmarks to justify or reject P1–P5 hypotheses in measured order. | Verified in the five linked hypothesis reports and the 198K candidate reprofile. |
| R2: Integrate only reproducible improvements (source: GPS loop, integration request and later 64K test limit) | Initial guarded cold/warm/tool comparison at 4K/32K/64K/128K/198K, then use 64K for subsequent end-to-end trials. Compare same-settings greedy IDs, correct task, memory and timing. Commit and push accepted changes to RedStrata `main`, reprofile the new baseline, and record failed trials and limits. | Verified for this round. Exact NextN/QSA integrated; private expert pair result recorded, not promoted. |
| R3: Deploy the final qualified build (source: final rollout request) | Existing Phoenix `strata.service` stays local and authenticated on port 8080, runs original weights with 200,000 cells, Q8_0/direct SSD PLE, native W2 and original projector at default `high`. Verify end to end including a real image with accepted native drafts, and preserve rollback. | Verified for deployed `96e246b9`. |

Complete the outcomes with the smallest measurable experiment that changes the next decision. Keep this plan
as a map of hypotheses; stop a direction when the measured cost or correctness falsifies it. Never silently
substitute a different model, output, or engine to show a gain. Only end the goal when its outcomes are resolved
or there is a proven blocker with a minimal unlock.

## Boundaries

- Original split UD-IQ3_S, embedded `blk.40`, original `mmproj-F16`, no requant/replacement. Use true Q8_0 K/V,
  SSD direct Engram with bounded caching, native W2 and vision. No standalone external language engine.
- Phoenix only: RX 6700 XT gfx1031 Wave32, Ryzen 5700X, 32 GB RAM, working desktop HIP. Other ROCm agent's
  RX 780M host, files, users' dirty checkout and processes are out of scope. Use our separate worktree and
  build/run paths. Keep Flash-Next default behavior. GPU runs use `rdna2-rnd/scripts/run_guarded.py`; maintain
  and restart the validated service around mutually exclusive maintenance runs. `general` reviews independently,
  at most two concurrently.
- Envelope: native prompt expert, dense and QSA kernel dispatch, prefill scheduling/KV and draft append,
  their actual loaders and residency consumers, minimal reproductions and validation. No new backend, weight
  transformation or dependency/toolchain migration. Raw profiles/probes stay outside source, findings go to the ledger.

## Hypothesis map (reroute on evidence)

1. **P1: mixed-quant native MMQ.** Trace `src/prefill/{prefill.cpp,moe_mmq.cu}` from `fits()` and plan admission
   to launched products. The real types are 8× (IQ3_XXS/IQ3_S), 16× (IQ3_S/IQ4_XS), 16× (IQ4_XS/Q4_K).
   A/B the runtime `STRATA_MMQ_KQ=1` gate at fixed placement. Capture expert multiplicities and actual grouped
   launches, then replay representative hot and staged gate/up and down shapes in kernel benchmarks. Test tile
   costs, registers, LDS, occupancy and ISA; use donor direct resident pointers and role views only if they fit.
2. **P2: dense RDNA2.** Screen `STRATA_DENSE_MMQ`, `STRATA_RDNA2_SGEMM`, `STRATA_HIP_PROMPT_F16` and
   `tools/hip/tune_rocblas.cpp` on real HC/GDN shapes. Separate native MMQ, dequant/GEMM, FP32 and FP16 costs
   and accumulation differences. Require a reproducible engine gain and compare output IDs.
3. **P3: scheduling and memory.** Measure chunk size from 512, expert multiplicities, ring depth, copying/compute
   overlap, reuse and resident-direct execution. Price removing duplicated CPU/GPU weights against stalls and
   residency hit rates before spending any reclaimed memory.
4. **P4: cached prompt draft ingestion.** Compare grouped writes to serial NextN append using the same residual
   and ID tape; audit the parked `run/chunk-append-fp16-unqualified.patch`. Preserve Q8_0 codes/scales,
   pools/tail, position and pending target residual, including vision and chunk boundaries.
5. **P5: long QSA.** Reprofile once the larger costs move. Try GCN's exact long scorer, tiled FP32 or TopK
   only at measured shapes that justify it; require same selection and greedy IDs on gfx1031.

## Results

- **P1 result:** [localized speed/ID trade-off](qwen4-prefill-gfx1031/p1-mmq.md). The 4K ABBA changed
  median PP 258.65→392.53 with 36/36 IDs; 32K PP rose 262.88→385.74 but differs at ID index 12.
  Captured all 40 layer routes and ran real-weight micros; layer 17 first differs after the first changed
  layer, 16, even with scratch carve held fixed. Keep the production flag off.
- **P2 result:** [dense screen](qwen4-prefill-gfx1031/p2-dense.md): none of the blanket dense flags preserved
  greedy IDs at 4K. The rocBLAS FP16-out tuner found HC-specific headroom but has a different output contract.
- **P4 result:** [draft ingest](qwen4-prefill-gfx1031/p4-nextn.md) removes row fences and eight D2D copies
  per staged cell. Exact live state, v2 SAVE/RESTORE, text and vision; repeatable callback savings at 4K,
  where E2E timing overlaps. The draft callback dropped 7.166→5.630 s in one 32K pair before copy packing.
- **P3 result:** [expert staging](qwen4-prefill-gfx1031/p3-staging.md) rejects 8→16 pending credits. A 1,024
  chunk hit 373.57 PP tok/s with matching 4K IDs in a single arm; the RAM complement reduces pinned bytes
  but raised startup and peak RSS. Both need separate evidence before use at production sizes.
- **32K:** [P5](qwen4-prefill-gfx1031/p5-qsa.md) is exact on captured FP32 scores, selected cells and
  three service tapes; selection falls 1.312→0.844 s, wall is flat. Packed P4 callback improves
  6.755→5.802 s with exact service tapes, also flat cold wall. The 1,024-row path reaches 367.40 PP
  but differs first at cold output index 12, so leave it off for exact rollout.
- **64K:** packed P4 + threaded P5 at fixed T512, no capture overhead: **265.49→268.64 PP tok/s** with
  correct and exact cold/warm/tool output and unchanged acceptance/reuse. The callback and selection
  gained; the warm legs and decode were slower in this pair. Do not infer a warm or decode win.
- **Follow-up screens:** FP32-out expert pairs preserve all 16 first-chunk fallback hashes and all 4K
  IDs with overlapping 4K wall ranges. One [64K pair](qwen4-prefill-gfx1031/p1-mmq.md#fp32-out-fallback-pairs-no-weight-or-activation-requantization)
  goes **269.21→281.58 PP**, exact 36/18/2 IDs, but is not repeated and stays private. The native HC
  norm/cast fusion changes a full-model greedy tape; the same-scratch dequant merger is exact but slower.
  Faster FP32-out solution indices and grouped KV/index writers remain leaf results.
- **128K:** reverse-order packed NextN + exact QSA reaches **256.67→268.15 PP tok/s**; cold first ID
  **510.727→488.860 s**, exact 64/18/2 output IDs across cold/warm/tool and unchanged draft counts.
  The warm append is slightly faster and the short vision tool answer is slightly slower, with no
  stable warm trend across contexts. See the [matched-context report](qwen4-prefill-gfx1031/qualification.md).
- **198K and production:** cold PP **255.42→269.11** and first ID **775.250→735.826 s**. Exact
  35/18/2 IDs, reuse and native draft counters through EOS; no guard stop. The verified build
  `96e246b9` is deployed with the two exact flags and original 200,000-cell settings.
- **Run boundary:** the operator asked for **64K** follow-up prompts and then to close the round.
  The service keeps **200,000 cells**. No further runs in this round.
- **Inputs:** [shipped profile](qwen4-gfx1031/intake.md#q8_0-and-direct-ssd-baseline), 131,072 IDs at 200,000
  capacity: 251.64 PP tok/s, 27.4% gate/up, 8.4% down, 12.9% dequant, 10.0% GDN, 8.7% HC read,
  5.6% QSA projections, 5.2% wait copy, 28.15 s draft callback. Near-cap 198,028 IDs: 252.6 PP, 48.2%
  expert GEMM/dequant combined, 5.0% QSA select, 42.47 s callback. These are not optimization results.
- **Donors fetched by SSH:** Strata `781d7d55`, GCNStrata `aa2da68d`, MI50 `185c1440`. The [initial RECON](qwen4-gfx1031/recon.md)
  already covers the earlier MI50 ledger and relevant negative results. Re-read only the relevant technique
  and new evidence for P1 before porting it.

## Completion

Exact NextN and QSA are in `96e246b9` on RedStrata `main` and active on Phoenix. Post-benchmark the
authenticated `/props` showed 200,000 cells, and the running engine holds the original PLE shard via
`O_DIRECT` (`0o140000`) without a map. Guarded service smoke, benchmark artifacts, and rollback are
listed in [qualification](qwen4-prefill-gfx1031/qualification.md). No private trial code or benchmark
artifacts are in source. Remaining performance leads are not production claims. Close as requested.
