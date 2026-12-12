# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## Qwen4 · RX 6700 XT · intake

### H-qwen4-artifact — matching the trunk geometry does not qualify the model

- **Verdict:** accepted as an intake constraint, no inference claim.
- **Conditions:** Original split Unsloth Qwen4-35B-A3B UD-IQ3_S and `mmproj-F16.gguf`, RedStrata `25666319`, gfx1031 HIP build and read-only headers.
- **Result:** `q4_lite` matches the 40-layer trunk. Stock `gguf_geometry_test --real` refused the real file at `compress_ratios[40]=4`: that entry is a full-attention MTP tail, not periodic trunk GDN. Trunk router is F32, indexer BF16, PLE has 128-wide IQ4_NL rows solely in shard 2. A real tokenizer piece (`anjutnya`) changes from three IDs to ID 155791 with the native `qwen4` whole-piece rule.
- **Why:** the native tail needs its own sparse QSA state, consuming-token alignment, per-stream norm and original head; the Flash-Next MTP pack does not have those contracts. A synthetic geometry pass or a converted sidecar run cannot prove native W2.
- **Revisit:** use the unchanged shards, RedStrata W1 and forced replay for the first W2; instrument real PP/TG before reopening MI50's rejected staging, CPU refinement or placement work. No external runtime or comparison is in scope.
- **Evidence:** [real intake and checkpoint](../2026-12-04-qwen4-gfx1031.md#current-state), [donor qualifications and native state contract](../qwen4-gfx1031/recon.md).

### H-qwen4-ple-io — real 128-wide shard, isolated 4K gather

- **Verdict:** both paths return the same rows; no inference default selected.
- **Conditions:** Phoenix Ryzen 5700X, original 10.73 GiB IQ4_NL shard, fixed 4,096 source-code IDs, 32,768 Direct row slots, unlocked mmap, D-M-M-D, no cache flush.
- **Result:** Direct 219–303 ms on new handles, 38–41 ms on immediate repeats. mmap 101–374 ms on new handles, 54–56 ms on repeats. No major faults; 31–33K minor faults on mmap's opening passes. All output rows bit-identical.
- **Revisit:** do not call the opening passes cold; measure E2E and page pressure with live expert residency and real prompts before picking an I/O mode. No full-table pinning.
- **Evidence:** [conditions and artifact names](../qwen4-gfx1031/intake.md#isolated-ple-gather).

### H-qwen4-target-w2 — resident table alone does not give a serial oracle

- **Verdict:** default mixed placement failed the short forced-reject ID check; stronger placement control passed it. Native MTP not active.
- **Conditions:** gfx1031, original UD-IQ3_S trunk, 4,096 context capacity, short arithmetic prompt, 3,455 filled slots, greedy, adaptive swaps off.
- **Result:** default PCIe share 0.55: forced accept matched W1, corrupt replay first differed at output index 14. With `--pcie-frac 0` and `STRATA_IQ_MT_MIN=1`, W1, W2 accept (9/9) and W2 reject (0/17) gave identical 18 IDs through EOS. The joint change does not isolate a single cause.
- **Revisit:** use the controlled path for native W2 bring-up; require live target/draft state at a rejected QSA pool completion, not just the short IDs. Reopen mixed misses once the fixed-placement state check passes.
- **Evidence:** [forced accept/reject check](../qwen4-gfx1031/intake.md#target-only-w2-acceptreject-check).

### H-qwen4-native-w2 — native Q4_K draft pays at decode, not yet at cold TTFT

- **Verdict:** first fixed-placement 4K runtime witness, single short answer. Neither default promotion nor serving parity.
- **Conditions:** gfx1031, same original shards, 4,096 input IDs and 25 greedy outputs, 8,192 capacity, 3,455 filled slots, no adaptive swaps, no PCIe offload, `STRATA_IQ_MT_MIN=1`.
- **Result:** W2 held 11/12 drafts, all 25 IDs matched both W1 arms. W1 with native draft state→W2: 36.65→45.47 TG tok/s; target-only 37.05. Target-only→W2 TTFT 14.32→15.03 s. W2 draft prefill callback cost 884 ms; weights + state occupied 486.30 MiB, proposal ~2.14 ms/call.
- **32K follow-up:** both arms keep draft state and emit 36 identical IDs; W1→W2 38.03→44.40 TG tok/s, 270.05→269.90 PP tok/s, 16/18 accepted at W2. W2's 6.94 s draft prefill cost and ~50.6% expert GEMM/dequant timeline outweigh short-context QSA selection (1.1%) as prefill targets.
- **Revisit:** establish live-state and serving parity; then measure batched draft append and the expert GEMM/dequant path at 4K/32K. Do not extrapolate 11/12 acceptance or cold TTFT to agent workloads.
- **Evidence:** [first native W2 runtime](../qwen4-gfx1031/intake.md#native-nextn-w2-first-runtime).

### H-qwen4-q8-ssd — current qualification requires Q8_0 KV and bounded SSD engram reads

- **Boundary:** the operator requires Q8_0 for both trunk/draft K/V and disk reads from the original engram shard, without loading the complete table into RAM. Prior FP16/mmap timings remain historical only.
- **Starting point:** inherited `--kv int8` uses 64 codes per FP16 scale. It is not the 32-code Q8_0 layout. Use the existing direct reader and measure its bounded cache/SSD traffic rather than adding another in-memory table.
- **4K result:** Q8_0 writers match scalar and each other; real W1/W2 all 36 IDs match. With 32,768-row engram cache W2 saw 44,377 direct reads (184.9 MB), 21.3% hits, 279 ms blocked, while draft prompt callback was 879 ms. Price both paths in the same configuration; do not attribute former FP16/mmap deltas to one change. [Evidence](../qwen4-gfx1031/intake.md#q8_0-and-direct-ssd-baseline).
- **32K result:** 36/36 W1/W2 IDs match; W2 37.50→45.33 tok/s, 16/18 drafts accepted. Direct engram read 1,025.5 MB and blocked 1.51 s; the draft prompt callback alone took 6.83 s. Prioritize batched draft ingest over engram tuning at this prompt/placement. Do not extrapolate to cold agent prompts or longer contexts without measuring them.
- **QSA rollback:** a rejected completion could replace the live spare key and advance the block position even after raw-tail replay. Repair both only when the rejected suffix crosses a pool boundary. Scalar-shape replay parity and a real native Q8_0 W2 rejection at 2,052 cells passed; whole live draft-state qualification is separate. [Evidence](../qwen4-gfx1031/intake.md#rejected-pool-completion-with-q8_0-and-native-w2).
- **64K and production budget:** 36/36 W1/W2 IDs match; W2 37.03→44.70 tok/s, 16/18 accepted. Minimum sampled free VRAM 2,070 MiB with a 1,536 MiB guard floor, so 200,000 cells cannot keep the same production-candidate expert placement: K/V and complete index pools alone would add about 1,663 MiB from this 69,632-cell capacity. Measure a re-budgeted run; 64K is not a deployment gate. [Evidence](../qwen4-gfx1031/intake.md#q8_0-and-direct-ssd-baseline).
- **128K on the production capacity:** `--max-context 200000 --expert-cache 2048`, 2,303 slots, minimum sampled free VRAM 1,950 MiB on the same RX 6700 XT. At 131,072 input IDs W1/W2 matched all 64 capped IDs, W2 34.53→39.29 tok/s and 30/33 accepted, no process swap. The smaller cache hit on 23.0% of decode expert lookups; this placement needs a real near-limit served run, not another sizing extrapolation. [Evidence](../qwen4-gfx1031/intake.md#q8_0-and-direct-ssd-baseline).
- **Near limit in the HTTP candidate:** 198,028 input IDs at 200,000 capacity, Q8_0/direct PLE and default `high` Thinking Mode. W2 answered 323, accepted 11/12 with 252.6 PP and 40.7 TG tok/s, then accepted 39/50 on a correct image answer. Minimum sampled free VRAM 2,134 MiB; no process swap. QSA selection reached 5.0% of long prefill; gate/up, down and dequantization together were 48.2%, with 42.47 s in the separate draft/progress callback. [Evidence](../qwen4-gfx1031/intake.md#near-limit-authenticated-serving-at-200000-cells).
- **Production baseline:** Phoenix `strata.service` runs the Qwen4 `6a5bbf49` build at 200,000 cells with `high`, Q8_0, direct SSD PLE and native MTP. Authenticated text and original-projector image requests answered correctly and accepted 8/8 and 39/50 drafts. Rollback to the saved Inkling configuration remains available. [Evidence](../qwen4-gfx1031/intake.md#phoenix-production-cutover).
- **Native vision:** pass projected rows, not image-pad embeddings, into the draft. Cold W1/W2 matched 17/17 and 40/40 output IDs on two 60-row images spanning chunks; W2 accepted 6/9 and 16/22. No native persistence, warm hit or sampled W2 claimed. [Evidence](../qwen4-gfx1031/vision.md#native-w2-with-projected-rows-q8_0-and-direct-ssd).
- **Sampled native W2:** retain target Philox draws by cell and accept only exact matches to the greedy draft. At Thinking settings, two seeds gave 171/171 matching W1/W2 IDs across text and vision; images accepted 40/75, with no meaningful request-time difference from one pair per variant. Active penalties stay W1. [Evidence](../qwen4-gfx1031/vision.md#native-w2-with-thinking-mode-sampling).
- **Paired live prefix:** require all committed IDs, image row/grid identity and the sealed draft frontier. Reused 28 text and 86 image-prompt IDs in real requests; both continuations matched their 18 cold output IDs, but internal state differed across decode and batched prefill partitions. Changed pixels with the same IDs and caller key missed, as did edited and STOP requests. [Evidence](../qwen4-gfx1031/vision.md#native-live-prefix-reuse).
- **Paired disk restore:** native v2 saves indexed draft K/V and its 34,820-byte running state at the target frontier. A fresh worker restored and re-saved 2,051 cells and a 149-cell image-bearing tool prefix byte-for-byte; uninterrupted vs restored matched 22/22 and 15/15 generated IDs and both live digests. v1 golden unchanged. Matched-image reuse and changed-image miss both passed. [Evidence](../qwen4-gfx1031/vision.md#native-saverestore-across-a-worker-restart).
- **Whole live-state rollback witness:** at cell 2,050, forced `T=2, keep=1` versus `T=1, keep=1` matched both output IDs and all checked live trunk and native draft state hashes at 2,051. The tentative row crossed the first sparse discard; stale rows were excluded. [Evidence](../qwen4-gfx1031/vision.md#live-state-after-a-real-rejected-qsa-pool-completion).
- **Width ceiling, not a native win:** a 4K integer-list request matched 121/121 target IDs for W2/W3/W4/W6 with perfect free proposals (48.02/52.18/55.89/63.35 TG tok/s). Real W2 was 45.53. Measure native proposal, rollback and canonical replay on both easy and ordinary prompts before selecting a width. [Evidence](../qwen4-gfx1031/decode-width.md).
- **Retain native W2:** actual W3/W4/W6 matched W1 IDs but lost on ordinary code/math (43.48 W2 vs 40.28/36.16/28.87 tok/s). W3 gained only in the single easy list run (43.09→45.75); W6 kept no more than W4 there and offered 169 vs 102. Do not widen on first-draft acceptance alone; revisit only with a signal for deeper acceptance or cheaper row sharing. [Evidence](../qwen4-gfx1031/decode-width.md#real-native-width-screen).

### H-qwen4-p1-kq-gate — Q4_K down can disable a whole expert layer

- **Result:** 4K real UD-IQ3_S, RX 6700 XT, fixed 2,303-slot concurrent placement, native W2 Q8_0/direct at 200,000 cells. `STRATA_MMQ_KQ=0/1` ABBA **258.65→392.53 PP tok/s** median; 36/36 output IDs on every arm. Wait-copy bucket grew ~0.4 s while gate/up, down and dequant/gather fell. No default or deployment change yet.
- **Why:** the planner requires both products to fit MMQ, so rejecting Q4_K down also deprives IQ4_XS gate/up of MMQ. The donor resident pointer-table paths are not a drop-in gfx103x kernel. The time bucket called dequant includes weight gather; price it separately before replacing it.
- **32K:** **262.88→385.74 PP tok/s**, but first greedy difference at index 12 (`2942→23985`), both answered 323. Actual capture confirms 24→40 layers on MMQ; earliest changed residual, mixed input and routed IDs at layer 17 immediately follow first mixed-path layer 16. Hashes reproduce within each mode and with scratch carve held fixed. Do not enable by default; neither changed product has been isolated from the other.
- **Micro:** real IQ4_XS/Q4_K group, 273 routed rows (max 99 per expert): GU 264.85 vs 2,864.32 µs, down 172.84 vs 705.60 µs (MMQ vs dequant+GEMM); Q4_K down rel RMS 2.13% against FP16, 68 µs packed gather. Selected Wave32 kernels have 200–256 VGPRs; measure skew, copy exposure and occupancy before claiming resident MMQ gain. [Evidence](../qwen4-prefill-gfx1031/p1-mmq.md).
- **FP32-out fallback pairs:** first-chunk hashes and 4K IDs exact, 4K wall spread overlaps. The one 64K pair at fixed T512 raises cold PP **269.21→281.58**, exact 36/18/2 cold/warm/tool IDs, and cuts GU **70.641→59.949 s** while dequant rises **31.316→33.752 s**. Vision end-to-end including CPU encoding is slightly slower. Limit is one 64K pair; trial remains private when the round closes.
- **Two leaf decisions:** rocBLAS gate/up `-552` halves FP32-out leaf time (**133–135→67–68 µs**) at six captured widths with exact bytes, without an E2E claim. A same-scratch IQ4_XS/Q4_K dequant launch merger is exact but slower (**218.5→221.9 µs** including T1 GEMMs); leave off.

### H-qwen4-p2-dense — globally changing prompt GEMM arithmetic does not qualify

- **Result:** 4K RX 6700 XT UD-IQ3_S, baseline 245.55–268.58 PP tok/s; SGEMM 249.46, dense MMQ 270.21, FP16-out 317.72. All three differ from the matching control IDs (first index 30/23/23, respectively). Keep defaults.
- **Micro:** actual HC/GDN shapes with synthetic inputs, FP16-in/out tuner on rocBLAS `5.4.0.ad84daa81c`: HC down/inject/up **0.754→0.223 / 0.746→0.063 / 1.049→0.134 ms** at T512. Production FP32-out parity is unproven, so tuning the rounded route is not an exact replacement. [Evidence](../qwen4-prefill-gfx1031/p2-dense.md).
- **Native HC norm/cast fusion:** two tiled target residuals give exact leaf outputs and **129–139→70 µs**, but the full 4K request differs first at output index 30 in both candidates. Small timing budget and insufficient exactness; leave off.

### H-qwen4-p3-prefill-credits — deeper routed staging did not improve prefill

- **Result:** 4K gfx1031, fixed 512 rows/2,303 slots, grouped MMQ 8→16 pending copies, identical bytes and 36 IDs: PP **267.65/272.19→263.91/253.93**, grouped wait essentially unchanged, 570–576 ms. Do not ship. A different 1,024-chunk arm measured **373.57** with matching 4K IDs and fewer transfers; it changed residency loan and scheduling, so it needs long and warm evidence separately.
- **32K:** 512→1,024 raises cold PP **270.23→367.40**, but the cold greedy tape differs first at index 12 (`2942→23985`). Warm append and vision tool outputs match and speed is flat there. Leave the 512-row schedule for exact rollout.
- **Residency:** 4K `--resident-experts` keeps all 261 lendable copies and drops pinned expert backing **14.45→11.57 GiB**, but peak RSS grows **15.36→22.58 GiB** and startup builds a 16 s complement. Same 36 IDs/transfers; no throughput claim from one pair. [Evidence](../qwen4-prefill-gfx1031/p3-staging.md).

### H-qwen4-p4-nextn-staging — amortize exact draft prompt submission

- **Result:** gfx1031, same raw model/Q8_0/SSD prompts; packed steps plus pair kernel preserve bytes of SAVE/RESTORE and live state at L2051 and image L149. 4K ABBA callback **872/871→695/634 ms**, all 36 IDs, PP timing overlaps. First staging-only 32K pair **258.72→269.27 PP**, callback **7.166→5.630 s**, 36 IDs match. Price final longer and warm arms before changing the service. [Evidence](../qwen4-prefill-gfx1031/p4-nextn.md).
- **Final packed 32K arm:** callback **6.755→5.802 s**; cold/warm/tool IDs, reuse and draft counters match, all three correct. Cold PP **270.23→270.74**, essentially flat; measure again on the longer workload.

### H-qwen4-p5-thread-scorer — existing Wave32 scorer is exact on the RDNA2 micro

- **Micro:** 256 rows, 4,097–49,501 live blocks, synthetic settled FP32 indexer activations, RX 6700 XT. All valid score bits and selected IDs match warp scoring. Score **0.735→0.264 ms** at 4,097 and **9.001→2.400 ms** at 49,501, with common TopK unchanged. No model or deployment claim until captured selections and cold/warm output are compared. [Evidence](../qwen4-prefill-gfx1031/p5-qsa.md).
- **Real:** 4.33M score entries and 1,024 selections match at 4,161–4,353 live blocks; the same score phase runs ~2.8–2.9× faster there. 32K selection bucket **1.312→0.844 s**, exact cold/warm/tool IDs and captures; wall flat. Require a larger prompt without capture for deployment evidence.
- **Combined P4 + P5, reverse-order 128K:** selection **17.720→6.825 s**, NextN callback **27.695→19.693 s**, cold PP **256.67→268.15** and first ID **510.727→488.860 s** on gfx1031. All cold/warm/tool tapes, prefix hits and acceptance counts match. Decode slower in this pair; no broad warm win. [Matched contexts](../qwen4-prefill-gfx1031/qualification.md).
- **Follow-up leaves only:** batched NextN Q8_0 writer/ordered index **495–496→86–97 µs** at 64 cells, exact write-only cache bytes (no projections). TopK: the existing wide dispatch wins at 32,769/49,501 blocks; forcing the smaller register threshold is only **0.034 ms** better at 4,097. Do not change TopK defaults.
- **Near-cap / production:** at 198,000 input IDs, cold PP **255.42→269.11**, native first ID **775.250→735.826 s**, 35/18/2 exact cold/warm/tool IDs. Promoted both flags on `96e246b9` with unchanged 200,000-cell service, Q8_0/direct Engram and original vision/native W2. Follow-up test prompts are limited to 64K by the operator. [Cutover and measurements](../qwen4-prefill-gfx1031/qualification.md#production-and-further-test-budget).
