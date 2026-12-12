# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## Qwen4-35B-A3B on gfx1103

- **Mapped CPU expert rows, W2:** at 16K on 7840HS/780M, eliminating assembly of 774 MB of native GGUF slices per round raised decode **9.87/10.12 → 19.62/19.59 tok/s**; 96 identical greedy IDs. The dot kernels alone became slower. Not a measurement of cold disk throughput. [Paired runs and conditions](../780m-qwen4-decode/README.md).
- **Q6_K W2 launch geometry:** four waves and unroll 2 instead of eight waves and unroll 4, bit-identical FP32 on all six Qwen4 Q6 matrix shapes. Stock GGUF head **8.74 → 4.86 ms** for two columns; real-model decode **19.68 → 21.52 tok/s** at 16K, matched IDs. Do not substitute the packed layout: slower W1 and different FP32. [Micro and E2E](../780m-qwen4-decode/README.md).

- **Q4_0 + direct PLE (E2E, deployed 2026-12-05):** On the Radeon 780M with ROCm 10.2, original UD-IQ3_S,
  W1, T2048 and 289 resident expert slots, 198,051 fresh input IDs ran at **185.4 prefill tok/s** with
  2,457.9 MiB minimum free VRAM and no disk swap-out after startup. Q4_0 matched its own restored
  continuation IDs, not the Q8_0 greedy tape. Use this placement as the 780M baseline, not the gfx1031
  W2/Q8_0 profile. [Conditions and cutover](../2026-12-05-qwen4-nxm.md).

- **UMA-native prefill roofline (E2E, opt-in, 2026-12-06):** On Radeon 780M (`gfx1103`, ROCm 10.2, `low-power`),
  FP16 WMMA measures **11.12 TFLOPS** vs **5.78 TOPS** INT8 WMMA. Combining direct GGUF role-pointer MoE FP16 WMMA
  (`STRATA_UMA_MOE_WMMA=1`, 0.0 MB prompt copies, 0.0 ms host stager), single-pass padded 2-block Q4_0 WMMA attention
  (`STRATA_ATTN_Q4_WMMA=1`, 23.03 → 6.76 s), direct FP16→Q8_1 dense MMQ with `kRows=4096` + shared `xq`
  (`STRATA_DENSE_MMQ_F16_DIRECT=1`), fused FP16 HC write+norm (`STRATA_HC_FUSE_F16=1`), and gfx1103 enablement for
  chunked GDN (`STRATA_GDN_CHUNKED=1`) and WMMA QSA scoring (`STRATA_SELECT_WMMA=1`) raised fresh 32K prefill from
  **285.79 → 571.98 tok/s** (114.65 → 57.29 s, **2.001×**) with 96/96 exact greedy IDs on the counting tape and
  **284.5 → 566.6 tok/s** (1.991×) on the 32,680-token English/code prefix with SAVE/RESTORE parity and 82.2% vs 79.6%
  MTP acceptance across 3×128 holdout completions (35.73 vs 34.89 tok/s decode). Rejected: `dense_q_wmma_128x64_4w` on
  Q8_0 HC, `STRATA_DENSE_MMQ_NO_Q8`, single-buffered `raw_lds` MoE staging, `--prefill 8192`, and `STRATA_PF_BK64=0`.
  [Report](../H-qwen4-uma-prefill-roofline-gfx1103/README.md).
- **Phoenix numerical replay (gfx1103, same ELF, 32,680 English/code IDs):** two fast runs matched all 511 sampled
  final residual rows and all 384 output IDs. Baseline vs fast relative residual L2 was 0.458 before SAVE. Removing
  early FP16 rounding of MoE role scales alone improved it to 0.431, but free-running divergences moved earlier on
  all three holdouts. Do not use counting or one forced decision to qualify this change. [Replay and conditions](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md).
- **Phoenix QSA scoring (partial, TRACE/E2E, LLVM 24):** the 6-term WMMA scorer displaced 190 cells over
  306,280 real sparse selections. Both weighted-cutoff rescore and an explicit per-head FP32 contraction matched
  full warp scoring on the 32K and independent 64K target rows and 688 continuation IDs. At 64K, PP took 120.16 s
  with rescore, 125.85 s with exact-order FP32 and 146.03 s with warp. Do not infer bit parity from matching
  selected IDs on a microbenchmark or from source-level reduction order across compilers. [Evidence](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md).

- **Phoenix exact Q4 attention (accepted, E2E):** packed K byte loads and register exchanges preserve the qualified
  LLVM 24 SIMT FP32 order, including the first rounded product. Five leaf cases have zero differing scratch and output
  words. Same merge-v1 on both arms: 32,680-ID median PP **94.716 → 88.015 s** on gfx1103 (7.08% less time).
  On two tapes through 65,280 IDs, all 768 free IDs, layer-end samples, target rows and full session files match;
  cold cross-restore works both ways. Normal exact prefill only; no approximate WMMA, TG or merge policy change.
  [Evidence](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#exact-order-q4-prefill-attention).

- **Phoenix WY versus exact recurrence (E2E, gfx1103):** WY alone reproduced old→fast target flips at Python 6
  and review 53 on identical token histories; FP16 role MoE alone changed all three free runs but none of those
  original forced winners. The exact two-column recurrence halves its 4096-row leaf time and cuts 32K PP
  **93.658 → 90.092 s** in same-ELF ABBA, with equal logits, state, and 384 IDs. Not a qualification of WY or of
  the full fast profile. [Isolated evidence](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#separate-moe-operand-changes-from-wy-recurrence).

- **Phoenix exact IQ3_S role sign packing (not promoted):** real mapped-GGUF gate/up/down leaves match all words
  and save 6.7–8.1% isolated on full/ragged tiles. Actual worker retains all 384 IDs, full target rows and native
  state. The minimum paired 32K PP saving (0.321 s) is below within-stock spread (1.214 s); median 93.829 → 92.792 s
  is not a resolved engine gain. Do not deploy on the leaf result. [Evidence](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#exact-iq3_s-role-loader-screen).

- **Phoenix FP16 WMMA over integer expert codes (offline, not pursued):** fitting the K32 integer sum in FP32
  does not establish hardware rounding. IQ3_S J48–J128 needs 26.5–30.4 extra vector instructions per WMMA;
  J96 uses 253 vs 198 VGPRs. None of the 48 full-row real groups selected J16/J32. Revisit only if a real
  independent trace shows material time in small tiles. [Arithmetic and build evidence](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#exact-iq3_s-role-loader-screen).

- **Phoenix exact unchunked GDN (accepted):** normal two-column FP32 scheduling cut worker 32K prefill time
  **88.366 → 84.126 s** with Q4 dispatch held fixed. On the mixed/code tapes (32,680/65,280 IDs), all 768 free IDs,
  logits, live state and independently saved payloads match split columns. Keep explicit WY and other overrides
  separate; do not alias ambiguous older session keys. [Qualification](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#qualified-normal-unchunked-gdn-dispatch).



### H-qwen4-gsq-bf16-kv — a native dense projection is not always GGUF quantized

- Verdict: rejected for the quant-only QSA admission rule on GSQ-RCO.
- Conditions: actual Qwen4-35B-A3B-GSQ-RCO-IQ3_S trunk, Phoenix gfx1103, physical 200K, Q4_0 KV.
- Result: the first real B prefill stopped at `blk.3.attn_k.weight`: all ten trunk QSA layers store `[2048,512]`
  BF16 K/V matrices, so the load correctly put them in the pack's BF16 arena, not the native quant table. The
  same quant-only assumption existed in W1/W2 verify. NextN is Q4_K and does not have this mismatch.
- Revisit: dispatch resident BF16 K/V to native BF16 products, preserving quantized Q/O and the cache write path;
  verify actual target prefill, decode and continuation. Do not requantize the source K/V to get past admission.
- Evidence: [GSQ 780M qualification](../2026-12-08-qwen4-gsq-rco-780m.md), `screen-B-before-bf16-guard`.

### H-qwen4-gsq-iq1m-native-prefill — keep IQ1_M in the original GGUF

- Verdict: accepted for native prefill on the audited Linux gfx1103 built-in `q4_lite` build.
- Conditions: actual GSQ layer 1 (IQ1_M gate/up and IQ3_S down); pinned GGML `3cf03257`, Q8_1 D4 inputs.
- Result: the integer WMMA loader expands the signed grid inside the tile without requantizing expert weights.
  Joined and split projections match bit for bit; relative L2 is `2.06e-7` vs the independent GGML/D4 FP64 oracle.
  The staged FP16 fallback changes the first greedy ID at position 26 on 4,352 fresh IDs. This is a different
  arithmetic policy, so keep its state identity separate. Direct and staged W2 placements are also distinct.
- Speed: the first FP16/native staged pilot had unequal disk reads. Controlled staged ABBA on 4,352
  prompt IDs, with equal disk reads to within 1.21 MiB, gave 329.49/329.67 → 336.89/336.11 PP tok/s.
  Direct-role enablement is measured separately. Do not select a PLE table by the kernel oracle.
- Evidence: [GSQ 780M qualification](../2026-12-08-qwen4-gsq-rco-780m.md), commit `f8fc3cfa`.

### H-qwen4-gsq-iq2s-mapped-prefill — output row tiling can block all-layer admission

- Verdict: accepted (micro and real-weight pilot) for the mapped scheduler only.
- Conditions: GGML `3cf03257`, 780M, GSQ's IQ2_S down at layer 2 and gate/up at layers 4 and 22.
- Result: `B-admission-04-guard` registered all 40 decoder layers, then the prompt role check declined
  layer 2 on tile scheduling. J=64 uses I=128; other viable widths use I=64. The mapped and staged groups
  keep `max_rows` and select the same J, and the I variants have the same K/load layout with no stream-K.
- Result with the fix: IQ2_S GU/down joined/split products were bitwise exact; real GSQ used direct roles
  for all 40 prefill and W2 layers, 128/128 IDs vs the same mapped decoder, and zero expert staging.
  4,352-ID B with Q8_0: 342.52 → 394.30 prefill tok/s; this pilot still paid the W2 validation oracle.
- Revisit for a changed donor, row shape, grouping or stream-K policy; do not extend to generic group sort.
- Evidence: [GSQ 780M qualification](../2026-12-08-qwen4-gsq-rco-780m.md).

### H-qwen4-gsq-decode-780m — profile the dense-format change before chasing attention

- Verdict: accepted for the three exact decode opt-ins on the qualified GSQ gfx1103 profile; trace
  attribution by itself does not establish a speedup.
- Conditions: original A and GSQ C with the same original IQ4_NL Engram, mapped roles, Q4_0, physical 200K,
  4,352 fresh input IDs, 128 greedy outputs, ten late W2 rounds. Each traced arm matches its own untraced IDs.
- Result: steady wall **55.338 → 64.560 ms**, kernel interval union **48.924 → 58.421 ms**, yield **1.73 → 1.78 IDs/round**.
  Dense projection totals outside the head/BF16 add **6.77 ms**; routed GU adds **2.58 ms** despite cheaper down.
  GSQ's 80 Q8_0 HC-ups [256,8192] alone cost **7.261 ms**, with one calculating wave out of four on stock MMVQ.
- Combined, untraced: on the same GSQ tapes, B goes 26.66 → 30.43 and 28.12 → 31.96 TG tok/s (4K / 32K);
  C goes 28.73 → 32.67 and 27.98 → 31.92. All 512 greedy IDs and draft counts match their own control. The
  original A still reaches 33.13 TG at 32K. Do not infer a better model from this kernel result or reprioritize
  routed down or the Q6 head without new attribution.
- Evidence: [GSQ 780M qualification](../2026-12-08-qwen4-gsq-rco-780m.md#decode-optimization-route-operator-follow-up).

### H-qwen4-gsq-iq3s-owner8 — 25 mapped W2 layers can reuse the LDS gate/up

- Verdict: accepted for GSQ on Phoenix 780M (`gfx1103`, built-in `q4_lite`, direct GGUF W2).
- Conditions: C with original IQ4_NL, `STRATA_RDNA3_IQ_W2_OWNER8=1` and `STRATA_PHOENIX_ROLE_LDS_Q8=1`.
  Scope the extra admission to `(IQ3_S,IQ3_S)` and `(IQ3_S,IQ3_XXS)` with `STRATA_PHOENIX_GSQ_W2=1`.
- Result: exact leaf parity, exact 768 greedy IDs and draft counts at 4K fresh / 32K restored. Same-ELF ABBA
  gives +3.25/+3.65% fresh TG and +3.80/+3.66% restored TG, with a ~2 ms W2 round reduction. No arithmetic
  or admission change to the original UD-IQ3_S. The unfused owner8 variant was checked for parity only.
- Evidence: [GSQ 780M qualification](../2026-12-08-qwen4-gsq-rco-780m.md#exact-gsq-routed-iq3_s-gateup).

### H-qwen4-gsq-low-bit-gdn-pair — share activation work over adjacent output rows

- Verdict: accepted for aligned gfx1103 Q4_K and IQ4_XS GDN at W2, opt-in `STRATA_PHOENIX_GSQ_GDN_PAIR=1`.
- Conditions: real GSQ-RCO weights, 780M/ROCm 10.2, GSQ C with IQ4_NL and no routed trial.
- Result: resident leaf, 532,480 exact FP32 words, Q4_K 1.235 → 0.981 ms and IQ4_XS 2.142 → 1.076 ms.
  Untraced same-ELF ABBA won at 4K (+2.23/+2.51%) and restored 32K (+2.25/+2.51%), all 768 IDs,
  native W2 counts and reuse matched. Separate QKV/gate launches, preserved lane summation; no evidence
  for the old rejected joined launch or for other geometries/backends.
- Evidence: [leaf and engine receipts](../2026-12-08-qwen4-gsq-rco-780m.md#paired-q4_k--iq4_xs-gdn-w2-projections), `e17e58fc`.

### H-qwen4-gsq-q8-hc-w2 — fill the unused waves on short HC reads

- Verdict: accepted for opt-in exact W2 on gfx1103; not an Engram quantization change.
- Conditions: GSQ C [256,8192] Q8_0 HC-up, exact MMVQ, Radeon 780M/ROCm 10.2. The stock path has
  one active weight wave, with three more adding zero via LDS.
- Result: four waves each own two output rows. 80 real weights gave 1,310,720 exact FP32 words and
  ~6.70 → 2.73–2.77 ms/sweep. Engine ABBA gave +7.14/+7.25% TG fresh 4K and +7.16/+5.42% TG on
  32K restored continuations, with all 768 IDs and MTP unchanged. Do not select by the leaf alone.
- Evidence: [Q8 HC receipts](../2026-12-08-qwen4-gsq-rco-780m.md#compact-q8_0-hc-up-at-w2).

### H-qwen4-gsq-engram-780m — do not infer rollout quality from the aggregate alone

- Verdict: neither table qualified for this GSQ rollout. Q8_0 did not improve overall pass count or
  paired paid time over IQ4_NL; each candidate missed a different holdout gate.
- Conditions: same GSQ-RCO/NextN, native mapped IQ1_M prefill and W2 on Radeon 780M, direct SSD lookup.
  B/Q8_0 versus C/original IQ4_NL; order reversed on the second seed in a six-block A/B/C study.
- Result: B 6/14, C 7/14, A/original 7/14 strict passes. On five B/C joint passes paid wall was
  19.36 vs 19.10 s (median paired `C-B` +0.014 s). B has two invalid tool completions and C none in
  this study. C uses 10.73 GiB vs B 20.27 GiB on disk.
- Holdout: task asks for a bare integer, A 9/10, B 8/10, C 6/10; all give the correct numerical
  value 10/10. C misses the predeclared strict gate due to Markdown wrappers; B passes. This is
  evidence about response format on these prompts, not a general quantization-quality claim.
- The independent Python holdout was A 5/8, B 5/8 against the predeclared B ≥7/8 floor. B's two extra
  AST-valid inline expressions are a format diagnostic (7/8 with equivalent Markdown wrappers), not
  qualifying passes. The exact final B build reproduced all eight visible contents and the same 5/8;
  at 1,024 output tokens the diagnostic was A 6/8 and B 5/8. Do not equate wins on shared tasks or a
  passing 198K runtime check with a passing quality gate.
- Evidence: [paired task receipts and times](../2026-12-08-qwen4-gsq-rco-780m.md#paired-task-outcomes-on-the-native-prefill-profile).

### H-qwen4-gsq-uma-budget — the table file size is not the RAM cost

- Verdict: accepted for the measured single-worker direct-GGUF 780M profile; peak and memory pressure
  limits remain unmeasured.
- Conditions: matched 200K Q4_0, T4096, W2, 4,352 fresh IDs and 64 greedy outputs, `O_DIRECT`, 32,768 PLE rows.
- Result: GSQ registers 12.22 vs 14.45 GiB of expert pages. Its BF16 embedding offsets 637 MiB of the
  saving. Endpoint worker RSS is 15.81/14.29/14.17 GiB (A/B/C), GTT is 6.28/6.43/6.43 GiB; separate
  views, not an exact sum. The two PLE cache payloads plus metadata differ by 2 MiB, not the table files'
  9.54 GiB difference. `MemAvailable` is not a safe budget for additional workloads with HIP-registered
  file-backed pages. Do not count file pins twice by adding them to RSS.
- Evidence: [budget formulas and guard receipt](../2026-12-08-qwen4-gsq-rco-780m.md#unified-memory-budget-on-the-laptop).

### H-qwen4-uma-decode-accel — the 780M W2 round is verify + commit + drafter in series

Radeon 780M (gfx1103), ROCm 10.2, original UD-IQ3_S, native W2, 200K Q4_0, direct PLE, low-power profile.
[Goal](../H-qwen4-uma-decode-accel-gfx1103/README.md).

- **Round anatomy (E2E timers + TRACE):** 52.2 ms/window at 4K–32K = verify graph 47.8 + commit/emit 2.1 + NextN
  proposal 2.2–2.3 (the proposal is outside the decode-timing `verify`). ~1,600 graph dispatches a round with
  2.1–3.0 µs between each; the NextN work is ~100 eager launches with three host syncs.
- **Overlapping the commit with the drafter (rejected, E2E):** highest HIP priority for the NextN stream plus a
  deferred `wait_commit` moved 0.4 ms from commit/emit into the proposal; the round did not shrink. Treat the GDN
  commit as critical-path work: make it cheaper (chained state), not concurrent.
- **GGUF page locality (rejected as a lever, MICRO):** registered file pages stream at 87–89 GB/s (hipMalloc 92) and
  83–85 GB/s in shuffled 768 KiB slices; sequential vs random page-cache refill moves this 1–3%. The 12–27% loss
  noted for 4K-page experts earlier does not reproduce for these reads; look at the routed kernels instead.
- **Per-row branch in multi-row MMVQ (accepted, MICRO + E2E):** a `row0 + i < n_out` check inside the loop put each
  row's loads in its own basic block (load, wait, load, wait). Dropping it when all rows are in range took the Q8_0
  HC down+inject pair from 69 to 76 GB/s, bit-identical. Check other multi-row kernels' ISA for the same shape.
- **Package 1 (accepted, E2E, opt-in flags):** two-row Q6_K HC up, branch-free Q8_0 pair, and the existing exact
  switches LFUSE (+MMVF_ROWS), TSUM, QDEDUP: 32,680 fresh **33.5 → 34.3 TG**, verify −1.1 ms/window, all IDs, drafts,
  STOP/retry and SAVE/RESTORE equal. QDEDUP is silently off when `STRATA_SH_STREAM` forks the shared expert.
- **Folded GDN commit (accepted, E2E):** the next W2 window applies committed rows in registers; a four-window ring
  writes the 63 MB state back once per three windows. commit/emit −1.64 ms, verify +0.85 ms; state byte-identical.
  The 32-block GDN step kernel is the limit for further gains (4-block split is slower on gfx1103).
- **Short-row routed downs (accepted, E2E):** K = 512 downs with one row per wave/half-warp ran at 48–62 GB/s; four
  Q4_K rows a wave and two IQ rows a half-warp: verify −0.96 ms, exact. Package 2 (fold + downs): 32K 34.3 → 35.5 TG,
  holdouts 35.1 → 36.6; live counting request 38.6 → 40.0 TG.
- **Occupancy of the folded GDN step (accepted):** gfx1103 has 1024 VGPRs a SIMD; the fold raised the step kernel to
  138 VGPRs (one 512-thread block per WGP). A launch bound of 8 waves per SIMD (107 VGPRs) took 0.6 ms off verify.
  Check `.vgpr_count` in the code object whenever a kernel gains a phase.
- **Package 3 (accepted, E2E):** lane-cell attention scores, branch-free attention values, forked shared expert, Q6_K
  gate+up pair and the fold bound: 32K 35.6 → 36.9 TG and 376 → 397 PP; live counting request 40.1 → 41.6 TG.
- **Routed downs are ALU/issue-bound on gfx1103 (MICRO):** with every group on one L2-resident expert the stock downs
  still take 84–88 µs a call vs a 70–91 µs read-only floor and 116–120 µs stock from DRAM; LDS staging of weights,
  activations or codebook does not help. What paid: prefetching the next group across four block rows (−5..−13 %).
- **Graph nodes cost ~2.7 µs each on the 780M and no HIP/ROCr knob changes that (MICRO).** Fusions that remove a node
  pay only if the fused kernel adds less than that: the Q8_1 image written by `pre_gated` and the alpha/beta pair
  paid; an atomic-ticket last-block SiLU, a fused top-k + plan launch, Q8_1 from the folded GDN step and DPP top-k
  exchanges did not. Forking the shared expert after the top-k (to free the router) made verify 0.3 ms slower.
- **Package 4 (accepted, E2E):** pipelined downs, multi-block argmax, `pre_gated` Q8_1, alpha/beta pair: 32K
  36.9 → 37.4 TG (window −0.65 ms), PP unchanged, state byte-identical; live counting request 41.3 → 41.8 TG.

### H-qwen4-uma-exact-prefill — exact prefill on the 780M: tile waste, LDS-bound attention, VALU around WMMA

Radeon 780M (gfx1103), ROCm 10.2, original UD-IQ3_S, native W2, 200K Q4_0, T4096, mapped GGUF roles, low-power.
[Goal](../H-qwen4-uma-exact-prefill-gfx1103/README.md).

- **Roofline (MICRO, warm clocks):** INT8 WMMA 14.5–15.7 TOPS, FP16 WMMA 14.4 TFLOPS, FP32 FMA 5.7–5.8 TFLOPS. A cold
  first pass gives 5.6 TOPS INT8, which is where the earlier "5.78 TOPS" roof came from. Exact production prefill:
  dense MMQ ~45% of the INT8 roof, routed MMQ ~30%, attention ~10% of the FP32 roof.
- **Routed MMQ tile waste (accepted, E2E):** 16-expert group launches sized by the largest expert computed ~38% padding
  columns at T4096. A compact grid of each expert's J=128 tiles plus the remainder in the narrowest of 16/48/64/96/128
  (one launch per width) cut the routed phases 26%. J=32 tiles cost more than J=48 on every routed format here; a
  compact grid alone (J=128 only) gained nothing, all-J=64 only 14.5%.
- **Exact attention is LDS-bound, not gather-bound (accepted, E2E):** thread per cell for all 8 heads alone gave 1.08×
  (one 16-byte LDS broadcast per 4 FMAs); queries through scalar loads, eight chunks a block and an 8-dimension value
  loop gave 2.0× in the leaf and 20.9 → 11.9 s at 32K, bit-exact. The 8-dimension partial's contraction must be
  written out (`fma(k0, q0, k1 * q1)` + 7 fused): a restructure left to the compiler changed which product it fused.
  The 32 partials summed in bit-reversed order reproduce the butterfly with a 5-deep stack.
- **Package 1 (accepted, E2E):** tiles + x8 attention + existing merge v2 vs production ELF: 4,352 IDs 404/419 →
  494/491 PP, 32,680 401/395 → 477/473, 65,280 378/379 → 455/454; held TG 38.5/38.0 → 38.6/38.3; all raw IDs, drafts,
  STOP/retry, replay and SAVE SHA-256 equal.
- **Q6_K MMQ is VALU-bound around each WMMA (TRACE, ISA):** per 16-K step each lane does 8 quarter-rate
  `v_mul_lo_u32` (int code-dot × int8 scale), 8 converts, 8 multiplies and 8 FMAs for one 32-cycle WMMA; WMMA and VALU
  do not overlap on gfx1103 (`leaf/overlap`). Since the 16-product code dot fits signed 24 bits (`[-65024, 65536]`) and
  the int8 scale fits signed 8 bits, `__mul24` (`v_mul_i32_i24`) gives the exact int product. Fixed `J=128` regressed
  small appends (`append13` 185 → 216 ms); matching llama.cpp's narrowest `J ∈ {16,32,48,64,96,128}` removed the
  regression.
- **Package 2 (accepted, E2E, 2026-12-09):** `9913df06` (`Q6K_MUL24` multi-J + `Q8_NARROW` N≤16 via `sudot4`) +
  `ef9d08fb` (`SWIGLU_Q8` with `#pragma clang fp contract(off)`) + `facb5d91` (`ATTN_X8=1m` last-block fused merge with
  caller-owned `Prefill` tickets and agent-scope release/acquire fences) vs Package 1 (`e7637fd1`): 4,352 IDs
  487.6/480.0 → **501.9/509.7 PP**, 32,680 466.6/471.1 → **495.5/492.0**, 24,491 retry 467.0/462.5 → **485.7/483.6**,
  65,280 452.2/452.4 → **469.7/471.4**; live 32K counting 477.2/471.4 → **493.1/493.4 PP** (395 → 493 total from
  `e73cf99a`); TG, drafts, holdout appends, smoke (vision/tool) and every raw ID + SAVE SHA-256 equal.
- **Package 3 (accepted, E2E, 2026-12-09):** `50566505` (`Q8_REUSE` layout-keyed activation reuse + `GR_MIX_TRIM` dead
  `m.mixed`/`m.mixed_bf` skip + `HC_WRITE_Q8` fused `gr_write_norm_rs` → LDS FP16 → `D4` Q8_1 with explicit `__fmaf_rn`
  and `asm("" : "+v"(x))` blocking `v_fma_mixlo_f16` single-rounding contraction + `HC_SILU_Q8` fused `gr_silu_f16` →
  `D4` Q8_1) vs Package 2 (`facb5d91`): 4,352 IDs 519.5/514.6 → **531.8/527.1 PP**, 32,680 493.8/490.5 → **503.9/503.6**,
  24,491 retry 485.6/479.1 → **489.7/494.7**, 65,280 470.9/470.3 → **479.6/481.8**; holdout appends 2–3 ms faster;
  live 32K counting 493.8/492.2 → **502.1/504.2 PP** (395 → **504** total from `e73cf99a`, +27.3%, crossing 500+ PP);
  TG, drafts, smoke (vision/tool), `STRATA_PF_PAD=1 STRATA_PF_GEMM=1` negative control and every raw ID + SAVE SHA-256 equal.
- **Rejected exact directions (MICRO/E2E):** fused HC up + `gr_mix_r` (14 vs 8 ms even with LDS transpose), x8 V dequant
  via f16-perm (1,056 vs 795 µs), Q8 narrow at `N=64` (beta/alpha), Q5_K at `J=96/64`, 260-row down+inject fallback
  (3.95 vs 3.31 ms). rocBLAS BF16 GEMM (router/PLE/indexer, ~3.1 s at 32K) is not a sequential FMA chain (70% outputs
  differ vs sequential FP32 FMA).

### H-PHOENIX-NATIVE-QWEN4-UMA — partial (gfx1103)

- **780M production profile:** opt in to both W2 Q5 GDN pair and LDS gate/up→Q8. Cold HTTP, 32,720 fresh inputs, 512 counting outputs, switches off/on/on/off: **34.8/37.9/37.8/34.8 TG**. Long restored English on/off/off/on: **34.50/31.99/31.57/34.68**, same 2,649 IDs each. Live cutover **35.2 TG / 285.0 PP**, not 37.9. [Binary, rollback and matched profile](../H-qwen4-uma-decode-roofline-gfx1103/README.md#wave-2-separate-the-first-launch-from-the-steady-verifier).

- **Wave 2, fresh 32K counting traces:** on the 780M, a 1.46 s difference in total decode between the deployed and main ELFs coincided with a **61 vs 1,532 ms host kernel launch during W1 graph capture**, not a slower verifier: steady rounds were **58.267 vs 58.372 ms**, same generated IDs. Compare time *inside capture* independently of replay before using short cold samples to decide a kernel default. The 1.70 ms recurrent commit overlaps NextN; do not add their inclusive dispatch durations. [Trace and 512-token controls](../H-qwen4-uma-decode-roofline-gfx1103/README.md#wave-2-separate-the-first-launch-from-the-steady-verifier).

- **MICRO:** On the 7840HS/780M, eight physical CPU readers and the GPU read separate 256 MiB coherent buffers at **48.03 / 86.29 GB/s isolated**, **71.46 GB/s total simultaneous**. Use measured shared throughput when pricing mixed placement, not the sum of the isolated rates. These are checksum-verified logical bytes, not DRAM counters.
- **E2E:** For original Qwen4 UD-IQ3_S, 200K Q4_0 and native W2, a 16K ranked draft head preserved target IDs on English and Russian at ~32K, but Russian acceptance fell **51/76 → 25/101** and 128-token decode slowed **6.49 → 8.20 s**. Do not select a global draft vocabulary using an English counting tape alone. [Runs and conditions](../H-qwen4-uma-decode-roofline-gfx1103/README.md).
- **Production E2E, 780M:** Original Qwen4 UD-IQ3_S direct file-backed GPU roles removed the per-layer CPU join. Live 32K HTTP with English native W2 shortlist, 4096-row prefill and DPP8 reached **32.1 decode / 284.3 prefill tok/s** vs initial **21.4 / 243.6**. For the placement-only comparison on the same ELF, full draft head and static 256 budget, counting decode **21.84 → 30.59/30.63** with 96 identical IDs. CPU/GPU placement is not bit-equivalent on arbitrary prose; packed GPU vs original mapped GPU outputs are. [Cutover, scope and tradeoffs](../H-qwen4-uma-decode-roofline-gfx1103/README.md#production-cutover-original-gguf-on-the-gpu).

- **Mapped Qwen4 role MMQ on Phoenix (accepted):** on the pinned original-GGUF INT8 path, use registered role spans without staging weights. At 32,680 mixed and 65,280 code tokens, 79,624 / 159,248 streamed expert blobs became zero and all 768 free IDs, full checked logits and save payloads matched. Matched 32K ABBA PP 93.610 → 86.907 s. Fresh batched appends, denied registration and image fallback passed. Not the approximate WMMA production profile. [Conditions](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#mapped-q8_1-mmq-with-matched-verifier-placement).

### H-qwen4-native-turn-frontier — keep exact state below a rewritten tail

- **Conditions:** one GPU, Qwen4 native MTP W2, ROCm 10.2, current model on each host. No repeated copy of historical
  K/V. Fixed-placement witness crossed a sparse-pool completion: target/NextN live state and all eight emitted IDs
  matched a same-frontier RESTORE on RX 6700 XT and Radeon 780M. A cancelled 12,288-ID prefill reused 8,192 on retry.
- **Production-shaped tape:** 99/99 warm continuations after the first request on both GPUs (65.7K / 32.9K starting
  depth), at most 81 fresh IDs. On RX 6700 XT, the matched edited 65,779-ID turn reached first ID in 62.27 → 0.384 s,
  all 16 IDs equal across the two matched turns. This is not a multi-session or post-compaction result.
- **Decision:** deployed `82c46a25` with `--native-turn-cache` on both hosts. [Conditions, receipts and rollback](../2026-12-06-qwen4-long-horizon.md#long-replay-and-rollout).

### H-qwen4-uma-long-decode-gfx1103 — exact long-context QSA selector & decode attention on 780M

- **Conditions:** Radeon 780M (`gfx1103`, Ryzen 7 7840HS, UMA DDR5, ROCm 10.2, `low-power`), original UD-IQ3_S,
  native W2, physical 200K Q4_0 KV, mapped GGUF roles, T4096 exact prefill, direct SSD external Q8_0 Engram
  (`--ple-gguf .../Qwen4-35B-A3B-ngram-Q8_0.gguf`). Same-day baseline (`50566505`): 32K PP 495.9, `explain` (63/63)
  41.62 / 40.57 / 38.66 / 36.99 TG at 32K/64K/128K/196K (W2 window `48.05 → 54.06 ms`, `+6.01 ms`).
- **P0 exact register-resident scorer (`STRATA_PHOENIX_QSA_QREG=1`, accepted `9f6ad273`):** `block_scores_phoenix_qreg_kernel<NQ>`
  eliminates query re-loads while matching `block_scores_multi_kernel`'s LLVM 24 FP32 contraction bit-for-bit.
  E2E 4K–196K sweep: 196K `explain` **36.99 → 38.92 TG** (`−2.64 ms/win`, −34.5% depth growth), 0/9,216 ABBA diffs
  and 0/1,280 sweep diffs.
- **P0/P2 rejected (`STRATA_PHOENIX_TOPK_REG66=1`):** regressed 128K/196K live E2E by **+0.31/+0.34 ms/win** despite
  isolated leaf wins. Mechanism: LLVM 24 compiles `block_topk_reg_kernel<66>` with **680 B/thread private-segment
  scratch spills** (~1.4 MB/layer), evicting live L2 inside the 40-layer model. Removed from `main`.
- **P1 bound-certified `Q8_4x32` compressed indexer (`STRATA_PHOENIX_QSA_Q8_BOUND=1`, accepted `fd5ff579`):**
  derived GPU-only `144 B/block` INT8 proxy (four 32-dim sub-vectors + FP32 scales) with strict RN/FTZ/DAZ error
  certificate (`v_sqrt_f32_e32` FP32 norm upper bound + exact FP32 fallback on non-finite/overflow/`CAP=4096`),
  fused sample-select → 2-stage scan-collect → exact FP32 rescore → parallel descending radix refine (`0` scratch spills).
  Subsumes P2 for all decode depths `> 2,051`. Canonical FP32 `idx_pooled` and SAVE remain byte-identical.
  E2E 4K–196K sweep: 196K `explain` **38.92 → 40.54 TG** (+3.55 TG vs baseline; 32K→196K window growth cut −69.1% to
  `+1.86 ms`), 196K `code` **42.41 TG**, 196K `agentops` **36.40 TG**; 0/4,608 ABBA diffs, 0/1,280 sweep diffs,
  0/18 production GPU regression failures (`p1_regress`). Rejected compressed formats on real-capture leaf: `Q4_4x32`,
  `INT8_1s`, and `SDOT4` (looser error bounds expanded candidate lists and slowed rescore).
- **P3-B exact z-fastest `X1` Q4_0 decode attention (`STRATA_PHOENIX_ATTN_DECODE=1`, accepted `6e91abd5`):**
  `attn_chunk_decode_x1_kernel` (64 threads, 1 chunk/CTA, 2,560 B LDS, `0` spills) reuses `x8::score_all<0>` (`9 × uint4`
  K loads, scalar-cache Q broadcast), dispatches `z`-fastest `(n_q, n_head_kv, n_chunks)` so W2 sibling queries share
  ~94% overlapping KV lines while hot in L2, and uses exact FP16-perm + `__fmaf_rn(..., -0.0f)` V dequant with 64-bit
  row indexing. Bit-identical to `attn_chunk_kernel<2, *, true>` (0/204,800 words in `p3b_parity` vs both `LANECELL=1`
  and `LANECELL=0`, incl. HIP graph, masked NaN row 0, ±0/subnormal scales). E2E 4K–196K sweep: **4K 38.50**,
  **32K 42.81** (PP **503.6**), **64K 42.23**, **128K 41.63** (exceeds original 32K baseline `41.62`), **196K 41.11 TG**
  (+4.11 TG vs baseline; 196K `code` **43.08**, `agentops` **36.84 TG**; 0/6,144 ABBA diffs, 0/1,280 sweep diffs,
  100% byte-identical SAVE/RESTORE/STOP). Rejected P3-B sub-variants: fused ticket merge `X1m` (`180.9` vs `113.5 µs`,
  atomic contention + single-CU merge) and `sched_barrier` inside `score_all<0>` (`248 B/thread` spills).
- **P3-A & P3-C rejected on `gfx1103`:**
  - `STRATA_NEXTN_GRAPH=1` (NextN HIP graph + device `ExpertPlan`): 0.00 ms steady-state speedup (`2.02/2.19 ms`
    both eager and captured) plus recapture spikes on `DraftVocabulary` growth; `rocprofv3`'s `0.88 ms` eager gaps on
    `stream=2` were profiler launch-interception overhead, not unprofiled CPU stalls. Reverted from `main`.
  - RDNA2 trunk fusion flags (`STRATA_ROUTE_DOORBELL` + `STRATA_FUSE_HITS` + `STRATA_FUSE_WAIT` ± `HEAD_MIX_MULTI` /
    `ONE_TOKEN_COMMIT`): −0.04 to −0.24 TG at 196K on `gfx1103`. Do not enable on Phoenix.
- **Remaining roofline (`rocprofv3`, Cutover 3 `6e91abd5`, 196K):** `48.35 ms` busy / `49.12 ms` wall (98.4% GPU busy);
  86.1% is DDR5 weight/state streaming (`Dense_GEMV` 40.0%, `MoE_all` 26.5%, `GDN_all` 19.6%), `QSA_select_P1` 4.6%
  (`2.25 ms`), `QSA_attn_X1` 1.8% (`0.86 ms`), `Engram_NVMe_wait` 1.5% (`0.72 ms`).
- **Evidence & live cutover:** [Goal report and Cutover 3 receipt](../H-qwen4-uma-long-decode-gfx1103/README.md).
