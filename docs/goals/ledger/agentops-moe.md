# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger) · [Qwen4 AgentOps baseline](agentops-prefill.md)

## Qwen4 AgentOps · Routed and shared MoE

### H-phoenix-native-routed-shape-split — real counts support distinct short and bulk dataflows

- **Verdict:** favorable BN16 leaf for short batched prefill; raster reorder near neutral.
  Initial wide resident weight decode is positive on the real layer-0 tape only.
- **Conditions:** pinned native R2, split UD-IQ3_S, 40 trunk layers, top-8 routes,
  original 64-row stock K3 tiles, 32K/196K matched-prefix appends.
- **Result:** at 196K/T128, 87.7% of tiles and 52.1% of rows are in tiles of no more
  than 16 live rows, including short expert tails. At T4096, 16.2% and 2.3%.
  78.7% of T4096 tiles belong to experts with multiple tiles; a cap-four grouping
  can eliminate up to 53.7% of repeated per-tile weight visits if the dataflow
  truly reuses weights (40.8% at T2048). This does not measure cache reuse or traffic.
  Paid T4095 L0 capture: wide GU + stock down **31.187→29.840 ms**, wide GU/down
  **31.240→29.630 ms** with identical H/Dm and guards. Streaming activation variants
  were closer to stock. Full-app and mixed-layer crossover remain open.
- **Revisit:** use actual route counts and captured activations to price narrow tile
  dispatch, wider accumulator capacity, and cache raster separately. Keep K3 FP16
  operands and FP32 accumulation fixed in those experiments.
- **Evidence:** [Captured routing](../H-qwen4-uma-agentops-gfx1103/README.md#captured-routing-distinct-narrow-and-large-append-problems).

### H-phoenix-native-compact-dm — narrow routed materialization, not residuals

- **Verdict:** positive paid leaf for large T; no gain established for tiny T.
- **Panel boundary (E2E):** versioned all-admitted-K3 BF16 removed the SAVE
  difference between one 2048-row and two 1024-row panels within one GEN on
  the tested tape; matched original BF16 at 2048. This does not cure cross-GEN
  seam differences or establish quality. [Panel and fixed-history probes](../H-qwen4-uma-agentops-gfx1103/README.md#bf16-on-every-admitted-k3-panel-the-tested-internal-cut-now-agrees).
- **Conditions:** original L0 IQ3_XXS/Q4_K, captured 196K route counts with synthetic X,
  native K3, BF16 only for private down output, FP32 accumulation and ordered combine.
- **Result:** paid T2047/T4095 **8.357 → 7.476 / 14.935 → 13.334 ms**;
  per-layer combined relative RMS difference about 0.047%, no overflow or guards touched.
  Logical Dm traffic halves; keep FP32 scratch reserve until fallbacks are understood.
- **Revisit:** large-only independent numerical policy and integrated PP/quality; avoid
  changing residuals, recurrent state, or short CPU/verifier paths.
- **Evidence:** [Routed leaves](../H-qwen4-uma-agentops-gfx1103/README.md#routed-leaves-driven-by-real-196k-appends).

### H-phoenix-shared-gu-consumer — keep the two shared projections private

- **Verdict:** positive original-weight leaf; combined end-to-end admission did
  not demonstrate a useful long-append gain. Keep it off.
- **Result:** paired original Q6_K GU → half SwiGLU with identical down charged
  **0.438→0.392 ms** T127 and **4.556→4.110 ms** T4095 (medians of two
  ABBA quartets). H/down same bits, FP64 and guards pass. T511/T2047 noisy.
  Keep stock arithmetic and do not infer a 40-layer aggregate from this leaf.
- **Stack check:** as a pair with Q5 S128 GDN output, 32K/T4096 **657.9→658.7
  PP** despite **17.5 ms** less router+shared and **9 ms** less GDN output.
  Cold 6144 **701.9→686.4 PP**; the apparent 4096-cold advantage is inside
  control-worker spread. IDs, W2 and checked committed payloads match.
- **Revisit:** isolate only one epilogue on a workload with substantial phase
  share; do not promote the pair off point-leaf improvements.
- **Evidence:** [Follow-up native leaves](../H-qwen4-uma-agentops-gfx1103/README.md#follow-up-native-leaves-and-c7-budget-confirmation).

### H-phoenix-k3-device-grouping — existing host overlap leaves little exposed work

- **Verdict:** defer the unbuilt stable device sort; no paid A/B result.
- **Conditions:** gfx1103 pinned native BF16 `c0d57332…`, all-mapped K3,
  append GPU rows 2047/4095, both B legs at retained 32K–196K.
- **Result:** `host grouping` rounds to **3 ms per pass**. The separate
  post-chunk draft/progress work is **40/85 ms**, not route packing. A
  bounded schedule would add roughly 98–100K empty workgroups per pass on
  the earlier R2 196K counts; neither that overhead nor the sort was timed.
- **Revisit:** show a removable queue gap not covered by the phase buckets,
  or a shape where the host path is on the critical path. Price stable
  packing and padded launches separately before promotion.
- **Evidence:** [Device-side route packing](../H-qwen4-uma-agentops-gfx1103/README.md#device-side-k3-route-packing--not-enough-exposed-work-in-the-trace).

### H-phoenix-native-routed-cohort-lds — cross-wave fragment handoff loses

- **Verdict:** reject this 32-output-pair split-cohort dataflow.
- **Conditions:** gfx1103 original IQ3_XXS GU / IQ3_S down, full real L0 bank,
  4,095 captured rows at 196K; same-ELF alternating ABBA/BAAB.
- **Result:** paid GU + stock down **30.877 → 44.420 ms**; H/Dm bits and
  canaries exact, no nonfinite values. **101 → 183 VGPRs**, **4 → 2** active
  blocks per multiprocessor. This does not invalidate the separate serial wide
  tile or other ways to reuse weights without the shared fragment barrier.
- **Revisit:** show lower issued handoff cost and enough resident waves, or use
  a different mechanism, not a second run with the same LDS exchange.
- **Evidence:** [Routed leaves](../H-qwen4-uma-agentops-gfx1103/README.md#routed-leaves-driven-by-real-196k-appends).

### H-phoenix-native-k3-odd-iu8-k256 — activation error blocks the wide dot

- **Verdict:** no HIP run for K256 one-byte operands under the frozen numerical gate.
- **Conditions:** laptop CPU replay of 4,095 original 196K L0 input rows and
  actual routes, 16 stratified experts, original IQ3_XXS GU / IQ3_S down;
  independent ggml decode plus FP64 chain.
- **Result:** pooled H/down relative RMS **0.0330/0.0410%** for the K3 FP16 model,
  **0.755/2.486%** with A8 alone, **0.970/2.648%** for the full variant. Fixed
  and adaptive odd-code shifts coincide; no clipping or nonfinite outputs.
  The A8-only arm already fails **0.2/0.3%**. No regression in speed was measured.
- **Revisit:** materially different activation representation, not a second
  weight-shift sweep at K256. [Evidence](../H-qwen4-uma-agentops-gfx1103/README.md#routed-leaves-driven-by-real-196k-appends).

### H-phoenix-native-k3-f16-odd-k256 — moving the base scale pays for another accumulator

- **Verdict:** no HIP for the full BN64 proposal. Static price, not a GPU loss.
- **Mechanism:** exact FP16 odd-times-grid lattice for IQ3, original FP16
  activations, FP32 WMMA K256 subtotal and one FP32 FMA with original GGUF
  scale. Not the A8 input scheme. IQ4_XS would need a separate RNE error gate.
- **Result:** optimistic 64 removed packed adds per lane/K256 versus 8
  scale gathers and 32 FP32 FMAs on full BN64, before reset/setup. Predicted
  VGPRs exceed the 128 ceiling for four CTAs unless enough live state is
  removed elsewhere. No new numeric replay or elapsed-time claim.
- **Revisit:** show a reduction/state schedule that avoids the extra live
  accumulator without duplicating quant decode, then pay the same real routes.

### H-phoenix-native-k3-sign-permute — centered-byte fold still adds VALU

- **Verdict:** no HIP for the simple register-only sign port from gfx1031.
- **Result:** packing `128 ± grid` is exact without inter-byte borrow for the
  admitted nonzero codebook. Two words cost at least eight vector operations
  instead of six plus one sign-LDS read; later half conversion remains.
  This is a static estimate, not a timed loss on gfx1103.
- **Revisit:** price a different bank-friendly layout on native IQ3_S GU;
  avoid attributing the gfx1031 MMQ result to this FP16 dataflow.

### H-phoenix-native-iq4-xs-pair-lut — compact lookup still needs eight LDS reads

- **Verdict:** no HIP for the simple pair LUT on the original byte layout.
- **Result:** stock half decode is 64 instruction sites per lane/K32 before
  metadata; a 1 KiB pair LUT trades about 20 VALU sites for eight dependent
  LDS reads. The ~160-site whole loop limits that static estimate; it is not
  a timing or occupancy prediction. Direct on-disk byte indexing pairs
  K with K+16, not adjacent half values. A sparse 16 KiB LUT risks residency.
- **Revisit:** show a more useful index/load dataflow or overlapping LDS
  latency, not merely a different lookup width. Keep half scale, native
  WMMA order, and FP32 accumulation; don't port legacy MMQ.


### H-phoenix-native-k3-sign-pair — narrower gather, small paid gain

- **Verdict:** hold under the frozen 1.5 ms/layer gate, despite exact GPU bits.
- **Result:** **MICRO** original L8 IQ3_S GU + stock IQ4_XS Down, real 196K
  4,095-row input and 256-expert bank, **0.844 ms** median paid saving. The
  sign gather shrinks b128→b64, LDS 15,360→13,312 B, 107 VGPRs unchanged;
  the two grid lookups remain. No basis to multiply conflict% by GPU time.
- **Revisit:** solve both indexed gather streams or widen actual layer
  coverage with a materially different layout before paying for integration.

### H-phoenix-native-k3-wide-iq3s — fewer tiles, below the paid gate

- **Verdict:** hold. Extending the serial 128-token GU to IQ3_S does not
  clear 1.5 ms per tested layer. Do not extrapolate to IQ4_XS GU.
- **Result:** **MICRO** 780M, same original L8/196K 4,095-row route and
  activation tape as the IQ3_S sign-pair experiment. GU tiles 666→425,
  155 VGPRs, 24,576 B LDS, no scratch. GU + unchanged IQ4_XS FP32 Down
  saves **1.255 ms** paired median (1.212–1.286 ms); H/Dm and guarded
  transition cases exact. No paid BF16 combine or E2E.
- **Evidence:** [native LDS layout screens](../H-qwen4-uma-agentops-gfx1103/README.md#native-lds-layout-screens-qk2-clears-the-gate-iq3_s-sign-pairs-do-not).

### H-phoenix-native-k3-xreuse4 — X reuse doubles accumulator pressure

- **Verdict:** no device launch. Four-wave BN64 IQ3_S with two output
  groups per wave cuts repeated LDS X addresses, but pinned gfx1103
  device compilation uses **189 VGPRs / five estimated waves per SIMD**
  (stock 107 VGPRs), outside the ≤168 / ≥6 gate. Do not select or infer
  output parity from the unchanged per-output K16 order.
- **Revisit:** shorter live accumulator or decode ranges without extra
  product traffic, not a larger CTA retaining the same live state.
- **Evidence:** [native K3 register screen](../H-qwen4-uma-agentops-gfx1103/README.md#routed-activation-reuse-hits-the-register-limit).

### H-phoenix-native-k3-iq3s-subnormal — real L8 gain below the gate

- **Verdict:** no integration. Original IQ3_S p4, unchanged FP16 operand
  math and IQ4_XS Down, real T4095 196K L8, two actual GU launches.
- **Result:** 659 fast tiles, seven stock fallback tiles. Corrected GPU
  code matches H/Dm bits and guards; **1.197 ms** paired full-chain gain
  plus **1.93 µs** extra host packing, short of the **1.5 ms** gate.
- **Reusable finding:** the initial Clang 24 build narrowed the lifted
  odd factor itself to FP16, yielding Inf and all-NaN fast outputs. Check
  emitted operand precision; explicit FP32 VGPR materialization fixes
  this case. Do not retry the same precision/shift or infer append PP.
- **Evidence:** [signed-subnormal K3 price](../H-qwen4-uma-agentops-gfx1103/README.md#signed-subnormal-k3-decode-saves-120-ms-on-one-real-layer).

### H-phoenix-native-k3-wide-three-formats — FP32 width wins; packed sums fail the precision gate

- **Verdict:** accept exact FP32 width for integration screening only;
  reject the tested full-K packed FP16 sum. No end-to-end conclusion.
- **Result:** original 196K/4,095-row L0/8/16 chains on gfx1103 with BF16
  Down and a fixed-weight combine proxy: bitwise FP32 BN128 savings
  **2.50/2.19/1.50 ms**; packed FP16 **3.93/3.83/2.56 ms** but
  **0.560–0.604% H, 0.585–0.688% Dm** relative RMS. No nonfinite/guard
  errors. Pack width does not account for the whole speedup; compare to the
  exact BN128 control. The prior single-format GU-only leaf omitted the
  Down/packing effects.
- **Revisit:** use FP32 wide as the exact comparator; change accumulator
  lifetime without accumulating the full K in FP16. Do not extrapolate leaf
  time directly to PP.
- **Evidence:** [structural routed cycle](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#structural-routed-cycle-wider-register-reuse-with-precision-separated).

### H-phoenix-native-k3-delivery-and-retirement — narrower handoffs do not accelerate the paid chain

- **Verdict:** no integration for striped transit, register-only Down stores,
  K32 ping-pong, output-slab retirement or GU/Down launch cohorts. Keep the
  exact BN128/64 span as the positive routed result.
- **Conditions:** low-power gfx1103, original L0/L8/L16 banks, real
  196K/T4095 inputs, BF16 Dm and paid FP32 slot gather, alternating GPU-event
  ABBA/BAAB. Every checked output bit and canary matches.
- **Result:** K64-striped transit loses **0.36–0.44 ms** against stock; X-only
  loses **0.51–1.01 ms**. Against wide, register Down stores lose
  **0.22–0.36 ms**, ping-pong K32 loses **2.58–3.02 ms**. Down slabs of 512/128
  columns lose **0.52–0.92 / 12.78–15.32 ms**; 16 GU/Down tile cohorts lose
  **1.60–2.28 ms**. These differences are between paired medians within each
  leaf suite, not integrated wall-time predictions.
- **Revisit:** show a reduction in issued operand work or delete mandatory
  Dm traffic; shrinking the retirement interval or moving the same bytes
  between LDS and lane exchanges is not sufficient.
- **Evidence:** [structural routed cycle](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-routed-span-and-delivery-controls).

### H-phoenix-native-k3-compact-half-lut — less decode arithmetic, slower chain

- **Verdict:** no integration. Do not retry the same wider LDS lookup.
- **Conditions:** low-power gfx1103; exact BN128/64 control, L0/L8 original
  full banks and real deep T4095 route tapes, paying BF16 Down and combine.
- **Result:** local binary16 magnitude lookup and packed sign masks keep
  the same global image and outputs bitwise, but lose **0.919/0.584 ms**
  on L0/L8. All settled quartets lose, guards and canaries pass.
- **Revisit:** remove dependent loads or enable materially different
  register reuse without returning to a widened global weight image.
- **Evidence:** [structural cycle](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-exact-span--selector-transpose-6742-pp-at-196k),
  `k3-compact-lut-v1/{COMPLETE,guard-L0-lut,guard-L8-lut}`.

### H-phoenix-native-k3-combine-hc-retire — deleting `bo` does not repay serial HC rows

- **Verdict:** no integration for the one-token-CTA sequential HC consumer.
- **Conditions:** low-power gfx1103; same-ELF span + selector transpose,
  both arms with 32K primer and identical 195,880-token B roots; +4,096 ABBA.
- **Result:** eliminate the FP32 combine buffer on 38 trunk layers;
  first-depth **676.1 → 671.4 PP**, repeat **671.9 → 667.7 PP**.
  Greedy IDs, W2 and finish match; guard passes. The route BF16 Dm
  stream remains, and no full-state or task qualification was attempted.
- **Revisit:** remove substantially more mandatory traffic or show a
  retirement layout that retains independent HC parallelism.
- **Evidence:** [structural cycle](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-exact-span--selector-transpose-6742-pp-at-196k),
  `k3-hc-retire-paid-v1-result{,-guard}`.

### H-phoenix-native-k3-nibble-lift — exact code lift saves repeat decode, not yet integrated

- **Verdict:** two positive paid IQ3 leaf controls; no model-wide dispatch result.
- **Conditions:** low-power gfx1103; original 256-expert L0/L8 weights and
  real 196K/T4095 inputs, same BN128/64 F32 accumulation and BF16 Dm.
- **Result:** same-size row-16/K64 byte permutation saves **0.30–0.39 /
  1.00–1.02 ms** in settled quartets. The 4.1875-bit nibble image (up from
  3.0625/3.4375) saves **1.85–1.87 / 2.58–2.84 ms** in separate settled
  quartets. The lift keeps the exact signed IQ3 magnitudes and scales but
  bypasses separate IQ3 grid/sign LUTs; not a new quantization. All H, Dm,
  combine and canaries match. Conversion, memory and decode not priced.
- **Revisit:** one admissible backing layout, or a bounded lift whose cost
  and overlap are paid. Add non-IQ3 coverage before claiming whole-chain gain.
- **Evidence:** [structural cycle](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-exact-span--selector-transpose-6742-pp-at-196k),
  `k3-compact-lanes-v1`, `k3-nibble-lift-v1`.

### H-phoenix-native-k3-independent-waves — skipping staged X/H is much slower

- **Verdict:** no integration for duplicated canonical global activation loads.
- **Conditions:** low-power gfx1103; archived real L0/L8/L16 near-cap T4095
  panels. Exact FP32 BN128/64; same weight image within each pair (lifted
  IQ3 at L0/L8, original IQ4_XS/Q4_K at L16), same BF16 and combine.
- **Result:** remove main-loop CTA barriers, keep the same output layout.
  Settled B-minus-A **14.51–14.57 / 14.55–14.63 / 15.17–15.20 ms**;
  all output bits and canaries match. Not a rejection of removing a
  barrier while still sharing one copy of each operand.
- **Revisit:** show a shared ingress that retains the original load reuse.
- **Evidence:** `k3-independent-waves-v1/{COMPLETE,guard-L*-direct}`,
  [structural cycle](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-exact-span--selector-transpose-6742-pp-at-196k).

### H-phoenix-native-k3-k64-double-bank — one shared ingress barrier saves a little

- **Verdict:** accept small exact leaf gain from K64 LDS double bank, not
  from reordering the low and high products across N16 accumulators.
- **Conditions:** low-power gfx1103; exact original-byte BN128/64 and
  BF16/slot-combine, actual 196K/T4095 L0/L8/L16. Stable quartets only;
  the first A of each series was anomalously slow.
- **Result:** K64 double-bank saves **0.26–0.34 / 0.21–0.24 / 0.21–0.27 ms**,
  whereas K16 product interleaving loses **0.48–0.57 / 0.71–0.77 /
  0.73–0.79 ms**. Bitwise H/Dm/combine and guards. Unlike the failed K32
  ingress, K64 matrix and weight grouping are unchanged.
- **Evidence:** `k3-wmma-interleave-v1/{COMPLETE,guard-L*}`.

### H-phoenix-native-k3-signed-grid — original-byte lookup wins are small and format-dependent

- **Verdict:** no integration. Original IQ3 bytes, SGN-normalized LUT replacing
  both sign expansion and magnitude gather; not the separate FP16 magnitude
  and sign-mask LUT.
- **Result:** L0/L8 196K/T4095 chain, matched BN128/64 and postops. Signed-byte
  form loses **0.02–0.07 ms** on L0 and saves **0.21–0.28 ms** on L8; signed
  half form saves **0.16–0.27 ms** on L0 and loses **2.57–2.72 ms** on L8.
  Bitwise outputs and canaries; settled quartets, low-power gfx1103.
- **Evidence:** `k3-signed-grid-v1/{COMPLETE,guard-*}`.

### H-phoenix-native-k3-span192-256 — less repeated weight delivery, slower compute

- **Verdict:** reject larger exact FP32 spans on this 8-wave mapping.
- **Conditions:** same real original three banks and T4095/196K routed replay;
  split by actual expert counts, leave BN64 and BN128 on short/remainder spans.
- **Result:** BN192 loses **6.84–6.90 / 7.93–8.03 / 8.17–8.20 ms** (L0/8/16),
  BN256 loses **9.00–9.03 / 10.58–10.73 / 10.00–10.05 ms**. Outputs match
  bitwise; guards clean. No E2E run for either rejected plan.
- **Revisit:** meaningfully less accumulator live state or different reuse
  without these per-cell FP32 register costs; not broader tail geometry.
- **Evidence:** `k3-span-256-v1/{COMPLETE,guard-*}`.

### H-phoenix-native-k3-bf16-block-retire — earlier packing and grouped retirement are format-sensitive

- **Verdict:** no selected epilogue. Packing BF16 before the block exchange
  and issuing vector8 stores for 32/64 token rows at a time avoids some
  barriers, but is not a material chain win. Original weights, BN128/64.
- **Result:** settles at +0.17–0.21 ms on L8, loses 0.22–0.29 ms on L0 and
  0.06–0.19 ms on L16. Three real 196K/T4095 layers; bit parity and canaries.
- **Evidence:** `k3-bf16-retire-block-v1/COMPLETE`, clean guards.

### H-phoenix-native-k3-half-scale-formation — removing FP32 metadata round-trips does not pay

- **Verdict:** reject standalone half-scale formation. For finite original
  blocks the small scale coefficient is exactly representable in half, so one
  packed half multiply emits the same FP16 scale/bias. K16 ordering unchanged.
- **Result:** 0.01–0.19 ms losses on three installed native format pairs.
  Combining it with K64 double-bank saves 0.06–0.32 ms vs stock, no better
  evidence than double-bank alone. All outputs and guard words bitwise.
- **Evidence:** `k3-scale-direct-v1/COMPLETE`, clean guards.

### H-phoenix-native-k3-k128-direct-ingress — same weights, selective route gain

- **Verdict:** eligible for an integrated screen, not runtime selection yet.
  Two K64 segments use one directly staged K128 activation tile; no doubled
  live FP16 operands across iterations, original quant bytes and K16 products.
- **Result:** settled L0/L8/L16 gains **0.39–0.40 / 1.11–1.28 / −0.09 to
  +0.01 ms**. All H, Dm, combine bits and canaries match. Not a PP price or
  an IQ4_XS→Q4_K improvement. This is native K3, not the earlier MMQ K128 plan.
- **Evidence:** `k3-k128-direct-stage-v1/COMPLETE`, clean guards.

### H-phoenix-native-k3-token-major-retire — better combine locality does not pay for scatter

- **Verdict:** reject both tested token-major layouts. The claim that the
  ordered combine would repay scattered Down retirement now has a paid test.
- **Result:** with the true-size BF16 vector gather and original order,
  expert→token/rank costs **0.14–0.31 ms** extra on all three original pairs;
  interleaving the eight ranks by D128 increases losses to **0.45–0.66 ms**.
  Reads/writes remain mandatory; exact H/Dm/combine, clean canaries and guards.
- **Evidence:** `k3-token-retire-v1/COMPLETE`.

- **Integrated ingress follow-up:** selective K128 plus K64 double-bank on the
  exact span+selector baseline measured **673.6→678.7 PP first**,
  **669.6→675.7 PP repeat** at 195,880/+4096. Details, outlier and attribution:
  [strategic reset](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-selective-ingress-6787-pp-at-196k).
  This is a joint policy; no independent E2E speed claim for either ingress.

### H-phoenix-native-k3-fixedpoint-retire — Dm eliminated, global rank updates cost more

- **Verdict:** no selected policy. Deleting the BF16 Dm buffer and ordered
  gather is not a win with one global atomic per weighted rank contribution.
- **Conditions:** real 196K/T4095 L0/L8/L16 banks/captures, unequal
  diagnostic weights, BF16-rounded terms, bounded Q23 accumulation with a
  charged clear and FP32 unpack. Not live router weights or exact residual math.
- **Result:** exact H; combine relative RMS **0.00030–0.00041%**. The first
  control was slow; settled direct-register quartets lose **3.40–3.92 ms**,
  LDS-coalesced quartets lose **0.94–1.18 ms**. Canaries, term bound and guards
  pass. Do not retry per-rank global atomics without less issued update work.
- **Evidence:** `k3-fixedpoint-retire-v1/{COMPLETE,bench.log,guard-*}`,
  timing log `33834717…`.

### H-phoenix-native-k3-16wave — sharing activation across more output rows loses

- **Verdict:** reject 512-thread output-row supertiles. No extra accumulator
  chains per lane, unlike the previous multi-output wave experiments.
- **Conditions:** full paid IQ3_XXS, IQ3_S, IQ4_XS chains on real deep panels.
  Matched BN128/64 and ingress policy; double paired GU rows or Down rows
  per CTA, not N/token expansion. All output bits and canaries match.
- **Result:** after the first cold quartet, GU-only loses **2.55–6.00 ms**,
  Down-only **1.40–2.67 ms**, paired **4.57–7.59 ms**. Keep the 8-wave mapping
  over these 16-wave variants on gfx1103; less global activation reuse did
  not mean lower latency. No E2E run.
- **Evidence:** `k3-16wave-v1/{COMPLETE,guard-*}`, guard `[]` for all nine cases.

- **Inverse wave-count control:** 128-thread tiles halve output rows and
  allow finer block placement, but cost **6.19–13.15 ms** across the same three
  paid chains with both stages changed. Each stage loses separately too,
  after cold controls. Bitwise H/Dm/combine and guards pass.
  `k3-4wave-v1/{COMPLETE,guard-*}`. No wave-count sweep under the same plan.

### H-phoenix-native-k3-aligned-fetch — alignment hints alone do not cut the routed path

- **Verdict:** no dispatch change. Original 196K L0/L8/L16 banks on the
  selective-ingress plan, identical H, BF16 Dm, ordered combine proxy and
  canaries. IQ3 alternates proven-aligned dwords with half pairs; IQ4_XS
  and Q4_K use the proven 8/16-byte payload alignment.
- **Paid settled pairs:** L0 saves **0.06–0.11 ms**; L8 ranges **−0.07 to
  +0.01 ms** and L16 loses **0.04–0.17 ms**. This changes neither logical
  read count nor cross-row layout. Receipt `k3-compact-aligned-ingress-v1`.

### H-phoenix-native-k3-branchless-fragment — unmasked tail work and shorter B scopes lose

- **Verdict:** no integration. Full tile loop, independent K16 activation
  reads, same ascending FP32 WMMA order, activation ingress and original
  compact weights, including on partial tiles whose extra rows are zero.
- **Paid settled pairs:** routed leaf loses **9.50–9.58 / 9.10–9.25 /
  7.52–7.71 ms** on L0/8/16. Bitwise H/Dm/combine and clean guards.
  This measures the combined schedule, not the separate cost of the guards
  or the load lifetimes. `k3-compile-fragment-v1/COMPLETE`.

### H-phoenix-native-k3-untraced-control — selective ingress remains a small warm gain

- **Verdict:** no instrumentation explanation for the remaining wall gap.
  Same ELF, 32K primer, B roots, transposed selector, span and W2 on both
  arms; no prefill GPU timeline. Turning on selective ingress takes the
  deep ABBA mean **674.3→674.9 PP**, repeat **670.5→671.3 PP**; pairs
  **+20.1/−9.8 ms** first, **+13.3/+1.2 ms** repeat. All IDs, admission,
  acceptance and finish match. Use the spread across both traced and
  untraced controls; the earlier ~55 ms is not a guaranteed wall gain.
- **Evidence:** `k3-activation-untraced-v1-result{,-guard}`, report
  `d5f4685c…`, guard `[]`, serving restored. The >700 PP 32K primer is
  not the near-cap target.

### H-phoenix-native-route-mass — negligible Qwen4 rows at a small omission budget

- **Verdict:** no small-mass pruning candidate. Real 195,880/+4096 B trace,
  all 40 MoE layers and all 4,095 batched rows, original top-8 normalized
  router weights read back as BF16. An oracle that drops the smallest
  weights while staying within each row's budget removes **0.066%** of
  assignments at 4% mass, **0.507%** at 6%, and **3.110%** at 8%.
  Removing **22.0%** of assignments takes a budget as high as 20% mass;
  the trace does not show downstream error or task safety for that policy.
  These are row counts, not measured speed or ceilings accounting for tile
  rounding. Do not copy Inkling's cold-expert threshold to this router.
- **Evidence:** `k3-route-mass-v1-result{,-guard}`, report `9a5735ed…`,
  all 16 B IDs match; capture is instrumented and not a PP comparison.

### H-phoenix-native-k3-nibble-live — four live IQ3_S side banks fail to transfer the replay win

- **Verdict:** no integration. Original B roots, selective-ingress span +
  transpose in both arms, four IQ3_S GU layers (L8–11) using 1.047 GiB mapped
  4.1875-bit/weight image in B. Same ELF, 32K primer then 196K and repeat.
- **Result:** check dispatch on all four layers and exact 16 IDs/W2/finish.
  First deep **675.73→675.83 PP**, repeat **672.14→671.86 PP**; negligible
  matrix phase change, 2.00 / 6.57 s one-time paid pack. The offline packed
  replay gain does not predict this worker. Disk-backed replacement rather
  than additional pins, or a more compact consumer cost, would be a changed
  premise; repeating the warmed duplicate cache is not warranted.
- **Evidence:** `k3-nibble-live-paid-v1-result{,-guard}`, report `7ace83a4…`,
  guard `[]` and service restored. `k3-nibble-live-v1/build.py` produces the carrier.

### H-phoenix-native-k3-parallel-hc-retire — parallel rows improve phase, not reliably wall

- **Verdict:** no selected addition. The per-token CTA eliminates `bo` and
  keeps original Dm and normalization order; parallel groups differ from
  the earlier serial HC rows. Same ELF, selective ingress enabled, 32K
  primer, 196K/T4096 with repeat, guarded ABBA for each group count.
- **Result:** four-group combine saves 23–39 ms on first and 24–35 ms on
  repeat; wall savings −43/+53 and −32/+58 ms, respectively. Two groups
  save 10/82 ms repeat but one first leg is a 6.925 s outlier, and the
  remaining B first leg splits the controls. IDs, W2 and finish equal.
- **Evidence:** `k3-hc-parallel-retire-g{2,4}-paid-v1-result{,-guard}`,
  reports `549f52a9…` and `e17235e9…`, `COMPLETE`, service active afterward.

### H-phoenix-native-k3-sign-xor — compact sign operations save a fraction of a millisecond

- **Verdict:** no selected addition. Packed-half sign XOR on original
  IQ3 bytes preserves H/Dm/combine on the three near-cap banks. Settled
  saves 0.14–0.21 ms L0 and 0.14–0.15 ms L8; L16 neutral. A pre-expanded
  FP16 magnitude-table and sign-XOR variant loses 2.53–2.61 ms L0 and
  0.60–0.67 ms L8 exactly. Control already includes the selected staged
  activation layouts. Neither changes the principal traffic.
- **Evidence:** `k3-compact-sign-xor-v1/COMPLETE`, `e3af9215…`.

### H-phoenix-native-k3-exact-span-bins — eliminating inactive predicates costs more

- **Verdict:** reject fixed 16-row-specialized stock-width span bins.
  Exact H/Dm/combine on original L0/L8/L16 near-cap banks; T4095 settled
  costs +6.30–6.45 / +6.70–6.84 / +6.96–7.02 ms, respectively.
- **Evidence:** `k3-exact-span-bins-v1/COMPLETE`, `f1d3dadd…`.

### H-phoenix-native-k3-dm-i8-groups — less traffic does not pay for in-epilogue quantization

- **Verdict:** reject group16/32 INT8 Dm with FP32 scales. Both groups
  quantize rounded BF16 in the existing Down epilogue and keep ordered
  vector4 combine; no extra matrix pass. Dm falls to 62.5%/56.25% of BF16 bytes.
- **Result:** near-cap original L0/L8/L16 GU→Down→combine settled pairs
  neutral or +0.03–0.27 ms; H exact; Dm/combined relative RMS 0.48–0.64% /
  0.37–0.52% on unequal diagnostic weights and actual assignments. All guards
  and canaries pass. Exclude cold first A in each ABBA.
- **Evidence:** `k3-dm-group-i8-v1/COMPLETE`, `630f9016…`.

### H-phoenix-native-k3-packed-short-sums — K-split improves accuracy, not the paid cost

- **Verdict:** no integration. Separate packed-FP16 contiguous K sums plus
  FP32 fold, no full-K half dependency. Same selective ingress control,
  three gfx1103 original near-cap banks and paid BF16 Dm plus ordered combine.
- **Result:** two parts gain at most 0.13 ms settled, H/Dm relative RMS
  0.34–0.42%/0.41–0.51%. Four parts reduce that to 0.20–0.29%/0.30–0.39%
  but lose 5.02–7.47 ms. Guard/canaries clean. Do not retry contiguous
  split-K packing without substantially different live ranges or reuse.
- **Evidence:** `k3-half-split-k-v1/COMPLETE`, `7132d066…`.


### H-phoenix-native-k3-k256-header-hoist — reuse unchanged scale headers within a block

- **Verdict:** selective measured leaf win; carry only IQ4_XS→Q4_K
  BN64/128 to worker test. Uses original weights, staged act, H, BF16 Dm
  and slot gather. Reuses K256 header registers across four stages.
- **Result:** settled L16 **−1.31–1.37 ms**; mixed-bank L0/8 within 0.08 ms
  either way. Centered IQ4 LUT alone **−0.09–0.25 ms** L16, not selected.
  Bitwise outputs and canaries on all three original T4095 banks. Cold
  first quartet excluded. Clean guards.
- **Evidence:** `k3-k256-headers-v1/COMPLETE`, `guard-L16-header/command.log`.
- **Paid integration:** GU only (Q4_K Down was unreachable in the GU
  dispatch; the 16 witnesses were selection logs). L16–31, own roots and 262,144 cached
  Engram rows in both arms. ABBA+BAAB first **703.23/705.14 PP** vs
  **700.91/701.87**; repeat **696.89/699.41** vs **699.84/697.42**.
  Routed phase falls, repeat wall mixed. All 16 witnesses, deep IDs,
  W2 and guard pass; experimental only. Receipts
  `k3-k256-headers-paid-v1{,-baab}-result/COMPLETE`.

### H-phoenix-k3-role-quartet — select header reuse and unroll independently
- **Verdict:** original routed banks, exact H/Dm/combine. Reuse on L0 saves
  1.23–1.29 ms; unrolling instead loses 0.91–0.95 ms. On L16 unroll saves
  0.32–0.39 ms over both-role hoist. L8 within 0.08 ms. Layer selection
  logs alone cannot qualify launch paths; count GU and Down separately.
- **Evidence:** `k3-k256-constant-quartet-v1/COMPLETE`, `f5acdb52…`.
- **Paid two-role integration:** after correcting the Down dispatch and
  counting launched tile spans for GU and Down independently, same-ELF
  ABBA **699.54→704.03 / 697.24→702.66 PP**. Routed matrix −18–26 ms
  first and −18–24 repeat, one slower repeat wall pair. Same deep IDs,
  W2 7/7. `k3-role-pair-v1-result/COMPLETE`, `e8ec5d80…`.
- **Reversed BAAB:** 702.28→709.61 / 700.92→707.93. Pooled with ABBA,
  **700.91→706.81 / 699.08→705.29 PP**. All eight deep pairs reduce
  routed matrix plus combine by 8–40 ms, including the host join; seven
  reduce wall. Seven of eight B visits exceed 700 individually. Same-tape
  32K primer, own H13/carry roots only, not a release certificate.
  `k3-role-pair-v1-baab-result/COMPLETE`, `3ac46849…`.
