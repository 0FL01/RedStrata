# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger) · [Qwen4 AgentOps baseline](agentops-prefill.md)

## Qwen4 AgentOps · GDN and dense projections

### H-phoenix-quad2c-vopd — scheduling and lower-cost lane exchange improve resident GDN

- **Verdict:** positive guarded leaf for `vopd_perm`; native-stack and deployed-C7-schedule
  trials have different outcomes. Reject `clause_stagger`
  under the same compiler and geometry.
- **Conditions:** `gfx1103`, ROCm 10.2/clang 24, q4_lite Wave32, default register-resident quad2c
  (not the older scalar recurrence), nonzero FP32 state and synthetic inputs.
- **Result:** **MICRO** 0 → 11 K-dot dual FMAC pairs, 224 → 204 VGPRs, no scratch. Replace six
  LDS bpermutes and drop two identity ones; **4.254 → 3.825 ms** at T1025 and
  **11.532 → 10.478 ms** at T4097. Bitwise state, raw and norm FP32/FP16, signed zero, canaries
  incl. split windows. `max-ilp` alone ~4.5% paired gain. `max-memory-clause` + stagger loses
  at both lengths (despite 183 VGPRs); occupancy estimates alone are not useful dispatch rules.
- **E2E (separate deployed-C7 control):** 196K/+4096 recurrence 464/451 → 423/424 ms;
  total PP time 8603/8565 → 8543/8594 ms. No consistent long-append wall win. All eleven
  jobs match IDs/W2/finish but the prefix-building B worker differs in two 32K output SAVE
  payloads from the fresh B and both A workers. Retained replay found only the first
  **unconsumed** Q4 cell (35055 / 37103) and checksum changed. Fresh C7 and fresh B
  payloads agree. This is not a committed-state regression or a long wall win; keep C7. See
  [C7 schedule-only ABBA](../H-qwen4-uma-agentops-gfx1103/README.md#c7-with-only-the-vopd-schedule-repeat-save-gate-failed).
- **Revisit:** keep the scheduler local to the recurrence TU; do not extend leaf timing to
  unrelated kernels, wall PP or a SAVE compatibility guarantee.
- **Evidence:** [Live dev and native leaves](../H-qwen4-uma-agentops-gfx1103/README.md#live-dev-and-native-leaves-december-10-follow-up).

### H-phoenix-gdn-projection-consumer — fuse causal conv, leave Z on a plain epilogue

- **Verdict:** positive guarded leaf for a conv/L2 consumer; no reliable paid win for prepacking.
- **Conditions:** `gfx1103`, ROCm 10.2, low-power, original split layer-0 Q5_K QKV/Z, K1 WMMA,
  synthetic FP16 X with nonzero history, standalone conv/L2 baseline.
- **Result:** **MICRO** projection+conv+L2 **16.28 → 13.99 ms** (T2048) and
  **32.83 → 28.01 ms** (T4096); short/ragged and history bitwise after fixing FMA order,
  with only six boundary rows/tile stored as raw. Q5_K K32 prepack paid **16.36/16.42 ms**
  vs **18.78/13.52 ms** direct at T2048, no stable gain against the warmed control.
- **Revisit:** integrate the fused consumer, charge real input production, history and
  recurrence. Do not add a per-use 27 MiB pack pass unless a new layout pays even when
  direct K1 is fully warm.
- **Evidence:** [Guarded frontier and projection leaves](../H-qwen4-uma-agentops-gfx1103/README.md#r1-saved-frontier-diagnosis-and-combined-projection-leaves).

### H-phoenix-fused-projection-admission — a chunk length is not a tensor stride

- **Verdict:** corrected in the isolated stack. The first R3 ABBA did not exercise its
  candidate and does not qualify fused arithmetic or timing.
- **Result:** both arms streamed the ordinary path even with correct effective bulk T and
  distinct keys. The local chunk `C` shadowed width 8192 in the shape and seam-capacity
  guard. Using the compiled channel count restored dispatch. Fusion-only cold 4096
  moved **637.5 → 652.8 PP**; the later paid long matrix required all four kernel
  witnesses and is recorded under H-phoenix-native-dense-stack.
- **Evidence:** [R3 no-op](../H-qwen4-uma-agentops-gfx1103/README.md#integrated-projection-dispatch-check--first-run-was-a-no-op),
  [corrected cold screen](../H-qwen4-uma-agentops-gfx1103/README.md#combined-projection-integration--cold-screen-not-long-qualification).

### H-phoenix-dense-register-superblock — pay once to load original bit planes

- **Verdict:** positive guarded leaves for large K1 Q5_K and two Q6_K shapes, not a cutover.
- **Conditions:** gfx1103/ROCm 10.2, low-power, original split UD-IQ3_S, seeded FP16 X,
  K1 FP16 operands/FP32 accumulation, same-ELF HIP-event ABBA and BAAB.
- **Result:** same-bit Q5_K QKV/Z **13.762→12.523 / 27.516→25.146 ms** at T2048/T4096;
  Q6_K Q **9.379→8.601 / 19.017→17.507**, QSA out **5.548→5.201 / 11.099→10.402 ms**.
  Q6_K Q loses at T128/257, QSA out not a stable short win. No global repack or extra
  launch. Follow-up original Q5_K GDN out K4096/N2048: S128 **4.468→4.206 /
  9.463→9.089 ms** at T2048/T4096, BN64 slower there. At T257 A128→S64
  **0.788→0.684 ms**. Same bits across all widths. Integrate and price whole
  appends before selecting dispatch.
- **Evidence:** [Paid dense leaves](../H-qwen4-uma-agentops-gfx1103/README.md#paid-register-held-dense-leaves-and-a-real-tool-return-miss).

### H-phoenix-native-dense-stack — pay for the fused and resident paths together

- **Verdict:** faster integrated experimental R4 on large 32K/196K appends; not deployed.
- **Conditions:** same gfx1103 ELF `90d6e11b…`, original UD-IQ3_S, low-power, guarded ABBA,
  all four runtime dispatch witnesses, copy-isolated policy SAVE files.
- **Result:** T2048/T4096 PP **609→646 / 615→648** at 32K, **553→578 / 569→595**
  at 196K; 14 jobs with identical greedy/sampled IDs, finish, W2 counts and six SAVE
  payloads. Nearly flat at T32/T512. Cold reaches 677 PP; control cold timing noisy.
  Cross-restore rejects without modifying the loaded same-policy state.
- **Revisit:** use this as a same-arithmetic large-shape R&D baseline, with the C7
  shipping engine still the independent quality control. Do not book all leaf wins again.
- **Evidence:** [Integrated dense stack](../H-qwen4-uma-agentops-gfx1103/README.md#integrated-dense-stack--confirmed-on-long-appends).

### H-phoenix-gdn-norm-wave — preserve math, elide the unconsumed normalized image

- **Verdict:** positive norm-only leaf; full-head resident fusion loses.
- **Result:** wave32 exact-FP16-only norm **3.231→2.132 ms** T4097, including signed zeros
  and underflow; no FP32 recurrent state change. Full-head recurrence+norm vs VOPD plus
  official norm **13.564→14.412 ms**, exact but slower.
- **Revisit:** gate half-only storage by the proven prompt output consumer and price full
  recurrence+projection. Don't retry full-head fusion without materially different work
  ownership that preserves resident concurrency.
- **Evidence:** [GDN norm leaves](../H-qwen4-uma-agentops-gfx1103/README.md#gdn-norm-output-ownership-matters-more-than-fusion).

### H-phoenix-gdn-split-dot-chains — fewer ISA stalls did not pay

- **Verdict:** rejected at long T on gfx1103 with the current schedule.
- **Conditions:** pinned clang24, VOPD resident quad2c + stock norm, fixed four
  contiguous FP32 FMA chains, no change to state layout or recurrence formula.
- **Result:** split-window/canaries/FP64 PASS within the new arithmetic, but
  T4097 full **13.624→13.608 ms**, recurrence-only **10.786→10.960 ms**;
  T1025 full ~0.7% faster. Do not trade state arithmetic for this result.
- **Evidence:** [Follow-up native leaves](../H-qwen4-uma-agentops-gfx1103/README.md#follow-up-native-leaves-and-c7-budget-confirmation).

### H-phoenix-native-gdn-bf16-stack — phase wins outpace total cold gains

- **Verdict:** native opt-in stage; crosses 700 PP on one repeated cold
  screening series, not sustained on every run and not a cutover.
- **Conditions:** same gfx1103 pinned ELF, dense stack on both sides; enable
  resident VOPD, exact-half norm and explicit large-routed BF16 Dm together.
- **Result:** 32K/T4096 **636→652 PP**, recurrence **491.5→407.5 ms** and combine
  **515.5→449.0 ms**; cold 6144 **667→671 PP** with more control spread than gain.
  Same-policy IDs, W2 and SAVE repeat; changed numerical recipe has distinct
  SAVE identity, some IDs and committed payloads. Cross-restore rejects as expected.
- **Ablation:** keeping Dm FP32 gives **629.5→639.0 PP** on 32K/T4096 with
  recurrence **505.5→410.5 ms**, identical IDs, W2 and committed payloads.
  Cold 6144 is **664.1→666.8 PP** despite **126.5 ms** less in the recurrence
  bucket. Separate SAVE keys reject safely in both directions.
- **Follow-up:** same planned native recipe (both epilogues off) measured
  **701.9 PP** at fresh 6144, individual **699.6/704.2**, and **657.9 PP**
  at 32K/T4096 in a later laptop guard. The distinction matters: different
  ELF and run series; the later actual-C7 control gave **680.9 PP** cold.
- **Actual C7 ABBA:** at 32K/+4096 **495.0→654.0 PP**, 196K/+4096
  **466.8→602.9 PP** (TTFT **8.864→6.868 s** after RESTORE); same-policy
  IDs/W2/finishes across 21 jobs, four repeat SAVE hashes per arm, and two
  wrong-key restore rejections left active state intact. 32K/+34 is flat;
  at 196K/+34 **124.1→134.4 PP**. Wide append wins do not remove the
  remaining **1069 ms** certified-selector or the **1230 ms** routed budget.
- **Lifecycle:** pinned `c0d57332…` passed mutually incompatible SAVE checks,
  C7 exact-off byte parity, implicit-on buffered vs explicit-on streamed restore,
  196K greedy/sampled STOP/retry and unpark, and 32K STOP during prefill/retry
  with full hash parity at two fixed cuts. This does not certify arbitrary cuts.
- **Revisit:** BF16's chunk-cut behavior, real HTTP appends and TTCC with
  warm-slot RESTORE charged, not higher PP on this exact tape alone. The
  locked V4 dev pair is not an independent release sample.
- **Evidence:** [Long ABBA](../H-qwen4-uma-agentops-gfx1103/README.md#native-bf16-against-deployed-c7-32k196k-matched-append-abba),
  [native lifecycle](../H-qwen4-uma-agentops-gfx1103/README.md#native-bf16-lifecycle-on-the-pinned-long-append-binary),
  [native landmarks](../H-qwen4-uma-agentops-gfx1103/README.md#native-stack-landmarks--repeatable-still-below-700-pp).

### H-phoenix-native-gdn-quad4c — recurrence improves, package not selected

- **Verdict:** hold this separately keyed FP32 recurrence. No deep re-prime
  or cutover based on a small attributable phase gain and lower observed TG.
- **Conditions:** B2 norm in both arms, same-ELF low-power gfx1103 32K/+4096 ABBA,
  actual 4095 batched rows, own retained policy roots; leaf uses T1025/T4097.
- **Result:** FP64 and split oracle pass, non-identical arithmetic. Recurrence
  **404/390 → 367/369 ms**, but concurrent changes in other phases prevent
  attributing the full PP difference; TG **36.58/36.55 → 22.62/29.82**.
  Within-policy IDs/W2 deterministic; cross-policy first difference at index 0.
- **Evidence:** [GDN leaf and native screen](../H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).

### H-phoenix-native-q5-out-s128 — paid phase gain, no append win

- **Verdict:** no selection or deployment. Same-arithmetic leaf and
  integrated phase gain, not an end-to-end speedup.
- **Conditions:** low-power gfx1103, same `054f6b3a…` ELF, native two-digit
  QK + interval, own-policy restored roots, 32,976 and 195,880 retained,
  +4,096 fresh ABBA, +8 near-cap decline.
- **Result:** GDN out saves **8–15 ms** in every pair. Near-cap wall is
  **18 / 8 ms slower**, 32K **27 / 848 ms slower**, with lower TTFT in neither
  pair. IDs, W2, finish and compared full near-cap SAVEs match.
- **Revisit:** material operator/dataflow change, not another end-to-end
  repeat for ~11 ms. [Evidence](../H-qwen4-uma-agentops-gfx1103/README.md#resident-q5-gdn-output-on-the-combined-qsa-stack).

### H-phoenix-native-q5-nband — one decode per band is not cheaper GEMM

- **Verdict:** reject bounded B256 for dense GDN QKV/Z. No B128 repeat.
- **Conditions:** low-power gfx1103, original layer-0 Q5_K/conv, same ELF,
  native fused resident S64 versus one reused 1 MiB FP16 band, warm ABBA/BAAB.
- **Result:** paid full projection+conv+L2 **25.79→57.31 ms** at T4095 and
  **12.89→29.02 ms** at T2047; all operands, outputs/history, tail guards exact.
- **Revisit:** remove repeated X sweeps and show a useful way to reuse decoded
  weights without forfeiting native raster/cache delivery. No E2E trial.
- **Evidence:** [native column-band replay](../H-qwen4-uma-agentops-gfx1103/README.md#q5-column-bands-decoding-once-did-not-pay-for-the-repeated-x-sweeps).

### H-phoenix-native-projection-traffic-triage — preserve the useful existing dataflow

- **Verdict:** static stops, not measured regressions. For S64 Z, a dedicated
  producer-wave K32 pipeline adds **512 MiB** of logical activation reads and
  **1.5 GiB** of useful LDS transactions for **192 MiB** fewer logical raw
  weight reads, and the proposed 64-column slice is too narrow for the fused
  complete-head QKV consumer. For an activation transpose, stock waves
  already fully populate four aligned 128 B spans; the copy adds 32 MiB.
- **GDN Z consumer:** fused Z→B2 must add no more than about **0.63 ms** to
  projection to save 1.5 ms/layer against 63.786 ms of measured B2 over 30
  calls. No credible head-wise epilogue yet; independent branch overlap is
  a different mechanism.
- **K3 IQ4_XS wide payload loads:** b128 already present in native ISA;
  8/24-byte payload offsets and 136-byte stride do not prove 16-byte
  alignment. No new alignment hint or HIP run.
- **Evidence:** [native static screens](../H-qwen4-uma-agentops-gfx1103/README.md#native-layout-opportunity-screens-that-did-not-warrant-hip-work).

### H-phoenix-native-gdn-z-overlap — distinct streams, too little paid overlap

- **Verdict:** no integration for the tested fork/join. Original L0 Q5 weights,
  seeded input/state, same native gfx1103 device images and output consumer.
- **Result:** end-to-end leaf ABBA/BAAB save **0.635 / 0.671 ms** at T4095
  with LD4160, **0.675 / 0.712 ms** at LD4096, and **0.357 / 0.332 ms**
  at T2047. Serial reorder alone is neutral. All checked output/state/history
  bits, canaries and FP64 oracle pass. Below the **2.5 ms/pair** gate; no
  instrumented overlap or full-engine timing inference.
- **Evidence:** [paid GDN fork/join leaf](../H-qwen4-uma-agentops-gfx1103/README.md#gdn-z-and-recurrence-overlap-only-a-small-fraction-of-their-cost).

### H-phoenix-native-q5-subnormal — exact packed decode, small Z leaf gain

- **Verdict:** no Q5 integration. Reusable measured opcode result on gfx1103:
  `v_pk_fma_f16` preserves the tested subnormal operands at mode 3/RN.
  This offers no proof about FP16 WMMA summation.
- **Result:** three shifts each pass 157,696 software RN16 words and the
  deliberately flushed control. Paid original L0 Z S64, seeded X, T4095:
  pooled **8.177→7.983** or **8.149→7.952 ms** with `2^21`/`2^20` scale
  lift; the `2^20` reversed pair loses with a slow first leg. All original
  FP16 operand bits, FP32 outputs and padding pass. Good quartets save ~0.2 ms,
  far below the combined **80 ms** opportunity gate. A `2^21` exception is
  rare per wave but present in every QKV and out tensor; a fallback vote is
  not free. No more Q5 shifts or integrated replays on this evidence.
- **Evidence:** [opcode, original-weight census and Z price](../H-qwen4-uma-agentops-gfx1103/README.md#packed-fp16-subnormal-operands-work-but-the-q5-z-gain-is-small).

### H-phoenix-gdn-qk-cta-order — Q/K locality is real; wall savings are small

- **Partial, Radeon 780M:** on the native H13 + Z-retire carrier (32 value heads,
  16 Q/K heads), grouping four CTAs per Q/K head cuts T4095 fetches from
  213.22 to 164.24 MiB, but the complete L0 chain saves only 0.021 / 0.023 ms
  at LD4160. State, history, raw Y, B2 and output remain byte-identical.
- The deep ABBA wall gain did not repeat in BAAB (688.9 → 688.8 PP first,
  683.9 → 682.7 PP repeat); slice-interleave also lost on repeat. No new frontier.
- An eight-wave CTA sharing a single Q/K load across sibling heads is exact but
  **loses** 0.754 / 0.776 ms in recurrence. No additional sync or wider-CTA
  dispatch. [Mappings, integrated comparisons and receipts](../H-qwen4-uma-agentops-gfx1103/gdn-qk-cta-order.md).

### H-phoenix-native-gdn-factored-decay — VOPD reduces the removable issue cost

- **Verdict:** static stop. With 45 removable issue slots per admitted
  row and 75% ideal admission, the 327 ms recurrence gives **28–41 ms**,
  or **46 ms** with optimistic re-pairing, before reciprocal and control.
  Below the **50 ms** gate. The deep gate fixture is not a model histogram.
- **Evidence:** [native arithmetic triage](../H-qwen4-uma-agentops-gfx1103/README.md#stop-two-more-native-arithmetic-screens-before-gpu).

### H-phoenix-native-dense-whole-image — whole FP16 staging loses with both GPU consumers

- **Verdict:** no integration. Original Q5_K L0, gfx1103/ROCm 10.2/low-power.
  The full image removes repeated decode and the old strip's serial X sweeps
  but does not reduce paid latency with either tested consumer.
- **Result:** with per-call expansion, rocBLAS Z/out/raw QKV at T4095
  **8.09/9.13/16.29 → 43.00/46.66/86.52 ms**; staged native WMMA with the
  original X raster and fused QKV consumer **25.79 → 37.52 ms** (T2047
  **12.98 → 19.70 ms**). The latter matches QKV/conv/L2, Z and history bits;
  the library variant passes sampled FP64 and guards, not stock bit parity.
- **Revisit:** show a more compact representation or different material
  on-chip reuse. Don't repeat this FP16 storage/raster or infer a vendor
  kernel's ISA from latency. [Evidence](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#dense-whole-matrix-staging-removing-repeated-decode-still-loses).

### H-phoenix-native-gdn-z-retirement — direct B2 store removes Z traffic

- **Verdict:** positive guarded full-GDN leaf and matched deep append; not a cutover.
- **Mechanism:** use unchanged S64 Z dot and original recurrence; after
  recurrence retire FP16 B2 from Z registers/LDS. A separate exact RMS
  scale uses another raw-Y read but no FP32 Z workspace traffic.
- **Result:** original L0 weights, seeded activations, gfx1103 T4095: paired
  **0.917/0.904 ms** LD4160, **0.761/0.715 ms** LD4096; T2047/LD4160
  **0.632/0.568 ms**. B2, output, state, history, padding exact, Z unwritten.
  `k3-gdn-z-retire-v1-result{,-guard}/COMPLETE`.
- **V2:** put the exact RMS wave reduction in the complete-head Z CTA.
  Eliminates the separate raw-Y pass. Guarded exact leaf paired
  **1.453/1.446 ms** T4095/LD4160, **1.500/1.422 ms** LD4096,
  **0.786/0.668 ms** T2047/LD4160. `k3-gdn-z-retire-v2-result/COMPLETE`.
- **Paid integration:** both arms H13, 30 B retirement witnesses per panel.
  **684.7→692.3 / 680.7→690.1 PP** first/repeat at 195,880/+4096, same
  16 B IDs and W2 7/7. 32K primer noisy. Need **65.0/83.5 ms** more for
  700, not achieved. Fixed-input R&D comparison only; H13 still unqualified.
  `k3-gdn-z-retire-integrated-v4-result/COMPLETE`, report `5c168af3…`.

### H-phoenix-native-dense-weight-raster — larger dense token groups lose on 780M

- **Verdict:** no selected map. Native original Q5_K GDN chain and Q6_K
  K128 Q/out, same ELF and bits, T4095 / T2047, ABBA/BAAB on gfx1103.
- **Result:** 512/1024-token groups cost 8.05–8.19 / 10.68–10.69 ms on
  the paid T4095 GDN chain. 512 with four-row interleave still costs
  0.29–0.36 ms GDN and 1.07–1.13 ms Q; QSA-out alone saves 0.42–0.45 ms
  on ten calls (~4 ms phase sensitivity, no wall result).
- **Revisit:** meaningfully different L2 or cache footprint, not the
  donor's gfx1151 thresholds. `k3-dense-raster-v1-result/COMPLETE`, `2ef9c7bd…`.

### H-phoenix-native-gdn-factor4-paid — factored decay is slower than VOPD

- **Verdict:** reject this four-token, globally rescaled state schedule.
- **Result:** gfx1103 gated 4-token factor, synthetic recurrence inputs:
  **+1.93 ms** recurrence and **+1.97 ms** with B2 at T4095; **+1.02 ms**
  recurrence at T2047. FP64 drift and guards pass in both arms. Different
  sliding window cuts are not bitwise for the changed arithmetic.
- **Revisit:** remove renormalization/dependent issue and show the actual
  paid schedule, not the static multiply count.
- **Evidence:** `k3-gdn-factor4-v1/{COMPLETE,guard-v3}`, command `d070942c…`.

### H-phoenix-gdn-v-lane-time — parallel V fetch barely moves recurrence

- **Verdict:** no worker test. On gfx1103 with VOPD permute output,
  distribute four V time steps across the four eight-lane groups instead
  of loading all on group zero. `rc1-v-result-guard/command.log` seven
  ABBA quartets, T4095 10.523→10.451 ms, T2047 5.256→5.228 ms; raw state,
  norm and split checks pass. Not a solution to multi-second stalls.

### H-phoenix-gdn-32col — more CTAs do not pay for shorter chunks

- **Verdict:** reject. Same VOPD output permute, HT4/64 columns → HT2/32,
  `rc1-c32-result-guard/command.log` seven ABBA medians 10.404→12.344 ms
  at 4095 and 5.219→6.205 ms at 2047, gfx1103. State and split checks pass.

### H-phoenix-bf16-staged-projections — K32 cooperative X/W, same K16 chain

- **Verdict:** positive seeded screen, gfx1103. Specialize the existing S23
  128×256 panel for BF16, not the quantized dense raster. Four ABC/CBA
  rounds against 64×64 and 128×128, K2048, FP32 output bytes identical.
  `rc1-bf2-result-guard/command.log` 1983×8192 36.34→16.64 ms, 1465×2048
  5.19→3.76, 4095×256 1.42→1.15, 4095×128 1.22→0.71. Keep 64×64 for
  4095×512 (2.11→2.64). `rc1-gate-result-guard/command.log`: uniform
  BF16 weight row for 4095×1 1.012→0.626 ms; parity also at T2047/129.
- **Worker J:** four new workers alternating same/shifted 32K primer, own
  A3 roots, `rc1-j-result/COMPLETE`. 195880+4096 first **698.72** (5742.0,
  6012.6, 5762.6, 5931.4 ms), repeat **707.00** PP. Same primer PLE
  113–115→51–56 ms and router+shared 272–277→246–250 across first visits.
  Shifted primer still pays 123 MB of reads and 183–255 ms in PLE. Same
  A3 greedy IDs and W2 on all legs. Not yet stable on changed content.

### H-phoenix-q5-resident-unroll — minor gains against a slower control
- **Verdict:** no worker edit. Uniform four-way replay on gfx1103 with
  original QKV/conv and Z retirement; unroll K128 loop twice saves
  0.131/0.141 ms, packed scale/min via FP16 alone loses 0.506/0.364 ms,
  both save 0.259/0.289 ms (T4095, ABBA/BAAB; `rc1-q5-result`). Parity
  passes but control ~46.5 ms versus ~45 in the earlier unbranched-body
  screen. Do not book the delta across builds.

### H-phoenix-q5-two-seams — reuse resident QKV over two conv segments
- **Verdict:** positive leaf for QKV only. Keep both 64-token seams and
  recycle the original LDS flush buffer. Original L0, gfx1103, LD4160,
  exact outputs, history, state and guards. T4095 ABBA/BAAB save 1.504/
  1.605 ms; T2047 0.581/0.631 ms. Widening Z alone costs 0.016/0.007
  and 0.185/0.184 ms respectively. `rc1-wide-result/COMPLETE`.
- **Worker M:** `rc1-m-result/COMPLETE`, ELF `65d97f9d…`, same A3 IDs
  and W2. Deep first GDN 506–519 vs L 561–572 ms. Alternating primers
  709.24/715.82 PP overall. Shifted first 5851.1/5875.8 ms, still below
  700 PP on average. No trace-free qualification implied.
- **Trace-free M, new prime:** `rc1-fresh-result/COMPLETE`, same IDs/W2 as
  A3 across four workers. First 5726.5/5935.4/5732.2/5995.2 ms, **700.49**
  overall, **686.6** shifted (123277312 B read each), repeat **711.55** PP.
  Freeze rejected. No evidence of swap-out during these four appends.

### H-phoenix-gdn-static-out — constant pitches, clamp inactive token loads
- **Verdict:** positive guarded leaf. Original Q5_K GDN output, 780M,
  K4096/N2048, same K order. S128 six waves/EU despite 12 bytes scratch:
  settled BAAB T4095 9.09→7.71 ms, T2047 4.49→3.81 ms. Five waves/EU
  slower (8.47 and 4.15 ms). `rc1-{so,so5}-result/COMPLETE`.

### H-phoenix-q6-static-out — constants for contiguous Q6_K projections
- **Verdict:** positive on output, near neutral on Q. `rc1-sq-result/COMPLETE`
  on 780M. Six waves/EU, clamp inactive token loads, original banks, exact
  outputs. Final BAAB 4095 QSA out 10.36→9.77 ms, Q 17.34→17.21 ms;
  2047 out 5.19→4.84 ms. Keep alignment fallback in the worker. Integrated
  effect must be measured, not inferred by adding phase wins.
- **Worker O (plus direct D4):** `rc1-fresh3-result/COMPLETE`, ELF
  `7993b6b2…`. Fresh roots and clean guard. First / repeat 708.76 / 718.05
  PP, but shifted first took 5957.2 and 5840.6 ms (694.37 PP) with ~123 MB
  worker reads, no swap-out. Original 5667.1/5651.6 ms. Same IDs and W2 as
  A3 across both primers. Freeze rejected. Do not select by combined mean.

### H-phoenix-gdn-kv-permlane — broadcast only the final ordered sum
- **Verdict:** positive. `rc1-kvperm2-result/COMPLETE`, gfx1103 VOPD leaf.
  Use permlane16 and permlanex16 to assemble the four terms in the first
  eight lanes; two final shuffles distribute the sums. No grid reordering.
  State, raw FP32, norm FP32/16, guards and signed zero checked through
  T257 and split T33. Seven ABBA quartets: T4095 10.557 → 10.033 ms,
  T2047 5.302 → 5.010 ms vs the original VOPD output permute schedule.
