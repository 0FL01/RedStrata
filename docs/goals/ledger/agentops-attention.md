# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger) · [Qwen4 AgentOps baseline](agentops-prefill.md)

## Qwen4 AgentOps · Sparse attention

### H-phoenix-u1-rank-reuse — matched rank tiles are rare on warm appends

- **Verdict:** no production multi-query reuse path warranted on these captures.
- **Result:** 32K/196K T512/T4096, all ten layers, two adjacent pair phases:
  exact rank-aligned K16 reuse **0.08–0.16%**; optimistic rank-64 QK-only union
  **9.2–12.4%** of K16 panels (not wall). Cold6144 has **11.1%/26.0%**;
  don't extrapolate it to warm appends. U4's numerical problem is independent.
- **Revisit:** substantially different real workload, or a cache/dataflow
  able to reuse shared data across unequal rank panels without the union/PV
  penalty. Do not select keys by similarity of the current probe outputs.
- **Paid V layout (MICRO):** one real 196K layer-9 selection, T4095, synthetic
  Q/KV. Direct quartet fragments admitted 50.38% of rank-16 groups. All output
  words matched; stock / regular V image / transposed-quartet V including prep
  **84.35 / 85.21 / 90.86 ms**. Keep the original V layout for this workload.
- **Band-256 QK:** preserve per-query rank and PV order, share QK only. At real
  196K L9/4095 ranks, fewer K16 panels (528,255 → 383,210 per KV head) but higher
  paid QK+store time (29.32 → 31.74 ms); all checked scores/canaries matched.
  [Reject this union/scatter schedule](../H-qwen4-uma-agentops-gfx1103/README.md#paying-for-rank-band-sharing-in-sparse-qk).
- **Same-operand control:** the actual U1-off X8 fallback was closer to stored-Q4
  FP64 than U1 on all 768 heads (worst head-relative L2 0.0000429 vs 0.04428%).
  Device traces confirmed both routes; no claim about task causality or speed.
  `u1-real-fallback-v2/report.json`, clean guard.
- **V skip / QK:** on 48 real U1 output rows the rank-64 proxy gives all-eight-head
  zero probabilities at only 6/196,896 key/head positions. Do not rely on bulk V
  skipping. Register-held FP16 QK lost on sparse synthetic inputs; INT8 QK won a
  32K synthetic screen. The real 196K 24-row GPU replay reproduces stock bits;
  candidate max per-head relative L2 0.783% vs ideal. Repeating eight rows/layer
  to 256 takes 20–21% less time. At 32K the same objects match 24/24 stock rows,
  candidate max 0.864% vs ideal; repeated L0/5/9 rows take 21–22% less time. Price natural locality and quality before promotion. [Numerical and timing receipts](../H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).
- **New integer arithmetic:** the integrated one-digit launcher matched all 48
  stock and paid integer rows, with no numeric retries. Using both halves of
  the WMMA rows for two signed digits of the *same* query lowered p95 relative
  head error to **0.01358%** in the CPU screen vs **0.02398%** for device FP16
  and **0.32984%** for device one-digit. Compiled two-digit p95 **0.01341%**,
  worst **0.02008%** on those 768 heads; no numeric retries. Price actual distinct
  ranks before integration; do not infer task success or reuse one-digit timing.
- **Paid one-byte QK, integrated:** same-ELF ABBA, qprep + BF16 Dm, separate
  parents. At 32K/196K +4096, **659.3→682.1 / 608.6→628.2 tok/s**; 196K
  attention **855/851→688/685 ms**. Short +34 at 32K regressed slightly.
  The below-gate cold control also varied. Same-policy IDs/W2/SAVEs repeated,
  both key refusals preserved state, four of nine cross-policy ID sequences
  differed. No task grade; don't transfer the gain to two-digit QK.
  [Append sizes and controls](../H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).
- **One-byte QK on real tool tasks:** one reused archive family, two depths × two
  seeds: FP16 3/4, one-byte 4/4, historical C7 4/4. Both 64K one-byte queries
  restored the same valid parent but could not extend it: 65,841 fresh IDs,
  ~99 s prefill, **112.73/110.01 s** to correct completion. The subsequent +241
  tool results were warm. At 193K successful +3,487 appends took **6.26/6.03 s**.
  Keep failed grades and query misses in TTCC; a fast tool return does not repay
  a cold query. [Paired cases](../H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).
- The 64K stock render dropped an assistant turn with empty visible content.
  Keeping it in a CPU replay still missed the saved prefix by three IDs. Don't
  enable empty-turn replay or relax token equality to recover that hit.
- An earlier **resident** checkpoint need not weaken prefix matching: a C7
  tiny test captured trunk+NextN at a real chunk end (2,051, odd pool tail).
  Rewind and independent v2 restore matched 12 IDs, W2 and committed state;
  changing token 2,050 rejected the mark. Capture cost 66,222,136 bytes / 94 ms.
  Full-tip disk restore still clears the mark. Verify the actual mixed 64K
  parent and charge capture before claiming a task win. `c7-mark-cut-tiny-v3/`.
- **Distinct-rank pricing:** at 196K L9, 4,095 captured rank rows, synthetic
  Q/K/V: median **81.30 / 65.11 / 74.35 ms** for FP16 / one-byte / two-digit
  (32K: **80.02 / 64.18 / 73.40 ms**). The accuracy gain on real operands is
  not free; neither this timing nor the oracle is a task result.
- **Two-digit integrated, gfx1103:** same qprep ELF, stock FP16 vs two-digit,
  separate restored parents: 32K/deep +4,096 **666.0 → 674.1 / 614.3 → 622.9
  PP**. Deep attention **851/850 → 780/780 ms**. 32K sampled +512 lost
  **481.1 → 458.0 PP**. Nine within-policy repeats, four SAVE checks and both
  cross-key refusals passed; generated IDs differed across policies on four
  workloads. Price actual tool trajectories; numerical accuracy and a faster
  attention kernel do not establish lower TTCC. `qk2-rowdepth-serve-abba-v1/`.
- **Two-digit real archive turns:** FP16 and two-digit each solved 3/4, with
  different failures (historical C7 4/4). Both two-digit 64K queries reread
  65,841 IDs after a successful RESTORE: **114.62/117.96 s** to correct
  completion despite sub-0.67 s tool returns. Both 193K returns were warm;
  seed 42 supplied incorrect evidence. Don't promote on operator accuracy,
  append PP, or pass count alone. `qk2-two-digit-archive-dev-v1/paired.json`.
- **Same miss without RESTORE:** two-digit seed 0 reproduced the historical
  65,768-token SAVE byte-for-byte. The canonical query matched 65,733 tokens;
  the resident mark was at 65,735, so the exact check still required a full
  65,841-token read (98.21 s PP). Warm +241 return 668 ms PP; correct
  completion 108.55 s. Keeping the current mark or tuning RESTORE alone cannot
  recover this hit. `qk2-role-resident-control-v1-result/`, guard `[]`.
- **Earlier ordinary v2 restores the exact prefix:** same gfx1103 dev request,
  saved at the existing 65,536-row cut without another prefill or verifier seam.
  Warm IDs, STOP and full tip SAVE unchanged; query wire and all 332 output IDs
  matched. **65,536 cached +305 fresh, 745 ms query PP, 11.91 s correct TTCC**
  including 945 ms explicit RESTORE (resident miss: 98.21 s query PP, 108.55 s
  TTCC; tip restore: 114.62 s TTCC). Independent file 574 MB / 856 ms at warm-up.
  Don't infer automatic or cross-policy reuse. Practical next test: a separately
  budgeted resident branch cut alongside the normal turn mark; validate lifecycle
  before exposing earlier-ancestor recovery. `qk2-role-disk-cut-v2-result/`,
  `report.json` SHA `eb4054c2…`, guard `[]`.
- **One bounded resident checkpoint prevents the miss:** exact same dev
  warm/query/tool wires, warm full SAVE and emitted IDs/STOP. At the existing
  65,536 cut, capture 66.48 MB in 77 ms; rewind in 18 ms, query reuses 65,536
  with 305 fresh. Correct TTCC 17.20 s without RESTORE vs 108.55 s resident miss.
  The reported 6.915 s query PP vs 0.761 s GPU timeline is not yet explained;
  the earlier explicit v2 measured 11.91 s total in its separate run. Do not book
  a resident-vs-v2 gain or generalize the one-shot private mark. Recover timing
  attribution, then test bounded retention/isolation and STOP/retry before
  promotion. `qk2-role-resident-cut-v1-result/report.json` (`0d812806…`), guard `[]`.
- **The mount interval, not the rewind copy, dominates the traced replay:**
  same authenticated branch, IDs/STOP and grade. Query PP 13.288 s: request
  through mount 10.180 s (16.344 ms in the rewind scope), prompt pass 3.096 s.
  TTCC 23.38 s; the previous replay was 17.20 s. Split the mount at the commit
  wait, matching/parking and rewind boundaries, with CPU/fault/I/O counters,
  before treating RAM or disk as the faster strategy. No deployment change.
  `qk2-role-resident-timing-v1-result/report.json` (`41d83bd4…`), guard `[]`.
- **The second traced mount is dominated by the folded-commit fence:** same
  qk2 branch, wires/IDs/STOP and grade. Mount 594 ms: `ver.wait_commit` 580 ms
  (558 ms thread CPU, no new thread faults or block I/O), rewind and release
  13.7 ms, matching/park <1 ms. Query PP 1.640 s and TTCC 11.77 s, vs the
  separate explicit earlier-v2 11.91 s. Not an attribution of the prior
  10.180 s mount or a RAM-vs-disk ranking. Check whether a repeated folded
  flush really has work and retain the commit/error fence where necessary.
  `qk2-role-resident-timing-v2-result/report.json` (`c7ce9eb3…`), guard `[]`.
- **Bounded resident near-tail match:** on the original authenticated 64K dev
  request, discover the existing 65,536 cut without fixing its position in the
  worker. Full warm SAVE and raw GEN/IDs/STOP matched the disk-cut control;
  branch reused 65,536 +305 and completed correctly in **14.34 s**, versus
  **108.55 s** with the resident miss. Capture **1.989 s**, rewind **18.6 ms**;
  no disk-policy change or task sample expansion. V3 repeats the grade, raw
  wires and warm SAVE: **14.04 s** TTCC, **77.1 ms** capture, **15.5 ms** rewind.
  A rejected `GEN 0` leaves the full SAVE unchanged and invalidates the mark:
  the succeeding probe has LCP 65,537 but reuses zero before being cancelled.
  No default or RAM-vs-disk ranking. `qk2-near-tail-v2-result` (`c78413b4…`),
  v3 (`4f1c4744…`) and `qk2-near-tail-lifecycle-v1-rejected-result`
  (`27b0b524…`) reports, guards `[]`.
- **Private v3 lifecycle:** LCP M−1 rejects the companion and reuses zero;
  unpark recovers the full 65,768-token SAVE byte-for-byte. STOP after a
  valid rewind commits no generated IDs; trunk/NextN at M matches ordinary
  v2. Retrying the real query reuses M +305 and matches IDs, finish and
  W2 (157/174) without a second rewind. `qk2-near-tail-lifecycle-v1-{before-M,stop-retry}-result`
  (`081dbc68…`, `ac447dcd…`), guards `[]`. No durable companion or production change.
- **Empty fold on C7:** 196K sampled same-ELF ABBA, preserve checked stream
  and event waits. All 16 full SAVE files and IDs/W2, STOP/retry and parking
  match deployed-reader control. 22 empty waits per arm, median **0.152 →
  0.010 ms**, follow TTFT 296.9–298.1 → 288.5–294.0 ms. This does not price the
  qk2 580 ms request fence or establish a task/production win. No cutover.
  `c7-fold-fence-price-v1-result/report.json` (`a686b38a…`), guard `[]`.
- **FP16 Q/P compensation:** on the same 768 real heads, the CPU rank-64 proxy
  improves median error by 27% but p95 by only 13.4%, missing the locked 15%
  gate. Exact Q/P with half K/V has essentially the same p95. No GPU price or
  inference about tool quality from this screen.
- **Evidence:** [Rank capture](../H-qwen4-uma-agentops-gfx1103/README.md#sparse-attention-rank-capture-and-exact-q-prep).

### H-phoenix-u1-scale-on-p — lower isolated PV error, now priced on QK2

- **Verdict:** partial. No GPU price under the original FP16-QK gate.
- **New premise:** frozen Q uses two-digit QK. On 780M, compensating the
  scaled P in spare FP16 rows improved all 768 real heads vs FP64 on stored
  Q4. p95 **0.013413 → 0.001281%**. Synthetic T4095 L0/L9 **+9.77/+6.91 ms**.
  Not a quality verdict. [Paid replay](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#coding-failure-boundaries-and-attention-precision-2026-12-12).
- **Result:** on 768 heads (48 actual operand rows), full-reference p95
  **0.02405 → 0.02081%** with fixed FP16 QK, **0.01358 → 0.00128%** with
  fixed two-digit QK. The first is only **13.47%** better, below 15%; neither
  is a service quality or speed result. Distinguish the raw-LDS layout idea
  from moving scale to P with a new numerical policy.
- **Evidence:** `u1-pv-scale-on-p-cpu-v1/report.json` (`1bcc61c0…`),
  [goal](../H-qwen4-uma-agentops-gfx1103/README.md#u1-on-captured-model-operands-and-three-attention-alternatives).

### H-phoenix-native-qk2-interval-stack — deep wall win, 32K not established

- **Verdict:** accept as a private deep-append R&D baseline, not a cutover.
- **Conditions:** one `da2570cd…` ELF, low-power gfx1103 ABBA, format and
  placement unchanged; authenticated own-policy roots and separately paid setup.
- **Result:** +4096 over 195,880 retained **614.9 → 634.8 PP**; prefill wall
  **−197/−222 ms**, TTFT **−253/−226 ms**, IDs differ from index 0 across
  arithmetic policies. At 32,976 retained, selector and attention improve but
  wall pairs split and TTFT worsens. Short +8 dispatch declines; not a
  short-append speed result. No service quality inference.
- **Evidence:** [native combined screen](../H-qwen4-uma-agentops-gfx1103/README.md#native-two-digit-qk-plus-certified-interval-selector).

### H-phoenix-u1-absolute-k16 — fixed tiles erase sparse-pair savings

- **Verdict:** no HIP run under the frozen 10% opportunity gate.
- **Conditions:** laptop CPU model, all ten original R2 L0–L9
  195,880/4,095 physical prefill row captures, both adjacent-query offsets.
- **Result:** canonical absolute K16 consumes **1.399–1.400×** the stock
  issued K16 count; a fixed absolute sparse tail consumes **2.073×**. Retaining
  a query-local rank tail saves **3.6%** of K16 issues, but costs **5.3–6.1%**
  more under all three charged work mixes; even with free control and softmax
  the proxy saves only **2.64%**. Counts/proxies, not latency or numerical proof.
- **Revisit:** show a materially denser canonical shared region before coding.
  `agentops-k123-qual-20261210/u1-absolute-k16-deep-cpu-v1/raw.jsonl`
  (`fd213e04…`; both phases, per-layer counts and capture identity).

### H-phoenix-native-qk2-lds-skew — aligned query/PV LDS layout clears the leaf gate

- **Verdict:** retain in the near-cap R&D stack. Integrated phase and paired
  prefill wall gains; no broad TTFT win or cutover. Identical query-local arithmetic.
- **Result:** **MICRO** same-ELF L9 **73.660→64.886 ms** at 196K and
  **72.986→63.991 ms** at 32K, actual 4,095 distinct ranks with synthetic Q/KV.
  All ten same paid-object near-cap replays save **89.732 ms** summed paired
  medians, every full panel exact. Original 48 real outputs, fallback/poison
  and signed digits also checked. Same registers, explicit LDS and retry ISA.
- **E2E:** same-ELF low-power gfx1103 195,880/+4096 ABBA, retained own-key
  prefixes: **616.6→625.1 PP**, QSA attention **771/773→680/680 ms**, prefill
  wall **52/129 ms** saved. TTFT mixed; 32K aggregate regressed, with one
  positive pair. IDs/W2/finish and full near-cap SAVE hashes match, +8
  declines, guard `[]`. No phase or wall gains booked across unmatched runs.
- **Evidence:** [native LDS layout screens](../H-qwen4-uma-agentops-gfx1103/README.md#native-lds-layout-screens-qk2-clears-the-gate-iq3_s-sign-pairs-do-not).

### H-phoenix-native-qk-iu4-digits — a faster opcode is not a faster PV chain

- **Verdict:** hold before HIP. This estimate covers packed sparse QK,
  not the previously measured routed Q4_K IU4 down path.
- **Result:** **EST** pack two signed nibbles of a signed Q8 code into the
  idle GQA rows. K needs the physical Q4 lane swizzle; the centered low
  Q digit requires an exact `8 * sum(K)` correction. At the measured
  register-only IU8/IU4 roofs, the examined L9 panel's QK matrix work
  alone projects **8.87→4.77 ms**; even that ideal **4.1 ms** saving is
  less than the **8 ms/layer** review gate before packing, correction,
  softmax and PV. A 12-bit variant issues two IU4 WMMAs, above the single
  IU8 issue-only time. No operator-quality or throughput claim.
- **Revisit:** show a reduction in full attention work, not an IU4 TOPS
  extrapolation or a downgrade to one-byte Q without a quality case.

### H-phoenix-native-pv-small-mass — negligible whole panels are rare across GQA heads

- **Verdict:** no HIP. Even an optimistic offline upper bound does not
  support a material rank64 PV skip under the chosen mass budget.
- **Result:** 48 actual rows at 32K/196K, final denominator known for free,
  all eight heads must qualify. At 196K L0/L5/L9 the necessary filter
  allows **0/2/0 of 528** at mass 0.001, and none at 0.0005 or 0.0001.
  Below the 25% gate; no new numerical mode or timing implied.
- **Evidence:** `u1-v-panel-mass-oracle-v1-result/report.json` (`211bce97…`).

### H-phoenix-native-pv-iu4-digits — native issue roof does not pay for packing

- **Verdict:** static stop against QK2 + skew, not a measured regression.
  Deep L9 optimistic **~8.5 ms gross** at peak rates and fully exposed
  additive savings for a **>8 ms net** gate, before new P scaling/digits,
  V transpose and reconstruction. Accuracy thresholds were not tested.
- **Evidence:** [native arithmetic triage](../H-qwen4-uma-agentops-gfx1103/README.md#stop-two-more-native-arithmetic-screens-before-gpu).

### H-phoenix-pv-key-compaction — arbitrary key omission is not a small perturbation

- **Verdict:** CPU oracle on 48 original rows; no small-error 25% pre-QK
  omission path established. This is not a task-quality regression result.
- **Result:** near-cap per-layer median worst-head omitted mass lower bound
  **0.93–2.62%** to remove a quarter of keys even with independent optimum
  per head; the common-set free-score heuristic changes output **0.56–1.80%**
  relative L2 by layer median. Do not retry fixed-panel skips on this basis.
- **Evidence:** [QSA omission screens](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#qsa-omission-screens-the-cutoff-matters-but-the-cheap-proof-must-be-paid).

### H-phoenix-qk2-four-wave-softmax — deep win, 32K unsettled

- **Verdict:** retain for integrated screening, not qualified. Same arithmetic,
  four fresh workers per build alternating original and shifted 32K primers,
  restored 195880/+4096 on low-power gfx1103 with integer selector.
- **Result:** `rc1-b-result` → `rc1-c-result`, 680.23/680.94 → 689.44/688.70 PP
  first/repeat. First attention bucket 680–698 → 632–634 ms. 32K original
  718.35 → 685.16, shifted 714.90 → 649.40 including 6868.9 ms outlier.
  No transfer during these runs. Same raw IDs and W2 as A3 on each tape.
- **Evidence:** both COMPLETE receipts, `rc1-wave-result`, [integration](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#release-integration-integer-selector-own-roots-not-yet-qualified).

### H-phoenix-qk2-peer-four-wave — one less barrier does not win

- **Verdict:** reject register exchange for packed K and removal of the
  pre-score barrier with four-wave softmax. 48 real outputs exact, unchanged
  W2 and greedy IDs vs C. `rc1-peer-result`, `rc1-e-result` gfx1103 195880
  +4096 **686.11/685.18** vs **689.44/688.70 PP**. No spills, six barriers.

### H-phoenix-qk2-tight-slab — reclaim slack beyond the skewed V fragment

- **Verdict:** positive target phase. Same four-wave softmax, 65 rather
  than 80 rows per wave including one skew row. On gfx1103 14,816 B LDS,
  122 VGPR, no scratch. `rc1-stride-result`: all 48 original rows exact.
- **Worker:** `rc1-h-result` vs ring-32 G2, attention 605–610 ms on the
  first near-cap calls. 689.83/695.18 PP first/repeat across four workers,
  725.91/719.02 on the original/shifted primer. Same A3 IDs and W2.
  First leg still 5991.1 ms; not qualified. No assertion about occupancy.

### H-phoenix-qk2-vpair — transposing pairs of ranks costs more

- **Verdict:** reject on gfx1103. Dropping the upper rescale and using
  negative-zero padding failed L0 bit parity. With positive-zero padding
  and the full rescale all 48 outputs pass but VGPR rises 122→139. Deep
  attention 605–610→662–666 ms, first/repeat 689.81/688.51 PP vs H,
  same greedy IDs/W2. `rc1-i-result`; revert to the tight slab.

### H-phoenix-qk2-early-k — issue all K blocks before the LDS exchange
- **Verdict:** small paid win, `rc1-kp2-result` 48 real outputs bitwise,
  135 VGPR, no scratch. Worker L on gfx1103 with the ring-32 recipe:
  near-cap first attention 589–601 vs J 600–605 ms; 701.09/706.70 PP
  overall, but shifted first 5894.2/5912.1 ms. Same A3 IDs and W2 on
  all legs. `rc1-l-result/COMPLETE`. Not release qualification.

### H-phoenix-qk2-early-v — fetch four V ranks before unpacking
- **Verdict:** replay passes on gfx1103 with early K, 137 VGPR, no scratch,
  same stock retry ISA and all 48 rows bitwise. `rc1-vp-result/COMPLETE`.
- **Worker N** (early V plus [static GDN out](agentops-gdn.md#h-phoenix-gdn-static-out--constant-pitches-clamp-inactive-token-loads)):
  `rc1-n-result/COMPLETE`, ELF `c84a6350…`, clean guard, 2428 MiB minimum
  free. Traced, A3 roots, matching 32/16 IDs per tape and W2. Deep first
  attention 567–572 ms vs M 589–594; GDN output 375–377 vs 422–425 ms.
  718.97/724.98 PP, shifted first 5782.2/5773.1 ms. Not the fresh-prime gate.
- **N without tracing** `rc1-fresh2-result/COMPLETE`, new 32K and 196K roots,
  first/repeat **711.01/718.79**. Shifted first mean 700.20 but one of the
  two legs was 699.76. Clean guards, `rc1-life-result/COMPLETE` passed both
  cross-key rejections, STOP, retry, park and SAVE comparisons. Improve the
  margin before release; this was not a check of task quality.

### H-phoenix-qk2-disjoint — reuse V storage without K/score alias
- **Verdict:** passes replay. Keep the four K exchanges beyond the eight
  score rows, load V before softmax, reuse the row-map barrier. Two fewer
  barriers, 135 VGPR, 14816 B LDS, no scratch. All 48 real outputs bitwise,
  retry ISA unchanged. `rc1-hoist-result/COMPLETE` on gfx1103.
- **Worker Q** `rc1-q-result/COMPLETE`, ELF `a95c59de…`, P plus disjoint
  QK2 and KV permlane. Four traced workers, same 32/16 IDs per tape as A3,
  W2 unchanged. Deep attention 541–550 vs P 569–572 ms, recurrence 562–581
  vs 577–593 ms. Deep first/repeat 727.44/731.63 PP. First shifted 32K
  primer had a 1279 ms PLE outlier (211.7 MB reads, no swap-out during GEN),
  6461.5 vs 5597.6 ms on the second, both retained. Guard clean.
