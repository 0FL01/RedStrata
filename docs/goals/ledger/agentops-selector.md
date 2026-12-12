# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger) · [Qwen4 AgentOps baseline](agentops-prefill.md)

## Qwen4 AgentOps · QSA selection

### H-phoenix-qsa-iu8-cheap-tier — conservative one-digit error bound costs more than it saves

- **Verdict:** rejected on captured 32K and 196K appends; keep certified split-INT8.
- **Conditions:** original C7 scoring contract, three R2 QSA layers at each depth,
  128 real queries per capture, split-INT8 confirmation and FP32 fallback charged.
- **Result:** selected IDs match; paid tier slower on all six captures. At 196K
  layer 5, 3.95 → 5.55 ms, cheap bound ~7,960 versus ~2,958 final candidates
  per query for split-INT8. Grouped reservation alone is near neutral.
- **Per-group scale / anchor follow-up, CPU only:** with 32 contiguous real rows
  on each of six tapes, separate 32-coordinate scales, first-query anchor and
  mean anchor all failed the prespecified all-tapes work screen. At 196K/L5,
  split retries were respectively 32/32, 22/32, 12/32. The mean-anchor work
  index there was 1.09× stock even before charging image movement. No GPU price
  or selection change. `agentops-k123-qual-20261210/qsa-anchor-price-v1/prices.jsonl`.
- **Revisit:** tighten the certificate enough to prevent overflow before paying
  for a second scan, or amortize the original certified scan using a different
  exact dataflow. Do not retry a simple one-digit substitution as a faster path.
- **Evidence:** [Paid selector replay](../H-qwen4-uma-agentops-gfx1103/README.md#one-digit-selector-tier-rejected-on-captured-queries).

### H-phoenix-qsa-f16-certificate — initial paid win; not an exact engine path

- **Verdict:** promising one-tape replay; do not enable with a provisional
  WMMA error bound.
- **Conditions:** certified split-INT8 control, 128 actual 196K/layer-5 R2
  queries on low-power gfx1103, same exact cutoff rescore/fallback.
- **Result:** **3.911 → 3.613 ms** in steady BAAB including FP16 key-image
  refresh, about **3.92 → 3.29 ms** reusing the image. All ordered IDs match;
  cap fallbacks **1 → 4**. Refresh **0.370 ms**, image **12,936,792 B**.
- **Revisit:** establish a hardware-supported outward bound or a cheaper
  independently exact verification step; charge conversion, capacity and
  overflow on diverse real tapes before integration.
- **Evidence:** [FP16 selector screen](../H-qwen4-uma-agentops-gfx1103/README.md#fp16-qsa-certificate-screen--paid-leaf-win-proof-still-missing).

### H-phoenix-qsa-certificate-aggregate — cheaper envelope can flood the exact cutoff

- **Verdict:** pure aggregate upper not qualified for promotion; exact hybrid
  modestly promising only in warmed 196K tapes. Keep C7 certified selector.
- **Result:** ordered exact lists on all six original 32K/196K query tapes. At
  196K layer 5 pure aggregate raises cap fallbacks **1→12/128** and candidate
  mean **2958→3379**; strong run-order drift obscures its paid timing. Hybrid
  retains candidate set and saves **2.5–5.2%** in stabilized 196K quartets.
- **Revisit:** charge full selector with warmed opposing orders and targeted
  cap/tie/masked-poison tests, then price integrated long appends. Do not relax
  certified bound, weighted cutoff or tie order to recover a proxy win.
- **Evidence:** [Follow-up native leaves](../H-qwen4-uma-agentops-gfx1103/README.md#follow-up-native-leaves-and-c7-budget-confirmation).

### H-phoenix-two-sided-rescore — fewer exact scores need not remove whole waves

- **CPU screen:** full split-IU8 admissions unchanged. On three deep R2
  tapes, weighted ordered thresholds remove 44–52% of exact-score visits but
  leave at most about 50–57 ms gross in a group-16 unique-key cost model.
- **Paid selector:** all 768 real ordered lists equal. At 196K the full 128-query
  selector took 3.299→3.118, 3.967→3.675 and 3.199→3.007 ms (L0/5/9); 32K also
  improved. One real L5 row fell back in both arms. Integrate for an append
  comparison; do not convert the operator savings directly to PP. [Six tapes and controls](../H-qwen4-uma-agentops-gfx1103/README.md#how-much-exact-qsa-rescoring-can-a-two-sided-interval-avoid).
- **Integrated:** 10,220 ordered lists/steps match four scorers; output IDs, W2
  and checked SAVE bodies match. 196K/+4096 selector **1053/1053 → 957/960 ms**,
  native qprep wall **614.9 → 625.7 PP**. 32K/+512 sampled lost **441.1 → 432.6 PP**.
  Qualify the deep large-append path separately, not a global enable or live TTCC claim.
- **C7 transfer:** 133,060 ordered lists and step tuples per arm matched deployed C7,
  rebuilt C7, full FP32 and the candidate off/on. Only 196K/+2048 and +4096 issued
  the new kernel. The +4096 SAVE bodies matched at both depths, and both cross-key
  refusals preserved live state. This is a separate correctness result; native
  qprep timings above do not establish C7 speed or tool TTCC.
- **C7 price, no cutover:** 196K/+2048 and +4096 saved 48/48 and 77/72 ms in
  the selector (same-ELF mirrored halves), but deployed/off/on PP was
  **452.7/452.7/448.2** and **475.0/464.2/476.7** respectively. The gate required
  a wall win at both widths. The inactive 32K/+512 control also had a 450 ms
  outlier. Do not retry this transfer unchanged or count the phase win as TTCC.

### H-phoenix-qprep-fused — preserve the two precise RoPE orders

- **Verdict:** paid leaf and integrated QSA phase win; still opt-in, not
  qualified for cutover.
- **Result:** corrected RMS square rounding and separate analytic/table
  RoPE contractions give zero output bit differences across checked modes.
  At pos196000 original Q6_K K1 projection plus Q prep **12.885→10.194 ms**
  T2048 and **25.997→20.580 ms** T4096. Keep gates, selector and KV contract.
- **Integrated:** with Q6 K128 and BF16 routed staging, same-ELF guarded
  32K/196K ABBA saves **29–58 ms** QSA projection at +2048/+4096;
  wall savings are smaller than the best cold or off/on means suggest.
  592 IDs per arm and six SAVE bodies match, W2/finish match and key
  rejection preserves active state. No short-append gain below admission.
- **Lifecycle:** qprep-on greedy/sampled STOP, retry and unpark passed at
  196K; two interrupted 32K appends matched the uninterrupted full SAVE
  hashes after retry. Exact-off and buffered/streamed controls passed.
- **C7 transfer:** authentic C7, carrier-off and carrier-on match IDs, W2,
  finish and committed SAVE at 32K/+2048 and 195880/+4096; stock certified
  selector and head visibly ran. Distinct ON key, both cross-key refusals.
  Unprofiled same-ELF ABBA on the 780M: **484.6 → 434.6 PP** and
  **446.9 → 471.3 PP** respectively. Near-cap ON was faster in both adjacent
  pairs, including the zero-major-fault pair (176 ms saved); storage reads
  differed substantially in the first near-cap pair and one 32K pair.
  No enable on those mixed replay results. [C7 parity and price](../H-qwen4-uma-agentops-gfx1103/README.md#c7-transfer-q-preparation-only).
- **Revisit:** comparable storage conditions and actual large-tool-return
  TTCC and quality before live use. Not a path to 900 PP by itself.
- **Evidence:** [Exact Q prep leaf](../H-qwen4-uma-agentops-gfx1103/README.md#sparse-attention-rank-capture-and-exact-q-prep)
  and [integrated ABBA](../H-qwen4-uma-agentops-gfx1103/README.md#integrated-qsa-query-preparation--exact-on-the-measured-tapes).

### H-phoenix-qsa-row-scale — one key scale fails the 196K candidate-cap gate

- **Stop before HIP:** keep both IU8 query digits, reduce K8 to one scale per
  pooled K128 row. CPU pricing on six authenticated tapes finds 196K L5
  failures at the candidate-cap or confidence gate **1 → 16/128**; the other
  five tapes were zero in both arms. No device gain or exactness claim.
  [Receipt](../H-qwen4-uma-agentops-gfx1103/README.md#paying-for-a-restored-parent-not-a-live-cache-hit).

### H-phoenix-qsa-mid-dot-reject — missing K32 groups leave the bound too wide

- **Verdict:** no HIP work justified for this bound, even with a free cutoff.
- **Conditions:** laptop CPU screen on six real R2 128-query captures, L0/5/9
  at 32K and 196K, original sample floor, all six fixed pairs of K32 groups.
- **Result:** zero visible pairs reject with the sample floor, and no whole
  16×16 tile skips even with the optimistic cutoff and free FP64 partial dots.
  The ideal issue saving is **0%**, below the **25%** gate. No production change.
- **Revisit:** show a materially tighter admissible upper bound for missing
  contributions and charge its own work before writing a device variant.
- **Evidence:** [Mid-dot selector screen](../H-qwen4-uma-agentops-gfx1103/README.md#mid-dot-selector-rejection--no-skip-opportunity).

### H-phoenix-qsa-physical-tile-bound — no early selector skips on the six captures

- **Verdict:** no HIP work justified on these physical K16 envelopes.
- **Result:** all three CPU bounds (centroid-radius, coordinate box, fixed H128
  box) cut zero waves on all six original R2 L0/5/9 captures at 32K/196K,
  even with the looser exact-target-only criterion and no cost charged.
  The sample cutoff is reconstructed, not a device bit capture.
- **Revisit:** materially different grouping or a stronger bound plus a paid
  summary/scan cost; not different rounding or a near-identical centroid.
- **Evidence:** `r2-qsa-physical-tile-cpu-result/price.jsonl` (`7023c582…`),
  [goal](../H-qwen4-uma-agentops-gfx1103/README.md#how-much-exact-qsa-rescoring-can-a-two-sided-interval-avoid).

### H-phoenix-qsa-f16-integer-lattice — conditional exactness, missing hardware proof

- **Verdict:** no certified HIP path yet. The lattice differs from multiplying
  general real-valued half operands under a provisional forward-error bound.
- **Condition:** widening the original K8 codes is lossless. With query codes
  rounded to integer-valued half and capped at 8192, every exact K16 partial
  sum is bounded by **16,646,144**; the two K16 sums may be rounded once
  when joined. The proof still needs WMMA to preserve representable products
  and partial sums. RDNA3 documentation gives F32 C/D and RN-even but does not
  specify the required internal precision. Tapes/canaries cannot certify it.
- **Opportunity, not measured:** **64 → 32** WMMA issues per full key/query
  tile, ~137 ms of register-only roofline difference for 196K/+4096.
  A 12.5–12.8 MB raw-half image must be built once per layer, not per
  128-query sub-batch. Keep the existing certified split-IU8/interval path.

### H-phoenix-key-owned-interval-scan — lower VGPRs and latency, below integration gate

- **Verdict:** working certified leaf; defer engine integration. No production change.
- **Conditions:** same ELF on low-power gfx1103; old interval versus key-owned
  transpose, full selector with original split-IU8 bound and weighted exact cut;
  six real 128-query tapes and 127-row error/tail controls.
- **Result:** ordered exact lists, packed interval payloads and fallback decisions
  match. **144 → 127 VGPRs**, 77 → 62 static VM instructions, same IU8 WMMA count,
  no LDS or scratch. Deep median saves **0.260/0.261/0.273 ms**, below the
  **0.3125 ms** gate. The 32K L0 leg has run-order drift. No E2E timing claim.
- **Revisit:** remove a material fraction of the epilogue issue or shared metadata
  traffic without reopening rejected precision tiers; don't repeat the same leaf.
- **Evidence:** [native interval transpose](../H-qwen4-uma-agentops-gfx1103/README.md#key-owned-native-interval-scan-a-leaf-win-below-the-integration-gate).

### H-phoenix-p1-packed-query-tiling — fewer query line addresses, small leaf gain

- **Verdict:** no integration; same certified output, below the paid gate.
- **Result:** on gfx1103, six real 128-query tapes plus tails, poison and
  overflow, prep/sample/collect share a tiled Q view with exact metadata,
  fallback and ordered FP32 IDs. Full-wave Q line addresses per load
  **16→2**, but the same full-loop distinct lines and 77 static VM ops.
  The full deep selector median gains **0.074/0.093/0.049 ms**, below
  **0.3125 ms**. 32K L0 showed large order drift and a slower pooled median.
- **Revisit:** address executed scan work, not another Q-only stride
  retune. No price claim for combining this with the key-owned transpose.
- **Interior/fringe-only split (static hold):** would leave the full-wave Q/K
  reads, numerical certificate and 64 IU8 WMMAs. Budgeting 200 serialized
  cycles/wave for removed guards/address work gives ~60 ms gross at an
  illustrative 2.2 GHz, below 100 ms. No dynamic ISA count or HIP measurement;
  only revisit for a proven larger cost or residency step. The interior cut
  requires minimum committed `bid`; never elide poison/certificate tests.
- **Evidence:** [coalesced Q](../H-qwen4-uma-agentops-gfx1103/README.md#coalescing-packed-selector-q-does-not-remove-much-selector-time).

### H-phoenix-selector-true-cut — sample floor is only part of the one-byte problem

- **Verdict:** CPU oracle; do not promote one byte or the tested projection
  certificate. Per-32 scales could support a different cheap *exact* filter
  if a strong paid cutoff is available.
- **Result:** six 128-query real R2 tapes, true weighted kth score supplied
  free. Single-scale L5 7,960 → 3,193 mean candidates but 8/128 rows still
  exceed 4,096; L9 7/128. Per-32 L5 free-cut 2,274 mean and zero overflow,
  but rescoring 1,024 keys from one exact anchor per 16 rows still overflows
  69/128. Rank-96 query PCA plus residual-norm bound, even with free exact
  cutoff, overflows all near-cap rows.
- **Evidence:** [cutoff and projection oracles](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#qsa-omission-screens-the-cutoff-matters-but-the-cheap-proof-must-be-paid).

### H-phoenix-selector-self-seed — current-query midpoint witnesses recover the cutoff

- **Verdict:** positive CPU work/contract screen, not an engine win. Changes
  the premise of the rejected one-byte selector, not a retry of the old anchor.
- **Result:** 64-bin histogram around the top 768 per-32-scale midpoints,
  exact seed scores and full weighted cutoff reproduce all 768 real ordered
  lists. Deep 845–864 mean seeds and 1,345–2,274 unique exact scores; no final
  over-cap rows. Pre-seed peak is 10,240 records, so bounded staging is new
  cost. Cheap lower-endpoint cutoff alone still overflows 124/100 rows on
  L5/L9. Existing split+interval may exact-score fewer keys; only the full
  cheap-scan-plus-seed route could pay for this new stage.
- **Evidence:** [native self-seed screen](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#a-stronger-cutoff-from-the-current-query-not-a-prior-anchor).

### H-phoenix-selector-self-seed-postscan — compact passes still leave no scan budget

- **Verdict:** no selector integration of the tested postscan. The midpoint
  witness works, but the executed GPU stages are too expensive relative to
  full split+interval on the same tapes.
- **Result:** 384 real 196K ordered lists match on gfx1103. Compact seed/survivor
  lists reduce postscan medians to **2.087/3.127/2.652 ms** at L0/5/9 from
  5.262/7.042/6.247 ms raw-grid. These omit the cheap scan and final ordering.
  Historical whole selector **3.118/3.675/3.007 ms**, leaving **1.031/0.548/
  0.355 ms** for the missing work; ~0.41 ms arithmetic alone at measured IU8
  peak is a scale estimate, not a paired GPU price or hard bound.
- **Revisit:** substantially different witness/transport with fewer record
  and exact scoring stages. No width/histogram sweep under the same design.
  [Evidence](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#paying-for-the-self-seed-after-the-scan).

### H-phoenix-qsa-q4-low-digit — partial low correction still floods the selector cutoff

- **Verdict:** CPU work screen fails for the tested cap/sample policy; no HIP price.
- **Mechanism:** exact IU8 high product, approximate signed IU4 low product,
  Cauchy residual certificate in addition to the stock key/query bound.
- **Result:** original six tape score intervals contain the FP32 tree and
  all certifying rows retain ordered IDs. With the best tested step 16 K32
  bound, deep fallback counts **1/75/24 of 128**, versus split **0/1/0**;
  L5 mean candidates **4,253 vs 2,958**. Aggregate and step 12/20 are no better.
- **Revisit:** substantially cheaper certificate or cutoff/overflow dataflow;
  do not implement the same candidate work in HIP hoping for an IU4 gain.
- **Evidence:** `qsa-q4low-hybrid-v1/report.json`.

### H-phoenix-native-qsa-stream-overlap — selector and attention slices do not repay the fork

- **Verdict:** no integration for 8×512 stream overlap. No demonstrated
  wall improvement against a stable matched control.
- **Conditions:** low-power gfx1103; span/transpose in both arms, skew QK2,
  32K primer then 195,880/+4096 and repeat, same ELF and roots, ABBA.
- **Result:** summed deep QSA phase vs first serial worker **+25–27 ms**
  and **+17–20 ms**; wall **+75–85 / +58–72 ms**. The second serial worker
  slows in unrelated phases too, so aggregate deep means cannot establish
  an overlap win. IDs/W2/finish match and guard `[]`.
- **Revisit:** show a more complementary producer/consumer resource mix or
  remove work; don't sweep slice sizes on this ambiguous mean.
- **Evidence:** `k3-qsa-overlap-paid-v1-result{,-guard}`, `COMPLETE`.

### H-phoenix-selector-four-head-lane-pack — smaller register live state does not repay shorter key tiles

- **Verdict:** no selector integration. Packs four query heads along the
  WMMA dimension, four queries per wave, and keeps eight instead of 32
  live FP32 head results per lane. Preserve the integer score, original
  head summation order and interval certificate. Tests direct key reads
  and a shared 2 KiB key tile across four query waves.
- **Result:** debug endpoint/record fixtures and six original ordered tapes
  match. Both narrower tiles lose against the incumbent key-owned transpose
  on all three settled deep tapes, by roughly **0.16–0.32 ms per 128 queries**
  in whole-selector event pairs/runs. Direct/LDS kernels use **71/70 VGPRs**
  and no scratch; register count alone did not predict the chain.
- **Evidence:** `k3-qsa-head-packed-v1-result{,-guard}`, `COMPLETE`.

### H-phoenix-selector-i8-sparse-outlier — better query scale does not rescue the cheap bound

- **Verdict:** no HIP variant justified at the stock weighted sample floor.
  One signed IU8 digit plus exact-in-model sparse coordinates (with a
  conservative floating-point bound), scale optimized for residual L2,
  global or per-K32. Six R2 query/key tapes, 128 rows each.
- **Result:** with two sparse corrections per K32, deep L0/L5/L9 fallback
  **3/106/68** of 128 versus **0/1/0** for split. Mean deep L5 survivors
  **4,982 vs 2,958**, before paying sparse correction gathers. Checked
  interval containment and ordered IDs for certifiable rows. Reduced
  outlier scale alone does not recover the sampled lower floor.
- **Evidence:** `k3-qsa-outlier-scale-v1/report.json`, `1dabaecf…`.

### H-phoenix-selector-h13-integer-half — paid full selector wins without a second digit

- **Verdict:** positive guarded leaf and paired provisional worker; not certified.
  Keep split-IU8 for sampling. Collect with integer-valued binary16 queries
  bounded by ±4096 and exact signed key bytes; K32 integer magnitude ≤2^24
  before FP32 dequantization. This bounds ideal FP32 intermediates, not
  actual WMMA accumulation. The counterexample in
  `H-phoenix-native-wave64-wmma` applies: H13 currently lacks a separate
  hardware error term and is not certified or snapshot-key interchangeable.
- **Result:** six 128-query real R2 tapes, all ordered IDs and canaries
  match. Direct conversion saves roughly 0.35–0.44 ms per deep 128-query
  selector (including rescoring/fallback) versus key-owned split; per-call
  key image comparable. Deep L0/L5/L9 fallbacks 0/3/0 vs 0/1/0.
- **Evidence:** `k3-qsa-h13-paid-v1-result{,-guard}`, `COMPLETE`, command
  log `4bc313e1…`; CPU H12 screen `k3-qsa-h12-exact-v1/report.json`.
- **Paid integration:** selective-ingress warm ABBA (one ELF, 32K primer,
  195,880/+4096 first and repeat) **673.4→685.1 PP / 667.7→682.6 PP**.
  Both deep visits match all 16 greedy B-frontier IDs, W2 7/7, guard `[]`.
  Paid selector phase drops 111–124 ms. **127/149 ms** remain to 700;
  snapshot-key compatibility and quality are unqualified. `k3-qsa-h13-integrated-v2-result`,
  report `080a9f33…`.

### H-phoenix-selector-cold-branches — compact fallback does not move the paid selector enough

- **Verdict:** no worker integration. Six actual tapes, same-ELF H13
  full selector with fallback compacted to 4 pair slots × 64 CTAs and
  a GPU queue pass, or lazy Q loads in interval rescore, or both.
- **Result:** ordered IDs match. Compaction changes H13 median L0/5/9
  **2.37/2.96/2.30 → 2.33/2.90/2.27 ms**, with comparable movement in
  the split control; relative win not established. Lazy/combined not
  reliably better either. No general statement about workloads with
  more fallback rows or separately different rescore algorithms.
- **Evidence:** `k3-qsa-cold-branches-v1-result{,-guard}/COMPLETE`,
  command log `efc9cd00…`, guard `[]`.

### H-phoenix-selector-coarse-endpoint — loose error sum fails as endpoint, weak as prefilter

- **Verdict:** no worker addition. On six actual R2 tapes, aggregate
  error replacing per-head error increases near-cap L0/L5/L9 full
  fallback counts from 0/3/0 to 11/18/0 for H13; exact split model 0/1/0
  to 9/12/0. H13 mean candidates +750/+445/+81. CPU bound sensitivity
  does not certify the underlying H13 WMMA.
- **GPU follow-up:** coarse bound used only to skip entire 32-lane
  packets with no possible upper hit; keep original endpoints otherwise.
  Lower-bound-only deferral also tested. All ordered IDs match on the
  six tapes; no material consistent control-relative leaf speed gain.
- **Evidence:** `k3-qsa-h13-aggregate-v1/report.json`, `a3f37881…`;
  `k3-qsa-h13-reject-v1-result{,-guard}/COMPLETE`, command `554c9d0c…`.

### H-phoenix-selector-h13-keyscale — folding key scale into the key image does not pay

- **Verdict:** no worker addition. Per-K32 pre-scaled half keys remove
  four FP32 tile updates, but paid prep and full selection on six real
  tapes do not consistently beat the existing unscaled H13 path. All
  ordered IDs match. This does not certify FP16 WMMA error.
- **Evidence:** `k3-qsa-h13-keyscale-v1-result{,-guard}/COMPLETE`, `8be1ca31…`.

### H-phoenix-selector-two-key-rescore — exact narrower groups do not pay

- **Verdict:** keep one candidate per wave. Two 16-lane groups reproduce
  the XOR16 sum in registers before the untouched tree; exact packed
  bounds, rescore keys and ordered IDs on six real tapes with prepared
  H13 and split-arithmetic synthetic fixtures.
- **Result:** settled deep pairs neutral or slower, typically +0.02–0.12
  ms/128 queries. No integration. Guard complete.
- **Evidence:** `k3-qsa-h13-two-rescore-v1-result{,-guard}/COMPLETE`, `4aafacd2…`.

### H-phoenix-selector-h13-vector-ingress — coalesced half tiles do not pay

- **Verdict:** no stack change. Layout-only interleave of vector8 records
  across 16 queries or both queries and prepared keys. Same H13 layout
  admission and original split sample. Inline key fallback also matches.
- **Result:** original six tapes, identical candidate/cut bits, ordered
  IDs and canaries. Deep settled median deltas (L0/5/9, ms/128 queries)
  **+0.036/+0.001/+0.085** for Q and **+0.035/−0.002/+0.081** for Q+K
  where key scratch admits prep. Clean guard. Not a proof of H13 math.
- **Evidence:** `k3-qsa-h13-ingress-layout-v1-result-v2/COMPLETE`,
  command `cd656108…`.

### H-phoenix-iu8-packed-cert — exact collector reduces atomic traffic
- **Verdict:** positive replay, not a release qualification. Keep H13 experimental.
- **Conditions:** gfx1103 split-IU8 transpose, 50,002-block cap, separate
  weighted tail, 16-bit candidate and certified-block counts. Magnitude
  outliers must request full scoring; do not extend beyond the count bound.
- **Result:** 25→17 static atomic sites, 127 VGPR unchanged; six ordered-ID
  replays pass, deep L0/5/9 time falls 4.86/5.44/2.71%. Transfer during the
  campaign; remeasure integrated wall independently.
- **Evidence:** [release screen](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#release-integration-integer-selector-own-roots-not-yet-qualified).

### H-phoenix-selector-cta-query-reuse — load split digits once for four key waves

- **Verdict:** positive replay on gfx1103. Unlike Q-only repacking, the
  CTA fetches each 16 KiB query panel once across four waves into XOR LDS.
  117 VGPR, no scratch. Same six ordered lists and synthetic checks.
- **Result:** `rc1-lds-result` deep L0/5/9 full 128-query selector medians
  2.866→2.598 / 3.326→3.017 / 2.710→2.492 ms vs unpacked-counter transpose.
  `rc1-team-result` eight waves 2.617/3.143/2.503; no further gain.
- **Worker:** `rc1-f-result`, four alternating workers, 551.07 first /
  685.60 repeat PP, deep selector 799–824 ms vs 841–854 in C. No wall win:
  GDN 5471 ms on shifted first leg 1, QSA attention 1047 ms on original
  first leg 0. Unit swap peak 168.4 MiB; no causal attribution. Same IDs.
- **Follow-up:** `rc1-seed-result`, high signed dot ×256 as WMMA C operand
  for the low dot. Exact IDs, 113 VGPR, 2.555/3.064/2.480 ms; mixed vs
  four-wave LDS. No reason to serialize those dots in the worker.

### H-phoenix-iu8-pack8 — fewer atomic sites, mixed latency

- **Verdict:** hold. `rc1-pack8-result` batches eight disjoint reservations
  per half-wave; 10 static atomic sites, 115 VGPR, no spills, exact six
  tapes and synthetic checks. gfx1103 deep 2.522/3.045/2.541 ms versus
  2.598/3.017/2.492 in separate four-wave LDS replay. No consistent win.

### H-phoenix-iu8-k32-lookahead — no incremental gain
- **Verdict:** no worker edit. Coalesced key certificate and next K32
  fetched before issuing current head WMMAs, `rc1-look-result/COMPLETE`.
  Same six lists and synthetic checks. Deep L0/5/9 2.592/3.022/2.507 ms
  vs 2.598/3.017/2.492 in the earlier four-wave LDS replay on gfx1103.
