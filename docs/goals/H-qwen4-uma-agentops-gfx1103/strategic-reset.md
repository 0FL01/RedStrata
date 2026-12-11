# Native prefill strategic reset (2026-12-11)

**Status: active R&D, not a cutover.** Target sustained **700+ PP** on long appends,
then establish whether **900–1,000 PP** is viable on the Radeon 780M (`gfx1103`,
Ryzen 7 7840HS, ROCm 10.2, low-power). Choose the faster arithmetic first and
then make it reproducible. Leave exact C7 (`d4ed5996` streaming RESTORE) as the
control/rollback. Do not treat unused leaf thresholds as release requirements.

Keep the original split UD-IQ3_S, external Q8_0 Engram, physical 200K Q4_0,
T4096, native W2, tools/vision and memory headroom. New arithmetic gets its own
snapshot policy and compatible roots. It does not owe matching C7 logits or
trajectory. It does owe causal masking, deterministic committed execution and
same-policy state, W2 and cancellation semantics. In R&D, separate local oracles
and paid dispatch from task/lifecycle qualification. A release must
avoid material task-quality regressions on paired `high`-effort AgentOps runs
with equal, sufficient budgets and separately checked lifecycle.

## Integrated baseline selection

Start from [native QK2 + interval](README.md#native-two-digit-qk-plus-certified-interval-selector),
not exact C7. The previous combined run's reference was **634.8 PP** at
195,880 retained / +4,096 (4,095 batched rows plus one verifier token).
The separate QK2 LDS skew run reduced the measured deep attention phase by
91–93 ms; the selective BF16 HC bridge screen reached **675.5 PP** at
32,976 / +4,096, with mixed attribution to HC. The exact Engram read-width
experiment won both paid 32-thread pairs on first and repeated requests. These
are reasons to test the package, not additive speed estimates. Leave the stock
GDN out and existing large routed BF16 Dm in the package; the S128 GDN out
phase win did not improve either paired deep wall time. Package A uses the
combined QK2+interval arithmetic, original LDS and HC, 16 Engram reader threads.
Package B uses the skew, compact BF16 bridge and 32 readers together. The same
private `2fc528c3…` ELF serves both with own-policy prefixes. RESTORE is reported
separately. This is a fixed-tape repeatable screening point, not proof of a real
AgentOps quality or time-to-correct-completion win.

## What could move the 900 PP target?

At +4,096, 700 PP is **5.851 s** and 900 PP is **4.551 s**. Do not divide a
single traced kernel delta by the whole budget or add gains from unmatched runs.
The [original matching trace](README.md#native-near-cap-dispatch-trace-after-the-qsa-stack)
shows that near-cap QSA scan/rescore and sparse QK/PV together cost **1.564 s of
profiled dispatch time**, while routed GU/down/combine costs **1.294 s**. Either
family alone is smaller than the prior **1.901 s** wall gap, before charging any
replacement costs. Trace timings are not removable wall time. The same low-power
GPU's register-only FP16 throughput is **16.115 TF/s**; IU8 is **15.616 TOPS**.
Changing opcodes alone is not a route to a higher compute roof.

- **Selector:** the paid one-digit tier overflowed the actual 4,096-record cap.
  Give it the exact weighted kth score for free before another GPU iteration.
  This distinguishes a loose sampling floor from a loose one-digit bound. A
  separate projection oracle asks whether reducing the K dimension with a
  residual-norm certificate could remove work without changing a selected ID.
- **Attention:** fixed rank64 skips and rank-aligned multi-query reuse have
  negative evidence. Give an oracle arbitrary key compaction and the complete
  eight-head probabilities. Sort/compact once in that thought experiment;
  charge actual QK and PV only to a later rule that can prune *before* QK.
- **Routed/dense:** 94% of issued routed rows at +4,096 are already useful; the
  repeat cost is decoding/delivering operands, not row padding. A compact
  layer-local weight representation with reuse across independent token tiles
  is worth more than a new CTA order only if a paid replay beats the existing
  register-held implementation, including panel creation, writes, reads and
  peak memory. Do not retry global FP16 expansion, wave cohort sharing, or
  dense output bands under unchanged traffic/register assumptions. Gufo's wide
  buckets show a place to share decode, not a Phoenix timing or an IQ4_XS path;
  its NPU offload and Carnelian's split-PCIe transfer savings do not transfer to
  this single mapped gfx1103 setup.

## Paid package: deep pairs win, prior absolute best still stands

Guarded ABBA (`reset-frontier-v2-result`) uses fresh worker processes and A/B/B/A
order with 32K/deep depth order reversed for the last two legs. The workers
restore their own policy's prefix, run the same +4096 tape and use greedy W2.
The 200K arm requests 16 output IDs so 199,976 prompt IDs and the output cap fit;
32K uses 32. The 196K B root was prepared separately in v1; the v1 performance
series did not complete because 199,976 + 32 exceeds 200,000. V2 reuses that
independent root and does not book the failed series as data.

| Retained / fresh | PP A → B | PP wall A → B (ms, two legs) | TTFT A → B (ms, two legs) | TG A → B |
|---|---:|---|---|---|
| 32,976 / 4,096 | 652.8 → 653.6 | 6202.9 / 6346.3 → 6110.7 / 6423.9 | 6360 / 6493 → 6261 / 6577 | 36.59 / 37.14 → 36.66 / 37.17 |
| 195,880 / 4,096 | 595.9 → **623.5** | 6862.2 / 6885.2 → 6577.0 / 6561.5 | 7335 / 7064 → 6757 / 6740 | 8.88 / 30.21 → 23.60 / 29.81 |

Deep paired PP wall savings are **285 / 324 ms**; QSA attention **92 / 94 ms**
and combine **205 / 203 ms**, with host PLE phase down from about 470 ms to
300 ms. The combine interval includes host wait and must not be assigned to
routed compute. 32K phase savings are offset by unrelated GDN and HC timing
spikes. Near-cap decode is noisy, including a slow first A; there is no TG
improvement claim. RESTORE is separate: 32K 0.58–0.60 s A / 0.51–0.54 s B and
deep 2.68–3.22 s A / 2.50–2.53 s B. The paired package point is below the
previous absolute 634.8 PP screen (different workers/run); do not add 285–324 ms
to the earlier reference. This package needs another **718 / 2,018 ms** for
700 / 900 PP on its measured deep mean.

Deep +8 declined QK2 and used stock HC. The +4096 witness logged all ten QK2
calls (original vs skew) and all 38 BF16 bridge pairs with both Q8 consumers in
B. All timed IDs, W2 counts and finish repeated within each policy; first
cross-policy ID differs at index 0 at both depths. Deep W2 7/7, 32K W2 15/15.
No quality, sampled or lifecycle qualification. Min sampled free VRAM **2,428.8
MiB**, guard `[]`, serving restored. Artifact root below is relative to
`~/.cache/opencode-tmp/opencode/polystrata-runs/agentops-k123-qual-20261210/` on
`phoenix-nxm`: `reset-frontier-v2-result{,-guard}`, report `80d9c86d…`, recipe
`f30bfe82…`, ELF `2fc528c3…`. Runner: `reset-frontier-v2/{lease.sh,price.py}`;
v1 holds the new immutable root (not written again by v2).

## Integrated warm-worker frontier: 654.9 PP at 196K

`reset-frontier-warm-v1-result` puts both original shapes in the same worker,
always 32K then 196K, and adds a second 196K GEN from the same root immediately
after the first. Same ELF, settings, roots, tape, greedy limits and A/B/B/A.
This distinguishes a new deep request after the model is warm from the first
GEN of a fresh worker, and from warming one particular append's Engram rows.
All rows below include both legs, including the 32K A outlier.

| Retained / fresh | PP A → B | PP wall A → B (ms) | TTFT A → B (ms) | TG A → B |
|---|---:|---|---|---|
| 32,976 / 4,096 first in worker | 550.0 → **690.4** | 6159.7 / 8734.5 → 5947.1 / 5917.9 | 6305 / 8895 → 6094 / 6074 | 37.29 / 36.76 → 35.67 / 37.14 |
| 195,880 / 4,096 first at depth | 639.1 → **654.9** | 6369.2 / 6449.7 → 6270.6 / 6237.5 | 6436 / 6520 → 6342 / 6309 | 39.94 / 39.65 → 38.95 / 38.98 |
| 195,880 / 4,096 same-tape repeat | 634.1 → **650.2** | 6430.8 / 6488.1 → 6317.7 / 6281.8 | 6504 / 6557 → 6387 / 6352 | 39.60 / 39.68 → 38.42 / 38.95 |

Deep paired wall savings **99/212 ms** first, **113/206 ms** repeat. The B
first-at-depth mean is a new absolute measured point, not the percentage gain
against historical 634.8 PP. Repeating the exact tape did **not** make either
policy faster in this run. The simpler fresh-worker experiment above remains
a separate regime. At 32K A's second PP/TTFT is an outlier with QSA attention
2,559 ms and combine 1,405 ms; do not infer a 25.5% typical improvement.
Deep W2 throughput is **2–3% lower** by the two-arm averages, with the same
7/7 acceptance. Deep first-at-depth RESTORE 2.68–2.70 s A / 2.55–2.56 s B.
Every same-policy ID array, W2 count and finish repeats; the cross-policy
first ID differs at output index 0. No deployment, quality or tool-return claim.
Guard `[]`; minimum sampled free VRAM **2,427.6 MiB**; serving restored.

For the 196K first-at-depth B mean of **6.254 s**, the remaining cuts are
**403 ms to 700**, **1,703 ms to 900**, and **2,158 ms to 1,000 PP**. On the
same-tape repeat B mean, 700 needs **448 ms**. Current B timing slices near cap:
**958–961 ms** selector, **688 ms** sparse attention, **1,211–1,212 ms** routed
matrix pair, **1,200–1,207 ms** GDN projection buckets, **390 ms** recurrence.
This is the actual integrated phase budget (not instrumented dispatch sums
borrowed from another package). Event periods can include waits; they are
not independently removable. See `reset-frontier-warm-v1/{lease.sh,price.py}`
and `reset-frontier-warm-v1-result{,-guard}` (report `f781c72b…`, checked `COMPLETE`).

## QSA omission screens: the cutoff matters, but the cheap proof must be paid

Laptop CPU only. Six original R2 selector tapes, 128 queries each, layers
0/5/9 at 32K/T512 and 196K/T2048. Compare the original approximate sample
floor with an oracle that supplies the **true weighted kth exact score** for
free; keep equality and the exact partial-tail weight. All modeled intervals
contained the original host FP32 tree scores. These are counts, not a claim
about the native package's new query distribution, gfx1103 FP bits or latency.

| Deep layer | Split/sample mean | One byte, sample → true | One byte, true over cap | Per-32 scales, true mean / max | Per-32 scales, practical 1024-anchor overflow |
|---|---:|---:|---:|---:|---:|
| L0 | 2,037 | 3,614 → 1,497 | 0/128 | 1,340 / 1,890 | 10/128 |
| L5 | 2,958 | 7,960 → 3,193 | 8/128 | 2,274 / 3,424 | 69/128 |
| L9 | 2,666 | 6,307 → 2,621 | 7/128 | 1,900 / 2,891 | 37/128 |

Even the free cutoff does not rescue all admissible rows of the single-scale
one-byte design. Per-32 scales remove this overflow **only** with the free
cutoff; exact-rescoring the first query's top 1024 IDs for other rows in each
16-query band does not recover the needed floor. On L5 the latter would visit
**4,710 unique exact scores per row** if allowed to bypass the cap, before the
anchor scan. Keep split-IU8/interval. A follow-up must produce a substantially
stronger *cheap certified floor*, not vary the list cap and count the cheap
pass alone.

An orthonormal projection with a residual-norm certificate also fails to remove
whole selector work on these tapes: even a free basis fit to the **same queries**
(not an online proposal), a free exact cutoff and rank 96 leave **128/128**
over-cap rows on each near-cap tape (means **11,976–13,216** candidates). The
older-key PCA also fails at rank 64. This rejects the tested residual-norm
envelope, not all indexing or approximate retrieval algorithms.

On the 48 original sparse attention captures (768 heads), give the offline
oracle all QK scores and allow arbitrary shared key compaction rather than
fixed rank64 drops. Dropping 25% of keys already requires a per-row median
worst-head omitted mass of **0.93–2.62%** at near-cap L0/L5/L9, *even allowing
different optimal keys for each head*. The actual common-set heuristic has
**1.08–3.88%** omitted mass and **0.56–1.80%** worst-head relative-L2 output
error by layer median. At 50% the relative error reaches **2.45–5.69%** by
layer median. This is not a task-quality verdict. It rules out extrapolating
small-error free PV skips to an all-head cheap pre-QK omission policy.
`reset-qsa-oracles-v1/price.py`, `reset-qsa-oracles-v1-result/{selector,attention}.json`
(`f4b6d6ca…`, `2118e844…`, checked `COMPLETE`).

## Dense whole-matrix staging: removing repeated decode still loses

The earlier B256 [paid chain](README.md#q5-column-bands-decoding-once-did-not-pay-for-the-repeated-x-sweeps)
repeated X sweeps. This time expand each original Q5_K matrix once in one
bounded 16–32 MiB FP16 image. Two guarded laptop tests separate the library
choice from the materialization dataflow. Both use original L0 weights,
seeded activations and gfx1103/ROCm 10.2/low-power, ABBA and BAAB. Charge the
expanded image every invocation, not only warm GEMM from an existing image.

| T4095 chain | Register-held stock (ms) | Full image (ms) |
|---|---:|---:|
| Z, rocBLAS FP16 inputs / FP32 output | 8.09 | 43.00 |
| GDN out, rocBLAS FP16 inputs / FP32 output | 9.13 | 46.66 |
| raw QKV, rocBLAS FP16 inputs / FP32 output | 16.29 | 86.52 |
| fused QKV → conv/L2/history + Z, native WMMA, stock X raster | 25.79 | 37.52 |

rocBLAS expansion itself took 0.33–0.65 ms; even its cached-image GEMM was
42.67–86.00 ms. Do not ascribe the loss to expansion or infer which rocBLAS
ISA was selected from that timing. Independent sampled half operands and
FP64 dots, output and scratch guards passed; max relative RMS between GEMM
arms was **0.00128%**. The raw QKV test deliberately omits the fused consumer
from both arms. Lifting the library out of the comparison reduced the loss but
still did not pay: at T2047 the fused native chain is **12.98 → 19.70 ms**,
and all QKV/conv/L2, Z and history bits match in both shapes. The latter is not
another strip sweep: both native arms use the original X raster and fused
consumer. Don't revisit whole FP16 staging with this raster, narrow bands, or
the tested rocBLAS route; require a new compact representation or materially
different on-chip reuse that doesn't put a widened weight stream on that path.
Receipts: `reset-dense-whole-v1-result{,-guard}` and
`reset-dense-wmma-full-v1-result{,-guard}`, both with verified `COMPLETE` and
empty guard stop reasons.

## A stronger cutoff from the current query, not a prior anchor

Same six CPU selector tapes. After the cheap per-32-scale scan, keep its
upper bounds and rank the interval midpoints of sample-admitted keys. Exact
scores of the strongest seed from *this query* certify a new weighted lower
cutoff; no assumption about similar neighboring queries. A 64-bin histogram
selects a whole boundary bin around the top 768, so it does not depend on a
large exact sort of approximate scores. A survivor has `upper >= cutoff`;
seed scores can be reused. All 768 complete ordered ID lists matched the
original FP32 tree, with the original partial-tail weight. This tests the
algebra/workload, not the device arithmetic or contracts of a full selector.

| Deep layer | Records before seed, mean / max | Histogram seed mean | Unique exact scores | Rows with final >4,096 |
|---|---:|---:|---:|---:|
| L0 | 3,291 / 5,160 | 863 | 1,345 | 0/128 |
| L5 | 6,010 / 10,240 | 864 | 2,274 | 0/128 |
| L9 | 4,929 / 7,589 | 845 | 1,900 | 0/128 |

All three 32K tapes also fit the final cap. Computing the weighted kth of
only the cheap *lower* endpoints is insufficient: L5/L9 leave 124/100 deep
rows over cap. The structured seed is a changed premise for one-digit work.
The input needs a separate bounded transport (up to 16,384 records/query in
this price); overflow or proof failure must route to the incumbent. Do not
allocate the transport as if 4,096 were the limit before the seed stage.
`reset-qsa-selfseed-v1/price.py`, `reset-qsa-selfseed-v1-result/report.json`
(`cd9d7083…`, checked `COMPLETE`).

Comparison is against **split + interval**, not raw split/sample. The older
interval screen exact-scored 979/1,713/1,187 keys on the deep L0/5/9 32-row
subsets, so the new route does **not** justify claiming a cheaper exact
rescore. Its potential is to replace the full two-digit pass, then pay the
seed, enlarged record stream, cutoff, survivor score and fallback. The
selection semantics need not change. Use a paid postscan/whole-selector
comparison on real tapes, not the free-cut CPU counts, for go/no-go.

### Paying for the self-seed after the scan

Guarded HIP on the same laptop, using saved records derived from the three
original 196K tapes. The full compact **postscan** pays for midpoint
histogram, seed compaction, exact seed dots, weighted radix cutoff, survivor
compaction and additional exact dots. It retains all 384 ordered lists against
the independent FP32 replay. The zone priced starts after group32 scan output
exists and stops before final GPU ordering/dispatch/fallback; host final
ordering is used only to check IDs. It is not a full-selector timing. An
initial one-wave-per-raw-record price lost much of its time; the compact
version replaces raw-grid sweeps with two issued lists and keeps Q fragments
across exact scores in each wave.

| Capture (128 deep queries) | Raw-grid postscan median (ms) | Compact postscan median (ms) | Historical full split+interval (ms) | Time left for all other work (ms) |
|---|---:|---:|---:|---:|
| L0 | 5.262 | 2.087 | 3.118 | 1.031 |
| L5 | 7.042 | 3.127 | 3.675 | 0.548 |
| L9 | 6.247 | 2.652 | 3.007 | 0.355 |

The cost is now measured, not implied by the number of exact visits. The
remaining time is a cross-run scale check, not a paired comparison. Even
ignoring all bound arithmetic and memory, at the measured register-only
15.616 TOPS the full one-digit 49K-key × 128-query × four-head K128 scan
needs about **0.41 ms**. L9's leftover time is less than this estimate and
L5 leaves about 0.14 ms for all other work. **Do not integrate this
self-seed implementation.** A viable revisitation needs a different cheap
witness/compact scan that doesn't pay this record transport and two scoring
stages, not a retry of the same histogram/launch schedule. This is not a
hard device lower bound or rejection of all certified one-digit arithmetic.
`reset-qsa-postscan-{v1,v2}-result{,-guard}`, checked `COMPLETE`, guards `[]`.

## Decision for the next structural cycle

Freeze the warm-worker recipe as the current experimental control, with the
fresh-worker result kept separately. C7 remains production. At near-cap +4096
neither replacing the entire current selector and attention event budget
(~1.65 s) nor eliminating the entire ~1.21 s routed matrix budget would
alone close the **1.70 s** gap to 900. Treat that as a scale check, not a
model of overlapping wall time. The tested attention omission and exact
selector staging do not provide a paid route to 900. Whole FP16 projection
expansion fails with both GPU consumers, despite eliminating repeated decode.

The defensible remaining bet is **avoiding repeated operand work without a
widened global stream**: a compact lossless weight tile reused across
independent token tiles, plus a separate certified sparse operator that needs
less scan or PV work. Start with a fully paid paired routed replay covering
IQ3_XXS, IQ3_S **and** IQ4_XS rather than one positive layer. Count on-chip
reuse, transferred bytes and the down/combine consumer, with actual route
widths and bounded scratch. If the compact producer still pays the same
LDS handoff, VGPR lifetime or widened-stream bill as the rejected attempts,
do not build it. To justify 900, show material wall gains in more than one
family on the same package; nothing measured here meets that bar. Re-run
paired real tool TTCC and the independent high-effort and lifecycle gates
only after freezing a substantially faster candidate. **700 and 900 remain
open; evidence is not a release qualification.**
