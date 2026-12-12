# Native prefill strategic reset (2026-12-11)

**Operator update (2026-12-12 23:08–23:09 UTC+3):** choose the best measured
speed/quality trade-off and deploy it on the personal Phoenix lab host.
Stop polishing prefill; defer the 1,000 PP research target. Run short
checks on the Radeon 780M (`gfx1103`, Ryzen 7 7840HS, ROCm 10.2, low-power)
at **64K**, not hour-long suites or another 196K run. Service interruptions
are allowed. This changes the rollout decision for this lab, not a public
release standard or the grades of any prior test. Keep C7 and its sessions.

**Operator update (2026-12-12 21:04 UTC+3):** Swift is retired. Stop the
weights experiment; no more Swift tests or cutover. Prioritize task quality
at high prefill on the original UD-IQ3_S. Keep the 700+ PP release gate,
`high` effort for paired comparisons against C7, original W2 and strict
answers. First price HRA on independent roots, then screen it on dev. Do
not select arithmetic from holdout. Defer wide decode until this is settled.

**Effort update (operator, 2026-12-12 16:04 UTC+3):** Swift uses
`xhigh`. Use `xhigh` on the original as the matched control. Compare
historical `high` runs separately; their prompt IDs and effort differ.

**Operator update (2026-12-12 15:55 UTC+3):** stop the original-only
qualification. Compare the original first shard with the operator-supplied
[Swift IQ3_S](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF)
**on the same Q engine**. This supersedes the earlier prohibition on a
model change only for this candidate. Do not replace or separately test
other shards. Switch to Swift only if **both quality and time to correct
result (TTCR)** improve. Keep the 700+ PP, lifecycle and rollback gates.
The operator also requested background architectural work on [50–60 TG](../H-qwen4-uma-decode-accel-gfx1103/README.md#new-target-5060-tgs-on-phoenix-2026-12-12).
Do not change decode policy during the weights comparison.

**Release window (operator, 2026-12-12 12:47 UTC+3):** resume the 700+
Qwen4 release first. The operator permits stopping production for isolated
tests for 12 hours, ending 2026-12-13 00:47 UTC+3. This supersedes the
morning no-interruption restriction, **not** the quality gate. Restore C7
between series and leave it selected unless the new worker qualifies. Keep
its executable and slots, use separate snapshot directories and verify the
live engine, text, tool calls and vision after cutover. Commit and push.

**Priority change (operator, 2026-12-12 after the morning check):** diagnose
quality losses against C7 before pursuing throughput. A modest prefill cost
is acceptable for stability. Keep C7 in service pending qualification.

**Arithmetic policy (operator, reaffirmed 2026-12-12):** choose the faster
arithmetic first, then make that arithmetic deterministic. **Do not optimize
historical MMQ arithmetic.** Compare against the chosen operator, not legacy
rounding. Keep exact C7 (`d4ed5996` streaming RESTORE) as the control and
rollback only. Do not treat unused leaf thresholds as release requirements.

Keep the original split UD-IQ3_S, external Q8_0 Engram, physical 200K Q4_0,
T4096, native W2, tools/vision and memory headroom. New arithmetic gets its own
snapshot policy and compatible roots. It does not owe matching C7 logits or
trajectory. It does owe causal masking, deterministic committed execution and
same-policy state, W2 and cancellation semantics. In R&D, separate local oracles
and paid dispatch from task/lifecycle qualification. A release must
avoid material task-quality regressions on paired `high`-effort AgentOps runs
with equal, sufficient budgets and separately checked lifecycle.

**Operator update (2026-12-12 01:47 UTC+3):** work autonomously overnight,
without questions. Target a working deployment on `phoenix-nxm` by 09:47
UTC+3. This goal stays open until the new **Qwen4** worker sustains 700+
PP on 195,880 + 4,096 first and repeat with both primers, passes lifecycle
and paired high-effort quality checks, is pushed to `origin/main`, and is
running with verified health, tools and vision. Keep C7 and its slots intact
for rollback. No Inkling deployment or model substitution. If qualification
fails, restore service on C7 rather than treating availability as a cutover.

**Lab access (operator, 2026-12-12 01:51 UTC+3):** `phoenix-nxm` is a
personal lab machine with no production clients. The operator authorizes
exclusive use, service interruptions and hardware configuration changes
without further approval for this campaign. Keep the GPU guard, lease,
rollback and the low-power comparison conditions. Commit and push verified
changes to `origin/main` as work progresses; an opt-in commit is not itself
a deployment or evidence of release quality.

**Operator update (2026-12-12 01:56 UTC+3):** continue to **1,000 PP**
on the same 195,880 + 4,096 workload. Require 4,096 ms or less for each
primer's first and repeat means, without phase timing, on real restored
roots with the full fresh append. A shorter prompt, a reused answer or a
leaf projection is not a result. The earlier 700+ release and deployment
remain a separate milestone. Keep that frozen binary unchanged during
qualification. Use the same quality and state gates for any later cutover.

Against Q paired first / repeat this takes another **1,567 / 1,537 ms**
off wall. Even after the shifted primer alone it takes **1,623 ms** off
first. Q's first traced worker spent 1,063 ms in routed projections,
276 in combine, 794 in selection, 541 in attention, 562 in recurrence,
508 + 375 in GDN projections and 442 in QSA projections. These timings
are not additive savings. Pursue independent reductions in the cost of
weight delivery, recurrence and certified selection; compare the combined
worker, not extrapolated peaks. Do not retry Q/K CTA grouping or assume a
resource reserve for shared/routed overlap.

**Frozen Q** ([`b7c76aa2`](https://github.com/0FL01/RedStrata/commit/b7c76aa2), split IU8 selector):
[719.98 / 725.38 PP on fresh roots and 723.29 / 727.17 PP paired](#frozen-q-against-deployed-c7)
on 195,880 + 4,096, first / repeat, without phase timing. Every measured
deep visit cleared 700 PP, including after a different primer. This is
worker throughput, not an HTTP quality result. See the
[build and worker settings](#reproducing-the-opt-in-worker). The earlier
[706.81 / 705.29](#two-role-confirmation-on-own-roots-70681--70529-pp)
used H13 and identical primer content. H13 has no proven hardware error
bound on this GPU and is **not** in Q. The gaps below refer to the baseline
of each experiment. No 900 PP result or production change.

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

## Structural routed cycle: wider register reuse, with precision separated

On the low-power 780M/ROCm 10.2, paid GPU events include paired GU, BF16
Down, and a slot-gather/FP32 combine proxy (equal weights in both arms;
not a live layer epilogue). The three original full 256-expert banks and
196K/4,095-row route/activation captures cover IQ3_XXS/IQ3_S (L0),
IQ3_S/IQ4_XS (L8), and IQ4_XS/Q4_K (L16). The L16 capture uses the prior
QK2+interval arithmetic, since the current HC bridge declines debug dumps.
In the wide arm, independent N16 products consume one decoded fragment,
using BN128 only on >64-row tiles and leaving shorter tails on stock BN64.
There is no widened global weight image or cross-wave weight handoff.

| Real layer | BN128 FP32 chain savings (ms) | Packed FP16 accumulator savings (ms) | Packed H / Dm / combined relative RMS |
|---|---:|---:|---:|
| L0 | 2.50 | 3.93 | 0.560% / 0.585% / 0.386% |
| L8 | 2.19 | 3.83 | 0.593% / 0.659% / 0.577% |
| L16 | 1.50 | 2.56 | 0.604% / 0.688% / 0.635% |

Savings are medians of four alternated ABBA/BAAB quartets. The first A of
each series was unusually slow; the other three quartets still show the
same sign on every layer. FP32-wide H, Dm and combine **all match bitwise**;
both variants keep the checked guards and produce finite values. Packing two
N16 accumulators into the same registers buys only another 1.1–1.6 ms and
exceeds the prior 0.2%/0.3% H/Down leaf error gates. Do not select full-K
FP16 accumulation. The exact branch saves much less than the ~10–11 ms
per layer that would close 700 by routed alone; qualify it together with
other substantial wins, not as evidence that 700 has been reached.
Receipts: `k3-packed-acc-v1/{COMPLETE,guard-*}` and
`k3-compact-cycle-capture-v2-result{,-guard}` under the same run root.

### Integrated routed span and delivery controls

The exact BN128/64 split was linked into the pinned B graph and compared
on one experimental ELF (the 32K primer was absent in this diagnostic).
Both matched arms restore the same immutable 195,880-token B root and
admit a 4,095-row GPU panel. At L0 the wide arm uses 244 wide and 163
stock tiles. The matrix phase saves **67/74 ms** first and **71/77 ms** on
repeat, but matched PP wall savings are **17/48 ms** and **32/47 ms**.
First request **625.7 → 628.7 PP**; repeat **660.5 → 664.8 PP**. A repeat
in this series is not the first-at-depth 654.9 PP recipe. All 16 greedy
IDs (including against the original B), W2 and finish match. No new SAVE
key was needed for this exact tile change. `k3-span-paid-v1-result{,-guard}`,
`COMPLETE`, report `acdda207…`, guard `[]`, serving restored.

Three other dataflows kept the same weight image and FP32 dot order but
did not improve the wide leaf on any of the three banks:

| Change to the paid chain | Cost versus its matching control |
|---|---|
| K64-striped X and H (including X rearrangement); X-only control | +0.36–0.44 ms, or +0.51–1.01 ms X-only, versus stock |
| Wave-local Down BF16 packing and direct stores on the BN128 path | +0.22–0.36 ms versus BN128/64 with the block epilogue |
| K32 ping-pong ingress in place of packed K64 staging on the BN128 path | +2.58–3.02 ms versus BN128/64 |
| Down/slot-combine retirement every 512 or 128 output columns | +0.52–0.92 ms, or +12.78–15.32 ms, versus the full wide chain |
| Alternate GU and Down in 16 bounded tile cohorts per width | +1.60–2.28 ms versus the full wide chain |

Every paid comparison matched H, Dm and proxy combine bits and canaries.
The slab test does not remove any mandatory Dm bytes and measures no
benefit from the earlier retirement. It does not reject fusion that
actually deletes the Dm stream. Receipts: `k3-striped-operands-v1`,
`k3-delivery-v1`, `k3-compact-retire-v1` (`COMPLETE` and per-case guards).

### Integrated exact span + selector transpose: 674.2 PP at 196K

On one privately linked ELF, A is B arithmetic and B is the same recipe
with routed BN128/64/32 and the key-owned exact interval collect. Same
restored roots and 32K primer, A/B/B/A, 4,095 batched rows. The new first-
at-depth result is **674.2 PP**, still below 700. All 32 primer IDs and
all 16 near-cap IDs match, as do W2 counts and finish. The W2 decode time
varies substantially on the primer; the deep TG ranges overlap.

| Request | Control → stack PP | Paired wall savings | Remaining cut to 700 (mean) |
|---|---:|---:|---:|
| 32,976 / +4096 (primer) | 690.3 → 704.0 | 43 / 189 ms | — |
| 195,880 / +4096 (first at depth) | 659.9 → **674.2** | 127 / 137 ms | 224 ms |
| 195,880 / +4096 (same-tape repeat) | 654.4 → **671.0** | 160 / 150 ms | 253 ms |

Deep routed matrix phase drops **83/86 ms** on the first append and
**88/88 ms** on repeat. Selector drops **83/73 ms** and **85/74 ms**.
These are phase measurements, not additive wall predictions. Guard `[]`,
production restored, no cutover. Receipts: `k3-span-tx-stack-v1`,
`k3-span-tx-paid-v1-result{,-guard}`, report `7b8e91df…`.

A separate compact IQ3 test keeps the original banks and replaces
signed-byte construction/recentering with a binary16 magnitude and
sign-mask LUT in LDS. The exact BN128/64 control is unchanged. Paid
GU→BF16 Down→combine on L0 and L8 matches every checked output and canary;
the new LUT is **0.919 / 0.584 ms slower**, respectively, by paired
medians. The three settled quartets only lose. Dropping arithmetic in
exchange for larger dependent loads is not enough. `k3-compact-lut-v1`.

The follow-up integrated A/B/B/A prices a different consumer, not an
earlier slab dispatch. One token CTA does the ordered BF16 slot gather,
keeps its 2,048 FP32 combine values on-chip, and uses them across four
ordered HC/RMS/D4 rows. This deletes the global `bo` write and read on
38 internal trunk layers; Dm is still materialized. Both arms keep
span + selector transpose, the original B roots and the 32K primer.
It loses **40/45 ms** at first depth (**676.1 → 671.4 PP**) and **46/32 ms**
on repeat (**671.9 → 667.7 PP**), with matching greedy IDs, W2 and finish.
The measured combined bucket is slower in both depth pairs. Replacing
four independent HC CTAs with one serial consumer does not repay the
traffic saved; do not integrate this fusion. `k3-hc-retire-paid-v1-result{,-guard}`,
`COMPLETE`, report `87e7066c…`, guard `[]`, serving restored. The matched
non-fused control confirms the 674 PP class; it is not a new operator gain.

Two paid compact-bank controls use the real 196K L0/L8 panels. A lossless
row-16 × K256/K64 permutation of original IQ3 bytes improves settled
quartets by **0.30–0.39 / 1.00–1.02 ms**. A separate lift stores the same
signed codes in K16 nibble spans and leaves D16 and K32 scale nibbles
unchanged. It removes the IQ3 codebook/sign loads; IQ3_S then decodes as
`2c − 15`, IQ3_XXS uses the original 16 signed magnitudes. This is **4.1875
bits/weight**, versus 3.0625/3.4375 in the GGUF, not an FP16 weight bank.
Settled gains **1.85–1.87 / 2.58–2.84 ms** with H, Dm and combine bitwise
identical. Both tests compare to exact BN128/64 and exclude each first
slow A quartet when quoting ranges. Conversion and model-wide RAM/decode
compatibility are **not** priced; no integration on this leaf alone.
`k3-compact-lanes-v1`, `k3-nibble-lift-v1`, both `COMPLETE` with clean guards.

The selector follow-up keeps the signed IU8 high dot, uses an IU4 dot for
an approximation to the low-digit contribution, and admits extra scores
under a residual-product norm bound. The CPU screen of six real tapes with
stock sample floor and cap finds no interval violations or completed-row
ID differences, but the best tested K32 variant has **1/75/24** deep
fallback rows out of 128 at L0/5/9 versus **0/1/0**. At L5 the mean
candidate count is **4,253** vs **2,958**. There is no GPU timing; do not
pay for this hybrid using the same sample and cap.
`qsa-q4low-hybrid-v1/report.json`.

Bypassing the routed activation LDS entirely also loses. Independent waves
read canonical X/H directly and keep the same K16 accumulation order,
block epilogue and BF16 slot gather. Compared to matched BN128/64 with
staged X/H (same nibble weights at L0/L8, original IQ4_XS/Q4_K at L16),
settled quartets lose **14.51–14.57 / 14.55–14.63 / 15.17–15.20 ms**.
All outputs match bitwise. Redundant activation loads cost more than
removing the main-loop block barriers saves. `k3-independent-waves-v1`,
`COMPLETE`, all three guards clean.

The original-byte routed replay also tests two exact K64 schedules. Issuing
all independent K16 low products before all high products **loses 0.48–0.57 /
0.71–0.77 / 0.73–0.79 ms** (L0/8/16, settled quartets). A disjoint two-bank
K64 activation LDS needs only one barrier per steady stage, without changing
K grouping or reloading X/H per wave. It **saves 0.26–0.34 / 0.21–0.24 /
0.21–0.27 ms** respectively. H, Dm and combine all match. This is a small
complement, not the structural cut by itself. `k3-wmma-interleave-v1`.

A paired engine control overlaps selector and QK2/PV in eight 512-row
slices, joining the attention stream before the FWHT and projection. IDs,
W2 and finish match. The serial arm's last worker slows across unrelated
phases; its 654.6/651.4 PP means are not representative of the previous
matched control. Against the settled serial first worker, the summed QSA
phase **1,555/1,573 ms → 1,580–1,582/1,590–1,593 ms** and wall time increases
**75–85/58–72 ms**. At the 32K primer, wall and summed QSA phases are also
flat to slower. The overlap did not deliver an isolated win; do not select
it on the misleading mean of the deep arms. `k3-qsa-overlap-paid-v1-result`,
report `0689d953…`, guard `[]`, serving restored.

A signed-grid lookup indexed by the original IQ3 code and sign nibble avoids
constructing the sign byte masks. The two exact variants keep the original
weights: normalized signed-byte records (8/16 KiB for IQ3_XXS/S), or signed
FP16 pairs (16/32 KiB). On the settled L0/L8 quartets the byte form is
**−0.02 to −0.07 / +0.21 to +0.28 ms** (positive is a saving), and the half
form is **+0.16 to +0.27 / −2.57 to −2.72 ms**. All H/Dm/combine bits and
canaries match; guards are clean. This small, format-dependent return is not
a route to materially cheaper delivery. `k3-signed-grid-v1/COMPLETE`.

Increasing reuse by taking BN192 or BN256 only for spans above 128 tokens
lowers CTA count but loses badly without changing operand math. Versus the
BN128/64 chain, settled L0/L8/L16 losses are **6.84–6.90 / 7.93–8.03 /
8.17–8.20 ms** for BN192 and **9.00–9.03 / 10.58–10.73 / 10.00–10.05 ms**
for BN256. Exact outputs and clean guards on all original banks. Do not select
a wider FP32 span with the same per-lane accumulators. `k3-span-256-v1/COMPLETE`.

Four additional paid controls use the same three near-cap routed tapes; all
match H, BF16 Dm and combine bitwise and pass the GPU guards. Settled quartets:

| Change | L0 / L8 / L16 savings (ms; negative is a loss) |
|---|---|
| Down pack before LDS, 32-token retire | −0.22 to −0.24 / +0.19 to +0.20 / −0.06 to −0.11 |
| Down pack before LDS, 64-token retire | −0.25 to −0.29 / +0.17 to +0.21 / −0.13 to −0.19 |
| Constant-exponent FP16 scale formation, original bytes | −0.13 to −0.19 / −0.07 to −0.13 / −0.01 to −0.09 |
| One directly staged K128 input tile, original K16 products | +0.39 to +0.40 / +1.11 to +1.28 / −0.09 to +0.01 |
| Token/rank-major Dm, ordered vector combine without inverse map | −0.19 to −0.24 / −0.28 to −0.31 / −0.14 to −0.20 |
| Same with D128 strips | −0.45 to −0.51 / −0.60 to −0.66 / −0.57 to −0.60 |

Only K128 ingress offers a selective positive lead, mainly on the
IQ3_S→IQ4_XS tape. It uses no widened weights and pays for all GU→Down
and combine work. Do not select it for IQ4_XS→Q4_K from these results.
`k3-bf16-retire-block-v1`, `k3-scale-direct-v1`, `k3-k128-direct-stage-v1`,
`k3-token-retire-v1` (all `COMPLETE`). This is not a paid engine result
or a 700 PP claim.

### Integrated selective ingress: 678.7 PP at 196K

On the span + transposed-selector stack, both arms use the same ELF, restore
roots, W2 and 32K primer. The wider group stages K128 for IQ3_S→IQ4_XS;
other 64/128-token tiles use two alternating K64 banks. The 32-token tiles
stay on their prior path. Same guarded A/B/B/A:

| Request | Control → selective ingress | Paired wall savings |
|---|---:|---:|
| 195,880 / +4096 first at depth | 673.6 → **678.7 PP** | 56.5 / 35.9 ms |
| 195,880 / +4096 same-tape repeat | 669.6 → **675.7 PP** | 55.6 / 55.3 ms |

Deep routed matrix phase falls **9–12 / 13–14 ms** first/repeat across
matching pairs. Unrelated phases move as well: don't assign all wall savings
to the new kernels. The first 32K A is an outlier (14.396 s, compared with
5.823 s for the other A); the B legs are 5.777 / 5.761 s. Do not book the
primer mean as a baseline speedup or as the near-cap milestone. All IDs, W2
and finish agree on each depth, including all 16 near-cap IDs with original B.
The remaining mean gap is **183.4 / 210.4 ms** first/repeat. Guard `[]`, serving
restored. Receipt: `k3-activation-paid-v1-result{,-guard}`, report `3922d4ec…`.

Deletion of Dm was tested independently of late HC fusion. A Q23
order-independent atomic sum uses each BF16-rounded Down contribution
and unequal diagnostic weights, with scratch clear and final unpack paid.
Against BF16 Dm + ordered combine, direct register updates cost **3.40–3.92 ms**
extra and LDS-coalesced updates **0.94–1.18 ms** extra on the settled L0/8/16
pairs. Combine error is small but not zero, and this is not a live router
arithmetic qualification. The tested implementation does not pay.

A different 16-wave tile shares the original-size activation raster across
2× as many output rows, with **no second set of accumulators per lane**.
Bitwise GU/Down/combined outputs and guard bounds pass, but changing both
stages adds **4.57–7.59 ms**; each stage tested separately also loses on all
three real banks. Receipts: `k3-fixedpoint-retire-v1` and `k3-16wave-v1`,
both `COMPLETE`; no dispatch selected.

The inverse 4-wave mapping also loses (both stages **6.19–13.15 ms**),
so finer placement alone does not beat the 8-wave leaf. An exact
selector complement packs query heads along the WMMA axis to cut live
FP32 head results by 4×. Both direct and 2 KiB shared-key variants match
endpoint/record fixtures and ordered IDs but lose **about 0.16–0.32 ms**
per 128 deep queries versus the current key-owned transpose. Receipts:
`k3-4wave-v1` and `k3-qsa-head-packed-v1-result{,-guard}`, `COMPLETE`.

Additional exact routed controls on the selective-ingress baseline:
proven dword/payload alignment for the original bank is neutral (L0
**+0.06–0.11 ms**, L8 **−0.07 to +0.01 ms**, L16 **−0.04 to −0.17 ms**, savings).
A combined branchless tile loop and separate K16 B-fragment loads costs
**9.50–9.58 / 9.10–9.25 / 7.52–7.71 ms** when also applied to partial tiles.
Every checked H, Dm and combine bit and canary matches. Receipts:
`k3-compact-aligned-ingress-v1`, `k3-compile-fragment-v1`, clean guards.

The matched untraced rerun has no GPU timeline in either arm. With selective
activation ingress off/on, first depth is **674.3→674.9 PP** (paired savings
**+20.1/−9.8 ms**); repeat **670.5→671.3 PP** (**+13.3/+1.2 ms**). The 32K
primer reaches 705.1 PP and does not qualify 196K. IDs, W2 and finish match.
This bounds observed wall sensitivity across runs, rather than treating
35.9–56.5 ms from the traced run as repeatable savings. Clean guard and service
restored. Receipt `k3-activation-untraced-v1-result{,-guard}`, `d5f4685c…`.

A full routed-weight capture on the paid 196K tape covers all 40 layers.
Even an oracle dropping the lowest coefficients up to 4%/6%/8% total mass
per token/layer removes only **0.066% / 0.507% / 3.110%** of assignments.
Removing **22.0%** needs a budget as high as 20% weight mass. This is not a
small-coefficient shortcut for this router; large-mass omission remains
unqualified. `k3-route-mass-v1-result`, report `9a5735ed…`, all 16 B IDs
match. Capture overhead excludes its wall from speed comparisons.

The nibble lift does not transfer from the mapped-bank replay to the worker.
A same-ELF ABBA on the selective-ingress stack packs all 256 original IQ3_S
Gate/Up roles at L8–11 into a **1.047 GiB** mapped side cache once per worker.
It pays **2.00 / 6.57 s** of measured allocation and pack in the 32K primer.
All four layers dispatch the side image on every B request; no repack at
196K. Deep first **675.73 → 675.83 PP**, repeat **672.14 → 671.86 PP**;
the routed matrix phase changes only **0–6 ms** on the first deep pair and
**−3 to +2 ms** in savings on repeat. All 16 deep IDs, W2 and finish match.
Do not expand this side cache beyond four layers based on the leaf. The
experiment does not isolate cache placement from the kernel change.
`k3-nibble-live-paid-v1-result{,-guard}`, report `7ace83a4…`, clean guard,
service restored. Source and carrier are in `k3-nibble-live-v1/`.

A different one-IU8 selector certificate screens outlying coordinates from
query quantization and adds their original values back as sparse dot terms.
Optimizing the int8 scale and correcting two coordinates per K32 reduces
survivors versus uncorrected queries, but still leaves **3 / 106 / 68**
of 128 rows on deep L0/5/9 in fallback at the real sample floor (split:
**0 / 1 / 0**). L5 keeps **4,982** mean candidate blocks versus **2,958**
for split, before charging four heads' sparse gathers. Checked every
interval against the FP32 tree and ordered IDs on certifiable rows on six
128-query R2 tapes. No HIP dispatch justified by this variant. Receipt
`k3-qsa-outlier-scale-v1/report.json` (`1dabaecf…`).

HC retirement was also priced with **parallel** HC rows in the same
per-token CTA, after eliminating the global `bo` handoff. This keeps Dm,
ordered weighting and the original normalization. With two groups, deep
combine saves **6–25 ms** first and **17–33 ms** on repeat, but one B first
leg takes 6.925 s. Compared with the other B (6.009 s), the two A first
legs are 6.004/6.069 s; repeat saves **10/82 ms** in matched order. Four
groups save **23–39 ms** first and **24–35 ms** repeat in the combine phase,
but PP wall differences straddle zero (**−43/+53 ms** first, **−32/+58 ms**
repeat, negative is a loss). All timed IDs, W2 and finish agree. The
parallel consumer improves the phase but has no demonstrated repeatable
wall win; do not stack its phase gain onto the PP frontier. Guard `[]`,
service restored. `k3-hc-parallel-retire-g{2,4}-paid-v1-result{,-guard}`,
`549f52a9…` / `e17235e9…`, `COMPLETE`.

### Integer-valued halves remove the second QSA digit in a paid leaf

The new scan keeps the split-IU8 **sample floor**. In the full collect,
round each query to integer-valued binary16 with `|z| ≤ 4096`; convert
original signed key bytes to exact binary16 integers. There are two K16
FP16→FP32 WMMAs per K32 instead of four IU8 WMMAs. Every integer product
is representable. `32 × 4096 × 128 ≤ 2^24` bounds the sum of absolute
products, so no addition order can lose an integer bit **in ideal FP32**.
That is not a hardware certificate: the earlier
[small-integer device witness](README.md#wave64-wmma-and-the-selector-integer-lattice-counterexample)
already observed nonzero error in both WMMA wave sizes. The measured H13
kernel does not add a separately established WMMA term to its interval.
Treat its matching IDs as a tape result under provisional arithmetic, not
as proof of selector equivalence or permission to share snapshot keys.
Outward query residual and FP32 score bounds still apply. The [RDNA 3
ISA reference](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content)
§7.9 specifies nearest-even rounding and internal DOT operations, but
not a precision/error bound for those internal operations. The rounding
mode alone does not establish a bound for the interval on gfx1103.

All ordered IDs and output canaries match on the six captured R2 tapes;
196K/L0/5/9 full-fallback counts per 128 are **0/3/0** versus **0/1/0**.
The settled, interleaved full-selector screen with direct key conversion
saves about **0.35–0.44 ms/128 queries** versus matched key-owned split;
preparing an exact half key image each call produces similar gains. These
measurements include the original sample, candidate cut, rescore, ordering
and fallback. They do not extrapolate directly to warm-worker PP. The
next paid integration can prepare the image once per layer in the
attention output workspace, which is not yet live during selector work;
no change to the committed indexer image. `k3-qsa-h13-paid-v1-result{,-guard}`,
`COMPLETE`, command log `4bc313e1…`. The per-K32 H12 CPU comparison
(`k3-qsa-h12-exact-v1/report.json`, `e3e92f98…`) used the same arithmetic
bound but sampled its own interval floor; it is not the measured device
variant.

### Integrated H13 experiment: 685.1 PP at 196K, not certified

Same-ELF guarded ABBA (`18768037…`) on the selective routed-ingress stack.
In B the selector prepares the half key image once per layer in the dead
attention-output workspace; it does not allocate another persistent cache.
Same original model, 32K primer, 195,880 retained +4,096, W2 7/7,
16 matching greedy IDs against A and the 654.9 PP tape on both deep visits.

| Visit | PP A → B | PP wall A → B (ms) | Selector A → B (ms) |
|---|---:|---|---|
| 32K primer | 700.5 → 702.9 | 5789.4 / 5905.0 → 5861.4 / 5792.7 | 287 / 288 → 274 / 270 |
| 196K first | 673.4 → **685.1** | 6068.0 / 6097.0 → 6021.4 / 5935.8 | 881 / 876 → 770 / 754 |
| 196K repeat | 667.7 → **682.6** | 6121.6 / 6147.7 → 6049.4 / 5952.1 | 890 / 885 → 777 / 761 |

Deep paired wall savings 47/161 ms first, 72/196 ms repeat. Means still
need **127 / 149 ms** less to reach 700 PP. Guard `[]`, min free VRAM
2,426.5 MiB, serving restored. `k3-qsa-h13-integrated-v2-result{,-guard}`,
`COMPLETE`, report `080a9f33…`. The first driver's wrong expectation that
32K would decline was corrected; v1 is not a timing series. V2 holds
both arms on the same input root to measure this one change; neither
ordered-ID equality on this tape nor the ideal integer bound establishes
cross-policy snapshot compatibility. No default, certification or cutover.

### Eliminating the GDN Z round trip (paid leaf)

Reuse the original S64 resident Q5_K Z projection, but place it after the
unchanged recurrence. A tiny `(token,head)` RMS image allows its epilogue to
emit the final FP16 B2 input to `ssm_out` directly. This removes one FP32
Z store and load and adds one raw-Y read for the RMS pass. In the full L0
GDN replay (original banks, seeded inputs), all B2/out/state/history bits
and padding match; the Z image remains untouched. Guarded paired savings
**0.917 / 0.904 ms** at T4095/LD4160, **0.761 / 0.715 ms** at LD4096,
**0.632 / 0.568 ms** at T2047/LD4160. No wall extrapolation. Evidence:
`k3-gdn-z-retire-v1-result{,-guard}/COMPLETE`. This is not the previously
rejected concurrent Z/recurrence launch.

The next leaf puts the existing wave RMS reduction into the Z tile, which
already covers a complete head. This also removes the raw-Y read for the
separate RMS pass. Exact guarded paired savings at T4095/LD4160 were
**1.453 / 1.446 ms** (LD4096 **1.500 / 1.422 ms**); at T2047/LD4160
**0.786 / 0.668 ms**. `k3-gdn-z-retire-v2-result{,-guard}/COMPLETE`.

### Integrated Z retirement: 692.3 first, 690.1 repeat

Same-ELF guarded ABBA on the original gfx1103 model; both arms enable the
experimental H13 selector. Only B retires Z. The witness reports all 30
GDN layers in B and none in A. The 32K primer remains noisy, so use the
matched deep results, not the best single request.

| Visit | PP A → B | PP wall A → B (ms) | Remaining mean cut to 700 |
|---|---:|---|---:|
| 32K primer | 678.0 → 672.9 | 6227.7 / 5854.1 → 5747.8 / 6426.5 | — |
| 196K first | 684.7 → **692.3** | 5973.3 / 5990.7 → 5908.7 / 5924.7 | 65.0 ms |
| 196K repeat | 680.7 → **690.1** | 6012.5 / 6021.3 → 5939.0 / 5930.9 | 83.5 ms |

Across GDN projection, conv, recurrence and out, the paid first-at-depth
phase drops **39 / 64 ms**; Z moving between counters is not a 250 ms saving.
All 16 near-cap IDs still match the original B tape, with W2 7/7 and the
same finish on both visits. Guard `[]`, serving restored.
`k3-gdn-z-retire-integrated-v4-result{,-guard}/COMPLETE`, report `5c168af3…`,
ELF `87578269…`. Earlier v1–v3 admission/witness failures are not timing
series. As for H13 above, this is a timing comparison on a fixed root, not
cross-policy certification. **Sustained 700 PP is not yet demonstrated.**

### Skip cold selector branches: a small effect, not the remaining wall cut

Tested lazy query-fragment loads only after endpoint classification and a
GPU compact fallback-pair queue (256 CTAs instead of 4096 for 128 queries,
including the queue pass and all fallback work). On six real tapes with
H13 both preserve admitted results and ordered IDs. Deep paired spread is
larger than the change. Prepared H13 medians on L0/5/9 are
**2.37/2.96/2.30 ms** original and **2.33/2.90/2.27 ms** compact, but the
paired split control also falls; no consistent improvement in relative
savings. Lazy loading alone and the combined arm do not show consistent
benefits either. No stack change. `k3-qsa-cold-branches-v1-result{,-guard}`,
`COMPLETE`, command log `efc9cd00…`, guard `[]`.

### Original compact IQ3 bytes: sign XOR does not remove a material layer cost

With the selective K128/alternating K64 path as control, the packed-half
sign-XOR decoder keeps original weights and exact H/Dm/combine on all
three near-cap banks. The clean settled pairs save **0.14–0.21 ms** on L0
IQ3_XXS and **0.14–0.15 ms** on L8 IQ3_S, with no change on L16 IQ4_XS.
Pre-expanding the magnitude grid into FP16 LDS instead loses **2.53–2.61 ms**
and **0.60–0.67 ms**, respectively. No integration. Evidence:
`k3-compact-sign-xor-v1/COMPLETE`, `e3af9215…`.

### Selector endpoint shortcuts do not buy a material deep gain

Summing the four positive error envelopes before ReLU on the same six
R2 tapes increased deep L0/L5/L9 fallback rows from **0/3/0** to
**11/18/0** for H13, even with zero additional WMMA error. Likewise,
split **0/1/0→9/12/0**. H13 mean candidates rose from **2062/3009/2708**
to **2812/3454/2789**. Do not replace the tight endpoint with that sum.
`k3-qsa-h13-aggregate-v1/report.json`, `a3f37881…`.

The subsequent GPU test used the sum *only* for wave-wide early rejection
and computed original tight endpoints for surviving waves. It also tried
computing the lower endpoint only for waves with at least one upper hit.
Both retained ordered IDs on all six tapes, with the same H13 candidate
counts reported. Settled relative timing was mixed for the coarse
rejector and neutral/slower for lower-only deferral; neither produced a
material control-relative deep win. No integration.
`k3-qsa-h13-reject-v1-result{,-guard}/COMPLETE`, command `554c9d0c…`.

### Donor screen: dense raster and HC residual recompute

The Gufo `2f9d7842` hypotheses were tested with local kernels rather than
its architecture-specific thresholds. Changing only CTA mapping, the
4095-token L0 Q5_K fused QKV/conv + GDN recurrence + Z→B2 + output chain
lost **8.05–8.19 ms** with 512-token groups and **10.68–10.69 ms** with
1024-token groups. Four-row interleave at 512 lost **0.29–0.36 ms**.
The original Q6_K L3 Q projection also lost with all three maps
(**1.07–1.13 ms** for the best alternative). Q6_K QSA-out alone saved
**0.42–0.45 ms** with interleave, or ~4 ms at ten calls before interactions.
T2047 does not change the conclusion. Same ELF, unchanged epilogues and
buffers; exact outputs, recurrence state, history, and canaries. No dense
stack change. `k3-dense-raster-v1-result{,-guard}/COMPLETE`, pairs `2ef9c7bd…`.

The three-arm HC leaf charges two successive residual transitions with
both D4/K1 consumers and ordered BF16 slot combine in each. Original Q6_K
and norm weights, near-cap L16 slot order, seeded residuals, Dm and route
weights; the intervening attention and routed matmuls are not timed. A is
the current FP32 carry + BF16 bridge. B carries BF16 across layers and
keeps the bridge. C recomputes the rounded bridge in FFN K1 and retirement.
B/C match **bitwise** on both final carries and all four D4/K1 products;
C never writes the bridge. T4095, two transitions: **37.288 / 34.702 /
34.842 ms** median. C loses **0.03–0.21 ms/pair** to B in every round,
so do not port recompute. T2047 C and B differ by about 0.02 ms/pair.
B's own **2.59 ms/pair** saving versus A is a distinct narrower-carry
result, not credit for removing the bridge or a numerical qualification.
`k3-hc-carry-recompute-v1-result{,-guard}/COMPLETE`, `104af07b…`.

### Additional eliminated alternatives

- Exact 16-row-specialized spans remove inactive predicates without
  changing the output widths; settled costs rise **6.30–6.45 / 6.70–6.84 /
  6.96–7.02 ms** on L0/8/16 original banks. `k3-exact-span-bins-v1/COMPLETE`,
  `f1d3dadd…`.
- Embedding four key scales in the H13 prepared half image removes FP32
  tile FMAs but did not show a consistent win against unscaled H13 on
  six real selector tapes, including key preparation. Ordered IDs match;
  rounding of the key image does not bound the hardware WMMA error.
  `k3-qsa-h13-keyscale-v1-result{,-guard}/COMPLETE`, `8be1ca31…`.

### Materialized compact carry improves the integrated experimental frontier

The next guarded same-ELF ABBA retains the BF16 attention→FFN bridge and
changes only the 37 interior inter-layer transitions. It leaves the PLE,
entry and final-layer residual in stock form. At each depth B witnesses
74 compact writes and 37 successor attention K1 reads. All arms retain
H13, exact GDN Z retirement and the existing routed stack.

| Visit | PP A → B | PP wall A → B (ms) | Remaining mean cut to 700 |
|---|---:|---|---:|
| 32K primer | 686.9 → 704.1 | 5720.6 / 6206.3 → 5725.2 / 5910.1 | — |
| 196K first | 692.4 → **696.8** | 5888.7 / 5942.5 → 5913.4 / 5843.2 | 26.9 ms |
| 196K repeat | 689.1 → **693.7** | 5915.1 / 5972.2 → 5934.0 / 5875.5 | 53.3 ms |

B wins one pair and loses one at each deep visit. Both arms repeat all
16 original greedy IDs, W2 7/7 and finish. One B request exceeds 700 PP;
neither deep mean does. This is timing from the same existing root, not
qualification of the changed carry or H13. Guard `[]`, serving restored.
`k3-hc-bf16-carry-paid-v1-result{,-guard}/COMPLETE`, report `d0ed258c…`,
ELF `41249f34…`.

### Two-key rescore and compact INT8 Dm do not improve their paid chains

Two keys per Wave32 preserve the original FP32 rescore reduction tree,
post-cut scores/classes and ordered IDs. Both arms use prepared H13 on
six real selector tapes, split arithmetic on synthetic edge fixtures.
The paired settled deep results are neutral or slower (typically
0.02–0.12 ms per 128 queries slower); no stack change.
`k3-qsa-h13-two-rescore-v1-result{,-guard}/COMPLETE`, command `4aafacd2…`.

Existing Down retirement can write INT8 Dm and a FP32 scale per 16 or 32
columns directly instead of BF16, and ordered vector4 combine can decode
in place. This saves 37.5% or 43.75% of Dm bytes, respectively, including
scales. On the original near-cap L0/L8/L16 banks it did not reduce the
settled GU→Down→combine cost: neutral or +0.03–0.27 ms. H is bitwise, Dm
relative RMS is 0.48–0.64%, and combined RMS 0.37–0.52% (diagnostic unequal
weights, actual assignments). Canary and guard checks pass. The first
ABBA A in each run is cold and not evidence for a 6 ms improvement.
No stack change. `k3-dm-group-i8-v1/COMPLETE`, `630f9016…`.

Splitting packed FP16 WMMA sums into two or four contiguous K parts removes
the full-K accumulation premise. Each part uses separate registers; one
FP32 fold precedes original SiLU/BF16 retirement. With selective K128/K64
ingress in both arms, two parts save only **0.06–0.13 / 0.12 / 0.01–0.04 ms**
settled on L0/8/16. Relative RMS is **0.34–0.42% H** and **0.41–0.51% Dm**.
Four parts reduce those errors to 0.20–0.29% and 0.30–0.39%, but cost
**5.02–5.15 / 7.20–7.22 / 7.41–7.47 ms**. Same three original banks,
physical T4095, no nonfinite values, exact canaries, clean guard. No
integration. `k3-half-split-k-v1/COMPLETE`, `7132d066…`.

### Reproducing the current frontier

The routed span/ingress, selector, GDN and HC implementations and relink
scripts are preserved on `phoenix-nxm` in `k3-carry-frontier-source-v1/`
(source bundle `e66746bf…`, 44 per-file hashes). These are private overlays
on the pinned native build, not a patch promoted to default dispatch.
`k3-carry-key-v1` (`b3a4ad6a…`) adds distinct H13 and BF16-carry policy
revisions to the snapshot key. Its runner `k3-carry-key-prime-v1/lease.sh`
prepares independent 32K and 196K roots and admits four fresh-worker
first/repeat timings. Do not reuse the old root to report same-policy
qualification, and do not infer an H13 certificate from matched IDs.

### Independent roots confirm determinism, not 700 PP

The new H13 + carry policy independently built both prefixes from a
4,096-token starting step (50.6 / 299.3 s including the separate setup and
SAVE). Four fresh workers each did the 32K primer, 196K first and 196K repeat
in the same order. Model, PLE, T4096, cache capacity and W2 are unchanged.

| Visit | PP wall (ms) | PP (mean wall) | Remaining mean cut to 700 |
|---|---|---:|---:|
| 32,976 / +4,096 | 5861.3 / 5860.1 / 5823.1 / 5915.5 | 698.38 | — |
| 195,880 / +4,096 first | 5988.2 / 5984.1 / 5953.2 / 5981.4 | **685.33** | 125.8 ms |
| 195,880 / +4,096 repeat | 6042.2 / 6017.5 / 5993.9 / 5996.3 | **681.25** | 161.1 ms |

Deep TTFT 6.021–6.056 s first and 6.062–6.110 s repeat. All eight deep runs
match all 16 greedy IDs and W2 7/7, finish `length`; the first ID differs
from the fixed-root speed screen, and the 32K 32-ID lists still match.
Not a matched old/new root timing pair: combine, PLE and GDN buckets also
move, so do not ascribe the elapsed difference to snapshot-key hashing or
carry alone. H13 is still experimental. Guard `[]`, serving restored.
`k3-carry-key-prime-v1-result{,-guard}/COMPLETE`, report `aae691f9…`.

### Factored GDN recurrence loses when paid

Four-token factored decay uses a single state rescale per window,
incremental products and renormalized deltas, with a uniform veto if
the product would be too small. On the gfx1103 FP32 VOPD leaf with
synthetic recurrence inputs, guarded T4095 recurrence is
**10.311 → 12.245 ms**, recurrence + B2 **12.374 → 14.348 ms**, and
T2047 recurrence **5.228 → 6.250 ms** (9 quartets each). The CPU FP64
oracle, canaries, same-cut B2 and repeat pass. Arbitrary split cuts
change the factored result (129 of the checked normalized FP16 words
on the dense T33 fixture, 10 on the coordinate fixture); the stock
control still matches. Neither a speed nor an exact-arithmetic candidate.
`k3-gdn-factor4-v1/{COMPLETE,guard-v3}`, command `d070942c…`.

### Coalesced H13 operand layout does not beat the matched selector

Interleaving aligned vector8 pieces across each set of 16 queries or keys
keeps the existing H13 operand bits and WMMA sequence. The corrected test
pays preparation in both arms, covers partially filled tiles and inline
key fallback, and matches all checked pre-/post-cut records, ordered IDs
and canaries on six original R2 tapes. In settled deep quartets, the
Q-only variant is **+0.036 / +0.001 / +0.085 ms** per 128 queries by
median (L0/5/9); interleaving the key image where allocated is
**+0.035 / −0.002 / +0.081 ms**. Not selected. This is parity to the
experimental H13 implementation, not a certificate for its arithmetic.
`k3-qsa-h13-ingress-layout-v1-result-v2{-guard}/COMPLETE`, command
`cd656108…` (guard lives in the `-guard` sibling).

### Larger raw Engram row cache closes most of the same-tape gap

With the independent H13/carry roots and unchanged ELF, ABBA compares
32,768 and 262,144 cached raw Q8_0 rows. The larger bound adds **37.2 MiB**
of row payload at full occupancy, plus metadata. Each fresh process does
its 32K primer, then the deep visit and its repeat. On this recipe the
primer and deep append share most fresh tokens: this is not a cold arbitrary
append or evidence that different primers give the same cache hits.

| Visit | PP A → B | PP wall A → B (ms) |
|---|---:|---|
| 32K primer | 704.8 → 510.5 | 5707.9 / 5915.6 → 10232.6 / 5813.0 |
| 196K first | 696.1 → **700.80** | 5863.8 / 5904.7 → 5826.7 / 5862.8 |
| 196K repeat | 692.7 → **698.76** | 5896.0 / 5929.7 → 5847.6 / 5876.1 |

B wins both deep pairs by **37/42 ms** and **48/54 ms** on repeat.
The combine bucket (which includes host Engram wait) drops from 227/275
and 238/287 ms to 216/218 ms. The primer has one 4.5 s combine outlier
and no speed claim. The deep repeat mean still needs **10.4 ms** for 700.
All IDs, W2 7/7 and finish match the earlier same-policy receipts; guard
`[]`, original service restored. `k3-carry-key-cache-v1-result{,-guard}/`
(result in the plain directory), report `dd17a7d2…`.

### Hoist original K256 headers across K64 stages only on the winning bank

Register-held IQ4_XS or Q4_K header loads are reused across the four
K64 stages of the same K256 block. Payload bytes and FP32 accumulation
order are unchanged. The paid GU→Down→ordered combine leaf matches all
H/Dm/combine bits and canaries on the three original banks. After the
first cold quartet, IQ4_XS GU→Q4_K Down (L16) saves **1.31–1.37 ms** per
call; mixed banks L0 and L8 differ by less than **0.08 ms**. A separate
centered IQ4 lookup (no sign-byte XOR) saves **0.09–0.25 ms** on L16
alone; not stacked. Integration test is limited to IQ4_XS→Q4_K and
BN64/128; BN32 and other type pairs stay on their original dispatch.
`k3-k256-headers-v1/{COMPLETE,guard-L16-header/}` with no guard stops.

**Dispatch correction:** the original integrated worker hoists only GU.
The Q4_K Down branch was misplaced in the GU lambda, unreachable with
IQ4_XS GU. The per-layer trace checked selection, not both kernel launches.
The two-role result above is a leaf measurement only. This also applies to
the header baseline used by the PLE experiments below.

The selected type pair covers **L16–31**, using
262,144 cached rows in both arms. With the own-policy roots and a shared-tape
32K primer, counterbalanced ABBA+BAAB confirms the routed phase reduction
at deep first and repeat, without confirming a reliable repeat wall gain.

| Order | 196K first A → B | 196K repeat A → B |
|---|---:|---:|
| ABBA | 700.91 → 703.23 PP | 699.84 → 696.89 PP |
| BAAB | 701.87 → 705.14 PP | 697.42 → 699.41 PP |

B first is 5810.2/5838.9/5818.3/5799.3 ms; repeat is
5842.4/5912.6/5857.4/5855.4 ms. All expected 16 layer selections, all
deep IDs/W2 and guard checks pass. Both repeat means remain below 700;
first-visit improvements do not close this gate. Receipts
`k3-k256-headers-paid-v1{,-baab}-result/COMPLETE`, report `186b1f73…` /
`165e88e0…`, ELF `b56ac219…`.

### Deduplicate Engram key/value projection work, not the residual

Within a PLE subbatch an identical input trigram has the same Engram
embedding. The candidate builds and uploads a representative map, applies
key/value projection only to representatives, and reads those results
indirectly in each token's gate and residual update. This leaves query
projection, convolution, and residual arithmetic token-specific. The deep
T4095 bulk subbatch has **3,288** representatives. A checked 134,479,872-byte
PLE residual+history witness hashes identically to the control
(`a384dafb…`); all subsequent token IDs and W2 offers/accepts agree on the
same-policy roots. Both arms include the routed header hoist and the larger
raw row cache. The guard stops list is empty; the running service was restored.

First ABBA at 195,880 + 4,096: **695.56 → 700.40 PP** first (5915.5/5862.0
→ 5812.2/5883.9 ms), **699.45 → 700.55 PP** repeat (5872.0/5840.0 →
5825.8/5867.9 ms). PLE is −2 to −29 ms in both matched deep pairs per
visit; whole-wall pairs split and the 32K primer regresses in this quartet
(**720.90 → 710.65 PP**). Two means above 700 in one quartet are not alone
sustained confirmation. `k3-ple-unique-v1-result{,-guard}/COMPLETE`,
report `c1f517cb…`.

The independent BAAB confirms **698.97 → 707.23 PP** first and
**697.26 → 701.34 PP** repeat. PLE falls by **21–27 ms** first and
**22–28 ms** repeat; all four matched wall pairs improve. The combined
eight-worker result is:

| Visit | Control → deduplicated PP | B wall (ms) | B TTFT (s) | B TG (tok/s) |
|---|---:|---|---:|---:|
| 32K primer | 717.63 → 718.10 | 5780.4 / 5747.1 / 5630.5 / 5657.7 | 5.804–5.938 | 31.51–37.55 |
| 196K first | 697.26 → **703.80** | 5812.2 / 5883.9 / 5780.5 / 5802.7 | 5.850–5.957 | 39.76–40.38 |
| 196K repeat | 698.36 → **700.94** | 5825.8 / 5867.9 / 5847.9 / 5832.6 | 5.896–5.939 | 39.54–39.71 |

Both quartet means exceed 700 on both deep visits. Three of four B workers
exceed 700 individually on each visit; the repeat mean has only **7.9 ms**
of margin. This meets the experimental milestone on the shared-tape
recipe, not a per-worker minimum or arbitrary cold append. The final
routed matrix phase is **1090–1105 ms** first vs **1211–1212 ms** in the
original 654.9 PP stack (~9–10% lower); those are full-stack observations,
not an isolated wall attribution. The matched span/ingress/header ablations
above isolate the routed changes. PLE is an independent saving for the last
part of the wall gap. Repeat across own roots verifies the recipe's 16 IDs
and W2 7/7, not compatibility with the earlier stack. BAAB guard `[]`,
report `d2ca3649…`, `k3-ple-unique-v1-baab-result{,-guard}/COMPLETE` on the
same ELF `bde9a6fa…`. H13 stays experimental and lacks a release-grade
hardware arithmetic certificate.

The header+deduplication implementation and replay scripts are retained in
`k3-ple-frontier-source-v1/source.tar.gz` (`8c3ed0df…`), on the laptop in
this campaign's run directory. The archive has source and receipts, not
model or snapshots; it complements the earlier carry stack source archive.

A separate downstream PLE experiment removed the gated FP32 image, keeping
one row's rounded products in registers for RMS and recomputing the current
product at convolution retirement. Its dilated-convolution CTA also kept
prior tap values in registers across four tokens of the same residue class.
It dispatched on the actual 4,095-row deep panel but **failed the required
full residual/history hash equality** against deduplication alone, without
a guard hardware stop. The driver rejected it before timing; the change is
not priced or carried forward. The divergence was not isolated to one of
the two kernel changes. `k3-ple-compact-postops-v1-result/witness.json`.

To reproduce the confirmed shared-tape ABBA on `phoenix-nxm`, from the
campaign run directory, with its pinned inputs and binaries still present:

```sh
systemd-run --user --wait --collect --pipe --working-directory="$PWD" \
  -E K3_HEADER_FIXED=1 -E K3_AB_ORDER=0110 \
  -E K3_RUN_SUFFIX="-repro-$(date +%Y%m%d-%H%M%S)" \
  python3 -B lease-v3/run.py k3-ple-unique-v1/guarded.sh
```

This wrapper refuses a busy GPU rather than queueing, charges the full 32K
primer, and uses the immutable H13/carry roots. The original C7 roots and
rollback have not been relinked, overwritten, or repointed.

### Change the primer, not the measured append

With `bde9a6fa…` fixed in both arms, advance only the primer's append by
4,096 positions in the fixture. The two primers share 999 of the original
3,289 distinct trigrams including the end token. In a new ABBA, the same
195,880 + 4,096 request goes from **704.92 to 684.86 PP** (5827.8/5793.4
to 5979.5/5982.1 ms), then **701.00 to 699.95** on repeat. All eight deep
visits match 16 IDs, W2 7/7 and finish. First combine (including the host
join) grows from 216–225 to 354–357 ms; PLE grows from 82–96 to 144–146 ms.
Routed matrix time is 1094–1103 vs 1091–1093 ms. This isolates a sensitivity
to primer content, not a pure disk latency measurement. The repeat is not
another new append. `k3-ple-warmth-holdout-v1-result/COMPLETE`, report
`e394beda…`, guard `[]`.

The compact postops retry explicitly carried `fmaf` through gated RMS
instead of relying on unrolled contraction. It changed the candidate digest
but still failed residual/history equality (`695bb57e…` vs `a384dafb…`).
The guard records command failure, no hardware stop. No performance claim.
`k3-ple-compact-postops-v2-result/witness.json`.

### Specialize K256 reuse by the two actual routed roles

Keep original banks and add IQ3 header reuse, a centered IQ4 lookup and,
in a second arm, a compile-time unrolled K256 quartet. L16's leaf control
hoists **both** headers; L0/L8 controls use activation staging alone.
Settled savings over three quartets after the cold one (ms per full
GU→Down→ordered combine, negative means slower):

| Actual tape | Reuse | Reuse + unroll |
|---|---:|---:|
| L0 IQ3_XXS → IQ3_S | 1.232–1.287 | −0.945 to −0.914 |
| L8 IQ3_S → IQ4_XS | 0.043–0.073 | −0.001 to 0.059 |
| L16 IQ4_XS → Q4_K | 0.028–0.038 | 0.325–0.385 |

H, Dm and combine bit-identical, canaries intact, all six guards clean.
Use reuse only for L0's pair, unroll only for L16's pair. No L8 change.
`k3-k256-constant-quartet-v1/COMPLETE` (`f5acdb52…`).

### Count both launches in the integrated worker

`k3-role-pair-v1` relinks the same H13/carry/unique stack with a separate
Down dispatch. Control keeps the actual GU-only hoist, not the two-role
leaf. The candidate uses IQ3 reuse on eight layers and the fully unrolled
IQ4_XS→Q4_K quartet on sixteen. Counters increment **after each specialized
launch**, separately by role. On every visit the driver requires both tile
counts to equal all eligible BN64/128 tiles in B. In A it requires zero
specialized Down tiles, GU only for the sixteen IQ4_XS layers. The small
BN32 tails, other type pairs and ordered slot reduction are untouched.

ABBA with the original 32K primer: **699.54→704.03** first,
**697.24→702.66** repeat. Routed matrix ms **1097/1099→1071/1081** first
and **1098/1103→1074/1085** repeat. One repeat pair regresses **8.3 ms**
wall. The primer is noisy (one control matrix interval 1587 ms). Minimum
sampled free VRAM **2427.4 MiB**. All 16 deep IDs, W2 7/7 and finish match
within policy. Versus the historical 654.9 PP stack the first deep greedy
ID changes at index **0** (16→40); these are different arithmetic and
snapshot policies. `k3-role-pair-v1-result/COMPLETE`, report `e8ec5d80…`,
ELF `a24b5cb2…`, guard `[]`.

No shared/routed GPU fork was tried. The available selected-kernel PMC
report (`native-deep-pmc-v1-analysis2/report.json`, `39cd9d33…`) covers
1,305 dispatches but has missing VALU samples even for routed kernels and
one routed wave-count discrepancy. Wave counts, L2 hit and LDS conflict
ratios do not demonstrate spare issue slots or UMA throughput during K3.
The timeline's joint router+shared bucket is not independent evidence of
an exposed shared chain. A new concurrent stream would charge scratch and
a join without an established resource opportunity.

### Two-role confirmation on own roots: 706.81 / 705.29 PP

Reversing the worker order to BAAB gives **702.28→709.61** first and
**700.92→707.93** repeat. Same `a24b5cb2…` ELF, one changed switch
(`STRATA_PRIVATE_K3_PAIR`), shared-tape 32K primer, 262,144 raw cache rows,
H13 and compact carry on their own roots, unique PLE in both arms. The
following pools all eight workers (four per arm), using 4,096 divided by
mean PP wall, not the best order. TTFT and TG are separate observations.
RESTORE is outside PP and TTFT (2.704–2.732 s first, 2.634–3.368 s repeat
for the deep B visits).

| Visit | A → B PP | All B PP wall times (ms) | B TTFT (s) | B TG (tok/s) |
|---|---:|---|---|---|
| 32K primer | 676.57 → 716.93 | 5636.1 / 5965.5 / 5617.2 / 5634.2 | 5.788–6.267 | 19.47–37.44 |
| 195,880 first | 700.91 → **706.81** | 5786.6 / 5849.2 / 5755.0 / 5789.4 | 5.825–5.917 | 40.02–40.32 |
| 195,880 repeat | 699.08 → **705.29** | 5774.5 / 5884.0 / 5772.3 / 5799.4 | 5.838–5.952 | 39.63–39.71 |

Both orders clear 700 on both deep means, with 56.4/43.9 ms pooled
margin. Four of four first visits and three of four repeats clear it
individually. Both roles passed the launch audit for each eligible span
in all 24 selected layers. First/repeat routed matrix savings in paired
workers were **17–27 / 18–28 ms**; including the combine bucket they were
**9–40 / 8–39 ms**. Combine includes a host join, not just the ordered
reduction. Against the older 654.9/650.2 stack, first matrix plus combine
went from 1460 ms to 1288–1309 ms, repeat from 1469–1473 to 1291–1314 ms.
That cross-policy comparison is not the marginal effect of the last kernel.
All 16 deep IDs, W2 7/7 and finish match the own-root reference on every
visit. Minimum sampled free VRAM across orders 2427.4 MiB. BAAB receipt
`k3-role-pair-v1-baab-result/COMPLETE`, `3ac46849…`, guard `[]`.

A separate shifted-primer ABBA on the preceding GU-only stack replaced
Engram submission and collection with 32 blocking direct readers writing
sharded output and publishing cache entries. First deep PP **679.92→650.13**,
repeat **703.27→701.49**. The 29,152 read jobs took 446–454 ms in the reader pool
including copies. Matching IDs and W2, clean guard. Reject this queue replacement;
`k3-ple-bulk-v1-result/COMPLETE`, `78b8f6e5…`.

For the **two-role** worker (not the older deduplication ablation), run
from `agentops-k123-qual-20261210` on `phoenix-nxm` with the pinned ELF,
fixtures and own-key roots. Use `1001` instead of `0110` for BAAB and a
fresh suffix per run. Do not start a second unit until the first exits.

```sh
systemd-run --user --wait --collect --pipe --working-directory="$PWD" \
  -E K3_AB_ORDER=0110 -E K3_RUN_SUFFIX="-repro-$(date +%Y%m%d-%H%M%S)" \
  python3 -B lease-v3/run.py k3-role-pair-v1/guarded.sh
```

### Shifted-primer check of the two-role stack

Keep the original deep append but shift the 32K primer's input by 4,096.
With the two-role path fixed, A gathers the whole panel. B starts GPU PLE
on 2,304 tokens while gathering the remaining 1,791, deduplicating within
each slice. The full deep residual and history match byte for byte
(134,479,872 bytes, `a384dafb…`), as do 16 deep IDs and W2 7/7. Guard `[]`,
service active. `k3-ple-first-slice-v1-result/COMPLETE`, `fe60b56d…`.

ABBA: **683.20→691.61** first, **699.19→699.93** repeat. First combine
including the join falls from 363/358 to 218/221 ms, but PLE rises from
133/152 to 206/223 ms. Wall saves 71.5/74.4 ms first and +35.8/−23.4 ms
repeat. Primer regresses 718.91→698.01 with a noisy B. This is a partial
win on new content, not a 700 PP holdout or a reason to split every panel.
Keep the unsplit two-role recipe for the confirmed warm result.

The supplemental `k3-role-frontier-source-v1/source.tar.gz` (`7a396b58…`)
contains the two-role kernel, build and run drivers, comparator receipts,
shifted-primer experiments and audit. It was copied from `phoenix-nxm` to
the same local campaign path and its SHA-256 verified. A clean extraction
passed the file manifest and `python3 -B k3-role-frontier-source-v1/audit.py
--offline` reproduced the live audit output without the ELF. This checks
archived evidence, not a standalone rebuild; the pinned native build and
model inputs remain on the laptop. No production dispatch change.

### Release integration: integer selector, own roots, not yet qualified

On phoenix-nxm, low-power gfx1103 with the original split, external Q8 Engram,
W2 and physical Q4_0 KV, `rc1-a3-result` uses the independently primed
32,976 / 195,880 roots (key `f7db38c97f3c07c3`, ELF `9c4bf1ae…`). It keeps
both routed roles, compact carry and sliced PLE but replaces uncertified H13
with transposed split-IU8. Four workers alternate shared and shifted primers.
First +4096: **622.39 PP** (6139.3/6304.0/6071.9/7809.2 ms), repeat
**670.76 PP** (6122.2/6086.8/6129.3/6087.7 ms). The last first visit has
2177 ms in the GDN recurrence bucket vs 584 ms in the preceding worker.
No outlier removal. Concurrent file transfer during the campaign makes this
screen unsuitable for qualification. All 16 deep IDs agree with the archived
carry reference; 32K original first differs at index 0. Shifted 32K is a
different prompt. Guard clean. An earlier interrupted prime (`rc1-a2-result`)
stalled at a routing stream wait; a successful prime is not proof of a fix.

Two follow-up guarded replays (not integrated PP):

- `rc1-tx-result/COMPLETE`, report `7efbb85d…`: fold candidate and certified
  full-block counts into one atomic, check magnitude once per operand, keep
  the exact interval expressions. Six tapes, same ordered IDs. Deep L0/5/9
  2.867→2.728 / 3.438→3.251 / 2.704→2.630 ms. 127 VGPR, no scratch in both.
- `rc1-wave-result/COMPLETE`, `3babd8f4…`: two softmax heads per wave instead
  of four on only two waves, contiguous rank reads and eight stored P rows
  replicated for the unused half of WMMA. All 48 real outputs match the
  earlier QK2 reference. No timing verdict. Both guards empty; C7 restored.

With rsync finished, the opt-out gfx1103 build (`1d1c49cc…`) passes 8551
snapshot and 972 validation checks. Release screens `rc1-b-result` and
`rc1-c-result` use A3's roots, packed split selector, elided local FFN
FP32 mixed output and event-based router wait. Four separate workers each,
primers alternating original/shifted. C additionally distributes softmax
across all four waves. Same raw IDs, offer/accept and finish as A3 on
each tape. Both guards empty.

| worker | 32K original / shifted PP | 195880 first / repeat PP | deep first attention ms |
| --- | ---: | ---: | ---: |
| B `5b6aa510…` | 718.35 / 714.90 | 680.23 / 680.94 | 680–698 |
| C `8888aea9…` | 685.16 / 649.40 | 689.44 / 688.70 | 632–634 |

32K attention itself falls from 659/663 to 610/617 ms on the original
primer. Recurrence, combine and routed time move against C on different
legs; the wall regression is real in this series, not isolated to softmax.
No outlier trimming. C still needs 90/96 ms off mean deep first/repeat.

### Integrated M: 128-token resident QKV with two causal seams

On the same machine, model and append, M keeps split-IU8 with the shared
query panel, four-wave QK2 with the compact V slab and early K fetch,
large BF16 projections, the uniform shared gate and ring 32. The Q5 QKV
kernel now decodes weights once per 128 tokens while retaining the two
64-token convolution seams. This is not grouping value heads by Q/K
in the recurrence ([rejected separately](gdn-qk-cta-order.md)).

| worker | 195880 first / repeat PP | first times, same / shifted / same / shifted (ms) |
| --- | ---: | --- |
| L | 701.09 / 706.70 | 5756.2 / 5894.2 / 5806.8 / 5912.1 |
| M | 709.24 / 715.82 | 5657.4 / 5851.1 / 5716.5 / 5875.8 |

`rc1-{l,m}-result/COMPLETE`, traced, four independent workers per row,
A3 roots, no trimming. Same 32 greedy IDs on each corresponding 32K tape
and 16 at depth, same W2 and finish. First GDN phase 561–572→506–519 ms.
M first PLE 53/187/55/186 ms. Shifted first 698.6 PP, short of the target.

### Integrated N: static GDN output and earlier V loads

M missed the shifted target in a separate trace-free test with new roots
(`rc1-fresh-result`, 700.49/711.55 combined, 686.6 shifted first). N keeps
M's arithmetic. It specializes Q5_K GDN output for contiguous K4096/N2048
with overwrite stores and a six-wave target. Inactive token loads in the
final tile duplicate the final valid input; their stores stay masked. QK2
fetches all four V ranks before unpacking. It still uses the split-IU8
selector, **not** H13. No shared/routed concurrency.

`rc1-n-result/COMPLETE` on the same 780M, original split UD-IQ3_S, Q8
Engram, physical Q4_0 KV, W2, 200K context, four traced workers with A3
roots. Guards empty, minimum 2428 MiB free. At 195880+4096 first PP was
**718.97** (5597.4/5782.2/5635.6/5773.1 ms), repeat **724.98**
(5658.7/5650.4/5666.0/5624.2 ms). Shifted legs read 123.27/123.29 MB
vs 0.25 MB for original; PLE 188/189 vs 54/54 ms. First TTFT 5673–5858 ms,
TG 39.49–39.66. First attention 567–572 and GDN out 375–377 ms vs
589–594 and 422–425 in M. At 32976+4096 original/shifted PP 736.04/744.21;
TG ranged from 12.11 to 36.47. All 32 primer IDs and 16 deep IDs matched
A3 on each respective tape, 15/15 and 7/7 drafts accepted. This compares
within policy, not against C7. Same deep IDs as the experimental carry
reference; first 32K original-primer difference vs that reference at ID 0.

### Reproducing the opt-in worker

On the qualified Linux `gfx1103` Release build (`q4_lite`, pinned HIP compiler,
no HIP compiler launcher, pinned GGML donor), enable `STRATA_PREFILL_MMQ`,
`STRATA_MMQ_KQUANTS` and `STRATA_PHOENIX_FRONTIER` in CMake. Build `strata`.
The runtime switch is separate. Start from the deployed Qwen4 C7 streaming
reader configuration, **not** a generic server configuration. Retain the
original GGUF splits, mapped roles, `STRATA_PHOENIX_QSA_Q8_BOUND=1`, native
W2, vision, 200000 physical Q4_0 slots and T4096. Use `--ple-row-cache 262144`
and a separate empty slot directory. The environment delta from C7 is:

```text
STRATA_PHOENIX_FRONTIER=1
STRATA_PHOENIX_APPROX_PREFILL=1
STRATA_DENSE_QUANT_WMMA=1
STRATA_WMMA_GEMM=1
STRATA_ATTN_Q4_WMMA=1
STRATA_ATTN_Q4_WMMA_U4=0
STRATA_UMA_MOE_WMMA=1
STRATA_GDN_CONVL2=0
STRATA_PHOENIX_GDN_PROJ_L2=1
STRATA_PHOENIX_Q5_RESIDENT=1
STRATA_PHOENIX_K1_Q6K_K128=1
STRATA_GDN_QUAD2C_VOPD=1
STRATA_GDN_WAVE_NORM=1
STRATA_PHOENIX_K3_BF16_DM=1
STRATA_PHOENIX_QSA_QPREP=1
STRATA_PHOENIX_QSA_INTERVAL_RESCORE=1
STRATA_IO_THREADS=32
STRATA_PREFILL_RING=32
```

Correction: this requests compact HC but the Q build cannot dispatch it (see below).
N also set the obsolete `STRATA_PHOENIX_HC_BF16_BRIDGE=1`; there is no
reader of that switch in this implementation. Do not mix C7 and frontier
snapshots. This is a reproduction recipe, not a cutover decision.

### Trace-free N, independently primed

`rc1-fresh2-result/COMPLETE` and `rc1-life-result/COMPLETE`, same N binary
and hardware. New roots at both depths, active C7 config plus the above
delta, four new workers, no phase timing. Each leg ran a 32976+4096 primer,
then two separately restored 195880+4096 visits. PP = total fresh tokens /
sum of PP seconds. No leg removed.

| Primer | First deep ms | Repeat deep ms |
| --- | --- | --- |
| Original | 5681.9 | 5721.7 |
| Shifted | 5846.1 | 5696.1 |
| Original | 5661.8 | 5695.2 |
| Shifted | 5853.4 | 5680.8 |

**711.01 / 718.79 PP**. Shifted first 700.20 PP; one leg 699.76. First TTFT
5737–5929 ms excluding RESTORE, TG 38.97–39.53, W2 7/7. Primer PP 727.54 /
695.53. Same per-tape IDs and W2 as A3. Each policy rejected the other's
snapshot and re-saved its own unchanged state. Decode cancellation, retry
and unrelated-session parking passed greedy and sampled checks. Prefill STOP
and retry matched uninterrupted IDs, W2, finish and complete SAVE hashes for
8217 and 10240 fresh tokens. Guards empty. This narrow margin is not a
per-request guarantee and the lifecycle checks do not grade tool quality.

### Stabilizing the first visit with a different primer

Adding the four-row HC writer and static Q6_K projection to N gave O
(`rc1-fresh3-result/COMPLETE`). First/repeat 708.76/718.05 PP with fresh
roots, but shifted first 694.37. The combined average hid a failure.

P interleaves 32 sorted runs of unique aligned Engram reads above 4096
jobs. This leaves row addresses, scatter ownership, the direct reader and
Q8 decoding unchanged. On the same low-power 780M with phase timing and
A3 roots, `rc1-p-result/COMPLETE` shows 722.37/726.61 PP, shifted first
5720.8/5749.1 ms. The two shifted calls still read ~123 MB each; PLE took
148/148 ms (N: 188/189). The original primer gave 54/52 ms. This is a
worker screen, not an isolated comparison with O. See the [Engram CPU
screen](../ledger/agentops-ple.md#h-phoenix-ple-striped-direct--interleave-sorted-ssd-runs).

Q adds an ordered K reduction via permlane in GDN and reuses the QK2 V
slab for **disjoint** K and score arrays. The V loads move before softmax;
its barrier and the next row-map barrier protect the slab. This does not
change GDN CTA order or use FP16 WMMA for selection. `rc1-q-result/COMPLETE`,
ELF `a95c59de…`, same traced setup and roots as P. Deep first 727.44 PP
(5545.3/5674.2/5564.8/5738.5 ms) and repeat 731.63 PP. Same A3 IDs and W2,
empty guard. Shifted **primer** 679.32 PP including one slow 6461.5 ms call
(1279 ms in PLE); original primer 753.72. No swap-out during the slow call.

## Frozen Q against deployed C7

Dec 12, same low-power 780M and model as above. Q SHA-256
`a95c59de2aa55a5d1c75c544ee794702acadcc1ca9072c370dd6172ea60c15ce`,
recipe `210a267f8d9af3dac4e381ea40aa5b288174435168c6bf7e6164cb55b1e92aab`.
Fresh Q prefix ladder, four workers, alternating original/shifted 32,976
+ 4,096 primers. Each worker restored before **each** deep append. No
GPU timeline. First visits took 5,616.5 / 5,769.7 / 5,615.4 / 5,754.6 ms;
repeats 5,655.6 / 5,653.7 / 5,644.2 / 5,633.4 ms. That is **719.98 /
725.38 PP**, or **729.35 / 724.97** after original and **710.85 / 725.78**
after shifted. The two primer rates were 757.06 and 732.03 PP. No trimming.

Separate ABBA + BAAB with C7 (A) and Q (B), original on the outer two
legs of each quartet, shifted on the inner two. Independent roots by
policy. PP = 4,096 divided by mean PP seconds; TTFT, TG and GEN wall
are means. RESTORE is separate from GEN. Times in ms, rates in tok/s.

| Visit | Policy | PP | TTFT | TG | GEN wall | RESTORE |
|---|---|---:|---:|---:|---:|---:|
| 32K original | C7 | 461.16 | 9084 | 23.03 | 10367 | 881 |
| | Q | 656.38 | 6459 | 22.25 | 7739 | 769 |
| 32K shifted | C7 | 463.23 | 9027 | 23.55 | 10216 | 1390 |
| | Q | 755.49 | 5578 | 36.57 | 6301 | 554 |
| 196K first | C7 | 468.12 | 8823 | 38.25 | 9196 | 2496 |
| | Q | 723.29 | 5738 | 39.51 | 6098 | 2411 |
| 196K repeat | C7 | 472.91 | 8734 | 38.48 | 9104 | 2507 |
| | Q | 727.17 | 5709 | 38.88 | 6074 | 2378 |

Q first/repeat after original **730.50 / 726.25**; after shifted
**716.22 / 728.09**. No claim of 700 PP on every 32K primer or faster
TG on the original primer. The original primer's 32 greedy IDs first
differ from C7 at index 0. Shifted 32 and deep 16 match. IDs, offers,
accepts and finish repeated within policy, including against fresh Q.
W2 15/15 on primers, 7/7 deep. Minimum free 2,429 MiB fresh and 2,428
MiB paired. Guards clean.

Both policies round-tripped 32K SAVE byte for byte, rejected the other
key and preserved their original SAVE after rejection. On Q, STOP during
prefill at T8217 and T10240 followed by retry reproduced IDs, W2, finish
and SAVE hash. At 195,880 + 2,048, STOP after four tokens, retry, an
unrelated prompt and resumption reproduced uninterrupted IDs and finish
at temperatures 0 and 0.7, seed 42. Receipts under
`agentops-k123-qual-20261210`: `rc1-{fresh4,life2,pair}-result/COMPLETE`,
`rc1/frozen.json`, `rc1/changed.sha256`. These are worker controls, not
an assessment of correct task completion.

## Frozen Q: restored dev tool loop

`rc1-archive-result/COMPLETE`, same deployment frontend, Qwen4, `high`,
seeds 0/42, 130 s deadlines; exact C7 and `b7c76aa2` Q each prepared and
restored their own warm session. The table charges restore, query and tool
return to time to correct completion, not the initial warm request.

| Depth / fresh tool IDs | Seed | Tool PP C7 → Q | TTCC C7 → Q (s) |
|---|---:|---:|---:|
| 65,536 / 241 | 0 | 308 → 398 | 17.43 → 105.20 |
| 65,536 / 241 | 42 | 308 → 400 | 18.10 → 109.13 |
| 193,000 / 3,487 | 0 | 431 → 640 | 28.61 → 26.77 |
| 193,000 / 3,487 | 42 | 446 → 635 | 30.24 → wrong evidence after 29.68 |

Q returned no visible content in the 64K warm turn. Its next canonical
request shared 65,733 of the 65,768 restored IDs. Reusing the whole state
would have been wrong. Reading 65,841 IDs again accounts for 94.10/90.46 s
of TTCC. The separate warm request also had 97.70 s decode for 33 emitted
IDs, including a large verifier wait; cause not established. At 193K both
queries reused 193,239 IDs. The miss had correct file, symbol and value,
but not evidence. All four Q tool returns reused their live query prefix.
Text → vision → text, tool call and follow-up smoke passed. Guard clean.
This repeats a known dev failure, not a population test. Do not select new
arithmetic by replaying the family. See `H-phoenix-q-archive` in the ledger.

## Loaded repair and restored widths on Q

`rc1-repair-result/COMPLETE`: the separate high-effort 131,897-ID development
repair passed public and hidden grading on both workers. Every turn joined
to the worker. End to end: **314.64 s / six turns → 202.67 s / five turns**.
The two trajectories differ. After the root, C7 read 181/293/181/17/109
fresh IDs and Q read 181/468/17/109. Neither lost its live prefix. This is
one repair, not a way to cancel the restored archive miss above.

`rc1-widths-result/COMPLETE`: same frozen binaries, low-power, untraced
ABBA with per-policy RESTORE before every GEN, 32 greedy output IDs, seed 42.
PP uses mean prefill time. GEN wall and TTFT exclude the separate RESTORE.

| Retained / fresh | PP C7 → Q | TTFT ms | GEN wall ms | RESTORE ms | TG | First different ID (0-based) |
|---|---:|---:|---:|---:|---:|---:|
| 32,976 / 34 | 48.7 → 66.4 | 870 → 818 | 1903 → 2387 | 592 → 1349 | 27.4 → 20.7 | 10 |
| 32,976 / 241 | 322.1 → 424.5 | 796 → 615 | 1491 → 1309 | 1150 → 520 | 43.4 → 43.4 | match |
| 32,976 / 2048 | 477.9 → 713.3 | 4334 → 2919 | 5205 → 3612 | 521 → 518 | 35.0 → 43.4 | 0 |
| 195,880 / 34 | 123.9 → 133.1 | 350 → 331 | 1059 → 1040 | 2458 → 2394 | 42.3 → 42.4 | match |
| 195,880 / 241 | 313.7 → 411.8 | 841 → 659 | 1560 → 1372 | 2425 → 2363 | 41.9 → 42.2 | 0 |
| 195,880 / 2048 | 461.2 → 680.6 | 4513 → 3082 | 5235 → 3790 | 2408 → 2342 | 41.7 → 42.4 | 0 |

IDs, W2 and finish repeated within each policy. The first 34-ID GEN in
each process was noisy: Q prefill 673/351 ms, restore 481/2217 ms. Keep
the wall regression. Both guarded jobs completed with no stop reasons.

## First 1,000 PP screens against Q

Private ROCm 10.2 probes on the same low-power 780M. All three guard
receipts clean. No changes to the frozen worker or its qualification.

- `rc1-kscan-result/{isa,report}.json`: one reservation per query per
  16 keys and lane-owned query metadata. Same ordered IDs on six tapes.
  Static atomic sites 17 → 3, permlane16 120 → 24, but 117 → 153 VGPR.
  At 49,003 keys, saving per 128 queries is 0.0392/0.0831/0.0017 ms
  (layers 0/5/9); at 8,277 keys all three lose 0.001–0.018 ms. No switch.
- `rc1-kpack-result/paired.txt`: 128-token Q5_K projection, persistent
  byte codes plus two FP16 parameters per 32 weights, original GGUF bank.
  Without/with subnormal lift (`S64`/`S128`, both 128 tiles) T4095 goes
  7.837 → 10.481 / 8.121 → 10.193 ms. T2047 also slower on average.
  This already loses before paying for conversion or extra residency.
- `rc1-klive-result/{report.json,COMPLETE}`: replay inside real 195,880 +
  4,096 GEN, eight observations per arm on each of L0/5/9. Every output
  byte, 16 greedy IDs and W2 agree with Q. Median QK2 ms **54.824/53.272/
  55.043 → 54.138/52.485/54.204** for byte-wide V transpose in LDS. Grouping
  CTAs by KV head saved −0.26 to +0.28 ms, shifted nibble dot and quad
  transpose both lost on every layer. Retain the byte layout as a private
  building block, not a measured improvement to whole GEN.

### Arithmetic and power screens on Q

`rc1-kpower-result/report.json`: sample sysfs every 50 ms, excluding 200 ms
at each end of prefill. Both primers, two 195,880 + 4,096 visits each. Same
IDs and W2 as frozen Q; prefill 5608/5635 and 5707/5604 ms. Per-visit means
2232–2255 MHz, 28.8–29.9 W reported average power, 82.8–85.9% GPU busy;
peak edge 63°C. These are whole-pass samples, **not** evidence that shared
and routed can run concurrently in their specific windows.

- `rc1/kgdn/result4-guard/command.log`: synthetic nonzero state, recurrence
  plus FP16 B2, FP64 oracle and split/tail checks. Median ms, T4095/LD4096:
  Q VOPD 11.912, ping-pong 16-row WY in LDS 12.884, compensated 12.968,
  precomputed WY 7.614. T2047/LD4160: 5.624, 6.379, 6.294, 4.084.
  The legacy WY **operator** is worth testing with raw output into native
  Z retirement. Prior forced-ID flips still apply; the changed premise is
  a separately versioned arithmetic policy, not equivalence to sequential Q.
- `rc1-kmini/COMPLETE`: **invalid**, including timing. The replay generator
  changed the BN64 vector store but left the separate BN128 store writing
  BF16 (`rc1-kmini/moe_fused_iq.experiment.cu:2653`). Combine then read
  unwritten byte values. This explains why the CPU decoder and ordered
  FMA agreed but output differed by >94%. Do not conclude anything about
  E4M3 range from this run. Check both stores and vary the byte sentinel
  before timing any replacement.
- `rc1-{kwide,kjoint}-result/report.json`: CPU work estimates only, 128 rows
  per L0/5/9 at 49,003 and 8,277 keys. Replacing four K32 scales with one
  K128 on the byte operand raised deep L5 fallback rows from 1 to 50
  (wide query) or 81 (wide key); K64 still had 5 or 16. Instead exploit
  `sum relu(q_i·k) = max_A (sum_{i in A} q_i)·k`: each subset shares one
  key error. Use the maximum of 16 query-sum norms and separately the
  maximum of 16 query-error-sum norms. With split IU8 this took deep mean
  candidate counts **2037/2958/2666 → 1959/1794/1754**, no fallback rows on
  any tape. Evaluating all 16 scores per key gave 1577/1717/1726. Even
  that expensive control left 1/57/15 deep fallbacks with byte-only queries.
  All observed intervals contained their references, and admitted rows
  matched ordered IDs. Not a device proof or a GPU timing. Try a single
  joint radius per pair, paying for the subset norms once per query.

### Morning checkpoint: frozen Q on the fixed suites

Dec 12, Phoenix low-power, same C7 and frozen Q as above. HTTP, `high`,
locked C7 budgets, seeds 0/42/1337/2026, all four tracks. No missing pairs.
Counts include failures. The paired bootstrap weights families equally;
it does not count seeds or multiple archive depths as new families.

| Fixed suite | C7 passes | Q passes | Families | Family-weighted change, pp (95% bootstrap) |
|---|---:|---:|---:|---:|
| Dev | 11/28 | 14/28 | 7 | +10.71 (+3.57 to +17.86) |
| Holdout | 15/68 | 15/68 | 13 | +1.28 (−5.13 to +7.05) |

Both solved all greedy live-repair families (2 dev, 4 holdout). Neither
solved a greedy diff family. One holdout C7 attempt hit the length limit;
none on Q or dev. No deadlines, total-token or turn caps hit. Both guards
were clean. A tied holdout count with that interval is **not** evidence
of population noninferiority. Do not select a new recipe on these tasks.
Receipts: `rc1-{dev,holdout}-result/{paired.json,COMPLETE}`.

On 10 common dev successes, mean TTCC was 23.03 → 17.85 s. On holdout,
Q gained two sampled tool attempts and lost one (14 → 15 of 16). Mean
TTCC on the 13 common successes went 30.62 → 27.97 s. Q **lost** the
only correct holdout archive answer (greedy, 196,608; 1 → 0 of 24).
Neither policy passed any holdout diff or structured reasoning attempt.
Charging each miss its full deadline raises holdout mean cost from
575.86 to 582.43 s. This cost is not measured TTCC. Do not trade a
long-context accuracy loss for speed without resolving the quality risk.

To restore the main service before 09:47 UTC+3, interrupted the independent
client at 09:41:16 between cases (C7 64/64, Q 56/64; counts of attempts,
not successes). The independent guard records `command exited 1` and
`final check: command exited 1`. No COMPLETE or grade. Preserve that run
separately. Require a clean paired series with the **same** sealed bank,
budgets, arms and seeds, not a merge of partial results. The fixed suites
above do not need to be rerun.

`rc1-morning.iaRYYy/{COMPLETE,SMOKE}`: fresh HIP probe verified 65,536
results on gfx1103. At 09:41 `strata.service` was active on loopback 8080,
Qwen4-35B-A3B loaded, 200,000 context and vision enabled. Verified running
C7 ELF `b6f8a4b7…`, config and worker PID 3360652 before and after text,
vision, text again, tool call and follow-up. Both new guards clean.
No deployment change. The 700+ release and 1,000 PP research goals remain open.

### Fewer IU8 products or fewer reconstructions?

On the 780M host, replayed six real R2 tapes, 128 queries each, on CPU.
Checked lower/upper containment on all visible keys and exact ordered IDs
on certified rows. Keep the 1/32 sample and the 4,096-record cap. Below:
mean candidates / fallback rows of 128, deep 195,584 fixture. These are
**work estimates**, not GPU times or proofs of outward device arithmetic.

| Proxy | L0 | L5 | L9 |
|---|---:|---:|---:|
| Q | 2037 / 0 | 2958 / 1 | 2666 / 0 |
| Split only the two highest-error heads, joint bound | 3143 / 5 | 3146 / 7 | 2670 / 0 |
| Split three, one signed byte for the fourth | 2685 / 0 | 2492 / 0 | 2298 / 0 |
| All byte, fitted query scale per 32 | 3349 / 13 | 3292 / 11 | 2795 / 0 |
| All byte, fitted K32, subtract first 1024 keys' mean | 3382 / 17 | 3856 / 47 | 3185 / 4 |
| Split all, one fitted scale per key, no subtraction | 2276 / 0 | 2140 / 0 | 1883 / 0 |

The mixed-head rows rank per-query residuals from max-abs scaling. Permute
only the scan proxy, never exact scores. Three split heads cut 16 IU8 sites
per K32 to 14 but leave **more** L0 candidates. Subtracting a prefix mean
assumes a free correction, and even then byte queries still overflow.
Instead, a single K128 scale plus joint subset bound permits a single integer
accumulation per digit and one reconstruction per head. The older coarse
scale rejection used separate head radii. Price key fitting, derived cache
and the actual scan separately before drawing a speed conclusion.
Receipts: `rc1-{kheads2,kgroup,kcenter}-result/{report.json,COMPLETE}`.

At **09:47:10 and 09:47:26 UTC+3**, the original service was active.
Loopback `/health` confirmed a loaded Qwen4, 200,000 context and vision.
Frontend and worker PID, executable path and inode matched the smoke run.
Keep C7 in service pending qualification. No release or slot change.

### Paying for the joint radius

`rc1-kbound-result` on gfx1103 with C7 resident, no second model. Same-ELF
Q versus all 15 nonempty query subsets, including prep, sample, full scan,
interval cut, exact rescore and output. Same K32 proxy. Deep L0/5/9 ms per
128 queries **2.691 → 2.457 / 3.077 → 2.250 / 2.527 → 2.148**. Exact
rescores 131591 → 118481 / 219787 → 105824 / 171385 → 83535, full fallback
rows 0/1/0 → 0/0/0. At 32K: **1.503 → 1.522 / 1.513 → 1.209 / 1.048 →
0.834**. Static lane permutes 120 → 72, VGPR 117 → 114, no scratch.

Checked ordered indices against full FP32 on six real tapes and 12 synthetic
fixtures, including ties, scale extremes, bad metadata and forced fallback.
On valid in-cap scans checked packed interval containment for retained full
blocks and score below floor for omitted ones. Guard clean. These are leaf
results, not a proof over all inputs, generated IDs or integrated PP.

`rc1-k128-result` changes **only the proxy and its reconstruction** on top
of the joint radius. The script's A label now denotes joint K32, not frozen
Q. One amax per 128 key elements and one final IU8 reconstruction gave
**2.392 → 2.491 / 2.368 → 2.241 / 2.150 → 2.056 ms** at depth, losing
0.018–0.043 ms on all three shallow tapes. Rescores rose to
155682/143217/98989. Separate full rebuild at 49003 rows took 7.60–8.10 ms
for K32 and 7.60–7.78 ms for K128. Both passed the ordered-index and
interval checks, guard clean. Keep joint K32: the mixed deep result does
not justify a second key layout or changing the proxy at RESTORE.

### Corrected routed byte replay with C7 available

`rc1-kmini2` replaces the withdrawn run. Both Down stores now encode the
clipped byte. Two different initial fills must produce the same live bytes;
check each sign and magnitude against the BF16 envelope, guards and the
ordered FP32 CPU combine against GPU. Real T4095 inputs and expert banks,
expert-sorted routes with synthetic unequal normalized weights, not a worker.
H matches. On L0/8/16 relative RMS vs BF16 is **2.66%** in Dm and
**1.84/2.41/2.50%** after combine. Four paired differences per layer
(ABBA, BAAB twice) give median savings **0.400/0.480/0.354 ms** on the whole
GU → Down → combine. First control per layer was slow; the next three pairs
save only 0.328–0.485 ms. Guards clean. This is too little to justify this
new lossy representation before trying to remove intermediate traffic.

### WY16 with vector writes before Z retirement

`rc1-kwyleaf-a` and `rc1-kwyleaf-vec` (Phoenix lease, gfx1103 with C7
serving) use the saved Z-v2 L0 harness: original GGUF, seeded X, gate
logits, history and nonzero recurrent state. Both arms pay QKV/conv, gates
and seam, recurrence, fused Z/B2 and output. Neither includes the projection
that produces gate logits. Control is the archived quad2c-VOPD plus Z retire,
not the full Q worker. The new path puts the precomputed 16-token triangular
and causal matrices in unused Z scratch, then emits raw FP32 for the same
Z epilogue. No historical MMQ changes.

Each wave owns 16 columns. Instead of eight scalar global stores per lane,
stage 16 × 16 floats at stride 20 and drain the prior chunk after the next
staging barrier, two vector stores per lane. Drain the ragged last chunk
separately. Five quartets per order, LD4160. Median paired savings (ms):

| WY writer vs quad2c | T4095 ABBA / BAAB | T2047 ABBA / BAAB |
|---|---:|---:|
| Scalar | 0.941 / 0.979 | 0.725 / 0.681 |
| Scalar with cache touches | −0.325 / −0.547 | 0.029 / 0.115 |
| Vector | **2.377 / 2.393** | **1.264 / 1.406** |
| Scalar in vector build | 0.778 / 0.978 | 0.684 / 0.688 |

Kept all samples, including a 400.96 ms vector outlier in T4095 BAAB;
these are not tail-latency guarantees. Both guards clean. Scalar and vector
WY agree bitwise on state, raw Y, padded FP16 B2 and output. H, gates and
history match control. Two full heads against FP64 at T4095 give relative
RMS 0.000423 state, 0.000512 raw and 0.000551 B2. Projection vs control
0.000509. **Not** equal to quad2c; needs its own arithmetic key, real-input
checks, greedy IDs and fresh task qualification before release. No PP inferred.

### Disentangling strict format from evidence loss (2026-12-12)

Rebuilt dev and holdout Track 3/4 prompts and verified their digests, matched
assistant events to the graded cases, and reproduced the original answer
checks. The one C7-only greedy archive success (196,730 prompt tokens) ended
normally on both workers, both with the budget wrap-up. Q returned a single
Markdown fence around a JSON object; **all four fields match C7 exactly**
after parsing its body. This is a real instruction-following miss, not a
missing fact or proof of a context-length limit. No judge or score changed.

As a diagnostic only, apply the same oracle to the interior of a single
whole-response JSON fence, without repairing any field or counting ungraded
turns. On holdout Track 3, C7 / Q used fences 17 / 18 times in 24, including
6 / 4 without wrap-up. Strict passes were 1 / 0. Both yielded 22 parseable
bodies. Correct file, symbol, value and evidence counts were respectively
22/22, 17/17, 22/22 and 9/16 (C7/Q). Complete correct bodies: 8 / 12,
7 common, 1 C7-only, 5 Q-only. Track 4: 0 / 0 strict, 4 / 4 complete bodies.
Dev Track 3: 0 / 1 either way; Track 4: 3 / 5 strict, 5 / 7 bodies. This
is not an alternate acceptance test. Do not strip Markdown in the worker,
change prompts or fit arithmetic to the held-out cases.

The separate 193K dev +3,487 return at seed 42 is **not** formatting:
Q points to the constructor (line 543) rather than the class declaration
(518, source `3aee725a:tools/strata_tokenizer.py`). Both have the correct
file, symbol, value, second pointer and identical tool payload. Q emitted
190 query tokens vs C7's 561 and 606 return tokens vs 164. The Q return
hit the reasoning wrap; C7's did not. The calls do not share identical
generated history. At seed 0 both passed. The same Q final answer and
byte-identical live and KV sections at both warm depths occur in the prior
`qk2-two-digit-archive-dev-v1/B` (not the same snapshot policy key).

The historical single-switch FP16 A vs two-digit B at 193K has identical
193,239 saved token IDs, but different state. Sampled Q4 K/V relative RMS
vs A is zero at QSA 0, 2.50/2.49% at QSA 1 and 27.26/30.57% at QSA 9.
Compared with C7, Q already differs by 7.71/7.82% at QSA 0, **before** its
first QK2 output. The FP16 arm also differs there. These are trajectory
differences, not errors relative to an oracle. Samples cover the first and
last 64 and every 97th starting at 128 of the 193,199 prompt-prefill rows.
Switching QK math changed the natural outcome on this task, but both older
arms scored 3/4 with different misses. A wholesale FP16 fallback or reverting
recent scheduling does not follow. Receipts under the campaign root:
`rc1-diag-{t2,sem2,kv1}/run.log`, scripts `rc1/{qd,qsem,qkv}.py`.

### Coding failure boundaries and attention precision (2026-12-12)

Priority now is explaining and stabilizing quality against C7, even at some
cost to PP. Keep C7 in service. No changes to the judge, locked suites,
production settings or release criteria.

The only Q-only live repair failure on holdout was at seed 42. The first
turn already diverged: both requested the target test, C7 also read a file.
At turn two Q requested **three** reads at once, outside the two-call limit.
The runner rejected the batch before any edit. No reasoning wrap. One of the
two reverse flips has the same three-read failure on C7. In the other C7
failed to match two edits; Q recovered after one miss. This is not a failure
of the tool executor to apply an otherwise correct patch.

All 48 Track 1 replies (8 dev and 16 holdout per arm) lack the required final
LF. Concatenating the logged SSE content exactly reproduces the graded texts;
the qualification frontend parser also preserves a supplied terminal LF in
192 replays (joined or split, with and without LF). No pre-parser IDs in those
receipts. Adding just one LF **offline** makes the unmodified strict parser
accept 8/7 dev and 12/8 holdout patches (C7/Q); no edits executed or answers
rescored. On holdout Q still has four incomplete/invalid hunks and four
header failures. Neither a shared framing miss nor identical scores imply
identical code quality. Receipts: `rc1-diag-{code1,sse1}/run.log`.

Verified equal **whole payload** SHA-256 (excluding header and trailer) for
historical QK2 B and Q warm sessions at both 64K and 193K, including draft,
`rc1-diag-hash1/run.log`. Do not infer individual kernel dispatch from a
startup flag or assume that both policies are interchangeable on every input.

With split-integer QK fixed, move each physical V scale to the FP32 softmax
weight P before rounding. Pack a second FP16 digit (residual × 2048) in
otherwise unused WMMA rows. Keep original Q4 codes until after the LDS
transpose. On 48 real operand rows from 32K/196K L0/5/9, **768/768** heads
improve vs global FP64 attention on the stored Q4 operands. Relative L2 error
in percent, median/p95/max: **0.005470/0.013413/0.020080 →
0.000552/0.001281/0.004128**. Control bytes match; signed scales, masking,
poison, permutation, retry and canary fixtures pass. On synthetic deep ranks
and inputs at T4095, 12-leg median L0/L9 goes **52.884/63.134 →
62.651/70.046 ms** on low-power gfx1103. Not live PP. Clean guard, C7
remained available. This narrows an arithmetic error, not proof it caused
any lost answer. Receipt: `rc1-qp2-result{,-guard}`, `rc1/qp*.py`.

### Where saved trajectories separate (2026-12-12)

All nine strict flips across dev and holdout had matching first-turn prompt,
cached and fresh counts. Both holdout losses began cold (731 and 196,730
fresh tokens). Six pairs had unequal cache counts; both arms failed all six.
The 731-token first turn diverged **before any row could use QK2**. The
mixed path changes more than attention. No support here for changing reuse.

In the separate FP16 vs two-digit dev ablation, compared every prefilled
Q4 cell and complete pooled group at 64K and 193K. QSA 0 equals throughout.
At QSA 1 the very first K, V and pooled differences occur at position
**32,000**, the row-depth activation point. K differs on all 161,199 rows
from there through the 193K prompt, V on 161,198. This is not a chunk edge.
Sample every 17th from that point, align the signs of both scale and codes
without changing their product. Only **0.992/1.108%** of K/V codes differ,
but these coordinates account for **99.06/98.58%** of squared differences.
K/V relative RMS is 2.854/2.940%; substituting only the new scales on the
old signed codes gives 0.294/0.385%. This last calculation is diagnostic,
not a proposed quantizer. It cannot separate pre-quantization perturbations
from threshold crossings without original FP32 values.

C7 and Q, in contrast, differ at position **zero**, already at QSA 0. On
every 41st row from 32,000 at 193K, combined K/V relative RMS vs C7 at QSA
0/1 is 7.699/9.387% (Q), 7.699/9.385% (FP16), 7.699/9.376% (one-byte QK)
and 7.689/9.374% (older `101`, stock attention and FP32 Dm). The two FP16
controls match on these samples. The `101` comparison is not single-switch.
Neither QK precision nor BF16 Dm alone explains the early C7 gap. Inspect
common native dense, recurrent and routed arithmetic before QSA 0. These
norms are not task scores. Receipts: `rc1-diag-{prefix1,step1,ladder2}/run.log`.

### Early-layer reconstruction and the missing carry (2026-12-12)

Found a real dispatch difference between the private carry experiment and
frozen Q (`b7c76aa2`, `a95c59de…`). `prefill.cpp::gr_unfused()` is always
true on q4_lite: compiled width 2048 vs default `ModelGeometry{}` width
2560. Q requires `!gr_unfused()` for `hc_bridge_policy`. The private
experiment checked the **explicit environment override**, not the geometry
fallback. Q still fuses the native FP16 HC read and the `fuse_f16` write,
but not the compact BF16 residual bridge or carry. `nm -uC` on the actual
`rc1/build/CMakeFiles/strata_prefill.dir/src/prefill/prefill.cpp.o` has the
ordinary D4 writer but no K1 or bridge consumers. The startup admission and
snapshot switch do not prove execution. Do not silently enable reduced
precision under that key or attribute the 723/727 result to BF16 carry.

Reconstructed the first three GDN + MoE blocks and the K/V path into QSA 0
from zero on the laptop CPU. Use GGUF metadata and ggml weight dequantization,
external Q8 Engram, FP64 reductions, gates, top-8, recurrence and projections,
RoPE and orthogonal Hadamard, then a separate physical Q4 rounding step.
This is a numerical reference on the quantized model, not an unquantized
model or a task oracle. No generated suffixes enter the calculation.

| Prefix from separately primed SAVEs | C7 / Q vs FP64 then Q4, relative L2 % | C7 / Q vs pre-Q4 FP64 % | Rows closer to rounded reference on Q |
|---|---:|---:|---:|
| 64K archive dev, first 64 rows | 7.684 / 3.962 | 9.121 / 8.759 | 61/64 |
| 32K performance, first 128 rows | 8.111 / 4.249 | 9.286 / 8.737 | 124/128 |

On the second input frozen Q's QSA 0 K/V match the pre-bridge interval
worker on all 256 inspected rows, not either compact HC worker. The private
bridge and carry have 4.093 and 4.022% error over the first 128 rows;
these are different builds, not a controlled single switch. Against rounded
reference, 21 C7 and **four Q** rows exceed 10% error. Forcing rank 9
instead of 8 on each token's closest first-three-layer boundary below a
0.015 logit margin (89 rows simultaneously) reduces squared distance by
70% or more for just **one** of those four Q rows; rank 10 for none.
Not sufficient to assign a cause to the other three. A forced route also
changes what later recurrent layers see. Do not infer the executed IDs from
an offline approximation. No reason here to restore C7's MMQ math.

Receipts: `rc1-diag-{attr1,cross1,force1}`, `rc1/{qref,gref,pref,qtest,qcross,qforce}.py`.
The approximate arms in `attr1` incorrectly model a bridge at L0; use its
unmodified FP64 reference and actual stored rows only.

### Route intervention, not just close logits (2026-12-12)

Reconstructed the **unbridged** policy. Keep FP64 accumulators; round the
HC down/inject input to FP16 then blockwise Q8 with half scales, HC up,
GDN, expert and K/V products to FP16 operands, PLE and router inputs to
BF16, and routed Down storage to BF16. This is a proxy, not the GPU:
it lacks device reductions, uses one operand rule across GDN projections,
and does not reproduce every tie or dequantization. Compare the same two
prefixes above. No fitting to output text or held-out tasks.

| Intervention | Relative L2 % to pre-Q4 FP64, archive / performance | Rows >10% after Q4 |
|---|---:|---:|
| Proxy | 1.662 / 1.612 | 3 / 5 |
| Only force proxy expert IDs into FP64, recompute weights | 1.654 / 1.603 | 3 / 5 |
| Only force FP64 expert IDs into proxy | **0.199 / 0.199** | **0 / 0** |
| FP16 router activation only | 1.858 / 1.612 | 4 / 5 |
| FP16 HC down/inject operands instead of Q8 activations | **0.803 / 1.016** | 1 / 3 |
| FP32 Dm only | 2.217 / 1.611 | 6 / 5 |

Against **actual** Q saves, the proxy and IDs-only intervention reproduce
six of seven >10% rows (within 5% of saved vectors), miss one and predict
two extra. This implicates discontinuous expert selection in large early
excursions. It does not show which routes were taken in a failed turn, or
that matching reference IDs would have changed the final grade. Do not
turn this into a rule to retain the incumbent expert or clamp scores.
`rc1-diag-solve1/{run.log,*.npz,second/}`, `rc1/qsolve.py`.

On separate captured T4095 inputs, ran the same 128×256 WMMA router tile
with BF16, FP16, or FP16 plus a second FP16 residual of X. The original
sorted logits reproduce all 12,285 captured ordered top-eight lists. For
L0/8/16, membership disagreements vs FP64 on the captured inputs fell from
**44/20/27 to 7/3/2 to 1/0/1**. Top-1 disagreements 12→0→0. Twelve-leg
median GEMM ms: 1.417/1.427/1.318 → 1.440/1.396/1.153 → 2.925/2.674/2.495.
Inputs and weights preconverted; excludes conversion, selection and dispatch.
`rc1-qr2-result{,-guard}`, clean on gfx1103 with C7 available. This separate
leaf explains why an accurate router alone is insufficient: its input may
already favor a different expert. Test HC and router precision together.

### Paying for upstream precision (2026-12-12)

Extend the early CPU screen to the first 192 positions of the 193K archive
**dev** prompt (overlaps the 64K archive; not independent). Proxy → FP16
HC down/inject → also FP16 router activation reduces pre-Q4 relative L2
from 1.253 → 1.157 → 0.319% and the number of differing top-eight sets
from 15 → 13 → 1 across 576 token-layer decisions. FP32 Dm on top gives
0.646%, also one change but at a different position. The proxy reproduces
only 3/8 actual Q outlier rows here. Its GDN alpha/beta uses FP16 operands,
not Q8. These are sensitivity tests, not predicted grades. `rc1-diag-hv1`.

Implemented the combined HC projection in a private HIP leaf using original
Q8_0 weights, expanding to half in bounded scratch and reusing FP16 normalized
rows without D4 requantization. On actual L0 attention HC inputs reconstructed
from saved IDs and GGUF embeddings, 128×256, 128×128 and 64×64 tiles give
identical output vectors. Including expansion and four inject rows, median
of twelve GPU events on 780M: T4095 **8.384 / 9.932 / 11.976 ms**, T2047
3.954 / 4.254 / 5.855, T731 1.521 / 1.660 / 1.447 and T129 0.813 / 0.595 /
0.757. For T4095 relative L2 vs FP64 on unrounded inputs is 0.00670% (down)
and 0.00732% (inject), vs 0.12310/0.06381% for CPU simulated Q8 activations.
No measured D4 time here, no summing to wall. Clean guard, C7 remained loaded.
`rc1-qh1-result{,-guard}`, `rc1/qh.{hip,py,sh}`.

### Putting narrow GDN gates back in the precision test (2026-12-12)

Corrected a material proxy mismatch: Q8_0 GDN alpha and beta are both
32-row projections. `dense_quant_wmma_handles` declines them. Simulating
Q8 activations here rather than FP16 changes the HC+router result on the
same 192 archive rows from **0.319% to 1.654%** pre-Q4 relative L2.
The baseline now gives 2.139%, 0.202% fixing reference expert sets, 1.569%
changing only router input, 1.708% only inject and 1.842% only down. With
FP16 routing, changing inject alone gives 1.460% and down alone 1.656%.
No single HC subset isolated a reliable winner. `rc1-diag-hv2`.

Built two private q4_lite workers with distinct snapshot keys: HR
`9e7661a2…` (FP16 HC down/inject and router) and HRA `5192e4f5…` (also
GDN alpha/beta). Both keep Q8 weights and FP32 residuals and use the dead
gate allocation for converted weights. Both passed 8,551 snapshot, 972
validation and 214 file checks. Linked HR's actual HIP object to the two
previous tests; all seven cases twice matched their output bytes and left
canaries intact. With HRA, linked that worker object directly into the
reconstruction. All 42 HC, 18 routing and 18 alpha/beta calls passed the
FP64-on-FP16-operand check (relative L2 below 0.015%) and buffer sentinels.

First 192 tokens each, 576 token-layer decisions per input. The first two
are separate public teacher inputs, not constructed from task failures.
Each cell gives relative L2 % **before** Q4, then differing expert sets vs
FP64. Outside the linked operators this is still the CPU proxy, not a
worker run. The shared scalar gate stays BF16 in this comparison.

| Input | Mixed proxy | AB only | HR | HRA |
|---|---:|---:|---:|---:|
| C++ | 1.198 / 17 | 1.305 / 20 | **0.964 / 9** | 1.044 / 13 |
| Prose | 1.570 / 14 | 1.337 / 10 | 0.974 / 6 | **0.655 / 1** |
| Dev archive | 2.139 / 31 | 1.797 / 24 | 1.653 / 16 | **0.718 / 2** |

HRA reduces >10% post-Q4 row errors from 30 to 7, but adding AB to HR
**regresses C++** (three to four). Compare beyond the first attention layer
before deciding. No inference yet about lost grades, wall time or lifecycle.
C7 stayed up, both GPU guards empty. Receipts: `rc1-qstable-build/{v1/,}COMPLETE`,
`rc1-{qlink2,qabc1}-result{,-guard}`, `rc1/{qstable,qabc,qabcguard}.py`.

### Does routing still matter after all 40 blocks? (2026-12-12)

Extended the hybrid oracle to the full trunk and all 248,320 logits. First
64 positions each, fixed inputs, zero history. Use FP64 accumulation on
ggml-dequantized weights, causal attention over all visible physical Q4
cells, and a common FP64 output mixer and head. At this depth every cell
fits, so this does **not** test sparse selection or QK2. Q is the operand
proxy above; HRA changes only the three projections via its linked GPU
object. Fixed runs Q with the reference's eight expert IDs at every token
and layer but recomputes probabilities on its own inputs. This deliberately
unavailable oracle isolates the feedback loop; it is not a proposed policy.

| Input | Mean KL(reference‖arm), Q / HRA / fixed | Top-1 changes /64 | Next-input NLL, ref / Q / HRA / fixed |
|---|---:|---:|---:|
| Archive dev | .06366 / .04941 / .00070 | 10 / 6 / 1 | 10.488 / 10.545 / 10.539 / 10.485 |
| Public C++ | .02888 / .03604 / .00026 | 1 / 2 / 0 | 1.807 / 1.787 / 1.754 / 1.801 |
| Public prose | .01530 / .01039 / .00025 | 5 / 4 / 0 | 3.593 / 3.602 / 3.563 / 3.592 |

Fixing membership reduces mean KL by over 98% on **each** tape. HRA helps
much less and regresses C++ KL although observed next-input NLL improves.
Across 2,560 expert sets per input, Q→HRA changes the number differing from
reference from 759→608, 1,184→1,188 and 804→698. Thus early-layer fidelity
is not enough. This is not a pass rate or a claim that C7 is the reference.

Cross-check: first 64 QSA 0 rows match the prior 192-row calculation for
ref, Q and HRA. On actual C7/Q archive SAVEs the reference's Q4 K/V are
closer to Q than C7 at **all ten** layers. The proxy isn't a clone: its
relative distance from Q is 4.80% at the first and 10.56% at the last.
Guard clean, C7 available; `rc1-qdepth1-result{,-guard}`, `rc1-diag-anchor1`,
`rc1/{qdepth,qanchor}.py`. No generated answer was used as an oracle.

### Which saved history moves the next distribution? (2026-12-12)

Used real `matrix/states-A` C7 and `rc1-fresh4-result` Q SAVEs. Checked all
32,976 or 195,880 prefix IDs against each other and the corresponding longer
`c7-qprep-c7-parity-v4-result/C7` session. On CPU only, continued the same
first three appended IDs from those states with common FP64 arithmetic over
the GGUF model, including all 40 blocks and the head. Prefix lengths are
multiples of four: select old blocks by positive indexer dot sum, in order
of descending score then ascending block, include all 1/2/3 causal new
cells and truncate to 2,051. Use stored Q4 K/V and pooled keys, RoPE at
actual positions, saved per-channel PLE and GDN convolution histories and
per-head recurrent matrices. No transplant into a running worker, snapshot
rewrite, task run or production kernel change. Each row changes only the
named component of the computational input unless marked all-Q.

| State read by common continuation | Mean KL(C7‖arm) 32K / 196K | Changed expert sets /120 at 32K / 196K |
|---|---:|---:|
| All Q | .19875 / .29145 | 72 / 79 |
| GDN only | .13385 / .29566 | 70 / 82 |
| Recurrent matrices only | .07579 / .22823 | 62 / 72 |
| Convolution history only | .06173 / .05982 | 48 / 39 |
| QSA pooled index only | .02504 / .06653 | 33 / 38 |
| QSA K/V only | .13128 / .20506 | 73 / 75 |
| PLE history only | .00060 / .01547 | 1 / 18 |
| All Q; force C7 continuation expert IDs | .20385 / .12182 | 0 / 0 |
| All Q; force C7 continuation cell IDs | .24386 / .22468 | 74 / 74 |
| All Q; force both | .21021 / .11757 | 0 / 0 |

Fixing **future** decisions cannot undo different histories. At 196K
GDN layers 8–15 alone give .18239, vs .03934 for 32–39. At 32K the first
two QSA layers alone give .23348. These nonlinear interventions cannot be
summed or turned into a general layer ranking. The second top-1 changes at
both depths, the first and third match. Next-input NLL moves **oppositely**
(8.932→9.288 and 9.851→9.570). The common continuation isn't the worker:
at 196K its three newly computed C7 K/V rows differ from actual C7 by
9.79% at QSA 0 and 14.79% at QSA 9. No evidence that C7 is the more
accurate state, or that a selector rollback repairs either task. Receipts:
`rc1-diag-long{1,2}`, `rc1/qstate{,2}.py`.

### First-layer recurrent state and the last input (2026-12-12)

Do **not** estimate the saved recurrence from a short suffix. Starting
at zero for the last 1,024 inputs versus 512 changes the reference state
by 28.06/22.41% at 32K/196K. The slowest head's product of decay factors
is .9983/.9976 over 1,024 inputs. Instead, project each distinct embedding
once for block zero (no earlier history), reconstruct every four-tap window
and run all 32 recurrent heads from zero for all 32,976 and 195,880 inputs.
Compare the full 524,288 state values to FP64 on dequantized weights.

| State | Relative L2 % at 32K / 196K |
|---|---:|
| Actual C7 | 2.131 / 2.067 |
| Actual Q | .597 / .495 |
| All-batched Q proxy | .091 / .082 |
| Proxy + linked FP16 alpha/beta | .051 / .047 |
| Proxy + linked FP16 HC and alpha/beta | .029 / .027 |

The proxy's last row is not how GEN ends. `generate.cpp` leaves the last
prompt token for the first verification window. The final raw QKV history
row in C7 and Q is **byte-identical**, unlike the preceding two. Relative
errors of those three rows vs FP64: C7 1.594/1.236/1.446%, Q .047/.048/1.446%.
Substituting **only** the observed last QKV row into the last convolution
before updating the proxy reduces squared discrepancy vs actual Q state by
**95.79/94.85%**. The all-batched HC+AB benefit shrinks to .606→.596%
and .500→.490% vs reference with that same last row. This isolates a shared
numerical boundary, not a Q-only bug or a reason to change W2. Keep the
last-token contract in tests. No task or speed claim. Guards clean, C7
stayed up. Receipts: `rc1-{qgates1,qscan1,qseam1}-result{,-guard}`,
`rc1/{qgates,qscan,qseam}.py` and `rc1/qscan.cpp`.

### Stabilization candidate and remaining evidence (2026-12-12)

Private HR and HRA have **not** been run as generation workers. HRA is the
next experiment, not a selection based on holdout. The private overlay
`hra.patch`, HIP tests, cross-checks, CPU interventions and source hashes are
in `rc1-qstable-artifact-v1.tar.gz`, SHA-256
`7c62b35e22104c293c4ef94b9494ef91ae717f1422198051474e56bf8b7f1010`,
under `agentops-k123-qual-20261210` on both hosts. Verified identical archive
hashes and `git apply --check` against the frozen Q source. It depends on
campaign-local inputs and the ROCm SDK; no weights or snapshots in the kit.

The evidence supports expert changes as an amplifier, not a demonstrated
cause of a specific lost answer. Distinguish tool limits, format and wrong
evidence. Do not rank policies by distance from C7. A real decision needs a
separate fresh root, matched worker runs and high-effort dev outcomes before
freezing any replacement for independent qualification. No production switch.
At the availability checkpoint C7 was still loaded; the second worker would
need 15,518,928,896 registered bytes plus 3 GiB reserve and its own arena.
Do not lower the reserve. A separate service window was subsequently authorized above.

### Independent panel: wire preflight failure (2026-12-12)

The 12:47–15:14 UTC+3 run on `phoenix-nxm` survived the **controller**
reboot. The original lease stayed with the same laptop service. Both HTTP
arms finished all 64 attempts. The **comparison command failed** before
writing a paired receipt. The guard records command exit 1 twice (including
final check). Keep this run diagnostic only, never replace its guard with
a passing health probe. C7 returned and a separate HIP probe passed.

The private fit check called `openai_to_messages` on an in-memory dict.
The AgentOps HTTP client sends `strict.dumps(payload).encode()` with sorted
keys. In the deployed Qwen4 template the order of properties in nested tool
schemas affects tokenization. Reconstructed both inputs from the sealed bank
with the deployed tokenizer, original model settings, `high`, actual limits
and both seeds. The in-memory version reproduced every fit digest. The
wire version reproduced all **128** root request hashes and reported prompt
counts: **+7** tokens on all 48 tool roots, **0** on all 80 other roots.
This was not truncation or a difference between the engines. Never hard-code
that offset. Compare the rendered wire body, not the pre-serialization dict.

With the original answer checks, `score.compare` on the intact receipts gave
**47 → 47/64**, 42 common successes (mean TTCC **97.17 → 70.81 s**), five
losses and five gains. Greedy 23 → 24/32, sampled 24 → 23/32. Raw diffs
0 → 0/8, tool repair 17 → 19/24, archive 16 → 15/16, structured 14 → 13/16.
Length/turn-limit failures 1/2 → 0/4, no deadline or total-budget failures.
32 families, paired bootstrap 95% interval −7.81 to +6.25 pp. Do not infer
population noninferiority. A clean repeat of this schedule is **not** 32
additional families. No change to model, tasks, seeds, profile or grader.

Receipts: `agentops-k123-qual-20261210/rc1-format-failure/SEALED`,
`rc1-wire-proof.XfuxTB/{COMPLETE,retest.sha256}`. The new wrapper differs
from `rc1/quality.py` only in the post-run comparison invocation. It verifies
both prompt renderings, request identity, event and result hashes, arm, run,
profile, complete schedule and actual context before comparing the two arms.

### Swift first-shard A/B: decision and controls (2026-12-12)

Stopped the original-only repeat at operator request. It had 44 recorded
C7 attempts and no Q arm. `rc1-independent-result-guard` recorded exit −2
at the command and final check. No score, reuse or merging. The isolated
worker exited, C7 was loaded on 8080 again, and the fresh HIP probe in
`rc1-swprep.LmG4Fc/guard` passed.

**A** = original UD-IQ3_S, **B** = Swift first shard, SHA-256
`678b8bfb6777dba3b942489403a772b7c74922f6959587727a32d71060ea54c8` on
Phoenix, 18,288,934,880 bytes. Both use `b7c76aa2` Q, `a95c59de…`, the
same 262,144-row PLE cache, Q8 Engram, mapped experts, physical 200K Q4_0,
W2, low-power, frontend, tokenizer, `xhigh`, caps and seeds. Use separate
slots and worker processes. Check both boot args and actual file mapping.
Do not point the original expert index at the new file: e.g. block 0 gate
starts at byte 359,859,296 in A but 915,812,832 in B. Regenerated the
Swift index and dense pack from its first shard only (901 tensors; all
80 conversions exact); `dense.bin` differs. All five exported tokenizer
files including the template match. The private split-name directory uses
links so the native loader can consume the existing companion unchanged.
No edits to the live pack, weights, other shards or existing slots.

**Readout fixed before scoring.** Dev first (28 pairs, B then A), then
separate held-out evidence (fixed holdout and independent, A then B).
Use strict graded passes, not reasoning length or a relaxed JSON check.
TTCR is the runner's `ttcc_ms` including tools and grading. Compare mean
and median on the same solved pairs, time charging each failure its
locked deadline separately, and total completion tokens. Report new wins
and losses by track and depth. For a switch require more correct results
and lower mean common-success TTCR on the held-out evidence; examine each
suite and failure costs, not just totals. A tie, saving tokens by failing,
or a material loss on long context/tools does not qualify. Check against
the deployed C7 control too. Keep diagnostics and unfinished series out of
the decision. The independent panel was already used to compare arithmetic;
it is not a new random sample. Do not fit settings to its answers.

### Swift effort switch (2026-12-12)

Before the operator changed effort, Swift passed the isolated text, vision,
text-after-vision, tool and follow-up smoke. Stopped the `high` run with
two recorded Swift dev attempts, no control, exit −2. C7 came back and a
fresh HIP health probe passed. Do not mix those attempts into `xhigh`.

The API already supported an explicit `xhigh`; config validation did not.
Allow it in the server defaults and require matching AgentOps profiles.
The inherited profile limits remain fixed for this screen, not proof
that `xhigh` fits. `weights-xhigh-v1.json` is separate from the C7 `high`
profile. On the laptop 15 effort tests, ten budget tests and all 28 CPU
self-checks passed. The private 32-family preflight used the sorted wire
request and asserted the literal `xhigh` instruction in every rendered
prompt. The longest root was 196,812 tokens. Prefix text, tasks, seeds and
oracles stayed unchanged. Receipts: `rc1-xprep.ncBZHZ`, `rc1-xbench`,
`rc1-xbank` on Phoenix. No deployment decision yet.

### Swift xhigh dev screen (2026-12-12)

Phoenix `gfx1103`, matched Q worker and `weights-xhigh-v1` settings above,
28/28 pairs, Swift then original. Seven tasks × four seeds, no infrastructure
failures. The service returned to loaded C7 between series. Guard `[]`.

| Dev measure | Original | Swift |
| --- | ---: | ---: |
| Passes (diff / tools / retrieval / structured) | 0 / 7 / 0 / 3 | 0 / 5 / 0 / 4 |
| Greedy / sampled passes | 3 / 7 | 2 / 7 |
| Total completed tokens | 64,310 | 56,558 |
| Tokens on eight common passes | 10,645 | 13,346 |
| Common TTCR mean / median (s) | 35.57 / 27.91 | 44.63 / 30.36 |
| Mean with every failure charged its deadline (s) | 360.98 | 373.88 |

**Swift lost two tool results and gained one structured result.** It
saved 12,699 tokens on diff tasks, but both arms returned eight invalid
diffs. Net savings on the whole panel were only 7,752 tokens. The median
paired change on common passes was **+2.31 s**. No generation-length,
total-token or deadline miss. One Swift tool case exhausted six turns.
The original hit 10,190/12,288 tokens on diff and 1,904/2,048 on retrieval;
three turns on each track showed the wrap-up text. Swift showed it on all
four retrieval attempts. Keep these limits for the matched screen, not as
evidence of unconstrained quality. Do not tune against the held-out answers.

Neither switch criterion passed on dev. The historical C7 `high` dev
control scored 11/28, so Swift's 9/28 also misses the separate deployment
floor. The latter is not a matched-effort comparison. Keep C7 selected.
The independent and fixed holdout panels are separate from dev.

Receipts: `rc1-x-dev-v1-result{,-guard}`. The offline scorer now reports
`common_success_ttcc_ms` for both arms on identical solved pairs. Replayed
these receipts separately in `rc1-ttcr.ZeSVch`: all prior score fields
unchanged, 11 budget tests passed. No change to the locked runner or scorer
used during this A/B.

### Swift xhigh independent screen (2026-12-12)

**Do not switch to Swift.** The independent panel shows a material loss
on tools. Both workers ran `b7c76aa2` with `xhigh` and `weights-xhigh-v1`.
Original first, Swift second, 32 families × greedy and sampled seed 42.
All 64 paired cases completed grading, with no infrastructure failures.
The paired, track-stratified family bootstrap interval for the pass-rate
change was −26.56 to −4.69 percentage points. This describes this panel,
not all workloads. These families had already been used for arithmetic
checks; neither arm was tuned against them.

| Independent | Original | Swift |
| --- | ---: | ---: |
| Passes | 40/64 | 30/64 |
| Greedy / sampled | 21 / 19 | 14 / 16 |
| Diff / tools / retrieval / structured | 0 / 14 / 14 / 12 | 0 / 4 / 15 / 11 |
| 196K+ | 4/4 | 3/4 |
| TTCR on 24 common passes: mean / median (s) | 94.78 / 43.17 | 84.07 / 47.21 |
| Mean charging misses their deadline (s) | 207.43 | 225.21 |
| Completion tokens on common successes | 26,323 | 25,460 |
| Completed-turn tokens on all cases | 98,654 | ≥100,258 |

Swift gained six passes and lost 16. The median paired time change was
−1.53 s. On the 13 common retrieval passes the mean improved from 137.42
to 113.56 s, but only two tool cases passed on **both** arms. One Swift
tool case timed out in flight, so its full token charge is unknown.

Of 24 tool trials, 4 → 13 exhausted the six-turn allowance. None of those
had a successful target test after an edit at termination. This is not
just a turn limit: **all 13 Swift turn-limit misses** had at least three
more requested calls than schema-valid calls (ten had three, three had
four). The runner rejects batches above two calls before its last-turn
check. At most two calls can be unvalidated because of the last turn;
each of these 13 therefore already had an invalid call. Only two of four
original turn-limit misses meet this sufficient condition. `runner.run_case`
requires all calls to be valid even after recovery. Extending the same
transcripts with extra turns could not turn these 13 into passes.
No relaxed scoring, task-specific prompts or model changes.

Receipt `rc1-x-independent-v1-result{,-guard}`, `wire.json` matches the
sealed fit, guard `[]`. C7 returned loaded after the series. The fixed
holdout is a separate check, not a way to average away this tool loss.

### Swift retired; original quality track resumed (2026-12-12)

Stopped the isolated `xhigh` holdout at operator request, 21:04 UTC+3.
42 original attempts, no Swift arm. **No comparison** from this series.
`rc1-x-holdout-v1-result-guard` recorded command exit −2 at both checks;
no COMPLETE. The isolated listener closed. `rc1-back-q.1vdkx7` verified
the live C7 ELF `b6f8a4b7…`, Qwen4 loaded, 200K context, vision, loopback
8080 and a fresh guarded HIP probe (65,536 results on gfx1103). Removed
both SHA-verified copies of the Swift first shard on Phoenix, its private
first-shard link and generated dense weights. No change to source weights,
other shards, C7 files or slots. Retain the completed measurements only.

For the original model, the fixed `high` [dev and holdout](#morning-checkpoint-frozen-q-on-the-fixed-suites)
are complete. The [47/64 tie](#independent-panel-wire-preflight-failure-2026-12-12)
is diagnostic, not release evidence. The 196K miss is strict formatting;
the separate 193K return is a wrong evidence line. Neither is explained by
Swift. Keep them distinct from the numerical routing counterfactuals.

### HRA on independent roots and fused injection (2026-12-12)

Original model only, Phoenix low-power, `gfx1103`, W2. HRA `5192e4f5…`
now ran as a full worker, with its own arithmetic key and freshly built
32,976 and 195,880 roots. The first chunk was 4,096. Untraced workers
alternated the two 32K primers twice; each restored the deep root before
both 4,096-token appends. PP is total fresh tokens over total prefill time.

| HRA | Per-worker prefill ms, chronological | PP | First differing greedy index vs Q |
| --- | --- | ---: | --- |
| 32K primer | 5803.0, 7010.6 | 639.32 | 0 of 32 |
| 32K alternate | 5848.6, 5928.6 | 695.58 | 0 of 32 |
| 196K first | 6013.7, 6172.7, 6329.7, 6334.2 | 659.31 | none of 16 |
| 196K repeat | 6041.2, 6102.7, 6332.4, 6262.3 | 662.28 | none of 16 |

Same-policy IDs, admissions, finish and W2 agree across repeats (15/15
on the primers, 7/7 deep). Historical untraced Q `rc1-fresh4-result` on
the same tapes: 719.98/725.38 deep. Not interleaved. **No HRA deep leg
reaches 700.** Keep all legs, including 7010.6. Deep first-leg worker
read counters increased by ~0.85 MB after the matching primer and ~124 MB
after the alternate. The last matching primer also had a slow deep leg;
do not attribute the full gap to reads. No quality inference from IDs.
`rc1-hra1-result{,-guard}`, `rc1-back-q.sGs49w` (loaded C7 after test).

The original HRA down kernel makes a separate 8192-wide pass for just
four inject coefficients. In a new 128×256 down tile each of eight waves
also handles one nonoverlapping 16-token inject slice. It reuses normalized
rows from LDS and stages four extra weight rows. Same FP16 K16 order,
FP32 result. Only the first 16 threads load the extra weights in version 1;
version 2 loads redundant copies. Median of 16 GPU samples in a rotating
forward/reverse schedule, including weight expansion, actual L0 inputs:

| T | HRA separate ms | Fused 1 | Fused 2 | BK64 separate |
| ---: | ---: | ---: | ---: | ---: |
| 4095 | 7.974 | 5.037 | 5.255 | 5.962 |
| 2047 | 4.034 | 3.068 | 3.052 | 2.817 |
| 731 | 1.547 | 1.217 | 1.214 | 1.679 |
| 129 | 0.843 | 0.706 | 0.724 | 0.748 |

Down and injection output bytes match each other and the historical
`rc1-qh1-result` on all four shapes. The 260-float guard after the output
stayed intact. `rc1-hci-v1-result{,-guard}`, C7 resident. Both GPU guards
clean. Fused 1 is a speed candidate for the **same** arithmetic. This is
not a worker measurement. Check dev quality before spending the window
on a full independent panel.

### Watchdog fired after the worker resumed (2026-12-12)

**Discard the entire HRA dev v1 comparison.** On original Qwen4, `high`,
`5192e4f5…`, 28 attempts include a worker abort. No model loss or win
can be assigned to that interrupted request. `rc1-hra-dev-v1-result`,
`stack/worker.log` lines 554–574 and `stack/server.log` lines 1095–1107.
Guard exit 1 at both checks, no COMPLETE. C7 returned loaded
(`rc1-back-q.tuL9G8`), no new kernel events; a separate guarded HIP
probe passed on gfx1103 (`rc1-hrawatchprobe1-result`, 65,536 results).

The 163-token prefill took 482 ms GPU / 486 ms wall. **Saving the native
turn checkpoint**, not the prompt kernel, took 71,170.88 ms (66,214,584
bytes reported; other saves at most 90.77 ms). The reason for that delay
is unknown. Neither diagnostic sample showed threads in disk wait.
The stall report started with the last verify at 33,467. Between its two
samples the checkpoint completed and verification reached position 251
on the new turn. Even so, the watchdog released the GPU waits (17 ms to
finish) and aborted the worker. Restarting it is not a successful retry.

Label the checkpoint and beat on completion and request exit. Recheck
busy, heartbeat and the blocking allowance after collecting diagnostics,
before releasing waits. Do not extend the timeout, treat partial layer
progress as a completed step, or disable recovery for a real stall.

### Route intervention inside the actual worker (2026-12-12)

`rc1-qrreal1-result{,-guard}`, `GPU`, `COMPLETE`, `TEACHER`, clean guard,
`rc1-back-q.2TSABv` live C7. Original weights, gfx1103. Run a cold 4,096
prompt (4,095 batched rows) for each worker and each input. In the first
64 positions of all 40 blocks, count rows with a different set of eight
experts from the [FP64 reconstruction](#does-routing-still-matter-after-all-40-blocks-2026-12-12)
with Q4 K/V. For the intervention, restrict HRA to the reference members
**after** all-256 softmax. HRA still ranks and weights those experts.
With no restriction the overlay exactly reproduces HRA's dumped routes,
weights and residuals over the whole batch and the single generated ID.

Read the actual BF16 residual dump through a **common offline FP64 head**
(248,320 logits). First 64 rows: set mismatches /2,560, mean KL(ref‖arm),
top-1 differences /64. Rounding just the reference dump to BF16 costs
≤.000002 KL and no top-1 changes at displayed precision.

| Input | C7 | Q | HRA | HRA + reference membership |
| --- | ---: | ---: | ---: | ---: |
| Dev archive | 983 / .087974 / 10 | 663 / .049627 / 8 | 551 / .043586 / 9 | 0 / .000614 / 2 |
| C++ | 1190 / .008864 / 1 | 1288 / .045951 / 2 | 1083 / .016994 / 1 | 0 / .000183 / 0 |
| Prose | 1019 / .014903 / 6 | 760 / .012047 / 3 | 712 / .009662 / 4 | 0 / .000221 / 1 |

HRA reduces set errors and KL vs Q on all three. Unlike the proxy, real
C++ improves vs Q but **still trails C7** on KL. Top-1 changes total
17/13/14/3. Reference membership is an unavailable oracle, not a dispatch.

For a different question, take one fixed random position per eight rows
in 503 disjoint groups starting at position 64 (seed 20261212). Predict
the actual next input token using the same offline head. Mean NLL in nats
(lower is better) / number of correct top-1 predictions:

| Input | C7 | Q | HRA |
| --- | ---: | ---: | ---: |
| Dev archive | 2.84266 / 288 | 2.87923 / 279 | 2.92291 / 277 |
| C++ | .99200 / 386 | .98157 / 385 | .98313 / 384 |
| Prose | 1.64136 / 301 | 1.64833 / 298 | 1.63553 / 298 |

The archive regresses on this readout despite better agreement on its
initial rows. Neither measure is a task score, a 196K continuation, nor
evidence that an arbitrary reference membership would improve generation.

### Watchdog decision test (2026-12-12)

`rc1-watch1-result`: rebuilt the serve translation unit and relinked the
original HIP libraries for Q and HRA on Phoenix (`4ef9ee7b…`, `2f0022ca…`).
The host harness compiled both decision blocks with the actual progress
header, injecting events from a stub report and counting releases instead
of aborting. Eight cases per version: no change, tick only and stage only
still release once and stop; an existing allowance skips both report and
release. A beat, idle, new allowance or idle→beat→busy **during** the report
now continue with zero releases (all four previously stopped). Not a
reproduction of the 71 s transfer or evidence for its cause.

### Fused HRA with joint K32 on restored roots (2026-12-12)

A = HRA `5192e4f5…`. B = `77f1f7ed…` with the watchdog recheck, fused
HC injection (first 16 threads load the four extra rows), and joint K32
radius for **both** sample and scan on mapped interval panels (≥16 queries,
≥8192 blocks). Use split IU8 dots, not H13. Bound the error of the sum of
four ReLUs by the largest subset-sum error. Pad both maxima for separate
rounded dots using the sum of individual norms, even on cancellation.
Reject nonzero half-subnormal scales by raw bits; do not rely on equal
half flush modes. Both workers use the same HRA policy key. This screen
does not measure how much each change contributes in isolation.

Low-power 780M, original model, untraced, ABBA then BAAB, RESTORE before
each 195,880 + 4,096 visit. Use the same HRA prefix for both, original
32K primer on outer legs, shifted on inner. PP from mean prefill ms:

| Primer | A first / repeat | B first / repeat |
| --- | ---: | ---: |
| Original | 678.35 / 673.61 | 714.47 / 710.45 |
| Shifted | 653.84 / 662.26 | **699.59** / 710.72 |
| Pooled | 665.87 / 667.88 | 706.95 / 710.58 |

B shifted first 5831.4 / 5878.3 ms (702.40 / 696.80 PP); both read
~124 MB vs <1 MB after original. No major faults or increase in worker
swap on these first visits. The shifted mean misses 700. All 32 primer
and 16 deep greedy IDs match within HRA, W2 15/15 and 7/7. Whole SAVE
hashes agree at depth and for six 32K extensions including ragged tails.

**Not a clean timing receipt.** `rc1-hraf1-result{,-guard}` retained all
eight workers, min free 2425 MiB. The following untimed diagnostic expected
the second route dump's offset to reset on RESTORE. It actually counts
rows already dumped: `(0,4095,4095,0)`. Command exit 1 twice, no COMPLETE.
After a fresh 65,536-word HIP probe, `rc1-causal1-result/{ORIGINAL,COMPLETE}`
binds those unchanged files and a **separate** clean causal check, not a
replacement timing. The original HRA captures reproduced byte for byte.
Across two different suffixes, HRA and B matched on all 4,095 rows of
ordered cell lists in 10 layers, routed IDs and weight dumps in 40 layers,
BF16 final residual dumps and generation. Cells strictly increase and
never pass the query. Within each worker the common first 2,049 rows
match despite changed later inputs; the suffix residuals differ. C7 loaded
again (`rc1-back-q.l0z6rl`). No task score or cutover from this check.

### Two verifier stalls in HRA dev (2026-12-12)

**No grade.** `rc1-hra-dev-v2-result` on `77f1f7ed…` attempted all 28
original-model `high` dev cases. Two transport errors, one on the diff
track and one on the 32K archive, invalidate the series. No `COMPLETE`.
The server restarted the engine twice. Do not join surviving rows to v1
or count a worker abort as a wrong answer. Unlike v1, the new watchdog
saw **no** heartbeat during either two-second report. Both reports show
W2 waiting at positions 754 and 33,139 with no pool work; neither release
finished within five seconds. The latter followed a 10.76 s checkpoint.
This is not evidence that the earlier stale-report fix failed or that the
prefill arithmetic caused either stall.

For PID 3490452 only, 1,120 one-second `/proc` samples, max gap 1.005 s,
no host suspend. In the 10 s bin ending 60 s before the first stall report,
worker swap rose 2→238 MiB, with 116 new major faults. System-wide direct
scan / kswapd scan increased by 195,048 / 470,826 pages. In the next 60 s
the main thread sampled runnable 60/60 times, with just one new process
major fault. The worker's subsequent 70,647 faults are **after** the report,
not its precursor. No equivalent sampler on the replacement PID; its stall
report shows **0 MiB swap**. Swap alone cannot account for both. The
14,800 MiB of registered GGUF roles are file-backed; `MemAvailable` of
~16 GiB at either report is not that much uncommitted room. There was no
process-local KFD event capture on these runs. Check that directly rather
than raising the watchdog limit or changing the system swap policy.

Guard: command exit 1 twice (including final check), no fresh kernel
records. Verified restored C7 on loopback (`rc1-back-q.TuBqet`), fresh
HIP 65,536-word probe passed (`rc1-hrawatchprobe2-result/COMPLETE`,
`rc1-diag-wdiag1/run.log`). No deployment.

### Mapped role queue suspensions on a 193K cold prefix (2026-12-12)

**Measured suspension, not a reconstruction of the earlier watchdog exits.**
`rc1-qar1-result`, low-power gfx1103. A private process-local listener
captured KFD SMI evictions, restore retries and completions in BOOTTIME.
Clip the union of nested suspension intervals to the first and last
one-second memory sample of each cold GEN (193,200 identical input IDs,
`max_new=1`, no SAVE in the sampled interval). Check against the independent
per-PID `evicted_ms` counter. Both primes admitted all 40 direct layers
with 3 GiB registration reserve. Q then C7, not a randomized timing pair.

| Worker | Sampled s | SVM / USERPTR evictions | Retries | Suspended s / longest s | Sysfs delta s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q | 268.4 | 2 / 3 | 8 | .731 / .527 | .737 |
| C7 | 455.8 | 22 / 10 | 167 | 37.189 / 12.698 | 37.270 |

Both streams balanced. The 12.698 s interval plus its ~2 s lead had no
increase in worker swap, worker major faults or system swap-out. System
direct / kswapd scans rose 373,054 / 651,800 pages and successful page
migrations rose 12,441. No attribution of individual pages. `VmSwap=0`
is not a useful exclusion test. Q's subsequent 128 s HTTP sample had
no suspensions or sysfs increase. Do not rank arithmetic by these times.

**No quality comparison from this run.** C7's fresh HTTP worker had
17,988,657,152 B available at registration; after the unchanged 3 GiB
reserve this left 14,767,431,680 B for a 15,518,928,896 B mapping. C7
fell back to CPU/VRAM and correctly refused the mapped prefix as another
configuration on the first RESTORE (HTTP 400). Guard: command exit 1
including final check, no kernel records, no COMPLETE. C7 loopback loaded
again (`rc1-back-q.GBBHZ7`), but that worker also reported `page_budget`
fallback. Check actual dispatch, not just ELF, argv and `/health`.
Raw histogram: `rc1-diag-sm2/run.log`.

### Listening during direct-role serve (2026-12-12)

The built-in Linux HIP KFD listener started only on the expert arena
path. Start it on successful direct GGUF role registration in serve too,
using the already checked device properties. Both stall samples show any
open suspension and process totals. The regular request note counts
since the last note (including startup before the first). No change to
watchdog deadlines, the blocking stream sync, or the GPU guard. The
existing host flag waits use their existing KFD accounting when listening.

`rc1-qarprobe1-result`: fresh 65,536-word HIP check passed. Recompiled
`generate.cpp` against Q and private HRA on gfx1103; tracker tests and
eight watchdog decisions for both old and new code passed. Linked the
same fused HRA device libraries with the new host object. In a separate
clean guard (`rc1-watchk1-result`, `rc1-wkcheck1-result`), Q `33759e3b…`
and fused HRA `81b609b3…` each subscribed once, used all 40 direct layers
and matched their own previous **32/32** greedy IDs, W2 **15/15**, from
32,976 + 4,096. First notes reported 23 and 33 evictions, respectively.
These are not steady-state timing samples.

A development-only smaller footprint keeps the registered roles, reduces
`--expert-cache` 256→16 (287→17 actual profile slots, .41→.02 GiB),
keeps one RAM park slot besides the GPU tail instead of four and raises
park headroom from 512 to 1,536 MiB above the registered-file allowance.
Image placement **changes the SAVE key**. Rebuilt 32,976 from zero with
the same 4,096 first GEN. Byte-identical payload excluding header and
trailer vs HRA at 32,976 and vs ordinary fused HRA after RESTORE +4,096;
32/32 IDs and 15/15 W2 again. KFD evictions still occurred. No vision,
multi-session or near-cap equivalence claim. C7 loaded again, still on
CPU/VRAM fallback (`rc1-back-q.Fzx5bS`, 17,462 MiB available at admission
vs 17,872 MiB required). No system, service or production config change.

### Pareto choice and short 64K check (2026-12-12)

**Choose frozen Q `b7c76aa2`, not HRA.** Only Q has both paired task
coverage and reproducible high throughput. Versus C7, strict `high` dev
11→14/28, holdout 15→15/68; the 13 common holdout successes took
30.62→27.97 s mean. The [archive misses](#disentangling-strict-format-from-evidence-loss-2026-12-12)
and [slow 64K tool re-read](#frozen-q-restored-dev-tool-loop) still matter.
This is a trade-off, not per-task dominance or proof of noninferiority.
The faster HRA screen missed 700 on a shifted first visit, with no clean
task improvement. Stopped the reduced-footprint v4 development runner
on the operator change. No grade from any interrupted HRA series.
`rc1-qproof2-result` passed the 65,536-word HIP check before the next run.

Reuse **unchanged** Q receipts, not an estimate from another ELF. `rc1/pareto.inc`
and `paretoreview.py` verified the pinned recipe, actual ELF, source manifest,
C7, frontend, locked budgets, paired schedules and strict counts, full repair
joins, prior lifecycle and guard receipts. The pre-existing fresh and paired
series cover 16 deep Q visits, all ≥709.91 PP. No new 196K inference. The
separate [independent postflight failure](#independent-panel-wire-preflight-failure-2026-12-12)
remains failed. Its sealed 64 pairs with corrected offline wire checks
(47→47, five gains and five losses) are diagnostic, **not** a new clean
qualification. No relabeling, merging runs or changed judge. The short
lab rollout does not claim the earlier full release protocol passed.

**`rc1-pareto64a-result`**: same low-power GPU, original UD-IQ3_S, Q8
Engram, physical 200K Q4_0, untraced W2. Verify the policy and payload
of Q's 32,976 root; extend by 32,560 IDs in 47.42 s, SAVE at 65,536.
RESTORE it before *each* measured 4,096-ID append. First / repeat:
5,436.1 / 5,336.1 ms (**753.48 / 767.60 PP**), RESTORE separately
839.14 / 821.67 ms, 16/16 greedy IDs identical, W2 7/7 twice. Short
TG samples 33.05 / 39.83, not a decode comparison. Guard `[]`, 83.815 s
including load, extension, both visits and service restart command. Reuse
this 64K SAVE for the deployment checks. The user-facing context stays
200,000. The 64K result is not a new deep measurement.

### Qwen4 lab cutover on phoenix-nxm (2026-12-12)

**Deployed** `qwen4-780m-frontier-b7c76aa2-q8-engram`, worker SHA-256
`a95c59de2aa55a5d1c75c544ee794702acadcc1ca9072c370dd6172ea60c15ce`.
Same executable as the measured Q receipts, **not** a later build with
the new stall diagnostics. Same frontend, original weights, low-power
profile and localhost listener. No model substitution or global default
change. New slots; do not copy old SAVEs into them.

The first trial and permanent smoke checks passed but the final log
check treated the required image-only placement as a text fallback. The
rollback returned to C7 (`rc1-deploy-b7c76aa2-64k/rollback.json`, all
40 layers confirmed in `rc1-back-q.d4gvZG`). Accept only the explicit
image-request line once during that smoke sequence. Still require mapped
admission, 10,240 triples, all 40 verifier layers and the W2 graph for text.

`rc1-deploy-b7c76aa2-64k-v2/{COMPLETE,promotion.sha256}`: temporary
systemd override first, persistent override only after guarded success.
Both processes restored the same 573,993,884-byte 65,536-token snapshot.
Text → vision → text, tool call → follow-up passed before and after the
switch. Live wall times 0.67 / 6.76 / 0.32 / 0.60 / 0.45 s. Same PID
through each set of checks. Both guards `[]`; no new kernel records;
minimum sampled free VRAM across the two guards and the initial 64K test
2,428 MiB. `rc1-after-pareto.6RD6Zn` independently checked the live
worker, persistent override, loopback, C7 hashes and separate slot paths.

**Rollback:** under the same lease, stop `strata.service`, move only
`~/.config/systemd/user/strata.service.d/zzzzz-qwen4-frontier-b7c76aa2.conf`
outside the drop-in directory, `systemctl --user daemon-reload`, then
start `strata.service` when the guard permits. Verify `b6f8a4b7…`,
`/health` on loopback 8080 **and** direct placement with `rc1/returnmap.sh`.
The C7 worker, configuration and slot directory remain in place.

### Repeat the check without rebuilding the prefix

Under the existing exclusive GPU lease, with serving stopped, use the
private non-secret launch tuple from `tools/qwen4_native_turn_cache.py`
(exact worker arguments including `--serve` and the tuning environment).
Supply absolute paths, new guard and result directories, the compatible
native V2 session and a JSON array of 69,632 IDs. Keep all files private.

```sh
python3 rdna2-rnd/scripts/run_guarded.py --output "$guard" -- \
  timeout --kill-after=15s 120s python3 tools/qwen4_native_turn_cache.py \
  "$launch" "$engine" "$result" --replay64 "$session" "$tape"
```

Require clean exit and guard before using `results.json`. The tool rejects
mismatched prefix IDs before launch and leaves the worker's full RESTORE
validation intact. Compare engine and tape hashes, raw IDs, finish and W2
against the pinned receipt, not just against the other visit. A new policy
needs its own compatible root; this check does not replace task grading.
Restore the service when safe and verify the live engine and placement.

`rc1-qshort1-result`: same installed Q, same tape, session and seed 42.
Bad prefix, short array and Boolean token rejected before launching a worker.
**28.693 s** through restart command instead of 83.815 s with the prefix
extension. PP **747.70 / 795.48** (5,478.1 / 5,149.1 ms); RESTORE
920.80 / 858.91 ms. Both visits matched all 16 previous IDs, finish
and W2 7/7. No throughput change inferred between runs. Guard `[]`,
minimum sampled free VRAM 2,428 MiB. Separate 8.443 s service check
`rc1-live-q.61t3KU`: active, Q loaded with vision and 200K context, 40
mapped layers, matching executable and arguments, no automatic restarts.
