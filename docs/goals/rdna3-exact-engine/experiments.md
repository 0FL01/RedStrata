# Wave32 exact multi-token experiments on Radeon 780M

Artifacts: `phoenix-nxm:~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-exact-engine/`. Build
Release with TheRock 7.13, gfx1103. Target GSQ-RCO-IQ3_S (Q5_K head), dense Q8_0 KV, 3 GiB reserve,
2,048 prompt batch, 200,000 configured context, no swaps, eight CPU threads, greedy, production prefill
flags. The Q4_K-mixed DFlash2 model shares the raw target head. Bare and loaded placements differ; use
loaded W1 for token parity. No raw routes, captures, binaries or weights are checked in.

## P1: stationary routed weights

48 real W4 DFlash2 rounds at 8,192 input IDs and 128 generated IDs. The 2,304 logical visit records
had 2,256 full 32-slot chunks and 48 remainders. Of 68,285 IQ4_NL down occurrences, **39.6%** could
reuse a matrix pointer within the launch. Group counts for C1/C2/C3/C4 were **24,674/9,203/4,271/3,098**;
the corresponding launch maxima were **1/104/569/1,486**. IQ2/IQ3 potential pointer savings were
**31.9–43.6%** depending on format, IQ1_S **28.8%**, Q2_0 **28.5%**. No C8 case in this W4 sample.

Replay took the first five launches per physical layer and max multiplicity class. [Leaf harness](grouped-leaf.hip)
reuses the model's real routed ID sequence and real expert matrices, using seeded Q8_1 activations.
All 566 selected launches in each 1/2/4-row-per-wave arm matched every FP32 output bit. Full
32-slot launch medians (µs, incumbent C1-per-slot versus grouping within the same process):

| Expert format and geometry | C2 max | C3 max | C4 max |
| --- | ---: | ---: | ---: |
| IQ4_NL one row per wave | 687 → 939 | 697 → 854 | 709 → 797 |
| IQ4_NL two rows per wave | 653 → 600 | 659 → 543 | 680 → 499 |
| IQ4_NL four rows per wave | 710 → 585 | 710 → 499 | 715 → 471 |
| IQ3_S packed signs (two-row IQ4 leg) | 1160 → 1027 | 1186 → 878 | 1212 → 837 |
| IQ1_S (two-row IQ4 leg) | 709 → 750 | 697 → 698 | 734 → 669 |
| Q2_0 original four-wave partials | 901 → 1063 | 904 → 1044 | 913 → 972 |
| Q2_0 map the second partial onto the first Wave32 | 395 → 597 | 404 → 573 | 445 → 501 |

Q2_0's 18 blocks of 64 values occupy 36 legacy lanes. The first 32 terms and the four terms of the
second wave can be computed by the same Wave32 without using LDS; add the partials in the old order.
The fast, independently dispatched C1 outputs matched the legacy byte digests across the capture.
Grouping remained slower than independent C1: it does not earn dispatch just because the products
are bitwise exact. IQ1_S grouping is strongest when one expert occurs four times. It must keep
`ds.y` (the stored half-rounded Q8_1 activation sum) for the delta term.

| Clean E2E leg, 128 IDs | 4K decode / p90 | 8K decode / p90 |
| --- | ---: | ---: |
| Corrected verifier, no reuse | — | 14.36 / 182.71 ms |
| Corrected verifier, prior IQ2/IQ3 grouping | 18.59 / 171.46 ms | 15.05 / 175.36 ms |
| Packed IQ + IQ1_S, group IQ4_NL (2 rows/wave), first Q2_0 group | 19.40 / 164.45 ms | 15.53 / 170.52 ms |
| Integrated batched Q8 + tuned P1 (IQ4_NL 4 rows/wave, Q2_0 Wave32) | 19.76 / 161.52 ms | 15.88 / 165.71 ms |

These are real emitted tokens. Acceptance stays **87/117** (4K) and **78/144** (8K). All trajectory
comparisons match the previous fixed-placement exact controls. The 8K timer of the two-row P1 arm
measured proposer **23.84 ms**, target **143.97 ms**, commit **0.87 ms** over 48 rounds, versus
**23.59/149.75/0.85 ms** for the prior IQ2/IQ3 group. Do not mix that timer and the later integrated
arm. The separate short trace had eight windows: IQ4_NL down **32.42 → ~25.20 ms/round** and Q8
decode attention **13.55–14.32 ms**; some costs differed between traces, so use clean rounds for
the whole-engine effect. The group kernels have no scratch spills. Typical C4 trace sizes: IQ3_S
56 VGPR, no LDS; IQ4_NL R2 40 VGPR, no LDS; legacy-shape Q2_0 C4 64 VGPR, 3,072 B LDS.

The tape's IQ4_NL repeats correspond to about **802 MiB per round** of logically redundant matrix
reads (1,492,992 B per expert). This is not a DRAM counter: L2 reuse, vector loads and stalls
change the traffic seen at memory. `rocprofv3 --list-avail` listed gfx1103 but no counters on this
installation. Gfx1103 code object metadata for IQ4_NL C4 one/two/four rows per wave uses
**25/37/58 VGPRs before allocation rounding**. The C4 IQ3_S pair path uses **92** versus **51**
for the single-row group. It has fewer static global loads per *two outputs* (49 versus two copies
of 52), no spills or LDS, but lower maximum residency. It is not a general W1 replacement.

## P2: shared K/V on Phoenix

Ran the actual W1/Batch8/Group4 and donor shared-LDS leaf on gfx1103, with Phoenix default 12 chunks.
All 56 comparisons including FP32 split/output and packed Q8_1 matched. Synthetic Q8 cache with
stock key/scale layout; HIP events around graph replay, full attention after a read flush, ms per
set of queries at one global visit, median of 11. No prefill or generation timing in this table.

| Span / width | W1 repeated | Batch8 | Group4 | LDS 2G/32 | LDS 1G/64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K W2 | 0.661 | 0.638 | 0.499 | 0.442 | 0.544 |
| 8K W4 | 1.274 | 1.185 | 0.808 | 0.771 | 0.760 |
| 64K W2 | 4.285 | 4.968 | 3.532 | 3.249 | 4.184 |
| 64K W4 | 9.172 | 9.308 | 7.343 | 6.235 | 6.590 |
| 199K W2 | 14.493 | 14.455 | 13.234 | 12.058 | 15.294 |
| 199K W4 | 27.927 | 27.528 | 23.800 | 19.847 | 20.084 |

Group4 uses 174 VGPR and zero LDS; donor 2G/32 uses 185 VGPR and 20 KiB LDS, without spills.
The prototype compares stock, earlier Group4 at 8K, shared global, and shared sliding-window
variants separately. Sliding window needs an absolute-key tile with a row-shift halo, not the
global kernel plus a modulo. Keep W1 chunk boundaries and W1 FP32 score/fold trees, including
when they change between adjacent queries.

At 8K with 64 generated tokens, stock verifier attention **13.93 tok/s / 168.00 ms p90**; Group4
at short spans **14.58 / 160.51**; shared global **14.60 / 160.35**; shared SWA alone **13.67 / 172.03**;
shared global + SWA **14.26 / 164.42**. All 64 greedy IDs and 35/79 acceptances match. The steady sliding
window is short: keeping the halo and synchronizing the second time for each tile did not pay. Only
global sharing stays in the release; stock SWA and W1 attention are untouched. For W8 use one KV
group per workgroup rather than a 16-wave CTA. Cohorts preserve each W1 split geometry.

## P3: projection arithmetic and registers

Real `output.weight`, `blk.0.attn_output.weight`, and `blk.2.attn_v.weight`, seeded activations. All
W2–W8 cases in [small-m.hip](small-m.hip) match repeated W1 floats. The W4 Q5_K vocabulary head packs two Q8_1 words, FP32
scale and the exact sum of their eight integer codes into one `int4` per activation subgroup. Its
per-weight minimum correction then needs no extra dot4s. In the first leaf leg the native batched
head was **8.09 ms → 5.39 ms** including prep (W2 **5.23 → 5.00**, W3 **6.04 → 5.12**, W8 **9.16 → 8.33**).
Ordinary W1 **4.48 → 4.81 ms** lost and stays unchanged. Four waves per workgroup lowered the measured
W4 Q6_K projection **153 → 115 µs** across two runs; it preserves W1's accumulator order. Q8_0 W4
**40.2 → 32.5 µs** against the ordinary batched path (the latter's tree is not W1), or **124.6 → 32.5**
against four exact W1 launches. Q8_0 eligibility is checked for the whole projection set.

Wave32 ISA contains native dot4, DPP and permlane operations, with no scratch spill in the named
variants. The W4 Q6_K Wave32 change reduces the static emitted instructions from roughly 579 to
417 and global-load instructions from 48 to 36; these are code counts, not retired instructions.
Packing Q5_K head activations cuts the W4 code from 64 to 24 static dot4 instructions across the
different unroll variants. The preparation leaves the FP32 scaling/accumulator tree unchanged.
Prior gfx11 WMMA gate/up and rank results are [separate](../rdna3-phase2/experiments.md). A new
target WMMA path that combines several scaled integer fragments into one accumulator is not the
W1 tree; zero-padding the W2–W8 columns and handling each 8-value partial separately was not
qualified here. Fused vocabulary argmax was not required to obtain this head gain and is not shipped.

Paired grouped gate/up reuses one activation fragment for each gate/up output pair. On C4-max
32-slot launches, IQ2_XXS grouped **777 → 662 µs**, IQ3_XXS **836 → 787 µs**, IQ1_S **695 → 600 µs**
across the two replay runs, exact. The existing SiTU/Q8_1 fusion stays where it is; down requires the
entire quantized activation row, not just the gate/up tile. No cross-workgroup fused down launched.

## P4/P5: cost to the speculative consumer

Eight traced baseline rounds on 8K show proposal head about **5.74 ms**, values **5.55 ms**, scores
**2.36 ms** and the remaining work dominated by projection kernels. Sharing FP32 V across four draft
GQA heads in one CTA did not speed the 64-output trial (**14.60 → 14.33 tok/s**; same accepted IDs).
The 32 KiB of weight scratch plus an 8 KiB partial means less resident work, despite fewer V reads.
Keeping draft K/V in FP16 saves **40 MiB / 13 resident experts** at fixed reserve. That is a footprint
win, not a throughput win. A separate raw Q5_K draft head with 938 (4K) or 1,316 (8K) distinct prompt
tokens cuts the proposal time but misses novel continuations. It does not duplicate the whole head.

| Trial (128 tokens) | Prefill tok/s | Decode tok/s | Gap p90 ms | Accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| 4K full draft | 252.9 | 21.65 | 146.97 | 87/117 |
| 4K compact draft (different placement) | 253.6 | 23.83 | 142.49 | 89/109 |
| 8K full draft | 247.6 | 17.66 | 149.13 | 78/144 |
| 8K FP16 draft KV only | 245.5 | 17.58 | 150.20 | 78/144 |
| 8K shortlist only | 244.4 | 16.95 | 144.71 | 74/156 |
| 8K compact draft (both) | 244.1 | 16.94 | 144.72 | 74/156 |
| 8K FP16 draft + lookup 6, budget 170 ms | 244.4 | 17.55 | 120.80 | 31/54 |

4K compact differs from the original loaded-W1 reference at ID 42 (`11 → 13`), but matches a
fresh **same-compact-placement loaded W1** on all 128 IDs. The 8K variants match the previous
loaded W1 on all 128. No compact proposer changes enter the release. They were not generalized
to a shortlist independent of the prompt. The 8K full mean over 48 W4 rounds is
**23.06 ms propose + 124.26 ms verify + 0.89 ms commit**, **148.61 ms wall**, 2.625 kept rows.
That verifier is below the 125 ms guide; reaching 20 tok/s still needs ~17 ms more per round or
more accepted rows at the same cost. Shortlist saves **6.40 ms** proposal but processes four more
rounds at 8K. Five lookup plus 23 model rounds in the hybrid do not eliminate its prefill penalty.

Shadow replay proposed K3 at each eligible serial anchor (127 anchors each at 4K/8K). At 125 8K
anchors with all three labels, **32/27/19/47** kept 1/2/3/4 rows respectively. Successive query rows
in full slot chunks added **8.00/4.65/3.62/3.25** distinct experts on average. Real routes are not
available for admission until paying the target visit. Training a bucketed conditional top-16
confidence cut at 4K and testing at 8K ([screen](acceptance-screen.py), W1–W4
58.2/83.0/104.0/125.5 ms, proposal 23.1 ms) models **17.54 → 17.72 tok/s** against fixed K3, with
**49 → 54** paid proposals. Pure lookup **17.51**, replacing model rounds with lookup when possible
**17.50**. A pre-proposal gate trained on 4K's lookup match and last paid draft outcome skipped
no proposals on 8K (**17.54**, 49 calls); an oracle with future labels gets **22.08**. These are
replay bounds/screens, not inference measurements. D-cut is a post-proposal decision, so it
cannot claim saved proposal cost. The donor's single-sync lookahead also does not remove a GPU
proposal, and commit was under 1 ms: even making it free would not close the gap to 20 tok/s or
bring p90 down to W1. No new scheduler or sync path is enabled.

The last footprint trial mapped the draft's **374.3 MiB GGUF** read-only and used mapped pointers
for its projection matrices. At 8K with fixed KV it returned **103 resident target experts**
(2,468 → 2,571), with identical IDs and acceptance (**78/144**). The normal and mapped arms each
ran at **18.02 tok/s**, p90 **147.84 → 147.38 ms**, prefill **244.8 → 245.1 tok/s**. This changes
placement and has no useful cadence/throughput win; the prototype stays private.

The final-width diagnostic runs the exact arithmetic at W2, W3 and W8, not as a search for a rollout K.
All 128 8K IDs matched loaded W1 in each. W2/W3/W8 accepted **55/71, 71/112, 84/298**;
rates **16.85, 17.67, 12.15** and p90 **106.34, 129.94, 244.93 ms**. They ran alongside build work
and are used for arithmetic and the order of magnitude of width costs, not a clean speed ranking.
W8 does not amortize even the faster exact engine on this trajectory.

## Release qualification

The release keeps the two exact independent slot switches. In a same-binary 4K ABBA the two flags
off/on/on/off measured **17.74/18.05/18.00/17.68 tok/s**; gap p90 **56.04/55.16/55.12/56.47 ms**,
prefill **264.7/268.2/268.6/267.4 tok/s**. All four emitted the same 128 IDs. At 8K, installed
`04bd7658` → release W1 **17.52 → 17.79 tok/s**, p90 **58.21 → 57.34 ms**, prefill
**256.6 → 256.2 tok/s**, 128/128 IDs. These are small serial gains, not the multi-token speedup above.

The final HIP build passed `iq_multi_parity`, `poly_inkling_attend_test` with shared W3/W8 enabled,
and `poly_mmvq_segments_test` after correcting the old Q8_0 test oracle (the generic four-wave
MMVQ was not gfx11 W1's segmented tree). Direct real-weight tests checked **530** routed launch
samples and **21** projection-width cases; all bitwise exact. The release guard falls back to
W1 if an expert lacks GPU access; enabling the drafter alone cannot change singleton slot arithmetic.

For the final multi-token A/B, use `--kv-whole --max-context 12288` so new KV mappings cannot evict
unmapped experts during prefill. The bare/loaded arms had 2,631/2,468 resident experts respectively;
all others were GPU-mapped. W4 and loaded W1 match all 128 IDs at each context.

| Context / release arm | Prefill tok/s | Decode tok/s | Gap p90 ms | Accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| 4K bare W1 | 271.3 | 18.43 | 54.95 | — |
| 4K loaded W1 | 258.0 | 18.11 | 55.94 | — |
| 4K W4/K3 | 257.1 | 21.73 | 148.12 | 87/120 |
| 8K bare W1 | 258.5 | 17.98 | 56.43 | — |
| 8K loaded W1 | 247.5 | 17.68 | 57.47 | — |
| 8K W4/K3 | 246.6 | 17.87 | 148.63 | 78/144 |

All three arms emit the same 128 IDs within each prompt. The 4K exact engine is **1.18×** bare W1
and **1.20×** loaded W1 by output rate. The 8K result is
**0.99×** bare and **1.01×** loaded; draft loading still costs around 4.3% of prefill versus bare.
Speculative p90 is 2.6–2.7× bare. Keep the two W1 switches in production and leave speculation off.

Reproduce on a `Release` HIP build for `gfx1103` with Q8_0 KV, reserve 3072 MiB, swaps off, 8 CPU
threads, prompt batch 2048, greedy, and 128 generated IDs. Keep the live [Phoenix
flags](../../RADEON_780M.md) equal between arms; add exact verifier, ragged MoE and multi-query only
for the verifier experiment. With `--window 4`, use `--draft-max 0` for the loaded control,
`--draft-max 3` for W4, and require a nonzero draft round count before comparing IDs.
Full receipts, including profiler output, are under `rdna3-exact-engine/` in the host's benchmark cache.

### 64K continuation

Restore the same 63,488-token target SAVE into three separate workers with `--kv-whole --max-context
67584`, feed the remaining 2,048 prompt IDs, then emit 128 tokens on the worker wire. Prefill counts
only those 2,048 new IDs, excludes the restore, and uses `DONE` prompt time. p90 is measured at the wire.
The SAVE took 350.9 seconds of prompt time to prepare once; that is not charged to any arm.

| Release arm | Fresh prefill tok/s | Decode tok/s | Wire p90 ms | Accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| Bare W1 | 145.66 | 14.45 | 70.62 | — |
| Loaded W1 | 139.86 | 14.24 | 71.61 | — |
| W4/K3 | 135.78 | 11.65 | 188.62 | 68/177 |

All three emit the same 128 IDs. W4 is **19.4% slower** than bare W1 despite the strong long-KV leaf
result. The longer rounds and lower useful acceptance outweigh shared reads; the leaf win does not
justify turning on DFlash2 at long context.

An instrumented release-source comparison at 8K uses exactly the same 2,468-slot layout hash,
same IDs and no swaps. For the first two aligned W1/W4 rows it compared **1,661 + 1,613** stage
payloads bit-for-bit, including packed KV, attention, the 48 visit outputs and every target logit.
This is a stage witness, not a timing run; the 128-token runs above check actual kept continuations.

### Release reprofile at 8K

`rocprofv3` captured eight real draft rounds (seven W4, one W2) with the release build. It saw
**64 shared-global dispatches**, **384 paired gate/up dispatches**, and **405 IQ4_NL slot dispatches**
(45 C1).
The paired and down kernel sums were **36.95 and 21.82 ms per round**, respectively. Shared global
was **5.14 ms per round** before folds and any serial cohorts. Draft values/scores remained
**5.28 / 2.49 ms** of GPU kernel time per round. The packed exact target vocabulary kernel was
**5.62 ms**; subsequent logits D2H copies were **0.05–0.09 ms** each. Removing that transfer alone
would not address the missing ~17 ms, and a fused exact argmax/WMMA variant did not enter the release.
These are sums of device events, not wall time or the untraced generated rate. The largest paid
target work is still routed MoE; the proposer and rejected rows are the other major costs.
