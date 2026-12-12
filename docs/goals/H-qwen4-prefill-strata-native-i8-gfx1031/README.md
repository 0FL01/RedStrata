# H-qwen4-prefill-strata-native-i8-gfx1031

Status: exact bundle qualified; earlier rollout records below are historical. [Operator request](request.md) · [Ledger](../ledger/qwen4-gfx1031-prefill.md#h-qwen4-prefill-strata-native-i8-gfx1031--the-launch-layout-and-the-arithmetic-are-separate)

## Contract

Improve Qwen4 prefill on Phoenix (RX 6700 XT gfx1031, Ryzen 5700X, 32 GiB RAM, 12 GiB
VRAM, ROCm 10.2 / LLVM 24). Start from the original split
`Qwen4-35B-A3B-UD-IQ3_S-Abliterated-Multilingual-v2`, `q4_lite`, native MTP W2,
trunk/draft Q8_0 KV, 200,000 cells and direct SSD PLE. 1,200 → 1,500 → 2,000+
tok/s are waypoints, not a reason to change arithmetic or budgets. Main workload is English,
code and AgentOps, with little Russian; 32K primary and 64K independent control. No gfx1103
runs, DFlash2, smaller KV capacity, guard exceptions or global FP16 prompt substitution.

Ship only measured wins. Check FP32 intermediate values, routes, teacher-forced target logits,
trunk/draft KV and recurrent state as well as greedy IDs, MTP acceptance, STOP, native turn reuse,
SAVE/RESTORE, vision and long-horizon serving. Hold decode placement fixed when qualifying
prefill; retain the old deployment for rollback. GPU work uses the existing lock and
`rdna2-rnd/scripts/run_guarded.py`. The production worker was inactive at intake; do not
leave an experimental worker running. Qualified code goes to `main` and the live service is
checked with the production ROCm 10.2 build before the service state is restored.

## Current qualification

The [consolidation evidence](kfd-backing.md#clean-compute-consolidation-on-physical-200k)
separates exact prefill, KFD backing and decode placement. The eight-path
bundle reaches medians above 1,350 PP at 32K/64K with physical 200K and c2560
on the 145K DEVICE / 55K HOST developer profile. That is not an all-DEVICE
c2560 throughput or TG result. Demand KV has separate hardware receipts for
failed map/access rollback and post-RESTORE trim; a hard physical capacity
guarantee and cache ownership handoff are different tests.

**Historical initial rollout.** The operator directed installing the measured exact bundle without another
Prefill qualification run. Source `05331a86` and the ROCm 10.2 gfx1031 ELF
`3334a743…ae21` are selected by `97-rdna2-exact-prefill.conf`. The preserved HC
profile is the rollback. After the competing worker was removed, the actual
`strata.service` start loaded the original model, native W2, all-DEVICE Q8_0
physical 200K, c2560 (2,881 cached experts) and T4096. `/health` confirmed a
loaded worker with 200,000 cells, vision and API-key enforcement configured.
The worker had **1,606.11 MiB** free after load, from **10,935.95 MiB** before
start. No prompt or throughput was measured. This startup does not qualify
all-DEVICE PP/TG, nor does it change the benchmark guard. Receipt:
`phoenix-kfd-backing-01/exact-live-rollout-L7GQ3t/`.

**Current deployment, observed 2026-12-08.** The [dated profile receipt](../../CURRENT_PROFILES.md)
records source `2585e5ad`, the distinct ELF hash, native W2 and the retained
MTP-20261207 graft split. The configured desktop profile is now
[350K physical Q4_0 with expert-cache c2560](../H-qwen4-decode-roofline/context-350k.md).
200K/c3200 is the rollback and throughput reference. Neither is the older
145K DEVICE / 55K HOST prefill measurement above. The desktop service was
inactive at cleanup intake; that observation is not a new live throughput result.

The [decode scope](../H-qwen4-decode-roofline/README.md#active-scope-native-w2-only-2026-12-08)
closed W3/W4 optimization and retains native W2. The old statement that no graft
was installed is superseded by the MTP-20261207 split. Preserve its model/NextN
identity and use the matching c2560 control when evaluating the capacity change.
Pre-fix native NextN SAVE files remain incompatible; user files are not rewritten.

## Starting point and measured limits

- Main at intake: `c07dee2a`; deployed native-turn-cache executable: `82c46a25`. The new
  baseline uses the deployed executable and a 1,792-largest-blob cache budget for the guarded
  replay. This is not a change to the installed cache setting. The supplied 2,560-budget
  RECON crossed the guard (1,454.5 MiB free, floor 1,536 MiB).
- Reused the user's `recon-strata-rdna2.dK3VW0/`, archived real-weight and route captures,
  [affine replay](../H-qwen4-prefill-roofline-1k/dot4-replay.md#q4_kq5_k-affine-correction-isolated-from-dispatch),
  and the local Strata clone. The RECON's stock/typical+ragged results on the *merged T512*
  tapes are ~18.8/18.58 ms (layer 8) and ~18.99/18.61 ms (layer 16), exact down rows.
  This is not evidence from actual T4096 routes or a short append.
- E2E/TRACE: T4096/R384, 32,745 IDs, deployed ELF, 1,019.05 PP and 58.84 TG with
  kernel tracing and diagnostic dumps. W2 accepted 28/35 and emitted 64 IDs. Device time
  summed across queues: MMQ 16.09 s, GDN 2.95 s (recurrence 2.30 s), QSA attention 3.75 s
  plus merge 0.45 s and scoring/selection, FP16 conversion 1.06 s. Types IQ3_XXS,
  IQ3_S, IQ4_XS and Q4_K together take 5.89 s (not an exact MoE-only breakdown).
- MICRO: register-only DOT4/DOT2 roof, 320 workgroups × 256 lanes, 8,192 dot instructions
  per lane, 8 accumulator chains for DOT4 and DOT2C. Median of five launches: 38.98
  INT8 TOP/s (DOT4C), 38.79 (DOT4), 19.47 FP16 TOP/s (DOT2C); two operations per MAC.
  Four chains reach 19.36 FP16 TOP/s for DOT2. Four verified lane outputs per shape;
  no expert decode, LDS loads, or operand traffic in the timed loop. At 1,020 PP the useful
  routed products alone account for about 2.05 TOP/s (`40 × 8 × 3 × 2048 × 512 × 2`
  operations per token), before padding, scale work and dense work. Even eliminating the
  entire 5.89 s category from 32.13 s would move this trace only to ~1,248 PP; a 1.35×
  speedup in that category alone would reach ~1,070 PP (EST, no overlap correction).
- Upstream [#8438](https://github.com/Niko1221/Strata/issues/8438) is not an A/B or a
  measurement of OWN-I8 on this GGUF. The RX 6800 XT has 72 CUs and 16 GiB VRAM vs
  40 CUs and 12 GiB; the report uses Strata 0.1.74.1 on ROCm 7.2, separate W3 MTP,
  global FP16 prompt GEMMs, FP16 KV with 32,768 resident cells, and 60.7 GiB DDR4.
  Q4 had 4,437–4,732 hot experts and ~5 GiB pinned KV. The UD-IQ3_XXS row uses
  a 32 GiB cgroup on the larger host, a different GGUF, and reaches 1,386 PP on
  an 18.3K synthetic fill. On upstream's Q4 configuration alone, T1024→8192
  reaches ~1,320→1,891 PP and FP16 KV gains 10.4% at 18.3K. A valid generated
  rocBLAS table has no repeatable E2E effect. None of these comparisons isolates
  codebook decode, DMA, or a compute kernel independently. Our traced dense MMQ
  and Q8_0 SIMT attention are different bottlenecks, and the previous local
  global FP16 arm changed token IDs. Do not copy upstream's precision settings.

## Direct-slot arithmetic and admission

Donor `f60fcb314f0e6e58f0609fbcd1b1e83eb263e800` (MIT): `i8_expert.cuh`,
`i8_expert_rule.hpp`, `i8_group.hpp` and their launchers. `a389331b93b491944b18bc710022113bd6611e26`
adds Q4_K down; neither revision supplies exact IQ3_S/IQ4_XS down for our layout. Use the donor's
slot pointers, tiling and decode-once scheduling, not its arithmetic contract. Oracle is
pinned GGML `3cf03257f219afbe7334045ff7c6a06ac68c627d` (combined MMQ), not the legacy
FP16 fallback. The independent arithmetic review and the deployed pack’s `native_experts.txt` establish:

| Trunk layers | GU (1024×2048) | Down (2048×512) |
|---|---|---|
| 0–7 | IQ3_XXS, D4 | IQ3_S, D4 |
| 8–15, 32–39 | IQ3_S, D4 | IQ4_XS, D4 |
| 16–31 | IQ4_XS, D4 | Q4_K, DS4 |

- D4 holds FP32 scales. DS4 holds half2 `(dx,sx)`; `sx` is the original FP32 sum,
  not `dx × sum(codes)`. Both form codes using FP32 `inv=127/amax`, `roundf(x*inv)`;
  DS4 rounds `1/inv` *after* forming the codes and uses `(4,2,1)` XOR reduction for `sx`.
  Consume the stock `[K/128][row]` image before replacing its quantizer.
- IQ uses signed DOT4, FP32 `dw*dx` rounded before the FMA into the accumulator, once per
  32 values. `dw`: `(ls*d+d/2)/2`, `d*(1+2*ls)`, or `d*(scale6-32)` respectively.
  Moving the subscale inside the integer dot changes bits. Q4_K groups two 32-value blocks:
  `sd += dx*float(sc*dot32)`, `sm += sx*float(min6)` in order; form
  `fma(d,sd,-(dmin*sm))` then separately add the pair. Do not split-K, merge partial
  accumulators, or fuse SwiGLU until its output and activation-quantizer bytes match.
- Use only admitted packed rows (e.g. IQ3_S down has 220-byte, not 16-byte-aligned stride),
  whole 256-value blocks, exact destination/stride and tail canaries. Cover repeated source
  rows, small and ragged groups, signed zero, subnormal and nonfinite cases before replacing
  the stock quantizer. Leave W1, unrelated shapes and legacy-MMQ-off fallback alone.
- `native-leaf/` in the run store is the private HIP prototype: 64 weight rows,
  J16/32/48/64, K64/128, direct packed weight slots, unique-token MMQ image,
  stock SwiGLU/down quantizer, original Dm destinations. The first combined layer-8 check
  **failed** (row 0/column 0, `bd7abc4f` vs `bcba435b`). IQ3_S's packed sign nibble
  had to be broadcast before a per-byte mask, not read from the next three sign bytes.
  IQ3_XXS also needs the seven-bit field masked before parity expansion. After the fix,
  separate GU and down on identical inputs match in the sampled first groups; combined
  down matches all 67,108,864 FP32 words per layer for layers 8 and 16, across all seven
  J/K variants. Stock times include grouped weight copy and GU-image expansion; candidate
  excludes both and both use the same SwiGLU/down quantizer. This is GPU-resident replay,
  not scheduled expert uploads.
- The first exact direct-slot tile is a **speed loss**: with J64/K64 the layer-8 chain
  takes 24.35 ms vs 18.51 ms stock, and layer 16 takes 26.19 ms vs 18.68 ms. J16 takes
  52–59 ms; K128 does not help J64. This tile is not an integration candidate. Its
  narrow M=64 redoes activation staging for twice as many row tiles as stock; it also
  uses a padded array-of-struct LDS layout, orders loads token-first, and computes full
  tail tiles. Those are design differences, not yet individually proven causes. Retest
  weight-stationary Wave32 mapping, narrower control-heavy tails and pinned tile direct
  loading, rather than adding this kernel as an opt-in.

### Real T4096 routes: address-only control and Wave32 remap

`capture-l{0,8,16,24}` preserves the first full chunk's original activation and
router IDs. The replay compares all 67,108,864 FP32 down words in original routed
slot order per layer, after stock SwiGLU and pinned down quantization. It covers
IQ3_XXS/IQ3_S, IQ3_S/IQ4_XS and IQ4_XS/Q4_K. All measured tiles match. This covers
real weights/routes, not a scheduler integration or exceptional activations.

| Layer | Stock group chain | Best M64 native | Best Wave32 remap | Pinned MMQ body, direct slots |
|---|---:|---:|---:|---:|
| 0 | 18.57 ms | 23.06 ms | 29.21 ms | 18.71 ms |
| 8 | 18.74 ms | 24.44 ms | 29.40 ms | 18.76 ms |
| 16 | 18.71 ms | 26.10 ms | 33.55 ms | 19.26 ms |
| 24 | 18.56 ms | 25.92 ms | 33.46 ms | 19.18 ms |

Times are typical of the matching pairs on gfx1031/LLVM 24; `guard-actual` and
`guard-pinned` record the full paired sweeps. The Wave32 remap (32 adjacent weight
rows per wave instead of 16, separate code/scale arrays and CTA-uniform tail skips)
regresses despite its simpler weight loads. The pinned control uses the 128-row tile,
stock DOT4 body and output writer but reads all resident or staged blob pointers
and unexpanded GU activations. It roughly ties on layers 0/8 and is ~3% slower on
both Q4_K-down layers; J32/J48 lose. This excludes real DMA and slot hold time.
The current `STRATA_MMQ_DIRECT` path can bypass some resident gathers but keeps
streamed blobs and GU expansion; it is not the all-slot control. No native leaf
has passed the speed gate. Next isolate fused SwiGLU/DS4 and D4 with an activation
byte oracle; don't promote a new tile on nominal issue width alone.

The first standalone SwiGLU→Q8_1 fusion, with a stock FP32 GU image, matches every
used D4 byte and final down word on layers 0/8 and saves ~0.26–0.32 ms per
32,768-route layer chain. Its DS4 byte oracle stops on layer 16 at byte 72,722
(offset 2 of block 505, the sum half): `b0` stock vs `af` fused. The first
implementation cannot replace the stock epilogue for Q4_K. Audit the removed FP32
store boundary and emitted contractions before attributing the difference.

The Q8_0 row-map reuse and a separate XOR16 reduction specialization built on
LLVM 24 and matched the chunk partials and merged output byte-for-byte on the
synthetic 1/2/9/32-query and masked cases. The 32K/32-query primary case took
380.89/398.05 µs stock, 383.81/370.44 µs row reuse and 380.48/374.66 µs reduction
(45-launch means). At masked 64K the reduction was slower (193.66–195.70 vs
190.83–191.94 µs). Lower static VGPRs and ISA count did not establish a stable
win; no dispatch change from this screen. Details: `q8-attn/`, `guard-qsa-leaf/`.

## Memory lifecycle: T8192 fits a smaller ring

At cache budget 1,792, the profile produces 2,010 physical slots / 2,911.95 MiB.
`plan_lend` must retain 128 slots. Fixed T8192/R384 prices at 3,184.59 MiB,
above the maximum legal loan of 2,728.48 MiB. The caller deliberately rejects a
halved T4096 plan for explicit T8192, leaving the full cache allocated and trying
owned scratch. This is what “no cache slots to borrow” means. The 826.89 MiB receipt
sampled during allocation/termination, not during a completed prefill.

T8192 scratch is ~1,100 MiB persistent chunk rows/HC/steps plus ~1,190 MiB shared half-layer
scratch (`max(GDN,QSA,MoE)`, with NextN reusing it), ~624 MiB ring, and ~198 MiB
workspace, dequant, grouped weights/IDs and PLE. The ring cannot alias live compute:
the copy stream writes while compute is reading other slots. The picker also includes
64 MiB for already-aliased `bo` plus 8 MiB slack; correcting that alone does not make
R384 lendable. A future hybrid loan can spill only the excess (~462 MiB estimated)
and return it after NextN/stream drains, before publishing rebuilt decode residency.

**Guarded no-code check:** `STRATA_PREFILL_RING=96` at T8192 on the same c1792/q8_0/200K
ELF borrows 1,874 slots (2.65 GiB). Minimum sampled free VRAM was 2,712.98 MiB (T4096
trace 2,797.82 MiB), no guard stop. 32,745 fresh IDs, 4 chunks, 1,049.59 PP;
40,416 expert DMAs vs 76,776. All 64 generated IDs, W2 28/35, sampled residual dump
and verifier-logit dump match byte-for-byte (`cmp`). This was untraced against a traced
control and is **not** a qualified speed gain or full state proof. Benchmark both
unchanged ELF arms untraced; ring size and chunk size independently affect residency.

The untraced six-arm comparison with the recurrence + dense candidate at c1792
(`chunk-*`) did not find a large-chunk speed win:

| Chunk / ring | 32K fresh PP, two runs | Decode tok/s, 64 IDs |
|---|---:|---:|
| 4096 / 384 | 1,194.34 / 1,188.16 | 74.00 / 67.55 |
| 6144 / 384 | 1,182.59 / 1,124.75 | 73.95 / 72.33 |
| 8192 / 96 | 1,181.70 / 1,093.87 | 64.32 / 65.70 |

All arms retained W2 28/35 and the same 64 IDs. T8192/R96 is a feasibility result;
keep T4096 as the measured baseline. This compares the combinations, not the chunk
size at fixed ring width.

The deployed arena-enabled c2560 profile now makes **T8192/R384** lendable in
one-shot prefill: 2,211 borrowed slots (3.11 GiB), minimum 1,663.55 MiB free
across two repeats, unchanged 1,536 MiB floor. With the same executable and
frozen R384, T4096 borrows 1,377 slots and T6144 borrows 1,794. All six 32K runs
match sampled residual and verifier logit bytes, 64 IDs and W2 29/33. Those runs
carry diagnostic dumps: T4096 1,097/1,121, T6144 1,187/1,087 and T8192 1,184/1,197
PP, with large decode and repeat variance. This is a fixed-ring parity and
memory result, **not** an uninstrumented speed comparison, full state proof, or
serving admission. Production stays T4096. Receipts: `prod-chunk-{a1,b1,c1,c2,b2,a2}`.

Donor KV offload pins the full host backing rather than just the tail. For this geometry
32,768 resident cells could save ~1,527 MiB net in PP after staging but add ~2.03 GiB
pinned host RAM beside the 14.45 GiB expert arena, repeated prefix DMA, and possible decode
PCIe misses. Keep Q8_0 resident and fix scratch ownership instead.

## Exact GDN and direct dense path screens

Same c1792/T4096 baseline, no global FP16 prompt. The 32K ABBA for GDN HEAD/PP2/CONVL2
with `NOY=0` gave **970.20/1,072.17** stock vs **1,122.48/1,121.20** candidate PP.
All 64 IDs, W2 28/35, sampled residuals and target-logit bytes match all four arms;
no new guard diagnostics. The low first A and one slow B decode (25.61 TG vs nearby
69–74 TG) show that the full wall delta is not a stable isolated measurement.

A recurrence-only traced pass confirms actual engagement: 240 split-column recurrences
and stock norms sum to **2.630 s** in the control, 240 quad2c recurrences and loop
norms total **1.078 s** on the candidate. 1,019.05 → 1,046.75 PP (one pair), same
sampled residuals, IDs and verifier-logit bytes. The recurrence-only comparison leaves
CONVL2 off so it isolates that change; keep `NOY=0` for signed zero.

Dense direct FP16→Q8_1 on the 4,097-ID traced tape admitted 4,096 instead of 1,024 rows
per slice, removed 2,237 FP16 widening launches (131.42 ms), and used 483 direct D4/DS4
quantizations (84.53 ms). It matches sampled residuals, 16 IDs, W2 4/11 and verifier
logits byte-for-byte; one pair **1,000.76 → 1,072.49 PP**, not a long E2E qualification.
The direct quantizer changes how an existing FP16 dense operand is read, not how the
model represents prompt rows. The Q4 prefill attention from `516a70eb` does not match
our Q8_0 format; current trace uses `attn_chunk_kernel_pre75<1,8,true>`.

### Recurrence plus direct dense, no CONVL2

On the same deployed ROCm 10.2 executable, c1792/T4096 with 200K Q8_0 and native W2,
these untraced ABBA series keep placement, prompt tapes and greedy settings fixed:

| Tape | Stock PP, A₁/A₂ | Candidate PP, B₁/B₂ | Change in midpoint | Stock TG, A₁/A₂ | Candidate TG, B₁/B₂ | W2 accepted |
|---|---:|---:|---:|---:|---:|---:|
| 32,745 fresh IDs | 1,051.37/1,054.62 | 1,166.30/1,094.32 | +7.3% | 72.91/70.98 | 74.55/75.20 | 28/35 |
| 65,515 fresh IDs | 1,064.73/1,032.18 | 1,132.09/1,171.08 | +9.8% | 69.62/79.77 | 69.61/79.27 | 30/32 |

All 64 IDs match within each series. The 64K series sampled at least 2,586.87 MiB free
across all four arms. The explicit policies are `STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=2`,
`STRATA_GDN_NOY=0`, `STRATA_GDN_CONVL2=0`, and `STRATA_DENSE_MMQ_F16_DIRECT=1` on the
existing `STRATA_DENSE_MMQ=1` path. These are existing engine paths, not a native I8 port.

A fresh `q4_lite` ELF from `28a55afc` was built with ROCm 10.2, LLVM 24 and `gfx1031` (no
engine edits from `c07dee2a`). Native W2 wire A/B tests at c1792 with placement frozen
include STOP before decode, marked turn rewind, partial STOP/retry, and same-process
SAVE/RESTORE on the real 32K prompt. Canonical live SAVE digests match before the
first window (32,745 committed cells) and after the 64-ID continuation (32,809).
The digest includes live trunk/draft K/V and index, the recurrent state and other
committed state, but deliberately excludes unwritten page tails and the trailer that
checksums them. This is not a claim that arbitrary older files are interchangeable. Cold A→B and B→A restores each reused
all 32,745 cells with the same 64 subsequent IDs and W2 29/33 (the wire workload,
not the one-shot wall clock). On the original executable, the teacher-forced
32K pair matches all 64 kept logit rows over vocab 248,320 (63,570,432 bytes),
16,781,312 bytes of sampled FP32 residual and 94,305,600 bytes of routes.

Fresh traces on the rebuilt ELF (`main-trace-a/b`) match sampled residuals and
verifier logits. At 32K they read 987.73 → 1,099.59 PP with profiler and dumps enabled.
Kernel spans sum to 31.905 → 29.505 s, including 2.867 → 1.666 s of GDN,
1.167 → 0 s FP16 widening and 0.813 → 0.852 s MMQ quantization. Q5_K and Q6_K
MMQ still total **8.547 s** in the candidate; the four expert formats total **5.440 s**.
The Q8_0 pre75 attention chunk alone consumes **4.499 s**. Span sums can overlap
and are not E2E times; don't use the traced TG as a throughput result.


### Production memory gate

The unchanged c2560 profile failed the live guard at **1,405.57 MiB free** during startup
(`guard-live-baseline`), below the **1,536 MiB** floor. Prelaunch free VRAM was 11,280.39 MiB;
the earlier passing rollout started with about 11,835 MiB free on the same board. That
headroom difference is larger than the difference in minima, but the workload and host
state also differed. The new direct dense path reserves an additional 27.01 MiB per live
Gemm (4,096 instead of 1,024 rows of worst-case K=8,192 backing), outside the loan.
Do not treat c1792 results as a c2560 deployment receipt or shrink the decode cache to
claim a prefill win. The old ELF/config remain installed; cleanup returned the worker to
its original inactive state. No floor change, new deployment or RUN approval follows from
this test. Repeat paired guarded c2560 bring-up with at least the earlier passing headroom,
or an exact, measured reduction in overlapping allocations.

Under the same guard, the **isolated c1792** HTTP canary passed authenticated text,
rewritten-turn reuse (1,238 of 1,239 original IDs), real CPU vision then text again,
and 15,004 fresh text IDs with capacity 200,000. The log confirms dense direct at
4,096 rows. This used an ephemeral localhost endpoint, not the production unit.

The original GGUF has 552 resident dense matrices (1,346,224,128 payload bytes).
A guarded allocation-only ABBA with these exact sizes and synchronized nonzero writes
used 1,572.63/1,576.59 MiB in sysfs for individual allocations versus 1,286.00/1,284.76
MiB for one aligned arena. The paired savings were **286.63/291.83 MiB** in sysfs and
**280/284 MiB** in `hipMemGetInfo`. Every matrix's endpoints were checked. This supports
packing unchanged bytes, not moving live K/V to the host. A per-shard arena with aligned
views was then tested in-engine; the allocation leaf is not that replay.
Receipt: `campaign/dense-arena/abba.*`. The isolated c2560 HTTP canary with the arena
started with 11,219.49 MiB free and passed at **1,670.59 MiB minimum** (134.59 MiB above
the unchanged floor). It loaded 2,881 resident slots (4.06 GiB), kept 200,000 Q8_0
cells, engaged the 4,096-row dense path, and passed the same 15,004-fresh-ID,
rewritten-turn and vision checks. Receipt: `guard-http-canary-arena-c2560` and
`http-canary-arena-c2560/engine.log`. This was not the production systemd unit.

The opt-in loader (`STRATA_NATIVE_DENSE_ARENA=1`) keeps the allocation base owned
separately from each read-only tensor view. It aligns the views, zeroes their guards,
and leaves the ordinary per-matrix path, MMQ scratch and split planner unchanged.
At c1792 on the same rebuilt ELF, arena off/on both admitted the same dense quantizer
and reproduced the old ELF's 64 IDs, all 64 kept teacher-forced logit rows, sampled
residuals and expert routes byte-for-byte. The arena also reproduced both 32K live
SAVE digests with W2 on, and passed STOP, rewind and same-process restore. Timed with
dumps enabled, the off/on pair read 1,166.28/1,166.17 PP; there is no arena PP claim.
Receipts: `arena-forced-{0,1}`, `guard-state-realArena`.

Cold A↔arena restores on the build from `e5561ed2` reused all 32,745 cells, reproduced
all 64 follow-up IDs and W2 29/33 in both directions. Receipt: `guard-state-arena-cross`.

### Live rollout (`e5561ed2`)

Installed the ROCm 10.2/LLVM 24 executable and versioned Phoenix profile. It enables
`STRATA_NATIVE_DENSE_ARENA=1`, `STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=2`,
`STRATA_GDN_NOY=0`, `STRATA_GDN_CONVL2=0` and `STRATA_DENSE_MMQ_F16_DIRECT=1`.
No code-level GDN or dense-quantizer default changed. Model, authenticated endpoint,
vision, c2560 profile, T4096, Q8_0/200K, native W2 and direct SSD PLE stayed in place.

The live systemd worker passed the 1,536 MiB guard: **1,608.27 MiB minimum** from
11,270.95 MiB prelaunch, a 72.27 MiB margin under this desktop load. It kept the
2,881 resident slots and admitted dense direct at 4,096 rows. Authenticated text,
rewritten turns (1,238/1,239 reused), CPU vision → text, and 15,004 fresh IDs passed.
A separate near-cap HTTP prompt read **197,167 fresh IDs at 1,145.4 PP**; its follow-up
reused **197,166** and read 24. Both emitted 16 tokens. These HTTP requests used
reasoning off and did not offer MTP drafts; actual W2 acceptance and parity are
covered by the 32K/64K tape and wire runs, not inferred from the HTTP near-cap pass.

`guard-live-candidate` records the run. The old profile/ELF remain unmodified. On
Phoenix, `95-rdna2-prefill.conf` selects the versioned profile; removing just that
drop-in and reloading the user unit selects the old profile again. The unit is back
to the original inactive state; the next start uses the new profile. No GPU work on
780M.

### HC norm/cast live rollout (`f9b8aa6c`)

The first systemd launch passed `/health` but stopped at **1,465.74 MiB** free
from **11,134.11 MiB** idle, before the HTTP, vision or near-cap tests. It removed
only its candidate drop-in. That result does not isolate a VRAM cost of HC.
Receipt: `guard-live-hc-f9b8aa6c-candidate`.

The same ELF passed the retry after desktop VRAM was freed: **1,707.41 MiB**
minimum from **11,350.84 MiB** sampled at start, with the **1,536 MiB** floor
unchanged. The recovery-aware guard passed a fresh HIP probe and logged no
new diagnostics or stop reasons. Authenticated text, rewritten-turn reuse
(1,238 of 1,239 IDs), vision followed by text, and 15,004 fresh IDs passed.
The near-cap request read **197,167 fresh IDs at 1,144.4 PP**; its next turn
reused **197,166** and read 24. Both emitted 16 tokens without draft offers.
This near-cap timing is a serving check, not a paired HC speed comparison.
The 32K/64K tape and wire checks cover native W2 acceptance separately.

Receipt: `guard-live-hc-f9b8aa6c-candidate-retry01`. The running executable
matched the ROCm 10.2/LLVM 24 `q4_lite` gfx1031 build. The engine retained the
552-matrix arena, 2,881 resident slots, and direct dense at T4096. The model,
c2560 expert budget, 200K Q8_0, native W2, direct SSD PLE and default code paths
did not change. The unit is back to `inactive`; its next start selects the HC
profile through `96-rdna2-hc-norm.conf`. Remove only this drop-in and reload the
user unit to select `e5561ed2` again via the preserved `95-rdna2-prefill.conf`.

### Reprofile of the production ELF

32K untraced one-shot ABBA with c2560, the arena on in **both** arms, and the same
32,745 fresh IDs, Q8_0/200K, native W2 and greedy seed. The variable is the existing
GDN recurrence plus direct dense FP16 quantization, excluding CONVL2:

| | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Prefill tok/s | 1,068.13 | 1,168.52 | 1,188.25 | 1,061.90 |
| Decode tok/s, 64 IDs | 80.04 | 83.31 | 81.65 | 84.77 |
| Min free VRAM (MiB) | 1,676.63 | 1,732.49 | 1,776.18 | 1,844.42 |

**+10.6% prefill** at the throughput midpoint; TG ranges overlap. All 64 generated
IDs and W2 29/33 match; all guards passed. Receipt: `deployed32-{a1,b1,b2,a2}`.
The candidate trace at **1,184.48 PP** sums to 27.462 s in kernel spans, not wall
time. Q5_K MMQ spans 5.008 s, Q6_K 3.416 s, four expert formats 5.396 s, selected
Q8 attention/merge 4.111 s, HC 1.917 s, GDN 1.387 s, scoring/selection 0.828 s and
weight gather 0.469 s. 32-query batches account for 3.652 s in the Q8 chunk kernel;
small-query decode and tails use a different share. Of the Q6 time, 1.998 s is in
720 products with 64×64 workgroups (8,192 output columns, 4,096 tokens in the
pinned 128×64 tile). Matching the quantizer and tensor K reduces the tested
Q6 specialization to 70 full K2048 products and 0.846 s of span.
Receipts: `deployed32-btrace`, `profile-focus.py`, `write-focused-profile.py`.

Changing the expert-cache budget is **not** a numerical A/B control. Across c1792 →
c2560, sampled 32K prefill residuals match but the first verify logit row differs
(first vocabulary ID 0, same argmax). To isolate decode from prefill, cold-restored
**the same** 32,745-cell SAVE on the same production ELF with adaptation frozen.
The first row still differs with `--pcie-frac 0`; forcing staging of the misses on
GPU with `--pcie-frac 1` makes all 248,320 logits byte-identical across cache sizes.
This isolates the observed drift to CPU/GPU miss placement, not the prefill kernel
or checkpoint payload. CPU native i-quant experts quantize to Q8_K, while GPU W2
resident experts read Q8_1; they are different activation images. The diagnostic
kept the same 64 continuation IDs and W2 29/33 in all four arms; it does not license
changing the production PCIe policy. Receipt: `guard-placement`.

The independent 65,515-ID tape also checks the deployed c2560 pair. In both
free and teacher-forced runs, all 64 verifier logit rows match; the forced
pair also matches every captured route and sampled residual word. Free output
IDs and W2 30/32 are identical. The unforced diagnostic reads 1,046.00/1,116.69 PP
with dumps enabled (one pair, not a second throughput ABBA). At c1792 on the same
forced tape, residuals and routes still match c2560; logits differ from row 0
and the first target top-1 difference is at position 65,565 (`599` vs `1144`).
The forced sequence is identical by construction, not a free-decode parity claim
across placements. Receipts: `deployed64-{a,b,forced-a,forced-b}` and
`same-elf64-c1792-forced-b`.

## Follow-up kernels

- **SwiGLU→Q8_1 fusion:** Real T4096 layer 16 first changed DS4 byte 72,722 (`b0`
  vs `af`). LLVM 24 contracted the final multiply of SwiGLU into the sum of four
  FP32 activations, skipping the rounding that stock gets from the FP32 store.
  A local `#pragma clang fp contract(off)` restores that boundary (CPU witness:
  FP16 `0x3cb0` vs `0x3caf`). The corrected probe matches all used D4/DS4 bytes
  and all checked FP32 down words on layers 0/8/16/24; finite ties, signed zero,
  subnormal and nonfinite fixtures also match. It saves ~0.3–0.4 ms per resident
  layer chain; extrapolating over 320 layer calls at 32K predicts only ~0.1 s.
  The private build confirms both fused kernels engage. The 32K ABBA is 1,154.50 / 1,192.34
  PP stock vs 1,179.85 / 1,194.27 fused; all 64 IDs and W2 28/35 match. The ~0.1 s
  leaf estimate is below the A/A spread; no production dispatch change.
- **Ragged vs typical width:** Real T4096 layers 8/16 show ~1.6–2.1% for a sparse
  worklist with stock width, not for the typical-width heuristic. On the *real*
  512-row append after reuse of 32,745, using mean routed width for tile selection
  yields ~6.48 → 5.80 ms and ~6.80 → 5.60 ms respectively with the same rectangular
  grid policy; the ragged list trims these to ~5.68 and ~5.41 ms. Full FP32 output
  matches. Private wire ABBA of 128/256/512/1,024 appended rows matched all 8 IDs and
  W2 counts per length; the repeated 512-row arms overlapped at ~0.84–0.86 s once
  warm. The 1.84 s first-A outlier is not a speed baseline. No dispatch change.

- **Aligned DS4 LDS reads:** Give LLVM the existing 16-byte LDS alignment in the
  J64 direct-slot Q4_K down body, without changing panel layout, ingress, dot or order.
  The LLVM 24 object uses 64 instead of zero 128-bit LDS reads and 117 instead of 213
  static waits; registers rise from 233 to 254 VGPRs, scratch stays zero. On actual
  T4096 routes from layers 16/24, all 67,108,864 FP32 down words per layer match stock.
  Isolated direct down drops 7.534/7.515 → 6.698/6.677 ms; whole direct chains are
  ~18.34/18.26 ms vs ~18.73/18.57 ms for grouped stock. This is a leaf gain, not an
  engine speedup. Isolate the same compiler hint against gathered MMQ before deciding
  whether direct-slot dispatch pays. Receipt: `campaign/native-next-tile/guard-aligned`.

- **Gathered alignment counterfactual:** With the stock grouped launcher/grid at
  L16/24, the Q4_K LDS alignment reduces the down product 6.63/6.56 → 6.20/6.16 ms,
  GU unchanged, and the total chain ~18.73/18.59 → ~18.28/18.17 ms. All 100,663,296
  GU+down words per layer match. This slightly beats the aligned direct-slot chain
  of ~18.34/18.26 ms in separate runs. The analogous IQ4_XS grouped down at layer 8
  regresses from ~5.18 to ~5.24 ms. Even if the grouped Q4_K leaf win carried over
  in full, eight chunks × sixteen layers × ~0.4 ms is only ~0.05 s at 32K. Keep
  both as evidence, not as pinned-dependency forks in production. Receipt:
  `campaign/native-grouped-align/guard-grouped`.
- **CTA K128 Q4_K decode-once loses to the aligned pin:** On real L24/T4096,
  RX 6700 XT gfx1031, ROCm 10.2 / LLVM 24, both arms replayed the same 16
  resident grouped weight and stock DS4 snapshots. The candidate kept the
  original DS4 sums and ordered pair epilogue. All **67,108,864** original-slot
  FP32 words matched and both arms left **16,384** bookend bytes intact.
  Isolated down ABBA: aligned **6.229 / 6.222 ms**, K128 **6.506 / 6.499 ms**
  (**4.45% slower** by median). Static J64 shows 249 → 223 VGPRs, the same
  six barriers and zero scratch, and no repeated nibble extraction in the
  inner loop. However, the extra **327 MiB** of logical LDS stores is an
  address-count estimate; static 128-bit reads rise 64 → 96 and waits
  114 → 138. The replay does not isolate the cause of the slowdown. The
  guard passed without fresh diagnostics; four VRAM samples do not bound
  the short preparation peak. Reject this stage-expanded X schedule; no
  full-chain or engine trial. Receipt in the sibling run
  `phoenix-q4-cta-k128-01/guard-l24-01`.
- **Q8_0 pre75 striping:** NC8 → NC4/2 lowered static VGPRs from 115 to 103/98,
  fixed LDS unchanged. Full partials and merged output are byte-identical across
  synthetic 32/64K and masked/tail cases. At 32 queries and no missing pages,
  ~372 → 393/463 µs, a regression. NC4 gains in the synthetic masked case
  (~192 → 178 µs), not the dominant production case. Receipt: `guard-qsa-stripes`.
- **Dense Q5_K DS4:** Original Q5_K weight, T512 FP16 activation from the 64K tape;
  all 4,194,304 FP32 outputs, DS4 bytes, and guard canaries match. Dense-specialized
  128×64 single-stage product is ~1.293 ms vs 1.322–1.331 ms pin; dual-Y/LDS
  panels avoid two barriers per iteration but run ~1.301 ms. Compact 64/32-row
  arms regress to ~1.48/1.90 ms. Removing static spills helps less than expected;
  check genuine T4096 before any change. Receipt: `dense-q5-dualstage/guard-T512-*`.
  On the genuine first T4096 chunk of the independent 64K tape, layer 0
  `attn_qkv.weight` (first 8,192 rows of the fused Q5_K tensor, no gate rows)
  matches all 33,554,432 FP32 outputs and 9,437,184 DS4 bytes. The single-stage
  product takes 10.09–10.15 ms vs 10.38–10.41 ms pin; including direct DS4,
  10.28–10.30 vs 10.54–10.58 ms. Dual-Y loses to the simpler candidate;
  compact tiles still regress. Even 2.6% over the entire 5.15 s Q5_K bucket
  would save only ~0.13 s on 32K, an optimistic estimate. Do not fork dispatch
  on this leaf alone. The real Q5_K and Q6_K T4096 operands are kept in
  `dense-capture/inputs/dense-t4096-e5561ed2-01`; receipt:
  `dense-q5-dualstage/guard-realT4096-ld8192`.

- **Dense Q6_K D4:** Layer 3 `attn_q.weight` at T4096, K2048, N8192 from the
  same true first chunk. Keep the existing FP32 D4 scales and pinned K order;
  stage both 128-code activation halves in LDS. All 9,437,184 D4 bytes and
  33,554,432 FP32 words match, including edge/stride canaries at ld8192 and ld8200.
  The product drops ~12.1 → 10.77 ms (11%) with zero scratch and 225 → 168 VGPR
  in the offline ISA; replacing the 70 eligible products would save about
  0.09 s at 32K if the leaf gain carries over, before measuring E2E. Unlike Q5_K, the
  single-stage specialization alone barely helps. Receipts:
  `dense-capture/q6-isa/guard-q6-T4096-{8192,8200}`.
- **Q8_0 LDS query layout:** The XOR of two float4 tiles per alternating four-lane
  group, and a planar float4 layout, match all synthetic pre75 partials and merged
  outputs at 32/64K with and without missing pages. The XOR arm changes only the
  shared-memory addresses, not the input operands or dot order. At 32 queries,
  unmasked spans are ~375 → 351 µs (32K) and ~370 → 353 µs (64K); the masked 64K
  case also improves (~187 → 172 µs). Single-query time overlaps the stock range
  and is not qualified for a dispatch change. Receipt: `guard-qsa-layout`.
- **Q8_0 locality on real IDs:** Last two chunks, layer 9, selections are sorted,
  unique and causal. Neighboring query Jaccard medians are 0.435/0.334 at 32K/64K,
  but the median overlap **in the same ordered 64-cell stripe** is only 14.7%/11.9%.
  A 32-query batch uses each unique cell a median 5.879×/4.624× over the full
  selection, not per stripe. Reusing the global union needs mappings back to the
  original stripe and slot for every query to preserve all three reductions; a
  same-stripe-only optimization cannot recover the union ceiling. Measurements are
  about cell IDs, not cache hits or DRAM traffic. Receipts: `qsa-real-{32k,64k}`,
  `q8-attn/real-locality.py` and the real selected-ID tapes.

- **MoE decode-once outside the CTA:** A group-local slab holds the pinned IQ
  GU decode panels, padded to 16 B. The prepass reads original slots once;
  all token tiles then load the same decoded panel with aligned copies. Down
  is unchanged. At true T4096, layers 0/8/16 match all 67,108,864 final down
  words each. Counting the prepass, the chain takes ~19.69/19.50/20.13 ms vs
  ~18.64/18.67/18.70 ms gathered stock, and is slower than decoding each tile
  from the slot in the same leaf. The slab budget is 64 MiB, not production
  storage. Reject this extra global round trip at these group widths; it does
  not reject register/LDS-only decode reuse. Receipt: `guard-decoded-iq`.
- **HC norm/cast and ordered write/norm:** Synthetic T1/17/512 passes complete
  residual, `xn`, FP16, mix and canary checks on gfx1031. Both modes also
  match all 16 output IDs, W2 6/9, sampled residual, routes and target logits
  on the first T4096 chunk at c2560. Dual output (mode 1) uses the same software
  half conversion as the split path; bulk conversion falls ~55 → 1 ms in the
  short trace. Ordered write + norm (mode 2) additionally consumes the rounded
  FP32 residual and starts the dot at the first square, not the second. Its
  short trace replaces 78 writes/norms; PP 1,075 vs 1,131 stock and 1,138 mode
  1, with unrelated trace buckets also moving. No long E2E claim from those
  traced runs. Receipts: `guard-hc-leaf`, `hc-short-{0,1,2}`.
- **Q8_0 real selections, synthetic values:** With actual late 32K/64K selected
  IDs and synthetic queries/K/V, exact direct query float4 loads and exact
  two-dimension V folding give larger gains than just swapping the LDS banks.
  Against ~381/390/394 µs stock on three held-out 32-query windows, bypassing
  query LDS takes ~336/342/343 µs, while XOR query layout plus paired V
  takes ~326/325/327 µs. Paired V reads two codes and shares their half scale;
  it preserves each output's original ascending-cell FMAs. Every partial and
  merged output byte matches in the replay. This does not yet show engine
  engagement or speed with real KV contents. Receipt: `guard-qsa-layout-real`.

- **Q8_0 arithmetic corners:** Direct query plus paired V matches every partial
  and merged byte for both masked and dense synthetic fixtures after injecting
  signed zeros, subnormals, infinities, NaNs, and `-128` in Q8 codes. These are
  targeted exceptional inputs, not an exhaustive nonfinite proof. It takes
  ~295–300 µs vs ~383–384 µs on the dense 32-query fixture and ~152–153 µs
  vs ~189 µs with masking. Receipt: `guard-qsa-corners`.
- **Dense Q5_K aligned DS4:** Applying the 16-byte LDS alignment alone to the
  fixed dense tile changes code generation; explicit aligned four-word reads
  improve it further. Original layer-0 QKV weights and the genuine T4096 input
  match all 33,554,432 FP32 words at ld8192 and ld8200. At either stride, pin
  ~10.38 ms, aligned single-stage ~9.27 ms, explicit wide single-stage ~8.86 ms;
  the wide dual-stage is slower (~9.56 ms). On the production 32K trace, the
  exact N8192/K2048/T4096 predicate can cover 210 products / 2.173 s. Transferring
  the leaf ratio would remove ~0.32 s of GPU span, not yet measured E2E; other
  Q5_K products require separate coverage. Receipts: `dense-q5-wide/guard-wide-*`.


- **Dense Q6_K integrated:** The covered 70 T4096 products hit the private
  kernel for 0.755 s, replacing ~0.84 s of pinned launches. The 32K forced pair
  matches sampled residual, routes and target-logit bytes; all 64 free IDs and
  W2 29/33 match. Dump-free A/B/B/A was 1,043.63 / 1,167.52 / 1,156.83 /
  1,140.20 PP. The A/A spread is far bigger than the ~0.09 s measured GPU
  savings. Do not promote this shape alone based on the E2E series. Receipts:
  `q6-engine-trace-{0,1}`, `q6-engine-{a1,b1,b2,a2}`.
- **HC up→mix fusion:** On original layer-0 Q6_K attention and FFN weights
  with synthetic `lo` and `xn`, the dual-stage tile remaps weight rows to 32
  adjacent dimensions × 4 HC streams. The stock pinned FP32 gate words and all
  mixed images (FP32, activation 16-bit, FP16, optional BF16 low) match at T4096
  and T4073; all canaries pass. Prepared D4 up+mix takes ~1.89–1.90 ms vs
  ~2.67–2.68 ms stock. The round trip of the 128 MiB gate image per T4096 half
  is gone; 640 eligible trunk pairs make this ~0.5 s of potential 32K savings
  if transferred. The private 32K c2560 integration engaged all 640 trunk
  fusions, leaving the 16 NextN mix calls unchanged. It matches forced logits,
  expert routes, sampled residuals, all 64 IDs and W2 29/33. The sum of the
  affected Q6_K grid bucket and mix bucket fell **2.658 → 2.208 s** (includes
  unmatched Q6_K launches); the 1,140.58 → 1,159.13 traced PP pair does not
  qualify wall time. Receipts: `hc-upmix-cpu/guard-{attn,ffn}` and
  `hc-upmix-trace-{0,1}`.
  A new private gfx1031 ELF stacks the same fusion on released HC norm
  `f9b8aa6c`; the build contains both kernels. The qualification runner
  requires 640 HC norms in both arms, 640 trunk fusions only when enabled,
  identical forced data, and untraced ABBA/BAAB. Unlike the prior trace,
  this stacked ELF has not run on the GPU. Scratch: `phoenix-hc-upmix-on-hc-01/`.

- **HC ordered write + norm over released HC (leaf):** Use the same
  256-thread FP32 reduction order and software FP16 conversion, but keep the
  rounded residual in registers between the write and norm. In the same
  gfx1031 build against release `gr_write` + `gr_norm_f16`, synthetic T4096
  and T4073 ABBA/BAAB give **2.162 → 1.790 ms** and **2.145 → 1.773 ms**
  (medians of batch medians, resets outside HIP-event intervals).
  All **33,554,432 / 33,366,016 words per image** of FP32 R, FP32 xn and FP16
  match, plus T512 conversion edges and six canaries. Both guards passed;
  the lowest sampled headroom was **10,715.14 MiB** and there were no fresh
  diagnostics. ~0.23 s at 624 eligible writes is a leaf projection, not a
  32K result. A private engine ELF combines the read/upmix and write/norm
  schedules on the released HC baseline. Its runner checks active geometry,
  split fallbacks before PLE and at chunk boundaries, and exact outputs;
  only its build and the trace checker fixtures passed so far. No separate
  deployment flag proposed. Receipts and runner: `phoenix-hc-write-leaf-01/`.
- **Q8_0 swizzle first engine attempt did not engage.** Both traced arms used
  `attn_chunk_kernel_pre75<1,8,true,false>`. The research define was attached
  to `strata_engine`, but the kernel compiles in `strata_kernels`; the faster
  untraced B arms cannot be attributed to swizzling. Use a symbol check on
  the replacement object and require distinct launches before evaluating time.
  Receipts: `q8-engine-trace-{0,1}` and `q8-engine-{a1,b1,b2,a2}`.


- **IQ3_S packed signs:** A register-only `v_perm_b32` schedule cuts the
  J64 decode loop from 2,091 to 1,254 static VALU instructions and VGPRs from
  219 to 207, no extra LDS. L8 GU 11.34 → 10.22 ms and L0 down 5.72 → 5.14 ms
  on real T4096 routes; all 33,554,432 GU and 67,108,864 down words match per
  layer. CTA-local grid+sign LUT is exact but slower than the register-only
  variant; grid-only LUT failed final down parity (L8 slot 10,547 / column 1,788,
  `00000000` vs `bccf1c1a`), so no speed claim for it. Root cause not established.
  Keep only `perm` for further tests. Receipts: `campaign/native-iq3s-lds/guard-*`.
- **32K and 64K routed padding:** On engine-captured routes, simulating a
  uniform compact J64 dispatch gives 10.478M/20.965M useful rows out of
  13.350M/26.681M work rows (78.5%/78.6%). Uniform J32 raises that to 88.8% but
  increased leaf time. The selection, width and original FP32 accumulators are
  unchanged in the measured sign-dispatch leaf. These are row-tile utilization
  estimates, not active-wave counters. Receipts: `qwen4-useful-dots.py`,
  `q8-engine-trace-0/routes.bin`, `deployed64-forced-b/routes.bin`.
- **ROCm 10.2 counter sanity:** `rocprofv3` lists gfx1031 occupancy and LDS
  counters and completes an actual Q5_K replay under guard. But a 4,096-CTA,
  eight-wave dispatch reports `SQ_WAVES_sum` of 32,768–56,542 rather than a
  constant 32,768; several `MeanOccupancyPerCU` values are >6,000. Treat these
  derived occupancy readings as invalid for this experiment. Keep separate
  ISA resource counts and HIP-event timings; do not infer achieved occupancy
  or attribute the speedup to bank conflicts from these counters alone.
  Receipts: `guard-pmc-{list,q5}`, `pmc-q5/`.
- **HC norm/cast long screen:** Scratch mode 1 (dual output only) reached
  **1,205.06 and 1,208.08 PP** at c2560 on the 32K tape, versus **1,173.65 and
  1,187.39 PP** stock on the same ELF. All 64 IDs and W2 29/33 match. This first
  untraced milestone crossing is in a research worker, not a deployed result.
  The 64K, persistent state and release-candidate gates remain. Mode 2 is not
  needed for this gain. Receipts: `hc32-{a1,b1,b2,a2}`.

- **HC norm/cast 64K holdout:** On the same scratch ELF and c2560 profile,
  untraced A/B/B/A at 65,515 tokens was 1,068.18 / 1,143.97 / 1,180.56 / 1,186.71
  PP. The A/A spread straddles the candidates, so this does not establish a
  64K speedup. Greedy IDs and W2 30/32 match in all four arms. The separate
  teacher-forced pair also matches sampled residuals, routes and target-logit
  bytes. Receipts: `hc64-mode1-{a1,b1,b2,a2,trace-0,trace-1}`.
- **Narrow HC release candidate, 32K:** With the T≥512 gate, the traced
  forced pair matches the same three byte-level checks and confirms 0/640 new
  norm launches. Stock spends 0.764 s in `gr_norm_kernel` and 0.442 s in
  `to_f16_kernel` (688 casts); the candidate spends 0.763 s across its 16 old
  and 640 new norm launches and removes 640 casts. Total kernel spans fall
  27.647 → 27.139 s; the trace pair is not a wall qualification. Untraced ABBA
  gives 1,193.14 / 1,208.07 / 1,087.37 / 1,176.77 PP and exact IDs/W2 29/33.
  The slow second B cannot be discarded without a cause. Repeat timing before
  enabling the opt-in in production. Receipts: `hc-norm-release32-*`.
- **Q8 reuse bound with fixed reduction stripes:** On the layer-9 selected
  lists from the final two chunks, only 9.25% / 7.85% of row reads are redundant
  between pairs of adjacent queries within the *same* original 64-cell stripe
  (32K / 64K). For four queries this is 18.32% / 15.83%. Whole-list dedup would
  raise those four-query bounds to 48.83% / 42.82%, but a kernel must still write
  each contribution into its original stripe and slot. The counts measure logical
  duplicate cell addresses, not DRAM savings. Receipt: `q8-attn/stripe-roof.py`.
- **QSA cross-stripe pairing (CPU bound):** Pair consecutive queries on the
  same late layer-9 T4096/tail tapes, letting each CTA pair *one whole original
  stripe* of A with one of B. In 4,084/4,085 pairs at 32K/64K, the original
  same-stripe duplicate rows are **9.25% / 7.85%**; a shift estimated from five
  pivots reaches **9.94% / 8.23%**, and even the best cyclic shift per pair
  gives **11.76% / 9.77%**. Do not build a cyclic-shift kernel for that bound.
  An optimal one-to-one stripe permutation raises the logical ceilings to
  **19.74% / 16.63%** (whole-list **28.15% / 23.89%**). It can preserve the
  slot and stripe index of every query's reduction, but achieving these
  numbers on device requires pairing metadata and K/V reuse without extra
  score/accumulator traffic; no device speed or cache-hit claim. Sorted IDs
  make the positive overlap edges monotone. A sparse linear DP after exact
  intersection uses at most 65 edges/pair and matches the dense assignment
  oracle across all 8,169 pairs. At most 32 shared packed rows per stripe
  pair retains **16.90% / 14.71%** of total logical reads as duplicates but
  would add 17 KiB LDS for both K and V before other storage. Measure a
  bounded reader against direct-Q/V2 before adding a device planner. Receipt
  in sibling run `phoenix-qsa-stripe-pair-01/`.
  Contiguous common runs of at least four cells retain **19.43% / 16.33%**
  of logical V-row reads, equivalent to **9.72% / 8.17%** of raw K+V bytes
  if only V is shared. A reference A-only/B-only/shared schedule checked
  both original fold orders; its metadata (including stripe lookup) averages
  **8,145 / 7,853 bytes per 32 queries**. This suggests an oracle V reader
  can test register reuse in four-cell groups without a raw K/V LDS slab.
  It would need two live accumulators and pay for score execution and dispatch
  mapping; neither the schedule nor the byte counts predict latency.

- **QSA joint K+V sharing, oracle reader (partial):** One CTA pairs original
  stripes, reuses packed K at matching ranks, and reads V once in common runs
  of at least four cells. It scatters the scores to the original slots and
  keeps each value fold in slot order. No global K/V expansion. CPU checks
  cover all 8,169 selection pairs; packed metadata averages **7,717 / 7,398
  bytes per 32 queries** at 32K/64K. On the RX 6700 XT, the same-ELF direct-Q/V2
  control and oracle match all **4,361,216 scratch words** and **131,072
  output words** per capture. Both full outputs match the captured attention;
  masked pages, empty/short stripes and width corners also match each other.
  The full-tape ABBA midpoints are **289.55 → 278.60 µs (−3.78%)** at 32K and
  **290.53 → 283.60 µs (−2.39%)** at 64K, for the chunk kernel alone. The corner
  fixture has slower oracle timings in both arms (single-repetition batches;
  not a throughput estimate). The guard passed all four runs; minimum free
  VRAM **10,440.83 MiB**, no fresh diagnostics. Planner, upload and merge are
  outside timing. Only **~11 / 7 µs** per launch are available to pay for
  metadata generation and extra dispatch cost on these tapes, or ~0.112 /
  0.142 s total if the kernel delta transfers to the 32K/64K launch counts.
  Do not implement a device planner for this reader on the leaf gain alone.
  Revisit if an existing selection stage can expose reuse almost for free,
  or a reader saves substantially more against the same direct-Q/V2 control.
  Evidence: `phoenix-qsa-kv-reader-01/guard-{32k,64k}{,-corners}-01`.

- **Fixed-placement HC state:** At c2560, the narrow release candidate and
  control produce identical committed trunk/draft SAVE digests after 32K STOP
  and again after the continuation. Rewind and same-process restore passed in
  both arms. Cold 0→1 and 1→0 then reuse 32,745 cells, yield the same 64 IDs and
  W2 29/33. This clears the state gate, not the throughput gate. Receipts:
  `hc-norm-promote/guard-state-{0,1,cross}`.
- **Repeated HC timing on the release candidate:** 32K B/A/A/B/A/B/B/A
  with the same ELF, c2560 and no dumps: adjacent pairs were
  1,166.47→1,169.57, 1,164.18→1,197.68, 1,183.31→1,196.79, and
  1,111.22→1,209.48 PP. Arm medians **1,165.33→1,197.24 PP (+2.74%)**;
  the largest pair includes a slow control, so keep the earlier failed timing
  pair and the full range in evidence. TG ranges 71.47–83.77 vs 77.98–85.24;
  TG medians 82.88/80.66, no change to the decode path. All arms matched the
  64 greedy IDs and W2 29/33 and had at least 1,655.78 MiB free. This supports
  the 32K opt-in, not a 64K speedup or a universal 1,200 PP guarantee.
  Receipts: `hc-norm-holdout32-{a1,a2,a3,a4,b1,b2,b3,b4}`.
- **MoE pointer-only reuse on the real arena source:** First T4096 chunk, all
  1,310,720 routed rows on GPU across 40 layers. The probe checks the complete
  GU, H, Hq and Dm images of one later group per format pair (layers 0/8/16) and
  the preceding Dm row before/after aliasing. All bytes match, as do sampled
  residual and target logits. This changes neither backing nor the loan.
  A separate compact-layout ELF preserves the logical NextN/PLE widths and
  can remove 176.93/353.82 MiB from the T4096/T8192 *carve*. Borrowed backing
  remains allocated; do not report those figures as free VRAM. Receipts:
  `phase-arena-short-{0,2}`, `goal/moe-phase-reclaim/`.
- **IQ3_XXS sign permute:** On real L0 T4096, all 33,554,432 GU and 67,108,864
  original-slot down words match the pinned MMQ. Packing the seven sign bits
  plus parity into `v_perm_b32` selectors (all 131,072 CPU codebook/sign cases
  checked) reduces its GU from ~10.9 to ~9.7 ms and total replay chain from
  ~18.7 to ~17.4 ms. The down kernel is unchanged; combine with the IQ3_S
  sign decoder only behind separately proven dispatch and state gates.
  Receipt: `campaign/native-iq3xxs-perm/guard-perm`.
- **Four-channel Q8 value pack loses to two channels:** On dense synthetic
  32-query/2051-cell input, direct-Q plus V pairs runs ~289–290 µs vs
  ~342 µs for direct-Q/V4 and ~378–382 µs stock. All partials and merged bytes
  remain exact in the finite, exceptional and masked fixtures. Fewer packed
  loads do not, on their own, justify concentrating the fold on 64 threads.
  Keep V2 for integrated evaluation. Receipt: `guard-qsa-v4`.

- **Engaged Q8 pair in the engine:** On gfx1031/c2560, the corrected build
  defines the experiment at both the prompt dispatch and kernel build targets.
  Direct query loads and two value channels per thread replace 10,230 calls
  at 32 queries, saving **3.872 → 3.022 s** in that chunk symbol. The decode-size
  1/2-query and ragged 9-query symbols stay on the original path. The forced
  32K pair matches every captured route and target-logit byte, sampled residuals,
  all 64 IDs and W2 29/33. The traced PP pair (1,129 / 1,211) is diagnostic;
  TG varied 66.35 / 16.28 and is not a decode result. Require untraced repetition
  and SAVE/RESTORE on the release build before enabling the path. Receipts:
  `q8-pair-cmake-{0,4}`.
- **Fully fused grouped GU→Hq:** Remap gate/up into the same CTA so it writes
  the pinned D4/DS4 image directly, no global GU/H round trip. On actual T4096
  for L8 and L16, all 33,554,432 GU words, 16,777,216 H words, 18,874,368 Hq
  bytes and 67,108,864 down words per layer match, including canaries and a
  separate finite edge fixture. Full chain saves only ~0.16–0.20 ms at L8 and
  at most ~0.08 ms at L16; GU→Hq savings are ~0.20 and ~0.12 ms. This is less
  than the earlier detached SwiGLU→Hq savings on these captures. Do not ship
  it for speed. Revisit only if direct expert addressing or smaller memory
  loans benefit from writing Hq at the tile boundary. Receipts:
  `campaign/native-fused-gu/guard-{8,16,edges}`.

- **Q8 untraced prototype holdout:** Same ELF, c2560, REC_DIRECT (before HC),
  32,745 fresh IDs, A/B/B/A **1,141.72 / 1,158.52 / 1,182.29 / 1,155.18 PP**
  (arm midpoints **1,148.45 → 1,170.41**, +1.91%). Both B runs engaged and
  beat their adjacent controls; all 64 IDs and W2 29/33 were exact. TG ranges
  overlap (62.94–81.04 vs 73.85–81.76). This is one untraced prototype series,
  not a benchmark of the cleaned candidate stacked on HC. The latter builds
  on gfx1031 and passes the 53-case CPU admission check; independent review
  found no source-level blocker. Require release A/B and persisted state.
  Receipts: `q8-pair-wall32-{a1,b1,b2,a2}`, `q8-pair-with-hc/`.
- **Real Q/K/V attention holdout:** Capture layer 9 after KV population on
  the 32K and independent 64K tapes (28,672 and 61,440 backed cells), with
  FP32 Q, original Q8_0 codes/scales, selected IDs and step metadata. Each
  32-query replay matches all 131,072 captured pre-FWHT attention words and
  the stock partial scratch image. Direct-Q/V2 takes **294 / 290–291 µs** vs
  **372 / 372–374 µs** stock; direct Q alone ~320–324 µs, V4 ~332–344 µs.
  This is actual input arithmetic and addressing, but isolated leaf timing.
  Receipts: `q8-attn/real-tape/guard-{32k,64k}`.
- **Smaller shared MoE carve:** The guarded c2560 forced pairs match residuals,
  logits, 64 IDs and W2 29/33 at T4096 and T8192. The tested implementation
  uses 438,306,816/876,611,584 bytes instead of 623,830,016/1,247,618,048 for
  the shared region, with the old logical PLE/NextN widths. Loans remain
  1,377/2,211 slots in the two pairs; no physical VRAM goes back to the host.
  Diagnostic timing does not show a speedup. Test a reduced *loan* separately
  to learn whether more resident experts improve T8192. Receipts:
  `phase-reclaim-{4096,8192}-{0,1}`.
- **Quantized QSA scorer (CPU only):** On four archived live 16K/17K indexer
  matrices, absmax quantization in 32-value panels changes the provisional
  selected block set on 1,019/1,024 query rows versus an FP64 dot oracle.
  It is not a replacement scorer. A possible conservative screen bounds the
  dot error by `||e_q||₂ ||k||₂ + ||q_hat||₂ ||e_k||₂` per panel, plus a rounding
  allowance. Refining blocks whose upper bound reaches the required rank of
  the lower bounds includes every oracle candidate, with ~24.7–25.5% median
  of complete blocks needing refinement. This does not yet model pinned
  FP32 evaluation, nonfinite ties, GPU interval arithmetic or its overhead;
  keep the original scorer and weighted cell selection. Receipt:
  `q8-attn/score-screen/cpu-report-refined.txt`.

- **IQ3 packed sign decode, integrated scratch:** On the guarded 32K c2560
  forced pair, all 3,982 qualifying grouped launches switched to the alternate
  symbol; sampled residuals, routes, full kept target logit rows, 64 IDs and
  W2 29/33 match. Covered span **2.497 → 2.441 s** hides a format split:
  IQ3_S GU **1.417 → 1.337 s**, IQ3_S down **0.370 → 0.332 s**, but IQ3_XXS
  GU **0.710 → 0.771 s** on this run despite the faster isolated layer-0
  replay. No production qualification; isolate IQ3_S if repeating and do not
  treat the two formats as interchangeable. Receipts: `iq3-perm-trace-{0,1}`.

- **Wide DS4 on the rest of dense Q5_K:** At T4096, real L0 gate (4096×2048)
  falls **5.18–5.19 → 4.44–4.45 ms** and SSM out (2048×4096) **5.28–5.30 →
  4.48–4.52 ms**. Both use the original GGUF and independent operands captured
  at the projection; the gate shares QKV's FP16 input, SSM uses post-recurrence
  `y_h`. Both normal and padded stride match DS4 and all product/guard words.
  A true T4073 tail (not cropped) also matches all bytes, but improves only
  ~1.5–2% for gate/QKV and ~1% for SSM out, so keep the pinned tail. The three
  full shapes account for 630 launches; the leaf deltas imply ~0.64 s at 32K
  before engine engagement or wall timing. Receipts:
  `dense-q5-coverage/guard-{gate,qkv,ssm-out}-*`.

- **Wide Q5_K integrated trace over HC:** On the guarded gfx1031 32K pair
  (c2560/T4096, 200K Q8_0, native W2), all **630** full products switch to wide
  Q5_K (210 per shape). Both arms keep **90** pinned T4073 products and **640**
  exact HC norm launches. The sampled residuals, routes, teacher-forced logits,
  64 IDs and W2 **29/33** match. Minimum free VRAM was **1,618.02 / 1,674.66
  MiB**, with no fresh diagnostics.

  Median per-launch spans for QKV/gate/SSM out fell **10.37→9.03**,
  **5.19→4.54**, and **5.31→4.60 ms**, but the **raw** 630-launch sum rose
  **4.933→5.629 s**. Both arms include very long recorded spans (one pinned
  gate **521 ms**, one wide gate **821 ms**; several other kernels exceed
  100 ms). Trace wall prefill also fell from **1,097.15 to 1,078.67 PP**.
  The typical leaf improvement does not justify discarding slow runs or claiming
  an E2E gain. Use untraced, balanced-order timings and state parity before
  considering promotion. Receipts: `q5full-01-q5full-trace-{a,b}`.

  The first untraced control finished at **1,138.57 PP / 81.51 TG**; then the
  guard stopped the first wide arm before completing prefill at **1,160.65
  MiB**, from **11,308.82 MiB** at launch. Free VRAM dropped by about **558
  MiB** early in startup, before the wide path; idle free VRAM after the stop
  was about **10,758 MiB**. There were no fresh memory diagnostics. The
  profiled wide arm previously passed at **1,674.66 MiB**; the timing stop does
  not prove a candidate allocation regression or a speed difference. No other
  timing leg or state arm ran. Keep the floor and placement; wait for sustained
  idle headroom comparable to the completed trace and retry with new tags.
  Receipts: `q5full-01-q5full-{a1,b1}`.

- **Additional dense Q5_K X/Y-wide RECON:** On Phoenix (gfx1031, ROCm 10.2 /
  LLVM 24), the same-build **pinned / wide-Y / X/Y-wide with per-product
  prepack** medians for direct DS4 + product were **10.518 / 9.860 / 9.435 ms**
  (QKV), **5.353 / 4.986 / 4.832 ms** (gate), and **5.496 / 5.110 / 4.887 ms**
  (SSM out), on original layer-0 GGUF and captured T4096 operands. All
  **58,720,256 FP32 words**, active DS4 bytes and tested canaries match. The
  receipt covers `ld=N`, not strided output or the tail. All three guards
  passed with no fresh diagnostics. The 4.02% reduction over this wide-Y
  control projects to **0.168 s** at 210 triplets, not measured 32K wall time
  and not a comparison with the earlier faster wide-Y leaves. The QKV panel
  grows from 11,534,336 raw to 18,391,040 packed bytes; do not keep expanded
  model weights resident. Materializing X in its stock layout (arm 9) is
  slower than the transposed prepack on all three shapes in the X/Y receipt.
  The row-first variant (arm 13) is exact but slower than arm 11 on all three
  projections in its own receipt; close it. Retain the prepack as a control
  for a direct, in-CTA X loader, not a deployment candidate. Evidence in the
  sibling run `recon-rdna2-dense-prepack.j2mS44/{guard,xwide/guard,rowfirst/guard}`.

- **Direct Q5_K X transpose in CTA (exact, below continuation gate):** Load
  the original Q5_K blocks and write a permuted, padded X layout directly to
  LDS, with no global backing or prepass. At T4096/QKV/ld8200 on gfx1031,
  compare against the original fast wide-Y device binary in the same replay.
  All **33,554,432 FP32 words** per arm, **9,437,184 DS4 bytes**, DS4 guards
  and stride/edge canaries match. Product medians **8.893 → 8.713 ms**;
  direct DS4 + product **9.044 → 8.863 ms (2.00%)**, four adjacent pairs in
  favor of direct X. The original pin's first product batch was **13.026 ms**
  vs **10.416 ms** in reverse; both are retained. The guard passed with
  **10,344.91 MiB** minimum and no fresh diagnostics. The QKV delta would
  cover only ~0.038 s over its 210 products at 32K if it transfers; not E2E.
  It is smaller than the ~3% gate for extending this schedule. Stop after
  QKV: no GPU result for gate/SSM-out, no engine integration or production
  change. Receipt: `phoenix-dense-direct-x-01/guard-qkv-8200-01`.

- **Low-headroom guard stops:** The next c2560 T8192 compact-loan series
  stopped at **1,494.08 MiB free** in the control before the candidate arm.
  The HC-stacked Q8 32K pair stopped at **1,531.14 MiB** in its pair-disabled
  control (11,020.89 MiB idle at start). Both are below the unchanged 1,536 MiB
  floor, with no fresh memory diagnostics reported. Neither is evidence for or
  against the new dispatch. Wait for higher idle VRAM and rerun matched controls;
  do not test a different cache placement and count it as a c2560 qualification.
  Receipts: `phase-loan-8192-0`, `q8-hc-release-32k-trace-0`.
  After the successful HC live rollout, the Q8 trace retry also stopped in the
  pair-disabled control, before prefill completion: **1,535.82 MiB** despite
  **11,372.94 MiB** free at start and **1,749.95 MiB** early in the run.
  The guard recorded no fresh diagnostics. A high idle reading alone did not
  hold through this run; keep the desktop load low for the full series. No Q8
  candidate ran. Receipt: `q8-hc-release-retry01-32k-trace-0`.

- **HC-stacked Q8 forced parity without ROCprof:** At c2560, the cleaned
  release ELF ran both arms on 32,745 and 65,515 fresh tokens. The pair-on
  launch witness reports the direct-Q/V2 symbol at `n_q=32`, `cap=2051`;
  the pair-off controls do not select it. Both arms match the previous HC
  release's target logits, routes, sampled residuals and all 64 IDs, with
  W2 **29/33** at 32K and **30/32** at 64K. Minimum free VRAM (off/on) was
  **1,584.72 / 1,618.52 MiB** at 32K and **1,584.71 / 1,564.88 MiB** at 64K,
  without fresh diagnostics. These runs show selection and parity, not a
  count of all launches or a repeated speed comparison. Receipts:
  `q8-hc-release-retry02-{32k,64k}-witness-{0,1}`.

- **HC-stacked Q8 launch count and state pass; speed not qualified:** A host HIP
  launch counter (not GPU timing) observes **10,230 / 20,470** successful
  pinned-to-paired replacements at 32K/64K, all `n_q=32`; the other pinned
  geometry stays at 63/62 launches. Forced tensors, routes, IDs and W2 again
  match HC. Both state arms match the installed HC prefill and continuation
  SAVE digests after STOP/rewind. Cold cross-RESTORE works in both directions:
  **32,745 reused + 1 fresh**, all **64 IDs** and **W2 29/33**. The unchanged
  guard passed without fresh diagnostics; minimum sampled free VRAM was
  **1,636.40 MiB** in the count series and **1,588.61 MiB** in the state series.
  Receipts: `q8-hc-release-retry03-{32k,64k}-count-{0,1}` and
  `q8-pair-with-hc/guard-state-{0,1,cross}`.

  On the same HC-stacked ELF, gfx1031/c2560/T4096 with 200K Q8_0 and native W2,
  untraced 32K greedy PP in ABBA/BAAB order was **1,185.61 / 1,220.95 /
  1,153.88 / 1,194.90** and **1,244.93 / 1,010.12 / 1,168.00 / 1,142.28**.
  Arm medians: **1,176.81 → 1,187.42 PP (+0.90%)**; two adjacent pairs favor
  each arm. TG medians **82.59 / 83.01**; one off arm read **46.73 TG** and the
  remaining seven read **82.29–84.14 TG**. All eight arms match all 64 IDs and
  W2 29/33, with **1,605.13 MiB** minimum free VRAM and no fresh diagnostics.
  The timing spread is larger than the median change. Do not promote or
  stage a live Q8 candidate on these results; the HC profile stays in use.
  Revisit with a quieter same-profile repeat and a same-build measured leaf
  discriminator, not the pre-HC prototype timings. Continue wide Q5_K over HC.
  Receipts: `q8-hc-release-retry02-wall32-{a1,b1,b2,a2,b3,a3,a4,b4}`.

### Execution-time tails on Phoenix

In the same 32K prefill interval (first to last dense Q5_K), the union of
recorded kernel intervals was **26.227 / 28.081 / 29.098 s** for earlier HC,
pinned A and wide B. The uncovered portion was **0.868 / 0.828 / 0.916 s**.
A→B adds **1.017 s** within recorded dispatch spans and **0.088 s** outside,
not mostly gaps. Only one queue recorded kernels in that interval. The
**821 ms** wide gate and **541 ms** unchanged rocBLAS spans in B are serial,
24.7 ms apart. A already has **521 ms** pinned Q5_K and **598 ms** unchanged
Q8 attention spans. Earlier HC/A/B totals for dispatches ≥20 ms are about
**0.36 / 1.83 / 3.13 s**. Keep those spans and all arms. A ROCprof interval
is not a count of active cycles, and a quiet dependent queue cannot rule out
an eviction of the whole process.

The installed ROCprof SDK uses BOOTTIME as its host reference, as do KFD
queue events; the journal uses MONOTONIC, and the guard's VRAM samples use
realtime. The old clock offset predates another suspend; these receipts only
bound the new offset to seconds, not enough to join individual events. The
one-shot workers logged listener attachment, not raw KFD evict/restore/drop
counts. There were no fresh guard diagnostics. B had **more**, not less,
sampled free VRAM than A (**1,675 vs 1,618 MiB** minimum); ~2 s VRAM samples
cannot see a millisecond transient. The captured desktop logs establish no
GPU activity and the receipts have no live clocks or per-client DRM engine
counters. Untraced RECON also has unequal first/reverse HIP-event batch times
with >10 GiB free; that does not establish a shared cause.

Reproduce on one pinned A before instrumenting B: collect loss-audited raw
KFD queue events, kernel/copy/runtime traces and paired clock markers; sample
target-card clocks, VRAM/GTT, memory pressure and available per-client DRM
engine counters at 25–50 ms. Correlate with the first reproduced span, or
report non-reproduction. Keep the untraced timing series separate. Reducer,
clock-domain evidence and remaining limits: `phoenix-tail-attribution-01/`.

**One profiled leaf tail correlates with KFD.** With original QKV/T4096
inputs, a live recorder check on gfx1031 found a **126.575 ms** wide-Y
span (same-symbol median **8.910 ms**). The clock-verified SDK paired
KFD records on the same PID and GPU overlap **107.920 ms (85.3%)**:
**12.620 ms SVM** and **95.300 ms USERPTR**. The SDK recorded **61 raw
restore retries** inside the span, but not raw evict/restore endpoints;
no drop record is not proof of complete coverage. There are no captured
overlapping kernels on other queues or copies. Two 50 ms samples inside
show **10,267.23 MiB** free, unchanged GTT and sampled memory-pressure
counters, low busy **6%/3%** and SCLK **138/68 MHz** (2,254 MHz just before).
That clock drop may follow the pause. The recorder sees no positive engine
counter delta on the selected KWin/Xwayland clients in the interval, but
cannot rule out every desktop client. The guard passed without fresh
warnings; no slow batches were dropped. This is evidence for one profiled
leaf tail, not attribution of the older engine tails. Full pinned A still
requires sustained headroom. Launcher, clock join and receipt:
`phoenix-tail-attribution-01/{TELEMETRY.md,leaf-readiness-01/}`.

[Follow-up: exact Fedora/ROCr paths, causal backing probe and the c1792 engine trace](kfd-backing.md).
All five ≥50 ms dispatches in the c1792 replay overlap raw KFD markers by
91.7–99.6%, including a 1.10 s GDN recurrence. This extends the evidence to
engine prefill at diagnostic placement. A separate live c2560 observation
identifies `kcompactd0` migrating both registered expert-arena and USERPTR
pages during a 343 ms suspension. It does not back-attribute the isolated QKV
or every historical tail, or identify who woke the compaction worker.

### Secondary donors: transfer layout, not rounding

The vLLM RDNA2 traces at `160184aa5cc12de3886e1e7e7ade34bf2df25c37` are useful
scheduling evidence, not a numerics oracle. `rdna_w4a8_moe.py` takes symmetric
uint4b8 with group scales, quantizes an entire token once, folds scale per group,
and applies the token scale at the store. Its V620 64×128×16, eight-wave, two-stage
win was against FP16 dequant + dot, not pinned D4/DS4 MMQ. Its native dense W8A8
uses per-channel INT8 weight shadows and a per-token scale, and explicitly reports
teacher-forced drift. Its blocked QSA code is a compressed **indexer scorer** (FP16
DOT2, ReLU/sum, causal tiles), not the selected Q8_0 K/V attention that dominates our
trace. Borrow key sharing and tile scheduling, not those operand images or XOR trees.
The V620 silicon guide at `7298fb9ca46760a2ae4901b14d1f66d8122d4278` shows that
independent loads matter most at low occupancy; static VGPR cuts alone do not
predict it. Our observed DS4-wide-load gain and smaller-Q8-stripe loss are examples.

`edwinbrowwn/llama.cpp-rdna2` at `e194cbdd`: [PR #4](https://github.com/edwinbrowwn/llama.cpp-rdna2/pull/4)
(`7ebde0f4`) widens already-aligned LDS reads, keeps Q5_K wide reads only at J≥64,
and compacts routed tiles. Its synthetic Q4_K/Q6_K and a single TP4 Laguna pair
are not a gfx1031 production forecast. [PR #24](https://github.com/edwinbrowwn/llama.cpp-rdna2/pull/24)
(`e170226c`) avoids materializing Q8 KV to FP16 for dense GQA6 verify; our selected
GQA8 pre75 kernel already reads compressed K/V. Neither path authorizes a different
QSA mask or FP16 input image. [`ik_llama.cpp` PR #2913](https://github.com/ikawrakow/ik_llama.cpp/pull/2913)
(`a4987594`) uses CPU experts and tiled delta-net, removes duplicate dense masks
and aligns pinned CPU buffers. We use sorted selected IDs instead of those dense
masks; the measured GDN schedule here is the ordered FP32 quad2c path, not their tile.

## Historical route and artifacts before consolidation

These directions record the earlier research state. The current qualification and
[deployment receipt](../../CURRENT_PROFILES.md) above supersede their rollout assumptions.

1. Keep the qualified exact HC profile and rollback. KFD notifiers can
   quiesce unrelated work in the process, and raw queue markers cover most
   of several real dispatch tails. A c2560 range/stack trace identifies host
   compaction as an invalidator, and four SVM validates return `-EAGAIN`
   during the 343 ms pause. Combined HOST VMM backing cuts the worst pauses
   in both matched repeats but loses PP, consumes almost all GTT and exposes
   a CLR shader-copy fallback. Selective NoCU recovers SDMA and improves
   the bounded GTT ring versus its own blit control, but TG drops versus the
   registered baseline. A reverse 4 MiB test isolates long-term anonymous
   pin. The isolated full-arena pin removes observed SVM starts in a profiled
   PP bracket, but leaves USERPTR and retry activity, and the natural ABBA
   does not consistently improve the tail. The ring and pinning are not
   production fixes. Guard and desktop stay unchanged; retain every arm. See
   [backing evidence](kfd-backing.md).
2. Use the private Q8_0 demand prototype to test c2560 without reducing
   cache placement. It passes forced and native state checks at 32K/64K,
   but reserves virtual addresses, not physical capacity at 200K. The
   five-candidate stack has three 32K pair wins and one loss; 64K ABBA gains
   6.34% by median, exact IDs/W2 and private state. Adding exact HC norm→D4
   reaches 1,350–1,352 PP in 32K, two matched wins over the stack alone; the
   faster control is 1,317. This is not a production qualification. Do not
   conflate backing and kernel effects. Consolidate the exact compute stack
   separately from any KV placement change, then pair on 32K/64K with
   persistent state and no decode regression. Do not count the draft K/V
   HOST VMM move as production headroom: the physical near-cap pair is exact
   but loses TG. Keep the draft head resident. Hard 200K capacity needs
   physical admission, failure-atomic growth, and a tested RESTORE contract.
3. Keep the exact T4096 arithmetic and NextN append/seal order while
   testing wider scheduling and weight reuse. L0 pair traversal isolates
   this contract: real L0 replay saves 681 H2Ds, with exact tensors but no
   timing win in the forced screen. Extend only for a material critical-path
   saving, not the raw transfer sum. QSA sharing must retain original
   stripes, slots and merge order. The exact K/V reader saves only 7–11 µs
   before device planning; revisit only with cheaper metadata or more reader
   gain. At ~1,267 PP, 1,500/2,000 PP still requires ~4.0/9.5 s less wall time
   on 32,745 IDs. Use measured critical-path time to choose the next experiment.

Artifacts under `~/.cache/opencode-tmp/opencode/polystrata-runs/`:
`recon-strata-rdna2.dK3VW0/` (operator RECON), `H-qwen4-decode-roofline/` (donor and
32K/64K tapes), `H-qwen4-prefill-roofline-1k/` (prior replays), and
`H-qwen4-prefill-strata-native-i8-gfx1031/{guard-roof,baseline-trace,t8192-ring96,native-leaf}`.
Receipt paths are relative to that last directory. Guards ran on gfx1031, not the 780M.
The native expert tile and other experimental kernels remain out of `main`.
