# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## Numerical and measurement contracts

### H-visit-state — shared weights do not imply shared recurrent history

- **Verdict:** accepted.
- **Conditions:** native Inkling's 24 physical layers / 48 visits, three core passes, visit-indexed KV and convolution state.
- **Result:** source/lifetime analysis establishes bank publication at visits 18 and 30; the banks survive the consuming pass, while live depth is overwritten. Coda uses live pass-3 residual/depth, not message banks. **UNVERIFIED** for any speed gain from changing pass count or introducing a reference branch.
- **Why:** `depth_[2]` cannot alias the immutable bank; moving work across `head`/MoE/`tail` must preserve each visit's consumers and state. Six physical coda layers are not logical visits 18–23.
- **Revisit:** any change to pass scheduling, reference-state reuse or prompt/terminal-row interpretation needs a fresh dependency/state proof.
- **Evidence:** [loop lifetime graph](../arch-decode-recon/loop/loop-dependency-graph.md), [architecture reference](../../INKLING2.md).

### H-backend-arithmetic — moving an expert changes more than the final sum

- **Verdict:** accepted.
- **Conditions:** Tideglass v2.1 Q4 paths, captured real row at visit 6; CPU AVX2 vs native GPU, not just reordered top-eight IDs.
- **Result:** **MICRO/TRACE** matching activation codes still gave **1,152/1,152** differing gate rows on the real fixture. CPU-reference HIP pack+gate/up **22.878 µs** vs native **14.190 µs**; SiTU still differed in 58/1,152 FP32 words. No complete exact backend transplant was qualified.
- **Why:** rounding, Q8_1 half-rounded sums/affine correction, FMA/reduction trees and libm/OCML differ. Preserving the final expert-add order alone cannot reconcile them.
- **Revisit:** only with explicit arithmetic and aggregation contracts covering mixed CPU/GPU routes and all formats; do not claim reinvested-VRAM placement is exact from unchanged greedy IDs.
- **Evidence:** [first divergence](../arch-decode-recon/arithmetic/README.md), [CPU-reference HIP costs](../arch-decode-recon/arithmetic/cpu-ref-rx6700xt.md).

### H-live-verifier — fixed multirow parity does not establish serial-policy parity

- **Verdict:** accepted.
- **Conditions:** DSpark and DFlash2, live follower with changing residency; compare against the same attached W1 target/policy, not only a frozen-map verifier.
- **Result:** **E2E/TRACE** DSpark fixed geometry fixes gave exact kept-row logits/state, yet live speculation still diverged; a conservative unchanged-map screen found **zero** width≥2 windows in three traces. DFlash2 later required both exact router/attention arithmetic and per-route backend checks with prefix commit/W1 replay.
- **Why:** W1 may change placement before every next token; a window shares choices and can count rejected rows in history. Epoch changes the W1 policy; it does not permit ignoring a real backend transition. SAVE does not preserve arbitrary past placement or draft rings.
- **Revisit:** qualify live W1-equivalent verifier, repair, commit, `keep()` and rollback before acceptance/cadence tuning; a LoopCD target needs its own serial reference and guided-state gates.
- **Evidence:** [DSpark disk verifier](../2026-11-24-inkling2-dspark-disk.md#verifier-measurements), [exact DSpark closeout](../2026-11-24-inkling2-dspark-exact-throughput.md#closeout), [DFlash2 checkpoint](../2026-11-26-native-dflash2.md#checkpoint).

### H-baseline-noise — warmup and tracing can exceed a small candidate gain

- **Verdict:** accepted.
- **Conditions:** Tideglass v2.1 architecture RECON, 2K live serial baseline and separate traces; no candidate between A/A arms.
- **Result:** **E2E** first 2K **32.86 tok/s**, warmed median **42.61**; four A/A deltas **+0.64…+1.62%** without an engine change. **TRACE** three first-run intervals accounted for 22.8% of that window; their cause was not established. The timing hook/capture itself perturbed execution.
- **Why:** first-run tail, placement, host scheduling and instrumentation affect the denominator. An event bracket can include queued/host work; GPU union and CPU spans overlap.
- **Revisit:** fresh same-day A/A and untraced mirrored pairs on the actual workload. The observed 1.62% is not a universal noise ceiling or a controlled cold/warm causal result.
- **Evidence:** [baseline review](../arch-decode-recon/review-baseline.md), [trace review](../arch-decode-recon/review-architecture.md).

### H-zen4-dflash-attention — CPU GQA tiling helps, but GPU BF16 WMMA is faster

- **Verdict:** partial; measured 8K option, not a serving rollout.
- **Conditions:** Ryzen 7 7840HS/Radeon 780M `gfx1103`, real GSQ-RCO-IQ3_S target with Q4_K-mixed draft, fixed 2,468 resident experts, greedy 128 IDs, packed head held constant.
- **Result:** **E2E** FP32 GPU **18.04–18.15 tok/s**, six CPU GQA groups and two GPU groups **18.46**, split-key GPU BF16 WMMA **18.77**. Proposal medians **21.80–22.07 → 18.69 / 16.63 ms**. All IDs and **78/144** acceptance match. CPU-only attention reaches **18.37**, not the best cooperative result. Real single-layer attention oracle relative L2 at most **0.00236** for the measured BF16 variants.
- **Why:** Widening the CPU query tile shares the transposed K/V loads and shrinks CPU work+join **1.04→0.71 ms/layer**; it still has a host/GPU join. WMMA keeps all groups on device and only merges split-key softmax state. Proof is conditional on the tested proposal/window/placement.
- **Revisit:** use compact committed BF16 rings, compare same placement and same physical reserve separately, and reprofile the now smaller proposer. Do not infer a production win from an 8K throughput result with >2× W1's p90 gap.
- **Evidence:** [Phoenix P1](../zen4-rdna3-cooperative/experiments.md#p1-cpugpu-attention-versus-gpu-bf16-wmma).

### H-dflash-wmma-compact-ring — round committed draft KV once, not per proposal

- **Verdict:** accepted opt-in draft mechanism; not a W1 or production policy claim.
- **Conditions:** same Phoenix exact W4 mechanism, 4K/8K, 128 IDs, packed Q5_K draft head, 2,468 resident experts at fixed placement.
- **Result:** **E2E** 8K FP32 → WMMA/FP32 ring → WMMA/BF16 ring proposal **21.74 → 16.58 → 16.04 ms**, decode **18.14 → 18.80 → 18.83 tok/s**. Compact ring saves **40 MiB**, restores **14** experts at fixed reserve and gives **18.87 tok/s**. All 128 IDs and 78/144 accepts match at 8K. At 4K WMMA changes proposals/acceptance while emitted IDs match. **TRACE** compact WMMA attention **1.62 ms** vs FP32 **7.64–7.98 ms** per actual K3 round.
- **Why:** reuse matrix-core GQA tiles and avoid reading FP32/rounding each committed K/V value again. It does not reduce dominant target verifier work or guarantee lower wire p90 than W1.
- **Evidence:** [Phoenix compact ring](../zen4-rdna3-cooperative/experiments.md#p1-compact-gpu-bf16-ring).

### H-dflash-packed-q5-head — a small exact full-head win at K3

- **Verdict:** accepted opt-in; scope is the draft projection, not the full decoder cadence.
- **Conditions:** same Phoenix real Q5_K, mixed Q4_K drafter, fixed K3, Q8_1 bytes unchanged.
- **Result:** **TRACE** 4K head **5.913 → 4.986 ms** median plus **0.002 ms** pack. Actual hidden inputs match all **600,174** FP32 output bits. **E2E** 8K with compact WMMA and equal placement: proposal **16.97 → 16.04 ms**, throughput **18.72 → 18.87**, same 128 IDs and 78/144 acceptance. The initial standalone ABBA had weaker E2E signal.
- **Evidence:** [Phoenix P2](../zen4-rdna3-cooperative/experiments.md#p2-packed-q5_k-head).

### H-zen4-q5-split — exact small vocabulary partition can overlap the GPU head

- **Verdict:** partial; native leaf positive, tested live split not promoted.
- **Conditions:** Phoenix AVX-512 VNNI + gfx1103, actual draft Q8_1 activation bytes (K3), raw real Q5_K head, physical-core workers, pinned handoff and partition-local top-16 merge included.
- **Result:** **MICRO** eight-core all GPU **5.984 → 4.847 ms** at 8% CPU; four-core **6.667 → 5.317 ms** at 16% CPU. Full CPU matches all 600,174 GPU FP32 output bits; every split matches all 48 ordered candidate ID/score pairs. Effective joined throughput at eight cores **53.0 → 65.4 GB/s**; 12% CPU reduces the same-size GPU suffix rate **13.7%** and is slower than 8% CPU.
- **Follow-up:** **E2E** all offered and emitted IDs exact, but 8K packed controls **18.76/18.83** and 8% split **18.84/18.82 tok/s**; 16%/four-core split **18.83**. The ready-input leaf does not establish a shorter live critical path. Revisit only with a different publication/top-k strategy or materially larger head cost.
- **Evidence:** [Phoenix P2](../zen4-rdna3-cooperative/experiments.md#p2-packed-q5_k-head).

### H-dflash-committed-top-shortlist — committed target candidates restore paid rounds at 8K

- **Verdict:** accepted opt-in in the tested 4K/8K workloads; broader acceptance and serving policy are unqualified.
- **Conditions:** same Phoenix exact W1 history, 126 real proposal anchors at each of 4K/8K, Q5_K head and original sequential top-16 correction. Target top-k comes from rows committed before the proposed tokens.
- **Result:** **SIM** static prompt 1,316 at 8K is **74/156** accepted/offered vs dense **78/144**. Cap 1,316 with the last eight committed top-128 lists plus context restores **78/144** at 8K and dense **87/120** at 4K. Full proposal sequences still change on some anchors. 938 with the same dynamic policy pays two extra rounds at 8K.
- **Follow-up:** **E2E** with compact WMMA and the packed head, 8K dense **18.66–18.88 → 19.55–19.59 tok/s**, independent 8K code review **22.86 → 23.72**. Exact target IDs and acceptance at each 8K input; 4K **24.25 → 24.51** with one extra paid round. Original 8K proposal **16.01–16.04 → 11.28 ms** (four CPU jobs). This saves head compute, not weight residency.
- **Release:** **E2E** compact dense **18.84–18.88 → 19.54–19.55 tok/s** with 78/144 and exact 8K IDs. At 64K dense → shortlist **12.12 → 12.35** despite 68/177 → 67/180, with equal IDs; bare W1 is still **14.37 / 71.26 ms p90** vs sparse W4 **175.51 ms p90**. Do not turn it on by default for interactive service.
- **Revisit:** new distributions and a cheaper target verifier or fewer paid/rejected rows. Admission must draw only from committed target rows.
- **Evidence:** [Phoenix P4](../zen4-rdna3-cooperative/experiments.md#p4-dynamic-vocabulary-admission-on-real-proposal-tapes).

### H-zen4-draft-vnni-small-m — decode-once wins CPU leaves before the GPU handoff

- **Verdict:** CPU leaves qualify against CPU ggml; the tested live projection splits lose.
- **Conditions:** Ryzen 7 7840HS, Q4_K-mixed draft, captured real M8 activations, CPU Q8_K, physical cores.
- **Result:** **MICRO** 8-core Q4_K gate **0.461 → 0.311 ms** with ZMM; Q6_K down **0.457 → 0.331 ms** with YMM. All 73,728 FP32 outputs bitwise equal to native CPU ggml for the tested matrices. Input conversion and handoff are additional costs.
- **Follow-up:** **E2E** all-GPU **18.79–18.88 tok/s**, eight-core CPU K/V **18.55**, CPU gate **18.32**, both **18.06**. All IDs/accepts match. CPU branch alone exceeds the entire corresponding GPU group, before joins. Keep Q/K/V and gate/up on GPU; a different CPU packing/cache locality mechanism must change the standalone critical path first.
- **Evidence:** [Phoenix P3](../zen4-rdna3-cooperative/experiments.md#p3-native-cpu-small-m-projections-on-captured-input).

### H-zen4-cpu-draft-control — full FP32-attention CPU proposal does not compete

- **Verdict:** rejected as a latency replacement for the tested draft; not a finding on BF16 CPU attention or sparse heads.
- **Conditions:** Ryzen 7 7840HS, pinned physical cores, 2,048 real DFT1 rows at 8K, raw GGUF with native ggml CPU dot, FP32 attention and Q8_K head activations.
- **Result:** **MICRO** full proposal **85.54/45.52 ms** at 4/8 cores vs **16.04 ms** for the separate GPU E2E proposal. The 8-core CPU attention/head cost **21.59/8.10 ms**. It uses no GPU allocations; actual target expert slots recovered by a live CPU draft were not measured.
- **Follow-up:** **E2E pressure control**, 8K W1 + simultaneous CPU DFT1 replay on disjoint four-core sets: target **17.99 → 16.73 tok/s**, gap p90 **56.35 → 61.41 ms**, package energy **1.697 → 1.823 J/token** with identical W1 IDs. CPU work is not free at this APU power/placement.
- **Revisit:** a separately qualified BF16/sparse CPU proposer with measured target residency improvement, or asynchronous preparation with a dependency and shared-budget proof. An append speedup by itself has less than one millisecond to win on the current GPU path.
- **Evidence:** [Phoenix P5](../zen4-rdna3-cooperative/experiments.md#p5-full-cpu-only-draft-control).
