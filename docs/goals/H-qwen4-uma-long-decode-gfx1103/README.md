# H-qwen4-uma-long-decode-gfx1103

Status: qualified and deployed (Cutover 3 `6e91abd5`, 2026-12-09). [Operator request](request.md), 2026-12-09. Continues
[decode acceleration](../H-qwen4-uma-decode-accel-gfx1103/README.md) and
[exact prefill](../H-qwen4-uma-exact-prefill-gfx1103/README.md) on `phoenix-nxm`.

## Contract

- **Target:** eliminate Qwen4-35B-A3B decode TG degradation as context grows on Radeon 780M (`gfx1103`, Ryzen 7 7840HS,
  UMA, ROCm 10.2, `low-power`). Nearest milestone: **40+ TG at 196K** at unchanged MTP yield on the control trajectory.
  Research target: bring long-context TG close to the 32K baseline, then push constant W2 decode cost further.
- **Fixed deployment contract:** original split UD-IQ3_S, native W2, physical 200K Q4_0 KV, mapped GGUF roles, T4096
  exact prefill (preserve 500+ PP at 32K), direct SSD PLE with the operator-selected external **Q8_0 Engram**
  (`qwen4-780m-prefill-exact-50566505-q8-engram`, `--ple-gguf .../Qwen4-35B-A3B-ngram-Q8_0.gguf`).
- **Exactness contract:**
  - Scheduling-only changes (P0 scorer, P2 top-k): bit-identical FP32 scores / identical selected IDs against the
    reference `block_scores_multi_kernel` / `block_topk_wide_kernel`.
  - Bound-certified compressed indexer (P1): mathematically proven worst-case error certificate (including rounding,
    FTZ/subnormals, finite ranges, and ties) guaranteeing exact selected IDs, with exact FP32 fallback whenever the
    certificate or candidate budget is insufficient. Canonical FP32 `idx_pooled` and SAVE state preserved byte-identically.
- **Qualification:** matched E2E at 4K/32K/64K/128K/196K plus independent coding/AgentOps holdouts; raw generated IDs,
  MTP yield, ms/window, STOP/retry, prefix reuse, rewind, SAVE/RESTORE, W1 fallback, vision, tool calling, host/GPU
  memory headroom; recovery-aware GPU guard and shared lock `rdna3-prefill-next/gpu.lock`.
- **Independent review:** use subagent `@general` for arithmetic, error-bound proofs, derived-state lifecycle, and
  integration review before cutover.

## RECON sources (preserved on `phoenix-nxm`)

- Primary RECON directory: `~/.cache/opencode-tmp/opencode/polystrata-runs/long-decode-recon-9vagU8Ob/`
  (`source.rev` = `142a27e5dce259c92f4599d49b81aed394693cc3`, `REVIEW.md`, `selector.cu`, `leaf-extra.inc`, `leaf.cpp`,
  `selector-bound.cu`, `bound-extra.inc`, `bound.cpp`, `real-pooled.bin`, `real-pooled-L4.bin`, `real-pooled-L10.bin`,
  `sweep/report.json`, `profile-summary.json`, `trace/pass_kernel_trace.csv.gz`, guard receipts).
- Prior RECON sweep (`50566505`, IQ4_NL Engram): 32K/64K/128K/196K explain follow-ups **41.66 / 40.50 / 38.67 / 36.97 TG**
  (128 IDs, 63/63 drafts; W2 window 47.27 → 53.26 ms; verify 44.54 → 50.08 ms).
- Traced attribution (`32K` vs `196K`, 11 QSA calls/window = 10 trunk + 1 NextN): QSA scoring **102.85 → 543.38 µs**,
  QSA top-k **38.51 → 105.14 µs**, sparse attention flat (**136.18 → 139.58 µs** chunk, **12.21 → 12.29 µs** merge).
- Working run directory for this campaign:
  `~/.cache/opencode-tmp/opencode/polystrata-runs/qwen4-uma-long-decode-20261209/`.

## Living research plan

1. **Same-day baseline** on the active Q8_0 Engram deployment (`qwen4-780m-prefill-exact-50566505-q8-engram`):
   4K/32K/64K/128K/196K sweep + 32K restored coding holdouts + saved 32K/196K frontiers + real model Q/key captures.
2. **P0 — Exact register-resident scorer** (`STRATA_PHOENIX_QSA_QREG=1`, opt-in under `STRATA_PHOENIX_QSA_EXACT` on
   `gfx1103`): W1/W2 register-resident query loads + explicit FP32 contraction order (`phoenix_score`) + exact
   reduce-scatter. Review via `@general`, qualify E2E across 4K..196K + holdouts + state/SAVE/STOP/retry, commit,
   deploy cutover 1.
3. **P1 — Bound-certified compressed indexer** (FP16 and/or tighter/smaller provable encodings, e.g. per-block scaled
   INT8 or FP16 with per-block max error):
   - Capture real model `q_idx` and `idx_pooled` across all 10 trunk + 1 NextN QSA layers at 32K and 196K.
   - Derive and formally verify with `@general` a strict IEEE-754 + RDNA3 FTZ/rounding worst-case error bound
     `|s_exact - s_proxy| <= E(q, block)` with explicit finiteness/overflow/tie admission and exact fallback.
   - Design derived cache lifecycle (append, batch append, speculative rejection/rewind, STOP/retry, RESTORE rebuild,
     zero canonical SAVE format drift) and measure memory headroom.
   - Prototype on real captures, qualify E2E across 4K..196K + holdouts + stress/adversarial cases, commit, deploy.
4. **P2 — Context-sensitive exact top-k** (compare `block_topk_wide_kernel`, `block_topk_reg_kernel<66>` with active
   or runtime depth check, and parallel sample-collect-refine top-k on real scores from 4K..196K; evaluate whether P1
   subsumes P2 or whether a standalone context-sensitive exact top-k still pays on fallback/short-mid contexts).
5. **P3 — Constant decode cost after long-context bottleneck is compressed:**
   - Reprofile the post-P0/P1/P2 ELF at 32K and 196K.
   - Investigate NextN proposal graph capture (device-side expert plan, removing eager launch gaps & host syncs),
     W2 attention scheduling (X2/X4 head packing / Gufo-inspired V staging), routed weight traffic, and any newly
     dominant critical-path phase.

## Baseline and results log

### Same-day baseline (`base-q8`, 2026-12-09)

Production ELF `qwen4-780m-prefill-exact-50566505` (`da52f9a1…8896`) with operator-selected external Q8_0 Engram
(`qwen4-780m-prefill-exact-50566505-q8-engram/server.json`, `--ple-gguf .../Qwen4-35B-A3B-ngram-Q8_0.gguf`),
native W2, physical 200K Q4_0 KV, direct SSD PLE, T4096, ROCm 10.2, `low-power`. Guard receipt:
`base-q8-guard/stop-reasons.json == []`.

| Depth | Request | Input | Fresh | PP (tok/s) | TG (tok/s) | Drafts | W2 window (ms) | Verify (ms) | IDs SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4K | count-4352 | 4,352 | 4,352 | 529.3 | 40.46 | 63/63 | 48.67 | 46.11 | `96331ea450` |
| 4K | explain-4352 | 4,521 | 42 | 162.6 | 37.95 | 54/72 | 45.57 | 42.97 | `532f806cd1` |
| 32K | count-32680 | 32,680 | 28,032 | 495.9 | 41.02 | 63/63 | 48.00 | 45.31 | `96331ea450` |
| 32K | explain-32680 | 32,849 | 42 | 156.6 | **41.62** | 63/63 | **47.31** | 44.63 | `532f806cd1` |
| 64K | count-65280 | 65,280 | 32,304 | 456.6 | 40.31 | 63/63 | 48.85 | 46.08 | `96331ea450` |
| 64K | explain-65280 | 65,449 | 42 | 155.6 | **40.57** | 63/63 | **48.54** | 45.77 | `532f806cd1` |
| 128K | count-131072 | 131,072 | 65,496 | 410.6 | 38.34 | 63/63 | 51.36 | 48.41 | `96331ea450` |
| 128K | explain-131072 | 131,241 | 42 | 141.4 | **38.66** | 63/63 | **50.94** | 48.01 | `532f806cd1` |
| 196K | count-195584 | 195,584 | 64,216 | 361.1 | 36.70 | 63/63 | 53.65 | 50.55 | `96331ea450` |
| 196K | explain-195584 | 195,753 | 42 | 125.2 | **36.99** | 63/63 | **53.23** | 50.15 | `532f806cd1` |

- Growth from 32K to 196K on the matched 63/63 `explain` trajectory (`532f806cd1`): **41.62 → 36.99 TG** (**−4.63 TG**),
  W2 window **47.31 → 53.23 ms (+5.92 ms/window)**, verify **44.63 → 50.15 ms (+5.52 ms)**, proposal remainder
  **2.11 → 2.51 ms (+0.40 ms)**, commit/emit flat at **0.57 ms**.
- Saved Q8_0 Engram session frontiers in `base-q8/`: `c32680.session` (306.8 MiB), `c65280.session` (547.7 MiB),
  `c131072.session` (1,033.8 MiB), `c195584.session` (1,510.5 MiB).

### P0 — Exact register-resident W1/W2 scorer (`STRATA_PHOENIX_QSA_QREG=1`)

**Code:** `block_scores_phoenix_qreg_kernel<NQ>` (`NQ ∈ {1, 2}`, 256 CTAs × 8 waves) in `src/kernels/cuda/qsa_select.cu`,
gated on `STRATA_PHOENIX_QSA_EXACT` (qualified Linux `gfx1103` `q4_lite` Release ROCm 10.2 AMD clang 24),
`qsa_prefill_phoenix_exact_policy(device)`, 16-byte pointer alignment (`pooled`, `dead`, `q_idx`), and opt-in
`STRATA_PHOENIX_QSA_QREG=1`. Default path (`STRATA_PHOENIX_QSA_QREG` unset) is untouched.

**Independent review (`@general`):** compiled `qsa_select.cu` with the exact qualified AMD clang 24 commit to `gfx1103`
Release device assembly; verified `block_scores_multi_kernel` matches `phoenix_score`'s explicit `x/y/x/y` contraction
order across heads 0–3, DS swizzles, XOR reduce-scatter tree, ReLU/head order, and `+1e9f` tail bonus; verified
`hipGetDevice`/`hipGetDeviceProperties` succeed across all three HIP stream capture modes; flagged 16-byte `q_idx`
alignment and `b < top` load predication (both added before qualification).

**Matched ABC-CBA multi-depth holdouts (`p0-abccba`, guard `stop-reasons.json == []`):**
Production ELF `50566505` (A) vs `STRATA_PHOENIX_QSA_QREG=1` (B) vs `+ STRATA_PHOENIX_TOPK_REG66=1` (C) on restored
32K/64K/128K/196K Q8_0 Engram frontiers across 3 independent tasks (`explain`, C++20 `code`, SRE `agentops`), 128 greedy
IDs each (**0 / 9,216** ID/draft mismatches across all 6 arms × 12 tasks):

- Steady `QREG` (B) vs `prod` (A):
  - 32K `agentops` (60/67): **41.26/41.21 → 41.77/41.79 TG** (`45.64 → 45.05 ms/win`, **−0.59 ms**)
  - 64K `code` (63/64): **42.21/42.01 → 42.96/42.68 TG** (`46.76 → 45.99 ms/win`, **−0.77 ms**)
  - 64K `agentops` (55/72): **37.35/37.29 → 38.05/38.06 TG** (`46.98 → 46.08 ms/win`, **−0.90 ms**)
  - 128K `agentops` (54/72): **35.26/35.25 → 36.44/36.41 TG** (`49.06 → 47.49 ms/win`, **−1.57 ms**)
  - 196K `explain` (61/66): **36.97/36.23 → 38.64/38.64 TG** (`52.20 → 49.44 ms/win`, **−2.76 ms**)
  - 196K `code` (63/64): **38.55/36.78 → 40.56/40.61 TG** (`52.30 → 48.52 ms/win`, **−3.78 ms**)
  - 196K `agentops` (52/74): **33.15/31.98 → 34.64/34.70 TG** (`51.73 → 48.58 ms/win`, **−3.15 ms**)
  - NextN W1 proposal at 196K: **2.53 → 2.41 ms** (**−0.12 ms/win**).
- **Rejected (`STRATA_PHOENIX_TOPK_REG66=1`, Arm C):** regressed 128K/196K live decode by **+0.31/+0.34 ms/window**
  (`196K code 48.52 → 48.85 ms`, `agentops 48.58 → 48.92 ms`). Mechanism confirmed by `@general`'s LLVM 24 ISA audit:
  `block_topk_reg_kernel<66>` compiles to 128 VGPRs with **680 B/thread private-segment scratch spills** (~1.4 MB
  scratch traffic per W2 layer), which sat in cold L2 in isolated leaf benches but evicted live L2 inside the 40-layer
  model. Removed from `src/kernels/cuda/qsa_select.cu` before qualification and commit.

**Full P0 qualification (`strata-p0`, ELF SHA-256 `cb245853…0985`, guards `stop-reasons.json == []`):**
- State & lifecycle (`p0-st-prod`, `p0-st-off`, `p0-st-on`, `p0-st-prod-x`): **0 diffs** across fresh 4K, SAVE A
  (`14a62912c4e9…`), mid-decode STOP/retry + SAVE B (`71a01e8fbaf8…`), RESTORE A + SAVE C (`71a01e8fbaf8…`),
  bidirectional cross-restore (`prod ↔ P0-on`), and 196K STOP/retry vs clean RESTORE (`761b4aa83cf8…`).
- W1 fallback (`logit_bias=0:0`, `offer=0/0`, `p0-w1-prod` vs `p0-w1-on`): 100% raw ID match at 32K (`9f9e568df4`,
  `21.29 → 22.89 TG`) and 196K (`0425d64441`).
- Full progressive 4K–196K sweep (`base-q8` vs `p0-sweep-on`, **0 / 1,280** ID/draft mismatches):

| Depth | Request | Base PP → P0 PP | Base TG → P0 TG | Base win → P0 win (ms) | Delta (ms) | Drafts |
|---|---|---:|---:|---:|---:|---:|
| 4K | explain-4352 | 162.6 → 162.3 | 37.95 → 38.17 | 45.57 → 45.32 | −0.25 | 54/72 |
| 32K | count-32680 | 495.9 → **504.2** | 41.02 → 41.70 | 48.00 → 47.23 | −0.77 | 63/63 |
| 32K | explain-32680 | 156.6 → 156.7 | 41.62 → **42.16** | 47.31 → **46.71** | −0.60 | 63/63 |
| 64K | count-65280 | 456.6 → 461.6 | 40.31 → 41.14 | 48.85 → 47.86 | −0.99 | 63/63 |
| 64K | explain-65280 | 155.6 → 157.6 | 40.57 → **41.41** | 48.54 → **47.56** | −0.98 | 63/63 |
| 128K | count-131072 | 410.6 → 415.7 | 38.34 → 39.88 | 51.36 → 49.38 | −1.98 | 63/63 |
| 128K | explain-131072 | 141.4 → 141.1 | 38.66 → **40.11** | 50.94 → **49.09** | −1.85 | 63/63 |
| 196K | count-195584 | 361.1 → 365.2 | 36.70 → 38.55 | 53.65 → 51.08 | −2.57 | 63/63 |
| 196K | explain-195584 | 125.2 → 123.1 | 36.99 → **38.92** | 53.23 → **50.59** | **−2.64** | 63/63 |

*(32K→196K `explain` window growth cut from **+5.92 ms** to **+3.88 ms**, −34.5% of the depth penalty.)*

**Cutover 1 (`9f6ad273`):** deployed to `qwen4-780m-long-decode-9f6ad273-q8-engram` (preserved as rollback).

### P1 — Bound-certified `Q8_4x32` compressed indexer (`STRATA_PHOENIX_QSA_Q8_BOUND=1`)

**Design & mathematical certificate:**
- Each 128-dim canonical FP32 pooled key block `b` is mirrored into a derived GPU-only `Q8_4x32` proxy (`144 B/block`:
  four 32-element sub-vectors with symmetric INT8 codes `q[i] ∈ [-127, 127]` and per-sub-vector FP32 scales `c_g = max|k_g|/127`,
  plus canonical FP32 `idx_pooled` untouched for exact rescore and SAVE). Derived proxy allocation is strictly gated on
  `with_idx_proxy && native_qsa_indexer_enabled()` (`0 B` when disabled or for non-indexed MTP).
- **Strict worst-case score error bound:** for each head `h` and sub-vector `g`, quantization error satisfies
  `|k_{b,g,j} - c_{b,g} q_{b,g,j}| <= 0.5 * c_{b,g}`, yielding per-block worst-case score error
  `E_b(q) = sum_g c_{b,g} * L_g(q)` where `L_g(q)` is a pure-FP32 upper bound on the query sub-vector L2 norm
  (using `v_sqrt_f32_e32`, explicit rounding/FTZ/DAZ margin + `FLT_MIN` floor, and all-32-lane/4-head query finiteness
  admission). Any non-finite/overflowing query, invalid proxy state, or candidate count exceeding the 4,096-block
  rescore buffer sets a per-step `invalid` flag and falls back cleanly to exact FP32 `block_scores_phoenix_qreg_kernel`
  + `block_topk_wide_kernel` (0 fallbacks observed on real model trajectories).
- **Pipeline (`src/kernels/cuda/qsa_select.cu`):**
  1. `p1_sample_score_kernel`: fused query prep + 2,048-block strided sample scan (`BURST4/128`) + register-resident
     256-thread parallel descending radix select to establish a certified lower-bound threshold `tau`.
  2. `p1_scan_collect_kernel<NQ>`: 2-stage pipelined scan (`128 CTAs × 8 waves`) screening all blocks with
     `s_proxy + E_b(q) >= tau` (conservative tie admission) into a bounded candidate list (`CAP = 4096`).
  3. `p1_rescore_kernel`: exact canonical FP32 `phoenix_score` on surviving candidates only.
  4. `p1_refine_kernel`: 256-thread parallel descending weighted radix top-k over exact FP32 candidate scores,
     emitting selected cell IDs in exact ascending block order.
- **Derived state lifecycle:** mirrored on single-token append (`qsa_idx_append`), batched prefill append,
  speculative rejection/rewind, STOP/retry, and RESTORE (`rebuild` enqueued on `conversation_detail::private_stream`
  after canonical copy); canonical SAVE format is untouched (`100%` byte-identical).

**Independent reviews (`@general`) & ISA audit:**
- Math/lifecycle audit (`9a0826c8`) and merge review (`47026a9e`, verdict **PASS**): verified RN/FTZ/DAZ underflow
  proof, all-lane query validation, 256-thread CTA barrier safety in `native_qsa_indexer.cu`, compiled capability API
  avoiding per-TU `STRATA_PHOENIX_QSA_EXACT` drift, zero-init for mixed W2 windows, split `invalid`/`scan_invalid`
  flags (no inter-CTA race), shared `p1_step_valid(...)` across all 4 kernels, and zero-byte arena gating when off.
- LLVM 24 `gfx1103` ISA audit: `private_segment_fixed_size: 0` (0 scratch spills) across all P1 and indexer kernels;
  `v_sqrt_f32_e32` confirmed for FP32 norm.

**Leaf & GPU regression evidence (`p1-leaf5`, `p1_regress`, guards `[]`):**
- Real-capture leaf (196K, all QSA layers, 0/252 real + 0/14 adversarial diffs):
  W2 selector Stock `626–637 µs` → P0 `392–401 µs` → **P1 `Q8_4x32` `189–207 µs/layer`**;
  W1 NextN selector Stock `464 µs` → P0 `386 µs` → **P1 `Q8_4x32` `165.5 µs`**.
- Production `libstrata_kernels.a` GPU regression suite (`p1_regress`, 18/18 cases incl. mixed W2 `2051/2052`,
  `q[0]=2e6` overflow counterexamples, half-subnormals, DAZ, `c_b=0`, `CAP=4094..4097`, tails `0..3`, captured HIP
  graph `fail→ok→fail→mixed`): **`TOTAL_REGRESS_FAILS=0`**.
- **Rejected compressed formats on leaf screen:**
  - `Q4_4x32`: quantization error bound too loose, causing candidate-list explosion and slower rescore.
  - `INT8_1s` (single scale per 128-dim block): looser per-subvector bound → higher candidate count than `Q8_4x32`.
  - `SDOT4` (INT8 query + INT8 key dot): extra query quantization error term widened the bound and increased candidates.

**E2E qualification & Cutover 2 (`fd5ff579`, ELF SHA-256 `78160cad…306a`, guards `[]`):**
- Matched ABBA vs P0 (`32K/64K/128K/196K × {explain, code, agentops}`): **0 / 4,608** ID/MTP diffs;
  196K `explain` `38.76 → 40.49/40.25 TG` (`−1.99 ms/win`), 196K `code` `40.67 → 42.41 TG` (`−2.01 ms/win`),
  196K `agentops` `34.80 → 36.34/36.45 TG` (`−2.16 ms/win`).
- Hardened 4K–196K progressive sweep (`p1-qual2/sweep-on`, **0 / 1,280** diffs, `MemAvailable 18.37 GiB`):
  32K PP **503.9**; `explain` 4K **37.95**, 32K **42.13**, 64K **41.72** (beats original 32K baseline `41.62`),
  128K **41.03**, 196K **40.54 TG** (**+3.55 TG** over baseline; 32K→196K `dec_ms/(n_out-accept-1)` window growth cut
  from **+6.01 ms** to **+1.86 ms**, **−69.1%**; milestone **40+ TG at 196K** achieved!).
- W1 fallback (`spec1`): 0 diffs at 32K (`22.23 TG`) and 196K (`21.42 → 22.34 TG`).
- `statecheck.py`: 100% byte-identical SAVE A/B/C (`14a62912…`, `71a01e8f…`, `761b4aa8…`) across off, on,
  bidirectional cross-restore with off & P0, and 196K STOP/retry.
- Live Cutover 2 deployed to `qwen4-780m-long-decode-fd5ff579-q8-engram` (preserved as rollback); HTTP `smoke.py` passed.

### P2 — Context-sensitive exact top-k assessment

- Subsumed by P1: for every decode depth `> 2,051` cells, `p1_refine_kernel` (parallel descending weighted radix top-k
  over `<= 4,096` surviving candidates) replaces `block_topk_wide_kernel` completely (`21.5 µs` at 196K, `0` fallbacks).
- Standalone `STRATA_PHOENIX_TOPK_REG66=1` was already rejected in P0 (`+0.31/+0.34 ms/win` live regression from
  `680 B/thread` scratch spills evicting L2). No separate P2 dispatch switch is needed.

### P3 — Post-selector constant decode cost (`rocprofv3` reprofiling & P3-A/B/C)

**Post-Cutover-2 `rocprofv3` attribution (`prof-p1/d32680`, `d195584`, guard `[]`):**
- After P1, all 11 QSA selector calls totaled only `0.91 ms` (32K) → `2.29 ms` (196K).
- Dominant constant-cost phases per W2 window: `Dense_GEMV` ~`19.6 ms`, `MoE_all` ~`12.1–13.0 ms`, `GDN_all` ~`9.6–10.7 ms`
  (`gdn_step_norm_fold_w2_kernel` at `54.9 µs` = `76.4 GB/s` DDR5 roof), `wait_flag_ge_kernel` ~`0.7–1.2 ms` (Layer 1
  direct SSD Q8_0 Engram I/O), and **QSA sparse decode attention (`attn_chunk_kernel<2, true, true>` + `attn_merge_v2_kernel<16>`)
  = `1.43 ms` trunk + `0.12 ms` NextN (~`16.5 GB/s` — 4–5× below DDR5 roof)**.

**Rejected P3 directions (removed from `main`):**
- **P3-C — Existing RDNA2 trunk fusion flags on `gfx1103` (`p3-flags-run`, guard `[]`):**
  `STRATA_ROUTE_DOORBELL=1 + STRATA_FUSE_HITS=1 + STRATA_FUSE_WAIT=1` (+ `HEAD_MIX_MULTI=1 + ONE_TOKEN_COMMIT=1`)
  preserved 100% IDs but measured **−0.04 to −0.24 TG** at 196K (flat/slight regression). Rejected.
- **P3-A — NextN HIP graph capture + device `ExpertPlan` (`STRATA_NEXTN_GRAPH=1`, `p3a-abba`):**
  100% ID parity, **0.00 ms steady-state speedup** (`native_propose + native_seal` stayed `2.02 ms` at 32K and
  `2.19 ms` at 196K in both eager and captured arms) while adding multi-hundred-ms recapture spikes whenever
  `DraftVocabulary` grew (`182 ms/win` warmup, `32K code 2962 → 3296 ms`). Mechanism: the `0.88–0.95 ms` eager gaps
  observed on `stream=2` in `rocprofv3` were profiler launch-interception overhead; unprofiled Ryzen 7 7840HS eager
  dispatch already saturates `low-power` 780M (`q6k_kernel<1,4,8>` draft LM head hits `~86 GB/s` DDR5 roof). Reverted
  cleanly from `main`.
- **P3-B fused merge (`X1m`/`X2m`/`X4m`) & `sched_barrier` VGPR reduction (leaf benches, guards `[]`):**
  - Fused ticket merge (`X1m` `180.9 µs` vs unfused `X1` `113.5 µs` W2) lost due to 132-CTA atomic ticket contention
    and single-CTA sequential 8-head merge idling 11 CUs.
  - Inserting `__builtin_amdgcn_sched_barrier(0)` inside `score_all<0>` caused `240–252 B/thread` scratch spills
    (`78 → 205–285 µs`).

**Accepted P3-B — Exact z-fastest `X1` Q4_0 decode attention (`STRATA_PHOENIX_ATTN_DECODE=1`, commit `6e91abd5`):**
- **Mechanism:** `attn_chunk_kernel<2, true, true>` re-read and re-dequantized every 144 B Q4_0 K row 4× across
  `HPT=2` threads, staged 8 KiB of Q into LDS per chunk, and dispatched query `z` slowest (evicting L2 between W2
  sibling queries that share ~94% of selected KV cells).
- **Implementation (`src/kernels/cuda/qsa_decode_attn.cu`):** `attn_chunk_decode_x1_kernel` (64 threads, 1 chunk of 64
  cells/CTA, 2,560 B LDS, **0 scratch spills** on LLVM 24 `gfx1103`), gated on `STRATA_PHOENIX_QSA_EXACT` +
  `STRATA_PHOENIX_ATTN_DECODE=1` + wave32 `gfx1103` + 16-byte `k_q4`/`part_acc` alignment + geometry bounds, dispatched
  from both `launch_chunks_batch` (`!prefill`) and `qsa_decode_attn_step`:
  - Reuses `x8::score_all<0>` (`9 × uint4` K loads, scalar-cache Q broadcast, exact qualified FP32 contraction).
  - Dispatches `z`-fastest grid `(n_q, n_head_kv, n_chunks)` so W2 sibling queries hit hot L2 KV pages simultaneously.
  - Uses exact FP16 permute + `__fmaf_rn(..., -0.0f)` V dequantization with 64-bit physical row indexing (`long long srow`).
- **Independent review (`@general` `9f0defd9`):** caught `int` vs `long long` row widening, 16-byte `part_acc`
  alignment guard, and `NOMASK` comment precision; after fixes, returned **PASS** (qualified LLVM 24 device build
  verified, exhaustive 1,048,576-case V dequant check).
- **Leaf & GPU parity (`p3b-overlap-run`, `p3b-parity2-run`, guards `[]`):**
  - Cold-DDR5 94%-overlap leaf: W2 `294.15 → 73.44 µs` (**4.0×**), W1 `121.99 → 54.04 µs` (**2.26×**), `0` diffs.
  - Production `libstrata_kernels.a` GPU parity (`p3b_parity`): **`0 / 204,800` word diffs** vs both
    `LANECELL=1/NOMASK=1` and `LANECELL=0/NOMASK=1` across `qsa_decode_attn_batch` (`n_q=1,2`), `qsa_decode_attn_step`,
    widths `0..2052`, masked pages with `NaN` in row 0, `±0`/subnormal scales, and HIP graph capture/replay.
- **Full qualification (`p3b-qual`, ELF `strata-6e91abd5` SHA-256 `d56edd21…270f`, guard `[]`):**
  - Warmed-up 4-arm matched ABBA (`32K/64K/128K/196K × {explain, code, agentops}`): **0 / 6,144** token ID/MTP diffs;
    steady **−0.51 to −0.67 ms/window** across all depths (`32K explain 43.19→43.66`, `32K agentops 41.95→42.56`,
    `64K code 43.52→44.11`, `128K agentops 37.43→37.95`, `196K explain 40.51→41.10`, `196K code 42.45→43.08`,
    `196K agentops 36.31→36.84 TG`).
  - W1 fallback (`--spec1`): 0 diffs; 32K `22.45 → 22.90 TG` (`+0.45`), 196K `22.25 → 22.37 TG` (`+0.11`).
  - `statecheck.py` (off, on, bidirectional cross-restore with Cutover 2, 196K STOP/retry): **100% byte-identical**
    SAVE A/B/C (`14a62912…`, `71a01e8f…`) and 196K STOP/retry (`761b4aa8…`).

## End-to-end progression (4K–196K progressive sweep, Q8_0 Engram, guard `[]`, 0/1,280 ID diffs)

| Depth | Request | Base PP → Final PP | Base TG | P0 TG (`9f6ad273`) | P1 TG (`fd5ff579`) | **Final TG (`6e91abd5`)** | Total Gain | Base win → Final win (ms) | Drafts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | count-4352 | 529.3 → 533.0 | 40.46 | — | 39.60 | **40.84** | +0.38 | 49.43 → 48.97 | 63/63 |
| 4K | explain-4352 | 162.6 → 161.0 | 37.95 | 38.17 | 37.95 | **38.50** | +0.55 | 46.20 → 45.54 | 54/72 |
| 32K | count-32680 | 495.9 → **503.6** | 41.02 | 41.70 | 41.58 | **42.05** | +1.03 | 48.75 → 47.56 | 63/63 |
| 32K | explain-32680 | 156.6 → 156.0 | **41.62** | 42.16 | 42.13 | **42.81** | **+1.18** | 48.05 → **46.72** | 63/63 |
| 64K | count-65280 | 456.6 → 461.6 | 40.31 | 41.14 | 41.36 | **41.99** | +1.68 | 49.61 → 47.63 | 63/63 |
| 64K | explain-65280 | 155.6 → 156.1 | 40.57 | 41.41 | 41.72 | **42.23** | **+1.66** | 49.30 → **47.36** | 63/63 |
| 128K | count-131072 | 410.6 → 414.6 | 38.34 | 39.88 | 40.74 | **41.31** | +2.97 | 52.16 → 48.41 | 63/63 |
| 128K | explain-131072 | 141.4 → 141.7 | 38.66 | 40.11 | 41.03 | **41.63** | **+2.98** | 51.74 → **48.04** | 63/63 |
| 196K | count-195584 | 361.1 → 364.7 | 36.70 | 38.55 | 40.21 | **40.67** | +3.96 | 54.49 → 49.18 | 63/63 |
| 196K | explain-195584 | 125.2 → 124.0 | **36.99** | 38.92 | 40.54 | **41.11** | **+4.11** | 54.06 → **48.65** | 63/63 |

*(Window time `dec_ms / (n_out - accept - 1)`: 32K→196K `explain` growth cut from **+6.01 ms** (`48.05 → 54.06 ms`) to
**+1.93 ms** (`46.72 → 48.65 ms`, **67.9% eliminated**; `strata decode timing` `47.31 → 53.23 ms` base → `46.00 → 47.90 ms`
final, **67.9% eliminated**). 128K `explain` (`41.63 TG`) now exceeds the original 32K baseline (`41.62 TG`), and 196K
`explain` (`41.11 TG`) closes to within **0.51 TG** of the original 32K baseline.)*

## Remaining roofline (post-Cutover-3 `rocprofv3` at 32K & 196K, guard `[]`)

| Phase | 32K (ms/win) | 196K (ms/win) | 196K Share | Notes |
|---|---:|---:|---:|---|
| `Dense_GEMV` (Q6_K, Q8_0, BF16, KQ, draft head) | 19.61 | 19.66 | 40.0% | DDR5 weight-bandwidth bound |
| `MoE_all` (40 layers × 8 routed + shared, mapped GGUF) | 12.31 | 13.00 | 26.5% | DDR5 weight-bandwidth bound |
| `GDN_all` (30 GDN layers, Q5 pair + `gdn_step_norm_fold_w2`) | 9.64 | 9.64 | 19.6% | DDR5 state+weight bound (`76.4 GB/s`) |
| `QSA_select_P1` (`Q8_4x32` certified scan + rescore + refine) | 0.89 | 2.25 | 4.6% | `+1.37 ms` over 164K (`p1_scan_collect<2>` `143 µs` @ `~50 GB/s`) |
| `Other_norm_rope_misc` | 2.23 | 2.23 | 4.5% | RMSNorm, RoPE, quantize, HC post-norm, argmax |
| `QSA_attn_X1` (11 QSA layers exact Q4_0 sparse attention) | 0.86 | 0.86 | 1.8% | Flat with depth (`73.1 µs` W2 trunk, `52.9 µs` W1 NextN) |
| `Engram_NVMe_wait` (`wait_flag_ge_kernel`, Layer 1) | 0.73 | 0.72 | 1.5% | Direct SSD Q8_0 Engram (`--ple-io direct`) |
| **Total GPU busy / Wall** | **46.26 / 47.08** | **48.35 / 49.12** | **98.4% busy** | `86.1%` pure DDR5 weight/state streaming |

## Production Cutover 3 receipt (`phoenix-nxm`, 2026-12-09)

- **Commit:** `6e91abd5` on `origin/main` (superseding Cutover 2 `fd5ff579`, Cutover 1 `9f6ad273`, baseline `50566505`).
- **Deployment:** `/home/stfu/.local/share/strata-deployments/qwen4-780m-long-decode-6e91abd5-q8-engram/`
- **ELF SHA-256:** `d56edd21138facf18b150224a30d97564a60dd17cb2690d4af8cf1f42d96270f`
- **Service drop-in:** `~/.config/systemd/user/strata.service.d/99-q8-engram.conf` (rollback paths to `fd5ff579`,
  `9f6ad273`, and `50566505` intact).
- **Active decode flags:** `STRATA_PHOENIX_QSA_QREG=1`, `STRATA_PHOENIX_QSA_Q8_BOUND=1`, `STRATA_PHOENIX_ATTN_DECODE=1`
  (preserving external Q8_0 Engram `--ple-gguf`, `--ple-io direct`, 200K Q4_0 KV, native W2, T4096 exact prefill).
- **Live HTTP `smoke.py` receipt (`p3b-cutover-smoke.json`):** text `323`, vision `green`, text-after-vision `323`,
  tool call `read_rollout_label` → `FERN-29`.



