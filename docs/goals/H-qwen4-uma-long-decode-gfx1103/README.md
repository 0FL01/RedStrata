# H-qwen4-uma-long-decode-gfx1103

Status: active. [Operator request](request.md), 2026-12-09. Continues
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


