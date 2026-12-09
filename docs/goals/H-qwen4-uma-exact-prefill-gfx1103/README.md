# H-qwen4-uma-exact-prefill-gfx1103

Status: active. [Operator request](request.md), 2026-12-09. Predecessors: [approximate prefill roofline](../H-qwen4-uma-prefill-roofline-gfx1103/README.md)
(570+ PP, rejected by the [stabilization](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md) qualification),
[decode acceleration](../H-qwen4-uma-decode-accel-gfx1103/README.md) (production baseline).

## Contract

- Exact prefill of original Qwen4-35B-A3B UD-IQ3_S on the Radeon 780M (gfx1103, Ryzen 7 7840HS, UMA, ROCm 10.2,
  `low-power`): native W2, physical 200K Q4_0 KV, T4096 chunks, mapped GGUF roles. Milestone 450 PP at 32K, research
  target 500+.
- Exact means the same target arithmetic as production: every changed kernel reproduces the production bits (scratch,
  outputs), checked bitwise in leaves on captured and synthetic inputs, then end to end by raw IDs and SHA-256 of the
  SAVE payload after fresh prompts, STOP/retry, prefix reuse and SAVE/RESTORE.
- No regression of TG, PP at other lengths, long-context appends, vision, tool calls or memory. Phoenix tests ≤ 64K.
- Opt-in switches; default path byte-identical. Qualified packages go to production with a rollback.

## Baseline (production `qwen4-780m-decode-accel-e73cf99a`, ELF `b5746304`)

Fresh 32,680-ID English/code prompt, warm worker, `STRATA_PREFILL_TIMING=1`: 81.0–82.0 s, **398–403 PP**. 4,352 IDs:
~10.2 s (424 PP, warm). GPU phases at 32K (ms): qsa attn 20,700 (25.6%), gemm gate/up 10,800, hc read 8,800,
gdn (Q5_K qkv/gate projection) 7,800, qsa proj 6,500, gemm down 5,700, gdn recurrence 3,600, gdn out proj 3,600,
router+shared 3,600, qsa select 2,800, combine 2,800, gdn conv 1,500, ple 1,400.

Recon trace (`gufo-prefill-recon-CDppb3AS/trace32`, same ELF): MMQ 37.0 s = dense 21.1 s (Q5_K 9.7 s at ~6.8 TOPS,
Q6_K 9.0 s — the K=256 HC up projections at ~2.9 TOPS — and Q8_0 2.6 s, of which 1.0 s is the 4-row inject on a
64-row fallback tile) + routed 15.9 s (~4.1 TOPS); attention chunk 18.1 s + merge 2.8 s.

## Roofline (measured on this laptop, warm clocks)

`leaf/wmmapeak.hip`: INT8 WMMA 14.5–15.7 TOPS, FP16 WMMA 14.4 TFLOPS, FP32 FMA 5.7–5.8 TFLOPS (dual issue). The first
cold pass measured 5.6 TOPS INT8: the earlier "5.78 TOPS" roof in the prefill roofline goal was a cold-clock number.
Dense MMQ runs at ~45% of the INT8 roof, routed MMQ at ~27–33%, the exact attention at ~10% of the FP32 roof.

## Results

| # | Change (opt-in) | Leaf | E2E (same ELF, ABBA/ABC-CBA) | Exact |
|---|---|---|---|---|
| P0 | `STRATA_PHOENIX_MMQ_TILES=1`: compact-grid routed MMQ, each expert's J=128 tiles plus the remainder in the narrowest of 16/48/64/96/128 | per-tile cost by width (J=32 costs more than J=48 on every routed format) | routed MMQ phases −26% at T4096; 32K gate/up+down 16.5 → 12.1 s | SAVE SHAs equal |
| A1 | `STRATA_PHOENIX_ATTN_X8=1`: eight chunks a block, thread per cell for all 8 heads, scalar-loaded queries, bit-reversed partial sums | 1,640 → 804 µs per 32-query 32K batch | 32K qsa attn 20.9 → 11.9 s; 32K 420 → 465 PP | bit-exact on 5 captured fixtures + synthetic 8K/32K; SAVE SHAs equal |

## Package 1 qualification and cutover (2026-12-09)

Main `667e98ca` (tiles) + `e7637fd1` (x8 attention; compiled only in the qualified q4_lite build), plus the existing
exact merge-v2 kernel (`STRATA_ATTN_MERGE_V2=1`). Candidate ELF `1bb6f12c…` (built from `e7637fd1`) with the package
env vs the production ELF `b5746304…` with the production env, fresh worker per arm, run dir
`qwen4-uma-prefill-exact-20261209/` (`pq1` statetest ABBA, `pq2` cold + held ABBA, `pq3` 64K ABBA, `cmpids.py`).

| Check | Production | Package 1 |
|---|---:|---:|
| fresh 4,352 IDs, PP | 403.8 / 419.2 | 493.8 / 490.6 |
| fresh 32,680 IDs, PP | 401.0 / 395.2 | 477.4 / 473.2 |
| fresh 65,280 code IDs, PP | 378.0 / 379.0 | 454.7 / 453.7 |
| 32,680 TG (128 IDs) | 37.53 / 37.40 | 37.56 / 37.31 |
| restored 32K holdouts, pooled TG (3 × 192) | 38.53 / 37.96 | 38.62 / 38.26 |

Identical in every arm: statetest IDs and SAVE SHA-256 A/B/C (`1a9ee1b0…`, `632add7a…`, `4099f5f3…`, the same as the
decode goal's reference), cold IDs at 4,352 and 32,680 with STOP/retry and SAVE/RESTORE replay, 576 holdout IDs and
drafts (85/105, 85/105, 82/109), the 64K output and its SAVE SHA-256. One first-request 4,352 decode in a package
arm ran 100 ms windows (TG 17.2); the repeat arm and all other requests were normal — the known first-request noise.

Cutover: `~/.local/share/strata-deployments/qwen4-780m-prefill-exact-e7637fd1/` via drop-in 95 (ELF SHA-256
`1bb6f12cb7d1a299c349b869b032ee0e7f56dfa832e31f241ba96e21ed73f2f0`). Live 32,722-ID counting request, two each:
PP 394.6 / 395.8 → **474.5 / 475.3**, TG 41.9 / 42.2 → 41.2 / 42.2, both answered 323. Smoke: text, solid-image
vision (green), text after vision, named tool call + follow-up (FERN-29). Rollback: point drop-in 95 at
`qwen4-780m-decode-accel-e73cf99a`, daemon-reload, restart.

## Rejected / negative

- Compact grid with J=128 only (no remainder tiles): no gain (the early-exit blocks of the group launches cost little).
- All tiles J=64: −14.5% routed MMQ, worse than P0's mixed widths. J=32 remainders: 4% slower than J=48.
- Attention, thread per cell with queries in LDS: LDS-bound (one 16-byte broadcast load per 4 FMAs), 1.08×; with 2 cells
  a thread the register file spills (256 VGPRs + scratch), 0.43×.
- Attention dot products left to the compiler's contraction: a harmless-looking restructure changed which product
  is fused and broke parity; the kernel writes the chain out (`fma(k0, q0, k1 * q1)`, then seven fused steps).

## Live plan

1. ~~Qualify P0 + A1 (+ exact merge v2) as package 1, cutover~~ — done, 32K 400 → 475 PP.
2. HC read: fuse the K=256 Q6_K up projection with `gr_mix_r` (saves the 128 MB `gated` write + read per call,
   ~3–4 s at 32K); cheaper first: tile width / occupancy of the K=256 product.
3. Dense K-quant MMQ (P2): per-element scale work on the VALU around each WMMA (Q6_K: int multiply, convert, two
   multiplies, add per 16-K step); exact rewrites of that epilogue.
4. 4-row HC inject: exact narrow product instead of the 64-row fallback tile (~0.5 s).
