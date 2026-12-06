# Goal: Qwen4 Long Horizon prefix reuse

Status: active

Last updated: 2026-12-06

Source: user request to fix, profile, verify, push and deploy Qwen4 Long Horizon reuse on RX 6700 XT and RDNA3.

## Objective and finish line

Keep the exact Qwen4 native MTP prefix through long OpenCode tool sequences. Read only the new suffix for an append;
rewind to a verified checkpoint for a rewritten last reply; on a retry after STOP reuse the safely committed prompt.
A real edit before all retained points can still require prefill. Never reuse state based on session ID alone.

| Outcome | Acceptance and primary evidence | Status |
| --- | --- | --- |
| R1: Same-session reuse | Matched native worker tapes (exact append, edited last reply, early mismatch, STOP/retry); check greedy IDs and state at the same frontier. | Verified |
| R2: Long agent run and switching | Guarded long-context multi-step replay including real OpenCode request shapes and auxiliary traffic. Quantify reread length, checkpoint cost and p95 TTFT; prevent unnecessary eviction by auxiliary requests. | Pending |
| R3: Both architectures and rollout | Build and run the same implementation on gfx1031 and gfx1103; push to `origin/main`, deploy behind the qualified option, and verify live health and reuse. | Pending |

## Scope

Qwen4, one HIP GPU, native MTP live and saved state, server/request diagnostics and focused fixtures. No new cache storage
format, inference arithmetic, client dependencies or implementation for other architectures beyond the shared fix. Keep the
default behavior unchanged. The cache's exact token/image and steering checks remain authoritative.

Complete the frozen outcomes with the smallest justified change. Replan on measured results, not speculative cases.

## Current checkpoint

R2/R3: profile the long OpenCode-shaped tape using the real Qwen4 tokenizer/template and production placement.
Roll out the qualified option without changing the model or other tuning. Independent conversations can still replace
the native live state; do not claim automatic isolation without a switch-time witness.

## Current evidence

The installed RX 6700 XT worker read all 6,181 IDs after a change to only the last ID of its 6,144-ID live prefix;
a true append reused 6,144. A STOP at 8,192 in a 12,288-ID prompt reused 0 on an identical retry. OpenCode's
21:55 reproduction missed after a tool call, then twice read from zero after the first request was cancelled.
Exact wire witness: `polystrata-runs/prefix-root-rx6700xt.mnRbxZ/` (local cache).

- R1 verified on gfx1031 and gfx1103 with the installed model on each host, ROCm 10.2, greedy, adaptive swaps disabled.
  The 2,051-cell rewind checkpoint crossed a sparse-pool completion; the live target/draft SAVE contents matched the
  original at the same position, including the open pool, excluding only uncommitted K/V after the position. All eight
  subsequent IDs and the live SAVE digest matched explicit RESTORE plus the same suffix on each GPU. Early edit reused 0.
- Both workers restored 8,192 after STOP and read only 4,096 of the 12,288-cell retry. At 32,809, a changed suffix reused
  32,768 and read 41 in 179 ms (RX 6700 XT) / 229 ms (780M). Capture was about 63.3 MiB of host state, 3.2–3.3 ms /
  11.0–11.2 ms at 32K; rewind itself 3.2 ms / 6.8–7.4 ms. This is running-state cost, not a K/V copy. The initial raw
  file comparison differed only in the stale end of a rounded page; that part is not committed or read on continuation.
- Primary receipts: `qwen4-long-horizon-20261206/{rx-pilot3,guard-rx-pilot3}` on RX 6700 XT and
  `{phoenix-pilot2,guard-phoenix-pilot2}` on `phoenix-nxm`. Fixture: `tools/qwen4_native_turn_cache.py --freeze`.
  Both guards passed. 36 targeted server tests passed. No production change yet.
