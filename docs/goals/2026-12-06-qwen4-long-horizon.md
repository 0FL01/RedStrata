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
| R2: Long agent run and switching | Guarded long-context multi-step replay including real OpenCode request shapes and auxiliary traffic. Quantify reread length, checkpoint cost and p95 TTFT; prevent unnecessary eviction by auxiliary requests. | Same-session replay verified; switch protection pending |
| R3: Both architectures and rollout | Build and run the same implementation on gfx1031 and gfx1103; push to `origin/main`, deploy behind the qualified option, and verify live health and reuse. | Verified |

## Scope

Qwen4, one HIP GPU, native MTP live and saved state, server/request diagnostics and focused fixtures. No new cache storage
format, inference arithmetic, client dependencies or implementation for other architectures beyond the shared fix. Keep the
default behavior unchanged. The cache's exact token/image and steering checks remain authoritative.

Complete the frozen outcomes with the smallest justified change. Replan on measured results, not speculative cases.

## Current checkpoint

R2 remainder: price a bounded explicit one-shot switch against routed auxiliary traffic. Independent conversations can
still replace the one native live state; the rollout does not add automatic parking or promise hot reuse after compaction.
Do not add a full snapshot on each turn. The next comparison needs the same long prefix, one short side request, and the
same returned request, with snapshot bytes, time, host headroom and resume position recorded.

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
  Both guards passed. 36 targeted server tests passed.

## Long replay and rollout

The synthetic tape renders 100 OpenCode-shaped requests using each deployed model's actual tokenizer and template,
with structured tool arguments/results and appended OCM meters. It is not a recorded interactive CLI run. The same
candidate binary used its normal placement settings for each leg, not the fixed-placement pilot settings.

| GPU and first prompt | Subsequent calls | Max fresh IDs | p95 wire TTFT | Median checkpoint save |
| --- | ---: | ---: | ---: | ---: |
| RX 6700 XT, 65,699 | 99, all warm (8 rewinds) | 81 | 489 ms | 3.23 ms |
| Radeon 780M, 32,924 | 99, all warm (7 rewinds) | 81 | 635 ms | 10.95 ms |

On RX 6700 XT, the matched second call with the flag off read all 65,779 IDs and reached first ID in **62.27 s**.
With the flag on it reused **65,698** and took **0.384 s**. All 16 generated IDs on the two matched calls agreed
(temperature 0, same model and executable). On 780M the second call reused 32,923 of 33,004 in 0.607 s to first ID;
no matched cold 780M arm was run. Long receipts: `rx-chat-{A,B}`, `phoenix-chat`, and matching `guard-*` directories.

Code `82c46a25` is on `origin/main`. The RX 6700 XT uses `qwen4-ablitv2-r102-native-turn-cache` (SHA `88694fa85bf8…`);
`phoenix-nxm` uses `qwen4-780m-native-turn-cache` (SHA `ced92be79e4e…`). Both run the same code, Qwen4, 200,000 cells,
ROCm 10.2, and the existing model, placement, auth and vision settings of each host. Guarded live HTTP smoke on each
reused 1,238 of 1,269 IDs after rewriting the previous turn (original prompt 1,239), and both passed vision then text.
Readiness, running executable and flag were verified. Receipts: `guard-rx-deploy` and `guard-phoenix-deploy`.

Rollback on either host: remove only the user service drop-in `90-native-turn-cache.conf`, run
`systemctl --user daemon-reload` and restart `strata.service`. The previous executable, config and slot directory
are intact. On 780M leave `80-exact-profile.conf` in place.
