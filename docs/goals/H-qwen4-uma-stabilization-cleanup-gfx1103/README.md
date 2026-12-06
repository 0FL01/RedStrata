# H-qwen4-uma-stabilization-cleanup-gfx1103

Status: active. [Operator request](request.md), 2026-12-06. Baseline: [prefill](../H-qwen4-uma-prefill-roofline-gfx1103/README.md), [verifier](../H-qwen4-uma-decode-roofline-gfx1103/README.md). Work in a separate checkout from the RX 6700 XT campaign.

## Finish line

- P1/P2: localize all three English/code disagreements on identical trajectories to operators and tensors; distinguish placement, rounding, state, nondeterminism and draft proposals. Qualify corrections with intermediate errors, target distributions, same-input IDs and same-day speed on Phoenix. Counting alone does not qualify a path.
- P3: exercise PP/TG, vision, failures, STOP, rollback, restore, slots and near-capacity state with the original GGUF. Preserve user sessions and rollback deployments; no production fault injection.
- P4/P5: after qualification replace proved losers, retaining necessary geometry/backend fallbacks. Count removed paths, switches and net lines. Record the R&D lifecycle in AGENTS.md. Verify the resulting production service. No W3 or 700 tok/s work.

## Current experiment

Use the previous campaign's `qual_ab.py`, `enmix-prefix.ids` and saved result JSONs on phoenix-nxm. Compare repeat runs of the deployed ELF before attributing ID differences to any kernel. Both prior arms registered 14,800 MiB and captured direct-role verifier windows on all 40 layers. The three short holdout suffixes ran with `chunk=0` after restore: their timing is not a measurement of WMMA prefill. The shared 32,680-token prefix did run batched; compare its residual before restoring or feeding any suffix.

## Matched 32K replay, 2026-12-06

Hardware and model as above; ROCm 10.2, 200K capacity, original UD-IQ3_S, direct SSD PLE, Q4_0 KV, native W2 greedy. Same deployed ELF (`6ea281e4…` SHA-256), deployment env from old/new `server.json`, otherwise the preceding goal's `qual_ab.py` arguments (including default short-read=64, **not** HTTP short-read=0). Independent processes and private snapshots. Evidence: `~/.cache/opencode-tmp/opencode/polystrata-runs/H-qwen4-uma-stabilization-cleanup-gfx1103/` on phoenix-nxm, `replay.py`, `guard-{fast1,fast2,base1}`, `qual-*/{result.json,prefix.r,engine.log}`. No user slots used.

| arm | 32,680-token PP ms | streamed experts | pooled 3 × 128 TG tok/s |
|---|---:|---:|---:|
| base1 | 113177.2 | 79624 | 34.82 |
| fast1 | 57467.6 | 0 | 35.33 |
| fast2 | 58577.3 | 0 | — |

- Fast A/A: identical 384 generated IDs and byte-identical sampled prefill residuals (511 positions × 8192 FP32 values; SHA-256 `45dc100b6057d7ce5f1126378d3f3922f62baa2a3ac6d7a05b14ead6a172f758`, including position tags). This bounds nondeterminism on the samples, not all tensors. Base vs fast: residual RMS difference 0.9970, max 37.8167, relative L2 0.4576, **before SAVE, proposals or generation**. Both logged `pinned_mib=14800 unregister_errors=0`.
- Fresh runs reproduced all three first different IDs, zero-based: DB 32 (`328` vs `2972`), Python 6 (`36760` vs `22306`), PR 53 (`7151` vs `5614`). Replaying with the shared reference trajectory and requesting just one output gave Python `36760/22306` with no proposals. For DB and PR, appending the shared trajectory to the request crossed the 64-token short-read threshold: the suffix ran as PP chunks of 72 and 95. Under that **different** schedule DB gave `2972/2972`, PR `7151/5614`. Do not count DB as fixed. For full-logit replay keep short suffixes on the verifier and check actual chunk sizes.

## MoE operand oracle

On the original first shard, first 256 contiguous blocks of the first gate/up/down tensor encountered for each format, CPU oracle using llama.cpp `19ff817fb` gguf-py, `role_rounding.py` in the run directory. Decode the FP32 reference, recover the integer codes and assert exact reconstruction in FP32. Holding those codes fixed, compare rounding the scale and affine term to FP16 before their application (as in `rm_decode32_to_f16`) vs rounding only the final weight. This does **not** test GPU byte permutes, routing or MMA layout.

| tensor | format | different / 65536 | max abs |
|---|---|---:|---:|
| blk.0 gate | IQ3_XXS | 12880 | 0.00024414 |
| blk.10 gate | IQ3_S | 13913 | 0.00012207 |
| blk.16 gate | IQ4_XS | 11417 | 0.00006104 |
| blk.16 down | Q4_K | 44428 | 0.00012207 |

An isolated single-rounding ELF is built; neither the weight count nor a token agreement can establish that this operator caused the first differing target logit. No inference path qualified for promotion yet.
