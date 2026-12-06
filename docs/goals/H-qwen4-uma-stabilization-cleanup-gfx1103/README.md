# H-qwen4-uma-stabilization-cleanup-gfx1103

Status: active. [Operator request](request.md), 2026-12-06. Baseline: [prefill](../H-qwen4-uma-prefill-roofline-gfx1103/README.md), [verifier](../H-qwen4-uma-decode-roofline-gfx1103/README.md). Work in a separate checkout from the RX 6700 XT campaign.

## Finish line

- P1/P2: localize all three English/code disagreements on identical trajectories to operators and tensors; distinguish placement, rounding, state, nondeterminism and draft proposals. Qualify corrections with intermediate errors, target distributions, same-input IDs and same-day speed on Phoenix. Counting alone does not qualify a path.
- P3: exercise PP/TG, vision, failures, STOP, rollback, restore, slots and near-capacity state with the original GGUF. Preserve user sessions and rollback deployments; no production fault injection.
- P4/P5: after qualification replace proved losers, retaining necessary geometry/backend fallbacks. Count removed paths, switches and net lines. Record the R&D lifecycle in AGENTS.md. Verify the resulting production service. No W3 or 700 tok/s work.

## Current experiment

Use the previous campaign's `qual_ab.py`, `enmix-prefix.ids` and saved result JSONs on phoenix-nxm. Compare repeat runs of the deployed ELF before attributing ID differences to any kernel. Both prior arms registered 14,800 MiB and captured direct-role verifier windows on all 40 layers. The three short holdout suffixes ran with `chunk=0` after restore: their timing is not a measurement of WMMA prefill. The shared 32,680-token prefix did run batched; compare its residual before restoring or feeding any suffix.
