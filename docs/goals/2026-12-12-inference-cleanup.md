# Goal: remove legacy inference paths from strata

Status: active. Source: operator request after the 2026-12-12 cleanup RECON on `2f4ab8f5`.

## Contract

Remove dead code, retire unused experiments and separate fault injection from serving.
Keep the deployed Qwen4 Q arithmetic, normal defaults, RDNA2 fallbacks, native W2,
vision, tools and session isolation. No model switch. The operator subsequently requested deployment of the cleaned
worker and frontend after qualification: trial first, then persist and recheck health.
Q `b7c76aa2` and rollback C7 keep independent executables, configs and roots.
See the [cutover and short check](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#repeat-the-check-without-rebuilding-the-prefix).

## Plan copied from RECON

1. C1: Delete TOP2, dead device helpers, unused fields and MMVQ/MoE entry points.
2. C2: Retire missing CMake targets; isolate the standalone QSA parity scorer.
3. C3: Remove unreachable compact HC BF16 carry and D4/K1 consumers, retaining
   startup admission, eager MMQ allocation and the ordered SAVE compatibility key.
4. C4: Remove research probes, move deliberate faults out of normal builds; preserve
   real guards and replay tools (state/cache/logits, QSA/MoE, speculative rollback).
5. C5: Simplify QSA/GDN dispatch and NextN vocabulary and head preparation.
6. C6: Review reachable losers separately: fused conv+AB, device plan, GDN NOY.
   Do not infer dead code from a single profile. Preserve all-resident planning,
   mixed CPU misses and proven architecture-specific choices.
7. C7: Fix Settings and launch argument precedence, aliases and scope; test them.
8. C8: Consolidate policy resolution, not kernel math. Keep request-specific and
   short/partial fallbacks, threshold and snapshot semantics.

## Acceptance

Build affected targets and test the changed contracts. Compare same-policy greedy
IDs, finish, W2 and SAVE/RESTORE on guarded gfx1103 65,536 + 4,096 at physical
200K, not Q versus C7. Check vision, tool follow-up and service restoration.
Prefer short checks over rebuilding long prefixes. Record hardware coverage,
limitations and any remaining compatibility decisions here.
