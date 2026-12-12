# Phoenix AgentOps: single-stream 50–60 TG/s

**Active**, 2026-12-13. [Operator request](request.md). Continue the
[W4 cost study](../H-qwen4-uma-decode-accel-gfx1103/README.md#w4-projection-and-gateup-replay-2026-12-12)
on the live **original** UD-IQ3_S, not Swift. Protect the [clean Q rollback](../2026-12-12-inference-cleanup.md#production-receipt).

## Initial plan

1. Verify worker ELF, service, flags and mapped roles. Recreate 34K/197K prefixes;
   measure IDs divided by decode wall, delivery gaps, acceptance, window costs and KFD.
   Re-profile long sampled W2. Keep trace, warm replay and HTTP wall separate.
2. Port the width-neutral lab harness and one-read Q5 and owner GU to current Q.
   Price W3 and W4 **including** reseal on real IDs. An oracle prices a verifier,
   never a production throughput result. Check per-layer owner counts and residual costs.
3. Test causal draft survival separately, including parallel masked proposals from
   intermediate states. Re-evaluate the earlier DFlash2 estimate if the verifier gets cheaper.
   Contrast bandwidth cuts for W2; don't repeat Q24, self-chain or Q3 top-20 as-is.
4. Re-profile and integrate only a paid winner. Require matched greedy and seeded runs,
   graded tasks, tools, isolation, retry, fallback, live state, prefill, memory and guards;
   verify the live worker and timed requests after any rollout. Keep losses out of dispatch.

## Receipts

On `phoenix-nxm` under `~/.cache/opencode-tmp/opencode/polystrata-runs/`:
`phoenix-agdecode-1213/handoff` (prior evidence), `phoenix-wide-1213` (this goal).
Use both GPU locks and `run_guarded.py`. `db6c79e0` and deployed `dbca6062`
have identical `src`, `include` and `CMakeLists.txt`. Release HIP `q4_lite`,
ROCm 10.2, Ryzen 7 7840HS, 780M gfx1103 low-power, Q8 Engram and physical 200K Q4_0.
