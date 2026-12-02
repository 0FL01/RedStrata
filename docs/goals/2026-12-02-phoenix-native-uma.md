# Native Phoenix UMA execution and agentic throughput

Status: active. Start: `8e387bd2`. Source: [operator brief and initial route](phoenix-uma/request.md), private Phoenix `polystrata-runs/rdna3-uma-recon/REPORT.md`.

## Contract and initial plan

- R1 (in progress; P1): turn prototype D into an engine-owned lifecycle. Measure same-ELF on/off switch cycles, registration, fallback, memory and IDs on gfx1103. A GPU address is not a resident slot; it lives with the registered file pages, not with KV.
- R2 (pending; P2–P5): reprofile after each change. Test direct versus staged prefill, bounded backing versus file-backed weights, KV/conversation admission, then the newly exposed execution cost. A negative result with hardware evidence changes the route; none of these kernel or allocation ideas is a mandatory rollout.
- R3 (pending; P6): compare to the **original installed** W1 using graded tool trajectories, cold/hot and parked returns, 32K/64K/128K/near-200K actual contexts. Report correct tasks and token counts alongside TTFT, p50/p90, prefill/decode, reuse, restore and memory. No adding gains across different series; resident GTT is not aggregate physical memory saved.
- R4 (pending; release): build for gfx1103, deploy qualified settings on Phoenix, preserve rollback; check the running `/proc` ELF, HTTP inference and tool scenarios. Commit/push checkpoints to main. Finish with cumulative evidence, failed approaches and remaining bottlenecks, not the first W1 gain.

Envelope: Inkling GSQ-RCO-IQ3_S, HIP/RDNA3 Phoenix, expert/KV/dispatch and direct serving consumers. Keep opt-ins off on other workers. No model or arithmetic shortcut, weakening verifier checks, production secrets, raw chat, weights or SAVE files in Git. Guard every GPU run and restore service; record untested cases. At most two general agents. Work on one measured bottleneck at a time.

## Current checkpoint

Repeat D against A in ABBA order on the supplied deferred ELF, then implement the same policy with actual engine ownership and eviction events. Primary controls: all four ID files, reused rows, post-short GTT, initial **and** return TTFT, total cycle. Validate the integrated build separately from the prototype. If trajectories or placement change, separate timing from quality and use a graded task.

## R&D handoff

- Original service worker `gemm-93825a2d7811-gfx1103`, SHA256 `93825a2d7811f29a26cd73c8c39cf61e75f2d1b331db3e2515bd1fad03aac425`, 200K capacity, 3474 MiB reserve, no swaps. Keep both qualified trim and small-GEMM switches. The RECON `live.env` omits `STRATA_HIP_SMALL_GEMM_2X2=1`; distinguish reproduction from release comparisons.
- Supplied RECON: eager W1 13.828→14.791 tok/s at 64K (96 equal IDs); 32K graded pair 56.409→51.051 s, different generated lengths. D single ordered switch screen 17.157→16.048 s; initial TTFT regressed 1.038→1.265 s while return improved 2.583→1.428 s. Invalid raw-prefix tool fixtures are not grades.
- Private new runs: `polystrata-runs/phoenix-uma-native/`, alongside rather than inside the source RECON. Use existing fixture/guard/lock; new build from the current tracked source, not the dirty laptop checkout. Start with `switch-abba.sh` (RECON `switch-three.sh`, order A1/D1/D2/A2). Next results determine whether to prioritize batched prefill or registered backing admission.

## Checkpoints

- **D replicated on the supplied ELF.** `recon-switch/switch-{A1,D1,D2,A2}`: wall from before RESTORE to end of return **17.350 / 16.103 / 15.793 / 17.041 s**; return TTFT **2585 / 1636 / 1417 / 2582 ms**. First TTFT **999 / 1231 / 1222 / 1050 ms**. D does not win every decode leg (return 14.61 / 14.33 / 14.79 / 14.54 tok/s). Same four ID files, same 63,536 reused return rows. Short2 resident GTT 10,505,476 vs 9,451,780 KiB. No guard stops, service restored. Proceed to integration: reconcile after real evictions, retain exact registration handles until teardown, do not infer placement from a TLS count.
