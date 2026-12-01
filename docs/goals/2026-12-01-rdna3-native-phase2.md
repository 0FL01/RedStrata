# Goal: RDNA3 Native Prefill & Decode Acceleration — Phase 2

Status: complete
Source: [request and initial plan](rdna3-phase2/request.md)  
Last updated: 2026-12-01

## Objective and execution directive

Improve native Inkling-2-Mini prefill first and serial decode where hardware evidence supports it. Iterate on Radeon 780M: profile → falsifiable hypothesis → real-weight prototype → measure → implement → E2E and greedy ID comparison → commit/push qualified changes → reprofile. Stop exploring a branch when there is no materially different testable hypothesis; close the goal only after rollout and verification. The throughput ranges are research guides, not gates.

## Frozen contract

| Outcome | Acceptance and primary evidence | Status |
|---|---|---|
| R1 — P0, eliminate Q2_0 prefill fallback | Grouped Q2_0 down and accompanying gate/up profiled on the three affected layers, with same-day 4K A/B and greedy ID comparison. Measure the whole MoE path, not just down GEMM. | verified, opt-in and not exact |
| R2 — P1–P5, pursue hardware-testable levers | Document adaptive tiling, RCO MoE WMMA, attention (SWA and global), ragged verifier/DFlash2, and remaining serial decode/staging hypotheses with evidence, dispositions, and the next distinct experiment if any; integrate qualified wins only. | verified, [experiment record](rdna3-phase2/experiments.md) |
| R3 — publish and roll out | Atomic commits in RedStrata `origin/main`; gfx1103 build in the existing `strata` user service on `phoenix-nxm`, production config points to that binary and enables qualified wins. Check actual process executable and HTTP inference, 4K prefill/decode, and long context after deployment. | verified, [production receipts](rdna3-phase2/experiments.md#production-rollout) |
| R4 — handoff | Keep this goal and the ledger current; final report includes before/after, failed experiments, residual bottlenecks, SHA and production state. Retain useful rerun inputs/results; remove Phase 2 throwaways. General subagent review. | verified, [archive and replay tooling](rdna3-phase2/experiments.md#production-rollout), reviews noted below |

## Constraints and change envelope

- `phoenix-nxm` (`ssh -i ~/.ssh/laptop stfu@192.168.76.144`), Radeon 780M `gfx1103`, HIP/TheRock 7.13, `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` and Q8_0 KV. Historical 4K baseline: **188.5 prefill / 17.37 decode tok/s**, 0.0 CPU-expert ms/token. Take new controls; do not compare across incompatible placement, `--prompt-batch` or sampler settings.
- Inkling inference only: `src/poly/`, relevant `src/prefill/` and `src/kernels/`, MMQ instances in CMake, research tooling/docs and the existing launch config. Keep default behavior outside measured paths (new features opt-in). Compare greedy IDs on identical prompts and report the first divergence if any.
- Avoid repeating planar packing, LDS-staged IQ3 lookup and full HIP Graph without a new mechanism. No unrelated worktree edits or artifact cleanup.

## Current checkpoint

- Phase 2 closed after the rollout. The user-requested DFlash2 verifier follow-up is a separate goal; it does not change this deployment.

## Current state

- `origin/main` started at `28ce217146ed90517492f5cda42d481d0af626c4`; it documents the `a7096225` production rollout. The original service was restored after the guards and supplied the HTTP baseline.
- Both original checkouts have unrelated changes. Phase 2 uses an isolated source/build under `~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-phase2/`. Previous results: [RECON](2026-12-01-rdna3-native-decode-recon.md), [ledger](ledger.md) and host `polystrata-runs/redstrata-recon/`.
- P0, P1, H2 and packed signs are on `origin/main` as `06a72ceb`, `81b4521a`, `c1ea220e` and `04bd7658`. The [experiment record](rdna3-phase2/experiments.md) contains P1–P5 screens, measured rates and rejected directions.
- Production is `04bd7658` on `phoenix-nxm`; the running ELF matches the qualified release. Controlled 4K **267.1–268.8 prefill / 17.71–17.73 decode tok/s**, versus historical **188.5 / 17.37**; CPU experts remain **0.0 ms/token** on that fixture. HTTP **255.0 / 18.2** on 4,128 tokens and **185.0 / 13.9** on 65,548 tokens. DFlash2 is off.

## R&D handoff

- P0 A/B on Radeon 780M: 4,096 prompt IDs from `redstrata-recon/prompt-4096.ids`, two 2,048-row batches, Q8_0 KV, reserve 3072 MiB, swaps off, 2,670 cached / 402 UMA experts, 128 greedy W1 IDs. Installed A1/A2 **184.9/186.4 tok/s**; candidate flag-off **187.0**; flag-on B1/B2 **250.3/250.2**. Decode **17.35–17.44** (installed) vs **17.37–17.39** (on); CPU expert time rounded to **0.0 ms/token** on all legs. The old runs and flag-off agreed on all IDs. Flag-on agreed across repeats; first old/new difference at **ID 40, 68199 → 68120** (39-ID shared prefix, 41/128 equal by position). This switch changes gate/up and down arithmetic; W1 dispatch itself did not change.
- Separate rocprofv3 pair, one output ID, inference span **22.44 → 16.83 s**. Total expert slot kernel time **6,026.60 → 41.97 ms**; Q2_0 MMQ **0 → 122.44 ms / 24 launches**; other MMQ (MoE and dense) **8,455.78 → 8,782.40 ms**. Activation quant (including dense) **539.15 → 559.17 ms**, SiTU including fused slot quant **286.21 → 269.45 ms**, expert sum **289.51 → 307.55 ms**, H2D copies (including staging) **275.67 → 286.46 ms**, D2H copies **14.20 → 14.65 ms**, flash unchanged within **11 ms** of **2.27 s**. The host's event waits overlap GPU work and are not additive. Raw logs/traces: host `rdna3-phase2/p0/{a1,a2,off,b1,b2,a-prof,b-prof}*`; [runner](rdna3-phase2/bench-prefill.sh), [trace summary](rdna3-phase2/trace-prefill.py).
- Final reviewed build (only `1152 → 2304` Inkling down, gfx11 not gfx115x): **189.1 → 250.6 tok/s** (+32.5%); 4K TTFT **21.657 → 16.344 s**; W1 **17.43 → 17.42 tok/s**, p90 **57.133 → 57.183 ms**. Each arm matched all 128 IDs of its earlier counterpart. Forced on the old 48-ID continuation both candidates had the same history at the split: at ID 40 the old top two were `68199:0.054219`, `68120:0.049476`; on they were `68120:0.052587`, `68199:0.051715`. First-token probability `16:0.205716 → 0.201533`, same top-1. Not a sampled-quality or logit-equivalence qualification.
- General review: Q2_0 down has 64 values / 18 bytes per block; K1152 ends two Q2_0 blocks inside the final K256 step, so the kernel reads 36 bytes into either the following same-type row or zero tail. Cached slots and staging already satisfy that rule. The existing parity tool's `0xFF` overread sentinel is appropriate for MMVQ but is NaN for MMQ; give this path the zero tail only after the vector check. Keep dense and gate/up Q2_0 outside the opt-in scope.
- `poly_mmq_tiles_test` passed 57 existing cases on gfx1103 (not Q2_0 math). The model-side `poly_expert_parity` helper stopped at `the GGUF has no routed experts`: it enumerates separate gate/up tensors, but the measured RCO GGUF has joined gate/up. It was not counted as a pass and wasn't modified. Use the real Q2_0 down tensor directly for a leaf check; engine traces/IDs exercise it already.
- P1: cached slots already launch in `<=32`, `33–128`, `>128` groups; staged slots are unpartitioned by default. `ncols_opt` chooses J, `ncols_max` still supplies the grid. Q2_0 moving from J96 to J112/128 also changes workgroup 128→256 and I64→I128. Record shape-specific outcomes; a J cap is a probe, not a histogram policy.
- P2/P3/P4 recon: Strata `93e5e393` RCO shares decoded blocks across TG × 8 token columns and fuses SiTU in the gate/up epilogue; gfx11's duplicate 16-int8 operands and 8 accumulators/lane change the register trade. Local `native_w11_kernel` uses macrotiles/64-value stages at another geometry, not an Inkling plug-in. PolyStrata `6864a41c` WMMA flash works on FP16 K/V and gfx12's 8-half fragments; local Q8_0 K/V is two-plane and gfx11 needs duplicate 16-half inputs plus a different accumulator layout. Check simple lane/lean/H2 paths first. PolyStrata `f98ad12d` changes short-RESTORE draft readiness on RDNA2, not verifier throughput; don't use it as evidence that the ID-49 gfx1103 mismatch is fixed.

## Checkpoint history

- 2026-12-01: isolated clean main, verified target service and compiler paths, froze P0 A/B. The existing remote RedStrata checkout is not the candidate source.
- 2026-12-01: P0 repeatable +34–35% prefill versus same-day flag-off/installed, no W1 gain, non-exact greedy trajectory. Reprofiled before picking the next tiles/attention probes. Reviewed narrower admission under validation; no deployment decision yet.
- 2026-12-01: final narrowed admission repeated both ID streams and +32.5% prefill on the same binary. Land behind `STRATA_RDNA3_Q2_0_MMQ=1`; use it as the next experimental baseline, not a byte-identical substitute for stock.
- 2026-12-01: first two P1/P3 screens: adaptive MMQ **252.9 → 257.0 tok/s**, all 128 IDs match P0. Packed-half H2 **230.2 → 246.3 tok/s** in a separate traced 8K pair, both SWA and global faster; H2 is non-exact. Gfx11 WMMA attention and staged partition/copy switches did not win. RCO down leaf gains did not survive E2E; rejected even with the same D4 quantization and 128 exact IDs. Continue with the distinct gate/up and verifier experiments, not more of the same downs.
- 2026-12-01: RCO gate/up also lost at 4K. K3 ragged reuse **20.15 → 21.56 tok/s** at 128 outputs and identical IDs vs stock K3; not equal to loaded W1 at ID40 and p90 gaps still **165 ms**. Packed signs landed with a repeatable exact W1 gain: **17.37–17.42 → 17.71–17.73 tok/s** and **24.25 → 22.79 ms** in expert slots. Rank-only WMMA was the last promising prefill arm from the rank/relative split; BF16 relative projection was slower.
- 2026-12-01: rank-only WMMA made 4K **276–278 tok/s** but missed the real-controller precision gate even with scaled correction halves, and the original arm differed at ID49 on held-out 8K. No promotion. Forced-history DFlash2 still differs at ID40 with RDNA3 MMVQ off; broad kernel toggles did not restore parity. Rollout uses only the four already qualified optimizations.
- 2026-12-01: first rollout rolled back cleanly. `serve/server.py` derives the engine family from the binary name; a custom arch-suffixed name made it add `--vision`, which Poly rejects. Retry with `strata-poly` as the basename and the code SHA and arch in its parent directory. No launcher or sidecar code changes.
- 2026-12-01: rollout succeeded with the corrected basename. Checked executable bytes and enabled flags in `/proc`, loopback smoke, untraced HTTP 4K and 64K, and unchanged vision setup. Removed scratch executables/sources/builds after archiving and verifying the evidence.

## Completion

- R1–R4 verified. Code changes are opt-in; the final build with all Phase 2 flags off matched the original 128 greedy IDs. Production opts into two arithmetic-changing prefill paths: first difference at output ID 40 (`68199 → 68120`) on the controlled 4K fixture. Adaptive MMQ and packed signs each kept all 128 IDs in their isolated on/off checks.
- Radeon 780M HIP checks: `poly_mmq_tiles_test` 57 cases; `poly_inkling_attend_test` with H2; `iq_multi_parity`; real-weight IQ slot byte comparison. The joined-RCO model is not supported by the older `poly_expert_parity` fixture. Results are hardware-specific and not a sampled model-quality claim.
- Production binary is isolated from both original development checkouts. Backup config and original executable are intact; host receipt archive retains traces, throwaway source overlays and build logs without putting those files into the repo.
