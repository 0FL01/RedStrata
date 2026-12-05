# Qwen4 decode on phoenix-nxm (gfx1103)

Status: active. Source: [operator brief](request.md), 2026-12-05.

Finish line: explain the previous 16K decode gap with a controlled intervention; implement and ship repeatable wins on fork main, build the production worker and verify E2E; report negative results and the remaining critical path. No changes on the RX 6700 XT or in its agent's checkout. Keep 200K Q4_0 KV, SSD PLE, original weights, MTP and loopback service; preserve rollback. Opt-ins first, compare greedy IDs. Runs are guarded on the 780M only.

## Initial plan (mutable)

1. **P1**: attribute time per W2 round to staging, CPU row kernels, GPU wait and MTP. Reproduce the suspected staging cost with the same model, executable, tape and routing on both arms.
2. Prototype direct mapped CPU expert rows, compare to the staged baseline in alternating order. No change to arithmetic or GPU residency. If staging is not causal, revisit caching and MTP separately.
3. Re-profile the winner; identify dominant kernels or waits and test the strongest remaining intervention. Promote only repeatable E2E winners. Build and verify the service, including output IDs and live settings.

## Evidence and checkpoint

Prior RedStrata `4f6e92bb` vs Strata `f60fcb31`: 9.89 vs 19.89 tok/s, 96 identical greedy IDs. Job preparation 106.270 vs 4.126 ms/round; ring wait 38.041 vs 36.512; CPU row execution 30.810 vs 36.088. The fork staged 777 MB/round; these are logical bytes, **not** physical SSD reads. This is a lead rather than a causal A/B: MTP and page-cache state differed.

### P1: disappear the copy, not the dot

Same original GGUF, embedded NextN, W2, 289 resident slots, 16,384 IDs, 96 greedy outputs. Ryzen 7 7840HS / Radeon 780M, ROCm 10.2. A1 is unmodified `ab5f4faa`; B1/B2/A2 are one binary with `STRATA_MAPPED_CPU_EXPERTS=1/1/0`. This pilot did not build prompt MMQ; compare decode within this series, not prefill to the previous release.

| In execution order | tok/s | job prep ms/round | CPU row run ms/round | wait for rings ms/round |
|---|---:|---:|---:|---:|
| A1 staged | 9.87 | 108.167 | 30.993 | 34.828 |
| B1 mapped | 19.62 | 0.087 | 40.010 | 36.699 |
| B2 mapped | 19.59 | 0.087 | 39.747 | 35.928 |
| A2 staged | 10.12 | 106.100 | 30.688 | 33.619 |

All 96 IDs match, 47/47 drafts accepted, 12.79 distinct CPU experts per layer per round on every arm. No fresh GPU warnings or stops. Staging copies 774 MB/round; the hot contiguous buffer makes the row kernels themselves about 9 ms faster, but costs over 100 ms to prepare. No read amplification of physical SSD I/O is inferred. This one fork change recovers nearly the whole original throughput gap without changing the drafter or shader arithmetic.

Strata donor: `f60fcb31`, same tree as `v0.2.28`. Its Linux file tier uses `STRATA_COLD_OVERLAP=4`; the standalone `strata-q4-lite` graph commits do not run in this executable. This fork opt-in restricts direct access to forward offsets in one validated mapping, no alternate RAM/direct-I/O source, and no per-expert scale tail; all other cases keep the staged path.

Checkpoint: restore production prompt MMQ, repeat on the production ELF, check an independent prose tape, price the Q6 head and routing-prefetch thread and compare the live service via HTTP. Receipts under `~/.cache/opencode-tmp/opencode/polystrata-runs/nxm-decode-gps/` on phoenix-nxm; previous pair: sibling `upstream-strata-nxm-20261205/`.
