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

### P2: production build and re-profile

`3a935053`, HIP Release with `STRATA_PREFILL_MMQ=ON`, ELF `3339f9b11203b1647f6d16a4f984591c36778f98a47acedae200e3ba2975f635`. Same binary off/on: 16K **10.09 → 19.77 tok/s**; 56-ID open-ended prose question **9.72 → 19.67 tok/s**, all 96 outputs match each baseline and prose acceptance is 43/51 in both. The production CPU-pool test passed all 168 comparisons. `rows.cpp` also compared every FP32 output for 13 real experts at each of layers 0/8/16. Removing copy prep took 0.946–1.719 → 0.001–0.002 ms per hot batch; hot repeated row times overlap. This micro does not reproduce the model run's colder rows.

- Disabling the lookahead thread **lost**: 19.19 vs bracket 19.67/19.74 tok/s on prose, despite removing work on another thread. CPU row run increased to 41.58 from 38.18–38.33 ms/round. Keep it on.
- Packed Q6 was the wrong transfer from the upstream 780M config. Eleven alternating device-event samples on the 248,320-row real head: W2 **8.830 → 5.928 ms**, but W1 **4.809 → 5.938 ms**, the packed/self-test FP32 outputs differed and prose E2E was only 19.55. No change to production arithmetic.
- `rocprofv3` on the mapped prose run: last 20 `hipGraphLaunch`-to-launch intervals (two launches per round), **45.66 ms/interval**. GPU wait flag **15.85 ms** is waiting for host work, not extra math to add to CPU time. W2 Q6 **9.13 ms** (4.45 head, remainder smaller matrices), W2 Q5 **4.84 ms**, W1 Q6 **2.76 ms**, GDN commit **1.59 ms**. Trace itself slowed 19.7 to 17.79 tok/s; release decisions use untraced arms.

### P3/P4: price the new bottlenecks

- CPU: `rows.cpp` at 12/24/48/96 pool tasks pointed to 48. W2 prose at 24 tasks **19.60/19.79**, 48 **20.07**. Gather alone **19.77**, gather + 48 **20.11**: no independent reason to enable gather. `cpu-probes.sh` substituted upstream's single VNNI `vpdpwssd` for multiply-add + add in the IQ gate/up kernel: verified instruction and FP32 checksums, but no repeatable speedup across three real layer types. Do not ship it.
- GPU: `q6probe.cpp` compared stock W2 with the fork's existing four-wave/two-unroll launch using the same real weights, Q8_1 inputs, FP32 accumulator order and all outputs. Head **8.737 → 4.861 ms**, `2048x8192` Q6 projection **319.44 → 176.88 µs**, `4096x2048` **223.93 → 106.17 µs**. All six distinct Q6 shapes exact. This specifically avoids the packed head's W1 loss and arithmetic change. Price it E2E on both tapes before promotion.

Receipts under `~/.cache/opencode-tmp/opencode/polystrata-runs/nxm-decode-gps/` on phoenix-nxm; previous pair: sibling `upstream-strata-nxm-20261205/`.

**P4 release gate:** `STRATA_RDNA3_Q6_W2=1`, no weight conversion. With mapped rows and 48 CPU tasks, prose ABBA **18.96 → 21.00 → 21.16 → 19.89 tok/s**, all 96 IDs and 43/51 accepted. With the same task count at 16K: **19.68 → 21.52 tok/s**, 96 identical IDs, 47/47 accepted, same number of verify rounds. All four-wave real-weight matrix comparisons used nine timed samples per arm after warmup. The 48-task setting alone was not a universal win: 16K **19.84 at 24 vs 19.68 at 48**, despite a shorter CPU pool time. Use 48 for this qualified combination, not as a new engine default.
