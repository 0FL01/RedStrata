# Qwen4 decode on phoenix-nxm (gfx1103)

Status: complete. Source: [operator brief](request.md), 2026-12-05.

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

Upstream code checked: `032fe60b27` (standalone one-stream graph, different executable), `902ea23283` (per-expert CPU dependencies), `5ea521afe4` (Q6/K-quant RDNA dispatch) and `c0120dde42` (grouped K-quant, not the IQ expert path). The fork already has gfx1103 dot4. Matching acceptance in the old comparison did not imply equal MTP cost: upstream loaded a Q8_0 sidecar, the fork kept the original `blk.40`. In the production fork the 47 proposals cost **307 ms total**, far less than the **~5 seconds** removed by bypassing CPU staging.

**Reverse intervention on upstream itself:** same `f60fcb31` ELF, Q8_0 sidecar and prompt, `STRATA_COLD_OVERLAP=0 → 4`: **9.35 → 17.89 tok/s**, **125.40 → 13.11 ms/round** job prep, **783.69 → 3.96 MB/round** staged. No ID or acceptance change (48/48). Mode 4 only bypasses assembly for eligible cached experts; different cache residency explains why this arm still staged some bytes. With mode 4 and its dependency queue disabled, row execution increased **36.15 → 38.39 ms** but less time went to staging and E2E improved to **18.81**. Do not rank the CPU schedulers using these end-to-end values alone. Absolute speeds in this series differ from the earlier upstream 19.89; both interventions agree on the cause.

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

### P5: re-profile and attempt the transfer to Q5

The final 20 traced launch intervals now average **42.31 ms**; Q6 W2 **7.05 ms**, Q6 W1 **2.76 ms** unchanged. Median W2 head dispatch across 51 calls **9.895 → 4.899 ms**. Block size **256 → 128**, VGPRs **40 → 48**, zero scratch in both: a claim of fewer registers or eliminated spilling would be wrong. The GPU waiting for the host is still the largest interval (**14.33 ms**), not a 14 ms shader calculation. This trace also has 48 rather than 24 CPU tasks; use untraced P4 ABBA for the isolated GPU switch.

The same scheduling idea in a temporary **Q5_K** kernel gave a much smaller return: `2048x12288` **340.03 → 320.93 µs**, `4096x2048` **93.52 → 91.61 µs**, all outputs exact. Prose **21.36** within flanking **21.12/21.46 tok/s**, so the Q5 patch is not in the release. Upstream's LFUSE/QFUSE/GDN_SPLIT/PLE_BATCH/SH_STREAM bundle was also inside that bracket (**21.29**). No shader throughput claim from these arms.

Two CPU scheduling probes kept identical FP32 checksums on layers 0/8/16. One whole expert per core was generally slower (layer 0 **0.91–1.00** vs **0.82–0.84 ms/batch**); the donor-style dependency queue sometimes improved the same layer to **0.79 ms** but also reached **2.08 ms**. No stable improvement across layers. The donor dense bundle (Q8_PACKED/MMVF_ROWS/ATTN_LANECELL/TSUM) gave **21.49 vs 20.99** on a reverse prose pair and **21.38 vs 21.00** at 16K, overlapping the earlier **21.52** 16K control. It is a small config candidate, not another 2× and not included in the initially qualified binary profile.

### HTTP is a separate release gate

The upstream service gave **20.4 decode / 203.9 prefill tok/s**, 85.11 s wall on the fresh 16,384-token request. The first fork cutover passed worker identity and direct PLE but offered **0/0** drafts on the very same request (**15.6 decode**); the gate rolled it back. The native verifier intentionally falls back to W1 with an active penalty history. The old server implicitly supplied `presence_penalty=1.5` from the non-thinking card even with explicit `temperature=0`; upstream does not. `b1ab2c71` ports that precedence rule as the run-config opt-in `greedy_without_card_penalties`: only card-provided penalties are removed, only when the effective requested temperature is zero. Explicit penalties remain supported on their previous W1 path. No change to unconfigured servers or sampled model-card settings. All eight `serve.test_model_card_sampling` tests passed, including explicit/shared/config precedence.

Rebuilt `strata` from integrated `main` at `b1ab2c71c739`, including the concurrent agent's landed commits (not attributed to this series). HIP Release `gfx1103`, `q4_lite`, prompt MMQ; SHA-256 `be52f2b01aa2e324d50b8f6f41723dce26f7358167c5119ba32cf82e0bc58671`. Final 16K dense-bundle on/off/on: **21.35 / 21.82 / 22.00 tok/s**; 47/47 acceptance and all 96 IDs unchanged. No repeatable **decode** win: do not deploy those extra switches. Prefill in those three runs was 266.29 / 254.14 / 266.84 tok/s; this goal did not optimize prefill.

## Production and closure

The deployed ELF matched the tested binary. One-shot qualification: fresh 16K **10.09 → 21.82–21.98 decode tok/s**; independent prose **9.72 → 21.52**, all 96 IDs exactly equal on both tapes. Fixed model/profile/placement and greedy W2. Kernel probes checked every FP32 output on the six Q6 shapes, not just argmax. No runs or edits in the other agent's working tree or on RX 6700 XT.

| Actual HTTP service, same fresh 16,384-token request | Upstream `f60fcb31` | Fork `b1ab2c71` |
|---|---:|---:|
| Prefill tok/s | 203.9 | 251.2 |
| Decode tok/s, 96 tokens | 20.4 | 21.6 |
| Total HTTP wall time | 85.11 s | 69.73 s |
| MTP accepted/offered | 47/48 | 47/47 |

Same returned text, 0 cached tokens on both arms; different MTP formats. This is one live pair, not a confidence interval. New service active and enabled on `127.0.0.1:8080`, capacity 200,000, Q4_0 KV, same two UD-IQ3_S shards, original projector (answered `green`), direct SSD PLE FD and no PLE shard mmap. No fresh GPU warnings or stop reasons during qualification; final cutover minimum sysfs free VRAM **2,458 MiB**. Five further requests of 24 output tokens: worker `RssAnon` unchanged at **652,572 KiB**, 9 FDs and zero `VmSwap`; the 628 KiB RSS increase was file-backed. Not a soak or a leak-freedom proof. No near-cap rerun in this series.

Deployment: `~/.local/share/strata-deployments/qwen4-nxm-b1ab2c71c739-decode-gfx1103/strata`. Config: mapped CPU rows, four-wave Q6 W2, 48 CPU tasks, `greedy_without_card_penalties=true`. Upstream rollback pointer: `~/.config/strata/server.env.pre-qwen4-nxm-b1ab2c71c739-decode-gfx1103`. Direct receipts: `guard-main16`, `guard-main-prose`, `guard-up-http`, `guard-cutover-qwen4-nxm-b1ab2c71c739-decode-gfx1103`, `wave-profile.txt` in the run directory above.

Stop here: both replicated changes are in main and active. The remaining large GPU wait overlaps CPU expert work. Neither a whole-expert job, a dependency queue, a VNNI substitution nor another Q5 launch gave a repeatable qualification win. Changing which experts run on CPU vs GPU is a different numerical policy; revisit that only with a quality gate and independent routing tapes. The full 417 MB head now streams at about **86 GB/s** at W2 on the isolated kernel; that is effective weight throughput, not a measurement of total DRAM traffic or a claim that the whole model is at its ceiling.
