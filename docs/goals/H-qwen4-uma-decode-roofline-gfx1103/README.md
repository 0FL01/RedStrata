# H-qwen4-uma-decode-roofline-gfx1103

Status: active. [Operator request](request.md), 2026-12-05.

## Initial plan

1. Compare the deployed ELF to a clean `main` on a fixed 32,768-ID tape: original UD-IQ3_S, 200,000 cells, Q4_0, embedded NextN, W2 greedy, 96 emitted IDs. Record prefill, decode, acceptance and round times separately. Profile the unmodified graph, not merely the fastest kernel. Inspect the six named commits rather than re-porting them.
2. Measure isolated CPU/GPU and concurrent bandwidth on Phoenix. Price an expert-byte pass against exposed CPU work, not the sum of overlapping CPU and GPU intervals. Prototype GPU-visible role pointers using the real IQ rows before changing placement. Check arithmetic separately from dispatch.
3. Reduce proposal cost independently: control with the existing prefix head, then compact ranked rows with a reversible ID map. Check draft coverage, verifier output, emitted tokens per round, and ms/emitted token. Revisit deeper chains and attention after repricing the verifier.
4. Independent donor and arithmetic review. Alternate against the same binary/control without profiling overhead, compare the greedy output IDs, build production and verify HTTP before advancing the deployed baseline. Follow new measured bottlenecks beyond 30 tok/s. No DFlash2, converted weights, or RX 6700 XT experiments.

Evidence and experimental sources: `~/.cache/opencode-tmp/opencode/polystrata-runs/H-qwen4-uma-decode-roofline-gfx1103/` on phoenix-nxm; donor clones in the corresponding development-host cache. Separate worktrees; no shared-checkout edits. R1 baseline/roofline in progress, R2 prototypes in progress, R3 E2E promotion pending, R4 final bottlenecks pending.

## First checkpoint: price a round, not a launch

- Running worker (`/proc/.../exe`), `b1ab2c71`, SHA-256 `be52f2b01aa2e324d50b8f6f41723dce26f7358167c5119ba32cf82e0bc58671`. The configured `1cebb043` deployment has the same ELF hash; do not identify a binary from `server.env` alone. Clean release `90ccedcf` (`gfx1103`, q4_lite, prompt MMQ, ROCm 10.2), SHA-256 `fd60b38c598174b957ed72fcc9705f9d08246bba79f477338960788168aa6432`.
- `guard-prod/`: 32,768 input IDs (tape SHA-256 `d0e2e48afa040fd4c5dc9d4c81ca287857eb1d66d033d47445770389088167a0`), 32,767 prefetched, 96 emitted, 49 rounds, 47/47 accepted. 4,427.2 ms decode = **21.68 tok/s**; prefill **217.24 tok/s**. Compilation overlapped part of this run; do not use it as an isolated prefill A/B. 824/30,720 target route hits (2.68%). Pool 40.016 ms/round (gate/up 25.078, quantization 0.279, down 13.343); ring wait 33.836 ms is a host-side timer, not another 33.836 ms of GPU math. NextN proposals 317.443 ms, appends/seals 148.552 ms total. Zeroing all proposal time would only give 23.36 tok/s at unchanged yield. For 30/35/40 tok/s the complete round must shrink from 90.35 to 65.31/55.98/48.98 ms at the observed 96/49 yield.
- Aaron donor `7d6a820e`: 43.72 tok/s at 32K comes from ~2.99 tokens per **68.49 ms** step, up to three drafts; not 43.72 plain decoder steps/s. 8845HS, different memory size, artifact, KV and sampling. Native already groups owners and reuses IQ weights within an expert; original gate/up/down spans and the per-layer CPU join distinguish it from the donor GPU MoE. QEngine `e836bdde` stores the token/previous-hidden pair one draft cell earlier than this engine. Do not copy its rollback/position logic wholesale. ik_llama `4c44dea7` normalizes one 8192-wide hidden row, not our four independent 2048-wide RMS rows.
- `698b2832` fuses verifier HC stages and pairs projections when supported; `a8fcea67`'s K=256 Q6 path comes **after** the gfx1103 Q6 dispatch and does not replace that dispatch. `41854924` adds prefix rows, not frequency-ranked IDs. `64d8d769` adds half-wave down only for eligible split IQ formats. `59d8a119` and `195fffcd` qualify their defaults for RDNA2, not this APU. `qsa_layer_impl` already returns immediately after KV/index append for a proposal-less NextN row. No port needed for that exit.

## Phoenix bandwidth and first 32K arm

32K quiet main control (`guard-main`): 96 IDs in 4,366.0 ms (**21.99 tok/s**); prefill 32,767 in 134.459 s (**243.69 tok/s**). Same 96 IDs as production. Experimental compact 16,384-row draft head (`guard-rank16`, 27,525,120 original Q6_K bytes, versus 417,177,600 full): **22.58 decode / 240.38 prefill tok/s**. Same 47/47 acceptance and all IDs. Includes the 1,879 distinct context IDs and special tail; frequency prior from separate repository documentation, not generated answers. Same-state proposal average **6.62 → 1.98 ms**. Total proposal saved 218.1 ms, whole decode saved 115.2 ms in this single pair. This is a preliminary result on a counting prompt, **not** a production promotion. The target still computes the full head.

Measured effective read bandwidth, decimal GB/s, five repetitions, coherent mapped disjoint buffers per reader, CPU pinned to even logical CPUs (one per physical core). Service active; system platform profile `low-power`, unchanged. Every CPU chunk and GPU pass matched its checksum. No inference and no DDR counter in this measurement.

| MiB per buffer / physical CPU workers | CPU only | GPU only | CPU simultaneous | GPU simultaneous | simultaneous sum (median of sums) |
|---|---:|---:|---:|---:|---:|
| 256 / 6 | 47.34 | 86.58 | 23.41 | 48.36 | 71.56 |
| 512 / 6 | 47.37 | 86.59 | 23.50 | 46.81 | 70.18 |
| 256 / 8 | 48.03 | 86.29 | 23.45 | 48.18 | 71.46 |

`bandwidth/run-20261205T191400Z-3565661/` has code hashes, controls and each guard. Adding isolated 48+86 would overstate the measured concurrent roof by ~1.9×. The main CPU pool reports **20.4 logical GB/s** across row phases: 42% of the isolated CPU read rate or 87% of the simultaneous CPU share in this particular synthetic mix. Neither ratio measures memory-controller occupancy during inference. Read-only GPU mapping can improve elapsed time even where simultaneous CPU+GPU readers reduce aggregate throughput. Use actual expert multiplicities and exposed waits to select placement.

## Where time goes at 32K

`guard-trace`, rocprofv3 on unmodified main: 98 graph launches for 49 rounds, traced decode 20.33 tok/s vs 21.99 untraced. A steady 20-launch span (ten two-launch intervals) took **91.46 ms per two launches**, of which 84.25 ms had at least one dispatch in flight, 7.21 ms had none. Dispatch residency is **not** shader occupancy. The wait-flag kernels accounted for 34.31 ms; do not add them to the host's 39.49 ms CPU pool. Two Q6 heads accounted for 9.22 ms per interval (10 target calls and 9 proposal calls within the selected span, not ten of each). Target Q5 GDN projections took 11.50 ms per two launches for 692.06 MB of original tensor payload (~60.2 GB/s effective). At 86.3 GB/s a single payload pass would take 8.02 ms; even reaching that synthetic streaming rate saves only ~3.48 ms here. GDN state commit alone took 3.21 ms (128 VGPR, 1,024 B LDS, zero scratch). QSA attention chunks took 2.91 ms (40 VGPR, 10,752 B LDS); pooled block scoring took 1.24 ms (64 VGPR, 16,896 B LDS, 48 B scratch). Scoring **already shares pooled key loads across W2 rows**. Counts cover only the named kernels, not every operation of each layer.

## Placement changes the critical path

Same 32K tape, ELF `fd60b38c`, original weights, prefix draft head 65,536 + control tail, trained `profile-mix6.bin` (`b537f8cf…`), 32 swaps per adaptation. All 96 IDs equal to the original control and 47/47 accepted in each arm. These cache slots are **copied device weights**, not the direct-GGUF prototype.

| `--expert-cache` / adapt every | Hit rate | CPU distinct per layer | CPU pool ms/round | PP / TG tok/s |
|---|---:|---:|---:|---:|
| 256 / never | 5.28% | 12.74 | 39.11 | 241.06 / 21.89 |
| 1024 / never | 14.50% | 11.52 | 36.56 | 239.12 / 23.60 |
| 1024 / 4 | 38.33% | 8.74 | 27.58 | 243.28 / **25.87** |

`guard-mix256`, `guard-mix1024`, `guard-mixadapt`. The adaptive path charged 582.2 MB of logical reads across 49 rounds, not necessarily SSD traffic. This is +9.6% decode from the matched 1024 static arm, rather than a universal speedup from increasing hit rate. Check reverse order, independent continuations and process memory before deployment.

**Holdout rejects a deployment shortcut.** Restore the same 32,680-cell native session, then ask independent English/Russian prose questions at 32,722/32,741 input IDs. Each emitted 128 tokens. Full main took **6,169.7 / 6,486.6 ms** of decode (accepted 55/71 and 51/76); compact 16K **5,731.3 / 8,204.2 ms** (55/71 and **25/101**). Prefix 65K **5,838.2 / 7,317.5 ms** (55/71 and 37/89). Both draft-only switches preserved **all 128 IDs** on both questions. English improved, Russian regressed; the counting prompt does not exercise vocabulary coverage. Do not select either subset globally on its counting result. With 1024 fixed trained placement + prefix, the first differences vs main were EN index 21 (10964 → 8213) and RU index 16 (151839 → 457). The GPU and CPU expert arithmetic differ, so that arm's time on a changed trajectory is not an exact same-work speedup. Receipts: `held-{main,rank16384,prefix65536,pl-1024-0}/result.json`.

The completed 32K counting sweep (`guard-main/rank16/rank65/prefix65/rank32/ref`) paid 47 proposals, accepted all 47 and emitted the same 96 IDs in every arm. Full-head controls at the ends were **21.99 / 21.45 tok/s**; ranked 16K/32K/65K **22.58 / 21.81 / 22.41**; contiguous prefix 65K **22.00**. Proposal times per call were **6.62 / 6.70 ms** on the controls versus **1.98 / 3.38 / 2.96 ms** ranked and **3.11 ms** prefix. The 32K row-list timing is nonmonotone in this series: do not infer a linear latency curve from bytes alone.

## GDN: save the verifier's delta, not the whole tentative state

`gdn/run-20261205T195018Z-3575598/`, **Radeon 780M gfx1103**, W2, 30 layers, 16 key / 32 value heads, state dimension 128. Saving 990,720 B of FP32 deltas and decays during verification allows commit to apply only the accepted prefix, without recomputing the reductions. Stock and candidate matched every one of **16,465,920 state floats and 245,760 verifier outputs** in each of two deterministic synthetic fixtures, keep=0/1/2. For keep=2 the median verifier cost increased **1.255 → 1.353 ms**, but commit fell **3.069 → 1.713 ms**. Paired verify+commit saving: **1.259 ms** for keep=2, **1.159 ms** for keep=1. The state read/write control was **1.683 ms**; 125,829,120 logical bytes / 1.713 ms = **73.4 GB/s**, not a DRAM counter. On-device commit resources **124 → 64 VGPRs**, LDS **1,024 → 0 B**, no scratch. This is a leaf result, not a model throughput or SAVE/RESTORE claim; next test in the native verifier graph with the same Q4_0 prompt, full greedy IDs and accepted/rejected state.

## Native MTP depth and the second-language control

`guard-chain{2,3,4}` on the 780M: same experimental ELF, original verifier, target-anchored native NextN, static 16K ranked draft rows, original 256 cache budget. CLI only; no lazy fences. The same 96 greedy output IDs at 32K cost **4,239.2 / 3,865.9 / 4,439.6 ms** respectively: W2 **22.65**, W3 **24.83**, W4 **21.62 tok/s**. Computed on paid rounds: W2 **86.51 ms** for 1.96 emitted IDs, W3 **113.70 ms** for 2.82, W4 **138.74 ms** for 3.00. To beat W2 on this trajectory W3 needed <124.68 ms and W4 <132.48 ms. W3 clears that bar, W4 does not. This highly predictable counting input is not evidence that a three-row chain wins on prose. CPU pool cost grows 40.25 → 53.55 → 65.99 ms/round.

`held-cyr/result.json`: including the shipped Cyrillic base, context and special tail (59,055 rows) preserved all 128 IDs and the full-head acceptance on both holdouts. EN **6.170 → 5.804 s**, RU **6.487 → 6.187 s** of decode. Static prompt-specific subset in this screen; qualify the request-aware implementation separately.

Isolated loopback HTTP A/B (`http-prod`, `http-adapt`), 32,719 uncached prompt IDs, 96 output tokens, 200K capacity, original weights, direct SSD PLE and native MTP. Production vs `main` + trained 1024 cache, adaptation every 4, 65K prefix: **21.4 → 25.3 decode** and **243.6 → 242.8 prefill tok/s**. Same returned text and 47/47 proposals; both passed vision. Wall time **138.86 → 138.61 s**. This changes neither the English-only nature of the counting benchmark nor the measured prefix regression in Russian. Do not deploy the combined profile on this evidence alone.
