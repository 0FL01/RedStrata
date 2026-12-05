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
