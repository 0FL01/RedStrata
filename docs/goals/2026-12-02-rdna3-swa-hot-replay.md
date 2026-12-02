# Goal: RDNA3 native SWA compaction and hot session replay

Status: active. Production baseline: `cf7071304157`, Phoenix Radeon 780M (`gfx1103`).
[User request](rdna3-swa-hot-replay/request.md) · [Initial plan](rdna3-swa-hot-replay/initial-plan.md) ·
[Hypothesis Ledger](ledger.md) · [Measurements](rdna3-swa-hot-replay/experiments.md)

## Objective and finish line

Qualify and activate exact Inkling KV and conversation reuse on `phoenix-nxm`, preserving all production wins at `cf7071304157`. Continue one hardware experiment at a time; ship only demonstrated wins. Record failures and revise the next hypothesis when the measured bottleneck moves.

| Outcome | Acceptance and primary evidence | Status |
|---|---|---|
| R1 / P1 — Exact SWA compaction | Production ELF off/on with matched placement; physical process VRAM/GTT and host RAM; borrowed contiguous stage, wrap and append, canonical SAVE/RESTORE both ways, rollback and speculative partial keep; long append with global H2 scratch; greedy IDs and prefill/decode. | Verified for measured W1 4K/8K/64K and W8 diagnostic; deeper workload matrix in R3. |
| R2 / P2 — Packed state transfer | Complete packed/unpacked SAVE/RESTORE lifecycle, same bytes and positions, page faults and actual transfer/borrow costs on UMA. Compare mapped or ownership variants where the measured costs warrant a prototype. | Verified for disk; flags selected, mapped bounce rejected. |
| R3 / P3 — Exact replay and hot sessions | OpenCode multi-session workload at 4K/8K/32K/64K/128K/near-200K covering title, tools, canonicalization, rollback, branching and parked return. Measure reused/wasted IDs, cold/hot TTFT, graded task time, RAM/GTT/restore and disk I/O. Compare delta 256 with 128/512 and adaptive scheduling; qualify anchors, prefix sharing, full tip, resident rollback and RAM/spill budget under UMA pressure. | In progress |
| R4 / P4 — Reinvestment | Isolate scratch alias, then compare expert residency with alternative reuse of headroom (batch, global KV, temporal H2 buffers, parked sessions). Measure phase ownership and pressure across VRAM, GTT, CPU and page cache before choosing a policy. | In progress |
| R5 — Rollout | Qualified changes reviewed by `general`, committed and pushed incrementally to `origin/main`, final gfx1103 build and permanent host config. Verify live ELF/hash, HTTP, switch/rollback and actual KV reuse; keep rollback config and report successful/failed hypotheses and remaining limits. | In progress: P1/P2/P3 live and verified; dedicated clean gfx1103 build queued. |

Scope: `src/poly/`, direct serving/cache configuration and bench/goal docs; HIP Phoenix, production Inkling 2 Mini GSQ-RCO-IQ3_S, dense Q8_0 KV, W1, 200000 max context, batch 2048, eight CPU threads, no swaps. Separate placement changes from exact gates and report the first greedy ID difference where any. No changes to Qwen, other GPU families, or model quantization. Existing mechanisms are the control, not a rewrite target without measured cause. Max two agents; production downtime permitted for guarded runs. Use independent private artifacts under the remote `~/.cache/opencode-tmp/opencode/polystrata-runs/`; do not commit prompts with private data, states, model files or service secrets.

## Current checkpoint

- R3: Production switch/rollback check passed. Extend the HTTP depth and L2/auto/spill screen. Test client retention of reasoning before considering adaptive delta scheduling: with stripped reasoning D128/D256/D512 all reuse the same checkpoint.
- R4: Isolate scratch alias at a binding expert+KV cap before spending saved bytes, then compare no-cap alias/funding and batch. Probe stable-address VMM handle ownership on gfx1103 before considering engine changes; remap must beat the real hot restore and fit actual GTT headroom.

## Current state

- SSH confirms `phoenix-nxm`, Radeon 780M (`gfx1103`), 4 GiB VRAM aperture, about 13.6 GiB GTT limit, 27 GiB Linux-visible RAM. Production worker hash `287fd03b8c45781e71ee1b71195df7be507e48fde6eb200136f5f6a6012a31d9`; packed routed signs and scoped H2 enabled; no compaction and zero conversation-cache budget.
- R&D donor reports: [exact SWA](2026-11-25-exact-swa-memory-compaction.md), [packed transfers and hot replay](2026-11-27-hot-session-cache-swa-replay.md), [arena/reinvestment](2026-11-28-unified-vram-arena.md), [Phoenix prefill baseline](2026-12-02-rdna3-native-prefill.md).
- P1: **−170.00 MiB worker GTT** after inference and at the sampled H2 peak, unchanged expert placement and no clear throughput change. Fresh 4K/8K and restored 64K greedy IDs match; diagnostic A/B full SAVE, rollback, bidirectional re-SAVE, and W8 partial-keep FP32/state tapes match. Adaptive stock A/A differed too; the byte gate is fixed CPU share, not free-running prefill. No engine patch needed. `d83e5b7e` pushed; live config verified on→off→on, same ELF and retained optimization flags. [Full receipts](rdna3-swa-hot-replay/experiments.md#p1-existing-worker-compaction-only).
- P2: **4.308→3.933 s** for 63,488-row disk RESTORE+SAVE; 64 greedy IDs and resulting complete canonical state match. Both flags are required for disk stage borrowing. Warm mapped ownership removes a hop in isolation, but pageable bounce and cold pinning lose. `0eace435` pushed and the flags verified on→off→on, same ELF and compact SWA still on. [Full P2 receipts](rdna3-swa-hot-replay/experiments.md#p2-save-and-restore-including-file-io).
- P3: 4K pilot eliminated **8,490** fresh reads and 1.13 GB of legacy spill writes with hot D256. Bounded-effort 4K fixture passed 11/11 grades with all tested intervals and saved ~9K fresh reads against parking off. Actual OpenCode ~1K A/B/A read-tool tasks solved with 1,079 reused + 22 fresh on hot A return. Native full-tip/branch/rollback matched conv+SWA and all global bytes. `48b48d29` pushed after `general` review; production config applied→rolled back→reapplied, same ELF and 11/11 live grades with 36,606 reused. 4096/2048 MiB total/L2, four slots, floor 3584, D256, eight prompt checkpoints. [P3 receipts](rdna3-swa-hot-replay/experiments.md#p3-parking-and-exact-swa-replay).

## R&D handoff

- Compaction already checks its exact switch and ring geometry without a gfx allowlist in `Inkling2::alloc_caches()`. Test the current binary before considering a host/device patch.
- Ready worker DRM on the initial live service: 13,804 KiB VRAM and 11,090,180 KiB GTT, 7,944 MiB shared GTT. This is a point sample, not the physical price of either feature. Use one DRM client per worker, distinguish shared import from private memory, and do not add process RSS to GTT (pages may overlap).
- `general` confirmed the borrowed input's last reader is the local sink GEMM, and gather/store/attention/commit and subsequent writes use `st_`. H2 has a separate workspace and another HIP admission check. Both traced arms show its eight prep/consumer pairs; only compact emitted the 40 gather/commit pairs. A true W8 worker requires a draft/verifier; `--window 8 --no-draft` alone silently tests W1.
- P2 uses a different, expert-transfer `stage_`. It fences compute and upload owners before borrowing. `STATE_PACK=1` alone can select async per-plane copies but does not enable full stage borrowing without `DIRECT_STAGE`. `general` reviewed disk and hot-cache ownership: don't pin long-lived `Spill`/parser buffers by pointer without an explicit lifetime and budget.
- Existing `DIRECT_STAGE` does not start the GGUF upload registration thread when UMA experts are enabled; later `h2d()` refills can split at already registered spans. Ordinary prompt checkpoints can invalidate staged weights, so include a long enough HTTP smoke after changing the flag. Keep the P2 result scoped to disk until R3 measures hot parking.
- Reinvestment accounting: `FUND_EXPERTS` only releases the budget credit withheld for compact SWA (and KV codecs); scratch alias savings can be consumed by new expert slots even with funding off. A boot-resident expert evicted at KV growth has no startup UMA alias. Larger batch can change session identity and H2 shape. Compare physical GTT plus `MemAvailable` and actual routes separately; do not sum overlapping RSS/GTT counters.
