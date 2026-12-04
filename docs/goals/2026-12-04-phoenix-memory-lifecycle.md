# Goal: Phoenix memory lifecycle — KV/VMM growth stalls and mapped-expert locality on the 780M

Status: complete
Source: operator request, 4 Dec 2026, Phase 2 after the [ROCm 10.2 rollout](2026-12-04-rocm102-migration.md): a new
research goal from the measured bottlenecks of the new production baseline, prioritising real AgentOps
time-to-correct, TTFT, warm append, session continuation and efficient use of UMA over isolated kernel benchmarks.
Start with RECON of H1 (KV/VMM lifecycle and decode-entry stalls) and H2 (THP/TLB-aware mapped-expert locality).
Last updated: 2026-12-04

## Objective

On phoenix-nxm (7840HS / Radeon 780M, gfx1103, ROCm 10.2 production), H1 and H2 each end with a measured answer:
the exposed cost on real multi-turn agent workloads, an oracle ceiling, and either a qualified exact opt-in change or a
closed hypothesis with its evidence. No new memory tier ships without a proven E2E gain.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest
unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text.
Finish when every required outcome is resolved and affected constraints remain satisfied. Stop substantive work at a
proven external blocker, an approved budget boundary, or when no remaining in-scope action has a falsifiable expected
result; record the exact evidence and smallest unlock.

## Frozen Contract

### Required Outcomes

- R1: H1 RECON — KV/VMM lifecycle and decode-entry stalls on ROCm 10.2
  - Source: "Разложи critical path на allocation, map/unmap, release, registration, synchronization, page faults и
    фактически exposed host stalls. Определи частоту … на реальных multi-turn agentic workloads. Изучи существующие
    механизмы … Не дублируй … Сначала оцени доступный E2E выигрыш. Если stall уже устранён или практически не влияет на
    workload, закрой гипотезу с доказательствами."
  - Acceptance: per-event breakdown of a KV-growth event (shrink, syncs, unmap/re-reserve, free-memory polling, map,
    UMA refresh/registration, faults), the number and exposed time of such events per real multi-turn agent task, an E2E
    ceiling, and then a qualified change (bounded reuse, amortised growth, incremental registration or fewer syncs) or a
    closed hypothesis.
  - Primary evidence: private probe build `LIFECYCLE` lines, client/task receipts, ABBA.
  - Status: verified (closed: H1a shipped opt-in, H1b closed by frequency)
  - Evidence: see [H1 results](#h1-results).
- R2: H2 RECON — bounded THP hot tier for mapped experts
  - Source: "read-only audit реальных expert access patterns, temporal locality, registration churn и TLB penalty.
    Построй oracle/ceiling для bounded hot tier с учётом …" (copy and registration cost, reuse and hit rate, extra pinned
    RAM, lost reclaimable file cache, memory pressure, swap, major faults, cold start and warm continuation, placement and
    numerics); "Проверь небольшие memory budgets … pressure-aware fallback … THP необходимо подтвердить фактически";
    no new memory tier without a proven gain.
  - Acceptance: measured access/locality/churn audit at ≤64K, a verified-THP leaf (AnonHugePages / smaps), an oracle
    gain per budget against its memory costs, and a decision; an implementation only if the oracle pays E2E.
  - Primary evidence: route capture, smaps, leaf and oracle receipts.
  - Status: verified (closed: no tier; ceiling below its memory and copy costs)
  - Evidence: see [H2 results](#h2-results).
- R3: qualification of anything shipped
  - Source: priority on AgentOps time-to-correct, TTFT, warm append, continuation; the rollout's qualification rules.
  - Acceptance: exact (IDs, SAVE), same-day ABBA ≤64K, real OpenCode/graded tasks, memory pressure receipts; opt-in.
  - Primary evidence: qualification table.
  - Status: verified for the one shipped opt-in
  - Evidence: `STRATA_PHOENIX_UNMAP_BASE` (`00849358`): exact (4K ABBA IDs and placement equal on the same ELF), real
    OpenCode client ABBA all passed, builds on 7.13 and 10.2; opt-in, gfx1103-gated, not deployed (rare event).
- R4: records
  - Source: goal/ledger/commits as in the previous goals; independent `general` review.
  - Acceptance: this goal, ledger entries for decision-changing findings, pushed commits.
  - Primary evidence: `git log origin/main`.
  - Status: in_progress
  - Evidence:

### Constraints

- C1: low-power profile; guarded hardware runs; child processes cleaned; service restored.
- C2: tests up to 64K tokens (operator, 4 Dec 2026).
- C3: one SDK per process (ROCm 10.2 production; 7.13 only as labelled control).
- C4: production changes only after qualification; existing sessions and caches are not destroyed for a test.
- C5: exact W1 numerics, placement policy unchanged unless qualified; opt-in, gfx1103-gated.

### Non-goals

- Kernel-level decode speed (closed in decode-speed), power profile, model or policy changes, copying the whole GGUF
  into pinned memory.

## Change Envelope

- Target: `src/poly/engine.cpp` (cover/vmm/shrink_cache/refresh_uma, expert placement), `disk_sessions.cpp`,
  `conversations.hpp`, serve consumers; Phoenix run dir `polystrata-runs/rocm102-migration/` (shared with the rollout)
  and `docs/goals/phoenix-memory-lifecycle/`.
- Allowed: private probe builds, opt-in flags. Forbidden: default-on changes, new dependencies, a shipped hot tier
  without an E2E win.

## Existing mechanisms (code map, before RECON)

- KV growth is capacity-triggered: `cover()` extends KV to `round_up(end + 1024, 4096)` rows (`kv_rows_for`); when free
  memory is short it first calls `shrink_cache()` (settle swaps, two `cudaStreamSynchronize`, D2D moves of hotter
  experts into lower slots, `vmm_unmap(arena_)`), then maps KV pieces (`cuMemCreate/Map/SetAccess`). With
  `STRATA_VMM_RELEASE_WITH_ADDRESSES` (Linux) `vmm_unmap` unmaps all kept pieces, frees and re-reserves the VA, remaps,
  and polls `cudaMemGetInfo` up to 100 × 1 ms until 7/8 of the returned bytes show as free. A shrink marks
  `uma_dirty_`; the next single-token eval runs `refresh_uma(true)`, registering newly non-resident experts
  (`hipHostRegister` read-only|mapped per merged gap).
- Existing opt-ins: `--vram-pool` (shared handle pool), `STRATA_INKLING_BATCH_KV_RELEASE` (one polling target for batch
  KV release), compact SWA, trim headroom (skips clean-trim advice under headroom), UMA lifecycle (production).
- No huge-page path for GGUF aliases or KV; no shipped hot tier (earlier bounded hot slots saved memory but did not win
  agent latency: [UMA goal](2026-12-02-phoenix-native-uma.md)).
- Slot RESTORE adopts IDs without checkpoints: a continuation that diverges from the saved tip re-prefills (seen on
  7.13 and 10.2 alike during the rollout).

## H1 results

Private probe [`lifecycle_probe_patch.py`](phoenix-memory-lifecycle/probes/lifecycle_probe_patch.py) on the production
configuration (ROCm 10.2, `8172af6e`, BF16_EXACT + KQ_UNIFORM, reserve 3462):

| Event | Breakdown |
|---|---|
| 4K CLI, decode-entry growth 4096→8192 rows | shrink 120.0 ms (unmap 85.6 MiB: **100 polls, 107.3 ms, target not reached**), KV map 5.9 ms, UMA refresh 7.2 ms (28 experts) |
| 64K CLI, prefill growth 4096→61440 | shrink 117.7 ms (107.4 ms polling, 982 MiB), map 78.4 ms |
| 64K CLI, decode-entry growth 61440→69632 | shrink 120.5 ms (107.4 ms polling), map 9.9 ms, UMA refresh **82.1 ms** (333 experts, 1.08 GiB) |
| Real OpenCode task, first long request 4096→20480 | shrink 128.8 ms (107.5 ms polling), map 17.9 ms, refresh 30.1 ms (91 experts) |
| Same task, return to the long session after a short request | KV had been trimmed by 0.27 GiB (expert cache 2579→2579, unused) and regrew: map **500 + 354 ms** (lc2), 6 + 15 ms and 8 + 109 ms (lc3) |

- **H1a (shipped opt-in).** [`freeinfo.hip`](phoenix-memory-lifecycle/probes/freeinfo.hip): on the 780M `hipMemGetInfo`
  counts unmapped and released VMM pages as free immediately (7.13 and 10.2, 128 and 960 MiB); a target measured from
  the post-unmap reading was not reached within 300 ms (free memory stayed flat after the release), one measured from
  before the unmaps was reached at the first check (1.1 ms).
  `STRATA_PHOENIX_UNMAP_BASE=1` (`00849358`) takes that earlier reading in `vmm_unmap()`. With it, real-task shrinks
  took 19–20 ms (0 polls). 4K ABBA on the same ELF: IDs equal, placement 2670. Real OpenCode ABBA (production vs flag):
  all passed; cold 16K request prefill 59.84/59.99 → 59.66/59.89 s; totals within client variance. KV trims already
  had this treatment via `STRATA_INKLING_BATCH_KV_RELEASE` (production). Frequency in serving: the production log shows **three**
  UMA refreshes after load (622 starts, ~600 requests since 1 Dec); shrinks that displace no expert are not logged, so
  this is a lower bound, not a census. The saving per shrink (~107 ms) is measured; its aggregate serving value is
  small on this evidence. Limits: the wait now ends on a reading taken before the address work, so memory another
  process takes or frees in that window can end it earlier or later than the old timeout would have (the old wait
  never succeeded on this host); under such external activity a following map or `/v1/vram` sizing could see
  different free memory and place experts differently. Not deployed on its own.
- **H1b (closed).** KV trim + regrow on a long→short→long switch costs 20–850 ms of map time depending on memory
  pressure (memory PSI `some` avg10 3.3 coincided with the slow regrow, MemAvailable ~12 GiB; the cause of the slow map
  is not isolated), and the freed memory went unused in the fixture. The production log shows only **11** KV trims in
  its whole history; in 7 the expert cache refilled (e.g. 2642 → 2665), which shows the memory was used, not that it
  paid. Observed rarely: no policy change on this evidence.
- Slot RESTORE re-prefills a diverging continuation on 7.13 and 10.2 alike (checkpoints are not restored); recorded,
  not pursued here.

## H2 results

Verified-THP leaf ([`slots_thp.cpp`](phoenix-memory-lifecycle/probes/slots_thp.cpp), production 10.2 kernels and env,
real GGUF expert bytes, 8 random experts of 128 per launch, 600 launches; THP copies show AnonHugePages = full VMA size
before and after registration, anon4k copies 0):

| Tensor | dev µs | map (file 4K) | anon4k | thp |
|---|---:|---:|---:|---:|
| IQ3_XXS gate/up blk 8 | 250.6 | 278.0 (+10.9%) | 278.9 | 251.9 |
| IQ3_S gate/up blk 9 | 277.7 | 308.6 (+11.1%) | 309.1 | 278.7 |
| IQ2_XXS gate/up blk 3 | 205.1 | 233.3 (+13.7%) | 233.2 | 205.7 |
| IQ2_S gate/up blk 6 | 233.4 | 262.5 (+12.5%) | 262.4 | 233.6 |
| IQ2_XS gate/up blk 12 | 222.2 | 251.7 (+13.3%) | 249.3 | 222.1 |
| IQ1_S gate/up blk 0 | 183.3 | 205.3 (+12.0%) | 205.0 | 184.3 |
| IQ4_NL down blk 6 | 152.7 | 156.1 (+2.2%) | 156.0 | 152.7 |
| down type 42 blk 0 | 106.1 | 113.8 (+7.3%) | 113.6 | 106.3 |

The mapped penalty follows the host page size, not file vs anonymous backing (anonymous 4K = file 4K), and host
memory verified as fully huge removes it, down projections included; smaps shows host backing only, so the GPU page
granularity is inferred from timing (the earlier unverified decode-speed note that THP does not help down is corrected). Copy
into THP: ~0.24 ms/MiB (4.2 GB/s; a 4K-page copy is 4.5× slower from faults); registration 23–27 ms per 92–280 MiB.

Real routes ([route capture](../goals/rdna3-decode-speed/probes/route_probe_patch.py) on the production configuration,
[`route_locality.py`](phoenix-memory-lifecycle/probes/route_locality.py)):

| | mapped picks | distinct mapped experts | reuse distance p50/p90 | tier 64: oracle/LRU | tier 128 | tier 256 |
|---|---|---|---|---|---|---|
| 4K, 128 tokens | 13.3% (51/token) | 338 | 1 / 13 tokens | 64% / 68% | 83% / 81% | 98% / 91% |
| 64K, 32 tokens | 18.3% (70/token) | 420 | 1 / 7 tokens | 53% / 51% | 71% / 65% | 90% / 78% |

All-mapped THP oracle ([`uma_thp_oracle_patch.py`](phoenix-memory-lifecycle/probes/uma_thp_oracle_patch.py): every
UMA-registered expert range copied into one `MADV_HUGEPAGE` arena per refresh, identical bytes; same ELF, ABBA, IDs
equal, placement 2670):

| | p50 ms | first token s | huge pages actually obtained (smaps) |
|---|---|---|---|
| 4K, file pages → oracle | 46.56/46.49 → **46.24/46.14** (−0.33, −0.7%) | 13.47/13.46 → 13.79/13.75 | load arena 1194 MiB: 46% huge |
| 64K, file pages → oracle | 59.77/59.75 → **59.28/59.17** (−0.53, −0.9%) | 320.0/320.8 → 325.9/322.6 | load arena 50–65% huge; decode-entry arena (1111 MiB, 333 experts) **0–1%** huge, copy 1.6–2.2 s |

Oracle caveats (independent review): an expert whose ranges straddle two refresh arenas cannot be mapped, so the
oracle's decode-entry refresh mapped 27/28 (4K) and 329/333 (64K) experts against 28/28 and 333/333 in the controls
(those went through the resident/staged GPU path; CPU experts 0.0 ms/token in all legs, IDs equal); it also bypasses
the refresh RAM floor and leaves the arenas pinned. The partially huge arenas mean these deltas neither bound a fully
huge tier nor translate directly into agent time.

Huge-page supply is the binding constraint: with production loaded, `buddyinfo` showed 304 free order-9 blocks (~600
MiB); after a 64K prefill the kernel produced almost none. For the tested GGUF mapping
([`filethp.c`](phoenix-memory-lifecycle/probes/filethp.c), Btrfs `compress=zstd`, `MAP_SHARED` and `MAP_PRIVATE`)
`MADV_HUGEPAGE` returns 0 but `MADV_COLLAPSE` fails with EINVAL and `FilePmdMapped` stays 0; the kernel config file does
not list `CONFIG_READ_ONLY_THP_FOR_FS`. A `madvise` success alone would have been a false witness. `buddyinfo` is a
snapshot of free order-9 blocks, not a guaranteed THP supply.

**Decision: no THP tier now.** Extrapolating the partially huge oracle, full coverage would gain on the order of
0.7–1 ms/token (~1.5% decode; agent time not measured); a 128–256-expert tier (0.4–0.8 GiB pinned, non-reclaimable) covers 65–90% of mapped picks only when the
kernel grants huge pages, which it does not reliably (0–65% here), its hot set shifts as KV growth displaces experts
(+333 at 64K), and copying costs 0.24 ms/MiB with huge pages or 1–2 ms/MiB without. A small (≤ ~600 MiB) tier allocated early with
verified huge pages was not built, so a paying bounded tier is not ruled out; it is not justified by these ceilings.
Revisit with a boot-time hugetlbfs reserve (operator/root decision), a kernel with read-only file THP or large
page-cache folios for the GGUF's filesystem, or a configuration whose mapped share is several times larger.

## Current Checkpoint

- None: complete (RECON of H1 and H2 answered; one opt-in shipped; no tier).

## Current State

- Resolved:
- Last relevant evidence:
- Blocker: none.
- Next: R1.

## Material Decisions

- 2026-12-04: tests capped at 64K (operator).

## Checkpoint History

## Independent review

A `general` reviewer read the change, probes and claims. It found no synchronization defect in `UNMAP_BASE` and
confirmed the gating (Inkling only; other models leave the member false). It pointed out the external-activity window of
the earlier reading, that three logged refreshes are a lower bound on shrinks, that seven refills do not prove a trim
paid, the oracle's straddled experts, RAM-floor bypass and pinned arenas, that smaps verifies host backing only, and that
a bounded tier is not ruled out. Each point is now stated in the sections above; none changed a decision.

## Completion

- Resolved outcomes: R1 verified (H1a shipped opt-in `STRATA_PHOENIX_UNMAP_BASE`, H1b closed), R2 verified (no THP tier;
  ceilings, costs and supply recorded), R3 verified for the opt-in, R4 records and review.
- Commands and artifacts: [`probes/`](phoenix-memory-lifecycle/probes/); Phoenix run dir `rocm102-migration/`
  (`lc1`, `lc2`, `lc3`, `ub1`, `ubx`, `lc/thp1`, `rt-*`, `thpo-*`, `lc/fi-g1`).
- Constraint and diff-scope check: low-power, guarded, ≤64K, one SDK per process; production unchanged; no sessions
  or caches removed; the only engine change is opt-in and gfx1103-gated.
- Final status: complete.
