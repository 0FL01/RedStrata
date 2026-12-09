# Phoenix Qwen4 AgentOps Performance (`gfx1103`)

**Goal:** Aggressively optimize end-to-end performance of **Qwen4-35B-A3B** on **Radeon 780M (`gfx1103`, Ryzen 7 7840HS, UMA DDR5, ROCm 10.2, `low-power`)** for real AgentOps workloads — prefill, decode, short tool-result appends, prefix reuse, and session switching / auxiliary isolation — including architectural changes that eliminate whole classes of redundant work.

## Original Operator Request & Contract

- **Hardware & Environment:** Laptop `phoenix-nxm` (`192.168.76.144`, Ryzen 7 7840HS / Radeon 780M `gfx1103`, 27 GiB RAM / 4 GiB BIOS carve-out, Btrfs, ROCm 10.2 SDK, `low-power`). Development checkout on Fedora (`~/ai/agent-frameworks/PolyStrata`); isolated build/run environment on the laptop under `~/.cache/opencode-tmp/opencode/polystrata-runs/agentops-gfx1103/` from current `main`.
- **Production Baseline (`4650af2b` / ELF `6e91abd5`, `qwen4-780m-long-decode-6e91abd5-q8-engram`, SHA-256 `d56edd21138facf18b150224a30d97564a60dd17cb2690d4af8cf1f42d96270f`):**
  - Original split `Qwen4-35B-A3B-UD-IQ3_S`, external `Q8_0` Engram (`--ple-gguf`), native W2 (`--native-mtp --spec 2 --mtp-max-t 2`), physical 200K `Q4_0` KV, mapped GGUF roles (`STRATA_QWEN4_GGUF_GPU_MIB=14900`), T4096 exact prefill, `--native-turn-cache`, `draft_vocab_en.bin` (40,525 base IDs).
  - Baseline numbers: ~504 PP at 32K, **42.81 TG** at 32K and **41.11 TG** at 196K (`explain` control), **36.84 TG** on 196K `agentops` holdout.
- **Correctness & Qualification Contract:**
  - Preserve target arithmetic, canonical state, raw generated IDs on exact matched fixtures, correct sampling, and task quality.
  - For speculative policy changes, separately prove verification, rejection, and lifecycle correctness; never claim an altered trajectory is exact-equivalent without proof.
  - Preserve 200K physical context, Q8_0 Engram, `low-power`, achieved PP/TG, memory headroom, vision, tool calling, STOP/retry, rewind, SAVE/RESTORE, cross-restore, and independent sessions.
  - Use recovery-aware GPU guard (`rdna2-rnd/scripts/run_guarded.py`) and serialize GPU runs.
  - Conduct arithmetic, lifecycle, and correctness reviews via `@general` subagent.
  - Localize reproducible stalls (RECON repeated 196K RESTORE stall; prior control verifier stall) rather than dismissing them as benchmark noise.
  - Qualify reproducible wins E2E, integrate into `main`, commit & push to `origin/main`, deploy qualified production ELF on laptop with rollback preserved; each cutover becomes the next baseline.

## RECON Sources & Real Workload Evidence

- **Primary RECON (`phoenix-nxm`):** `~/.cache/opencode-tmp/opencode/polystrata-runs/agentops-recon-yT3ZrRZb/` (`REVIEW.md`, `bench.py`, `smallsel.cpp`, `selector.cu`, `proxy.cu`, `freshshort.py`, `suffix_replay.py`, `suffix-summary.json`, guard receipts; `source.rev = 4650af2b`).
- **Additional Evidence:**
  - `~/.cache/opencode-tmp/opencode/polystrata-runs/qwen4-uma-long-decode-20261209/` (`base-q8` canonical 32K/64K/128K/196K snapshots, `replay.py`, `sweep.py`, `smoke.py`, `statecheck.py`)
  - `~/.cache/opencode-tmp/opencode/polystrata-runs/long-decode-recon-9vagU8Ob/`
  - [H-qwen4-uma-long-decode-gfx1103](../H-qwen4-uma-long-decode-gfx1103/README.md)
  - [H-qwen4-uma-exact-prefill-gfx1103](../H-qwen4-uma-exact-prefill-gfx1103/README.md)
  - [H-qwen4-uma-decode-roofline-gfx1103](../H-qwen4-uma-decode-roofline-gfx1103/README.md)
  - [2026-12-06-qwen4-long-horizon](../2026-12-06-qwen4-long-horizon.md)
  - [Hypothesis Ledger](../ledger.md)
- **Real `strata.service` Journal Analysis (Dec 5–9, `phoenix-nxm`, 1,011 requests):**
  - **825 warm continuations (`cached > 500`)**: **693 (84.0%)** append `9–16` fresh tokens (median `pp_ms = 660 ms`, total `460.4 s`), **55** append `17–32` tokens (median `913 ms`), **10** append `33–64` (`985 ms`), **14** append `65–128` (`1,499 ms`), **11** append `129–256` (`2,120 ms`), **22** append `257–512` (`2,814 ms`). Over 90% of warm continuations fall in the `1–512` short-append regime.
  - **Observed real evictions:** e.g. Dec 6 `57,140` warm session (`56,928` cached) followed by short `38/40/85`-token independent requests (`cached=0`) then `45,328`-token return (`cached=0`, **78.86 s** cold prefill); and RECON confirmed a 23-token title request evicts a 32K hot session costing **65.6 s** to return (disk SAVE+RESTORE prototype cut this to **5.18 s** with 64/64 exact IDs; 196K disk SAVE+RESTORE took **8.12 s** total for 1.58 GB).

## Live Architecture & Optimization Plan

1. **Triage & Infrastructure (Cycle 0):**
   - Build clean `4650af2b` baseline in isolated laptop directory (`agentops-gfx1103/`), verify parity against deployed `6e91abd5` ELF.
   - Localize the RECON repeated-196K-RESTORE stall with stage/wait instrumentation (`SWAIT`, host I/O/faults, HIP sync/copy timing) and audit `Verifier` wait boundaries.
   - Establish reproducible AgentOps benchmark harness covering session isolation / switching, short appends (2..512 at 32K/196K), and multi-turn replay.
2. **P0 — Native Session Isolation (Bounded In-Memory Prefix Undo-Log + Multi-Session Parking):**
   - **Architectural insight:** Full 200K QSA K/V + `idx_pooled` + `q8_proxy` is **1.63 GB**, but the non-KV recurrent frontier (30×GDN S/conv + PLE + NextN running + QSA tails/deads/cursors) is only **66.2 MB**, and an auxiliary request of `N` tokens only overwrites `[0 .. N)` (~**8.1 KB/cell** across all 11 QSA states: **340 KB** for a 40-token title, **33.4 MB** for a 4K summary/sub-query, **267 MB** for a 32K session!).
   - **Design:** Instead of calling full-arena `qsa_state_zero()` and evicting the primary 32K–196K session, support **bounded in-memory session parking with copy-on-write / incremental prefix undo-log**:
     - Save primary's 66.2 MB fixed frontier + metadata on switch-out (reusing the exact same fixed GPU device pointers so HIP graphs never recapture!).
     - Incrementally back up ONLY the `[0 .. backed_up_cells)` prefix of `K/V`, `idx_pooled`, and `q8_proxy` before the side request writes them (bounded by a RAM headroom budget; zeroing only the active prefix, never wiping `[backed_up_cells .. 200000)`).
     - On return to primary, restore only the 66.2 MB frontier + `[0 .. backed_up_cells)` prefix (~**10–30 ms** for title/short aux vs 5,182 ms disk park / 65,605 ms cold at 32K, and ~**10–30 ms** vs 8,120 ms disk park / ~400 s cold at 196K!).
     - Supports consecutive auxiliary requests without ping-ponging, multi-session switches within RAM budget, rewind/STOP/retry/SAVE/RESTORE parity, and vision/image-key/steering isolation.
3. **P1 — Exact Short-Append Acceleration (`1–512` fresh tokens on hot `32K–196K`):**
   - Profile real AgentOps `T=2..128` routing histograms (unique experts/layer, rows/expert distribution) and phase costs.
   - **P1a — Bound-certified `Q8_4x32` selector in small prefill:** Context/NQ-gated dispatch (`>= 64K`, `T <= 8`, handling odd singleton + ragged `n_bid`), saving ~14–16 ms at 196K `T=8` with exact ID parity.
   - **P1b — Exact `X1` / `X2` attention scheduling for small `T`:** Measure crossover vs `X8=1m` at `T=1..16` (at small `T`, `X8` under-populates 12 CUs with only `8*T` CTAs; `X1` has `z`-fastest L2 KV sharing and 64 CTAs/query).
   - **P1c — Exact narrow routed MMQ (`r=1..8` rows/expert) & device grouping:** Eliminate J=16 WMMA padding waste and 40 synchronous host-grouping barriers on small appends; exact MMQ inner arithmetic verified bit-exact.
   - **P1d — Small-T HC read & dense/GDN/QSA projections + per-turn fixed overhead:** Attack the 41 ms HC read and 27 ms dense/GDN/QSA at T32, plus per-request `DraftVocabulary` rebuild overhead.
4. **P2 — Speculative Yield, Draft Vocabulary & Native MTP:**
   - **P2a — DraftVocabulary overhaul:** Immutable base gathered once + incremental delta-only gather + remove the 48,717 hard full-head cliff (indexed overflow / bounded adaptive); test lower-bit Q5_K/Q4_K base head on acceptance and E2E wall.
   - **P2b — Width-neutral Verifier (`max_t <= 4`) + paid W2/W3/W4 curves:** Decouple direct-role validation scratch and actual-W2 GDN saved/fold stride from `max_t` capacity so W2 suffers zero regression, then measure paid W2/W3/W4 curves on current `6e91abd5+` verifier with `STRATA_PHOENIX_Q6_W34=1`.
   - **P2c — Confidence-gated suffix + native MTP hybrid:** Calibrated suffix consensus + unified multi-row verify/commit/reseal loop on real AgentOps/code/explain workloads.
5. **P3 — Post-Structural Re-Profile & Further Decode/Prefill R&D:**
   - Re-profile updated production ELF with `rocprofv3` and phase timers.
   - Attack remaining top bottlenecks (decode weight/state traffic, GDN recurrence, Q5_K/IQ prefill loaders, HC traffic, donor mechanisms from Gufo / llama.cpp / SGLang / vLLM).

## Receipts & Cutover Log

### Cycle 0 + Cycle 1 — Streaming Disk `RESTORE` (196K Stall Fix) & P0 Native Session Isolation (`NativeParkCache`)

- **Reproduced & Root-Caused 196K Repeated `RESTORE` Stall (`triage-r2` / `triage-bt3`, `phoenix-nxm`, 27 GiB RAM):**
  - After 3×32K `GEN` faulted `14.95 GiB` of HIP-registered file-backed GGUF pages (`RssFile`), non-streaming `RESTORE` of `c195584.session` (`1.58 GiB`) allocated `1.58 GiB` of pageable `RssAnon`, triggering Linux direct reclaim (`pgscan_kswapd=493,331`, `allocstall_normal=60`, `allocstall_movable=206`, `pswpout=1,517`) against HIP-registered GGUF pages and KFD MMU-notifier queue livelock (`61.2 s` read + >35 s hang in `SWAIT transfer 437`).
  - **Fix (`session_file_read_streaming`):** Two-pass 16 MiB `O_DIRECT` streaming disk `RESTORE` (Pass 1 parses metadata + hashes payload and per-span K/V digests without materializing K/V in RAM; Pass 2 streams K/V spans straight into device pools via `FileSource` with in-buffer `seek_aligned` reuse and verifies Pass-2 span digests against Pass 1, fail-closed `FATAL` on any mid-transfer change/error; escape hatch `STRATA_SESSION_STREAM_RESTORE=0`).
  - **Measured (`qual-p0-run3`, `phoenix-nxm` `gfx1103`, ROCm 10.2, `low-power`, guard `[]`):**
    - 32K A/B (`c32680.session`, `321.7 MB`): non-streaming `656.4 ms` (`VmHWM +353.6 MiB`, `RssAnon +340 MiB`) vs streaming **`618.2 ms`** (`VmHWM +103.6 MiB`, `RssAnon +93 MiB`, **−246 MiB peak RAM**, 64/64 exact IDs `535fda211f849935`, exact drafts `29/33`).
    - 196K repeated `RESTORE` (`c195584.session`, `1.58 GiB` × 3): non-streaming livelocked (`>61.2 s` + stall) vs streaming **`2,551 / 2,539 / 2,534 ms`** (0 stalls, 0 allocstalls, 64/64 exact IDs).
    - Also captured previously-missing 196K short-append phase breakdown (`triage-stream1`, `STRATA_PREFILL_TIMING=1`):
      - 196K `T=8` (`165 ms`): routed GU `44` + down `22` = `66 ms` (39.7%), HC read `26 ms` (15.8%), `qsa select` `23 ms` (13.7%), router+shared `11`, gdn `10`, qsa proj `9`, qsa attn `4`.
      - 196K `T=32` (`277 ms`): routed GU `86` + down `44` = `130 ms` (46.9%), HC read `40 ms` (14.5%), `qsa select` `32 ms` (11.7%), gdn `15`, qsa attn `12`, router+shared `12`, qsa proj `10`.
      - 196K `T=128` (`550 ms`): routed GU `124` + down `63` = `187 ms` (34.0%), **`qsa select` `125 ms` (22.7%)**, HC read `50 ms` (9.1%), qsa attn `46`, gdn `36`, qsa proj `24`, router+shared `20`.
- **P0 — Bounded In-Memory Native Session Park (`NativeParkCache`, opt-in `STRATA_NATIVE_PARK_MIB`):**
  - Keeps primary session's untouched GPU K/V + `idx_pooled` + derived `q8_proxy` tail in place across auxiliary requests and session switches while monotonically backing up only overwritten page-aligned prefix `[0..backed)` into segmented `ConversationBuffer`s with hard `allocation_peak` budget + safe UMA headroom (`MemAvailable - registered_file_bytes >= min_free_bytes`), plus full-RAM LRU slots for secondary sessions and a 1-slot pre-faulted `recycled_ckpt_` pool.
  - **Measured (`qual-p0-run3`, `STRATA_NATIVE_PARK_MIB=1024`, `phoenix-nxm`, guard `[]`):**
    - **32K primary + 2 consecutive aux (title + summary) + return:** tail unpark **`17.35 ms`**, return TTFT **`377.8 ms`** (vs RECON disk park `5,182 ms` / cold `65,605 ms` = **173× faster** than cold!), **64/64 exact IDs** (`535fda211f849935`), exact drafts `29/33`, **100% byte-identical 322 MB `SAVE` SHA-256** (`2664f65127b971fe`).
    - **Repeat parking with `recycled_ckpt_`:** cold park `83.15 ms` → warm repeat park **`10.95–16.45 ms`** (7–8× faster).
    - **32K turn-rewind after aux (OpenCode stripped `<think>`):** unpark **`9.24 ms`**, TTFT **`240.5 ms`**, 32/32 exact IDs (`0af35f8952bd5617`), `reuse=33007`.
    - **`STOP` mid-decode during aux:** preserves parked 32K tail cleanly; return unpark `15.89 ms`, TTFT `379.7 ms`, 64/64 exact IDs (`535fda211f849935`).
    - **Multi-session `A(32K) ↔ B(689) ↔ Title ↔ A(32K) ↔ B(689)`:** 100% exact IDs on A (`reuse=32976`, TTFT `374.6 ms`) and B (`reuse=689`, TTFT `255.7 ms` vs cold `1,531.9 ms`), AND **100% byte-identical 72 MB `SAVE` SHA-256** (`affc8a8e3ed2d613`) on B after RAM-slot unpark.
    - **Tight budget (`STRATA_NATIVE_PARK_MIB=80`):** graceful `drop tail` on 6,418-token aux (`cow delta=31.7 MB`), clean recovery on subsequent requests.
    - **196K primary + 2 consecutive aux + return + 2nd park cycle:** 1st park `84.23 ms` (`67.8 MB`), COW backups `4.30 ms` (`2.36 MB`), 1st unpark **`20.49 ms`** (vs `3,374 ms` disk RESTORE = **165× faster**!), return TTFT **`539.6 ms`** (vs cold ~400 s), **64/64 exact IDs**, exact drafts; 2nd park **`11.02 ms`** (recycled!), 2nd unpark **`18.43 ms`**, TTFT **`343.2 ms`**.
    - **Review (`@general` `e50dd7f2`):** PASS on all streaming RESTORE and `NativeParkCache` paths; 271/271 buffered + 271/271 Btrfs `O_DIRECT` streaming fault checks and 119/119 save-reclaim checks passed.
