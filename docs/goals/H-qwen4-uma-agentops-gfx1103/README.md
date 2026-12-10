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
    - **Cutover 1 (`959ec59a`):** Deployed `qwen4-780m-agentops-959ec59a-q8-engram` (ELF SHA-256 `09680d63daeefd5936fa72688b10680ca376ba3a6448b039397e6ca71878fef`) on `strata.service` (`STRATA_NATIVE_PARK_MIB=1024`), preserving `6e91abd5` rollback. Passed live HTTP `smoke.py` (text, vision, text-after-vision, tool call, tool follow-up) and live HTTP P0 isolation (`1,841`-tok primary → title → return `0.38 s`, `unpark=15.36 ms`, `cache_n=1842`).

### Cycle 2 — P1 Exact Short-Append Acceleration (`1–256` fresh tokens on `32K–196K`)

- **Real AgentOps Routing Skew & `rocprofv3` Profile (`p1-baseline`, `32k-T32-base`, `196k-T128-p1a`):**
  - Real `route_T*.bin` histograms across 40 layers: at `T=8/16/32/128`, only `24.1 / 43.4 / 65.3 / 122.4` of 256 experts are active per layer, and **`85.9% / 82.8% / 73.8% / 53.3%` have `r <= 4` rows** (wasting ≥75% of the `J=16` WMMA tile).
  - `rocprofv3` at 32K `T=32` showed top GPU consumers: `mmq_tiles_kernel<IQ3_S, 16>` `56.7 ms`, `IQ3_XXS` `32.2 ms`, `IQ4_XS` `26.0 ms`, `mul_mat_q<Q8_0, 32>` `18.0 ms`, `Q5_K` `16.8 ms`, `mmq_dense_q6k` `14.8 ms`, rocBLAS BF16 `14.2 ms`, **`q8_narrow_kernel<4>` `14.1 ms` (1 CTA for 2.7 MB of `hc_inject` weights!)**, `attn_chunk_x8_kernel` `12.7 ms`, `Q4_K` `10.0 ms`.
- **Three Qualified Exact Winners (all reviewed PASS by `@general` `a92456c8`, `0` scratch spills across all kernels):**
  1. **Scalar-broadcast `q8_narrow_row_kernel` (`src/prefill/mmq_tiles.cu`):** `grid=(ceil(T/32), n_rows), block=32` (`62 VGPRs, 0 spills`), active by default under `STRATA_PHOENIX_Q8_NARROW=1` on `gfx1103` for `T <= 256` (`STRATA_PHOENIX_Q8_NARROW_ROW=0` disables). Isolated 32K win: **−7.2 to −11.1 ms across all `T = 2..256`**.
  2. **Batched bound-certified `Q8_4x32` prefill selector (`qsa_select_phoenix_q8_bound_batch` in `src/kernels/cuda/qsa_select.cu` + `src/prefill/prefill.cpp`):** Reuses unused upper rows `[nq, scores_rows)` of `m.sel_scores` (zero extra VRAM, disjoint from fallback `[0, nq)`), `p1_sample_prep_score_batch_kernel` (`92 VGPRs`), FP32 `G=4` `p1_scan_collect_batch_kernel` (`106 VGPRs`), `p1_qreg_fallback_batch_kernel` (`49 VGPRs`), all `0` spills. Active by default under `STRATA_PHOENIX_QSA_Q8=1` on `gfx1103` for `active_blocks >= 16384` (64K+; `STRATA_PHOENIX_QSA_Q8_PREFILL=0` disables). Isolated 196K win: **−4.4 to −36.5 ms across `T = 2..256`** (100% exact IDs).
  3. **Exact direct-register narrow-`r` routed MMQ (`mmq_narrow_r_kernel<type, 1/2/4>` in `src/prefill/mmq_tiles.cu` + contiguous binning in `src/prefill/prefill.cpp`):** Covers `IQ3_S`, `IQ3_XXS`, `IQ4_XS`, and `Q4_K` for `1..4` rows/expert (`44–62 VGPRs, 0 spills`), preserving exact `sub = 0..7` FP32 FMA order. Active by default under `STRATA_PHOENIX_MMQ_TILES=1` on `gfx1103` (`STRATA_PHOENIX_MMQ_NARROW_R=0` disables).
- **Closed P1 Hypotheses (reverted / removed from `main`):**
  - `mmq_narrow_r_kernel<..., 8>` (`RMAX=8`, `85 VGPRs`): lost to `RMAX=4` at every `T = 2..256` (`+1.7 to +11.1 ms` on 32K) and cold 8K (`+282.9 ms`) because WMMA `J=16` already achieves 31–50% tile utilization at `r = 5..8`. Removed.
  - `q8_small_t_kernel` (scalar `sudot4` on `hc_down` `N=256`): lost `+6 to +81 ms` vs WMMA `mul_mat_q<Q8_0>` at `T >= 4`. Reverted.
  - `q8_narrow_small_t_kernel` (8-lanes/row shuffles on `N <= 16`): lost `+8–9 ms` at `T=32..64` due to 96 shuffles/superblock; superseded by zero-shuffle `q8_narrow_row_kernel`. Reverted.
  - `STRATA_PHOENIX_ATTN_PREFILL_X1` (`X1` attention for small `T`): flat/slower (`+2.1 ms` at `T=2`, `−1.2 ms` at `T=16`) vs `X8=1m`. Reverted.
  - `p1_scan_collect_i8_kernel<4/8>` (INT8-Q × INT8-K `sudot4` P1 scan): lost `+33 to +502 ms` at 196K `T=32..256` due to 166 VGPR occupancy hit and looser INT8-Q bounds triggering `P1_CAP=4096` fallback. Reverted.
- **Measured Combined P1 Results (`qual-p1` + `qual-p1-def3`, pure default Phoenix env, `phoenix-nxm`, ROCm 10.2, `low-power`, guard `[]`):**
  - **Byte-identical 32K `T=32` `SAVE` SHA-256:** `b4bee2e2232af0d5` (matches baseline bit-for-bit across all KV/GDN/PLE/NextN/indexer state).
  - **Cold 8K `T4096` PP (`qual-p1`, exact IDs):** `15,766.3 ms` (520.1 tok/s) → **`15,312.0 ms`** (**535.5 tok/s, −454.3 ms, +3.0%**).
  - **32K short appends (`qual-p1-def3`, 16/16 exact IDs at every `T`):**
    - `T=2`: `103.7 → 91.0 ms` (−12.7 ms); `T=4`: `121.5 → 107.8 ms` (−13.7 ms); `T=8`: `137.8 → 123.7 ms` (−14.1 ms); `T=16`: `179.8 → 159.5 ms` (−20.3 ms); `T=32`: `241.6 → 219.9 ms` (−21.7 ms); `T=64`: `332.7 → 306.6 ms` (−26.1 ms); `T=128`: `486.2 → 463.8 ms` (−22.4 ms); `T=256`: `776.1 → 751.2 ms` (−24.9 ms).
  - **196K short appends (`qual-p1-def3`, 16/16 exact IDs at every `T`):**
    - `T=2`: `122.0 → 98.0 ms` (−24.0 ms, **1.24×**); `T=4`: `127.8 → 114.0 ms` (−13.8 ms); `T=8`: `159.0 → 129.4 ms` (−29.6 ms, **1.23×**); `T=16`: `222.8 → 172.1 ms` (**−50.7 ms, 1.29×**; TTFT `295.2 → 244.2 ms`); `T=32`: `272.8 → 244.5 ms` (−28.3 ms); `T=64`: `395.9 → 355.5 ms` (−40.4 ms); `T=128`: `594.4 → 551.2 ms` (−43.2 ms); `T=256`: `984.9 → 890.5 ms` (**−94.4 ms**; TTFT `1,057.1 → 952.6 ms`, **−104.5 ms**).
  - **Cutover 2 (`5eceb75f`):** Deployed `qwen4-780m-agentops-5eceb75f-q8-engram` (ELF SHA-256 `dd8c4ea01f41b1194effbf237836cef69363e8733cd68cee72714c9703d36a36`) on `strata.service`, preserving `959ec59a` and `6e91abd5` rollback. Passed live HTTP `smoke.py` (text, vision, text-after-vision, tool call, tool follow-up).

### Cycle 3 (P2-A) — Incremental `DraftVocabulary`, Indexed Overflow MMVQ & Lower-Bit Immutable Base Head

- **Architectural fix (`src/core/native_nextn.cpp`, `src/kernels/cuda/native_mmvq.cu`, `src/kernels/cuda/verify_kernels.cu`):**
  - Gather the immutable `40,525`-row base vocabulary ONCE at model load instead of copying all `40,525–48,717` rows (~164 MB R+W) on every turn and every newly generated rare token.
  - Prefix-aware `begin_request()` with `O(|delta|)` reset and exact `decode_added` retention/pruning (preserves exact `{base} U {tokens}` set across continuations, stripped `<think>`, rewinds, and session switches).
  - Exact global-ID tie-breaking `argmax_rows_global_id` (`(score, -global_id)`, never admitting `NaN` or `-inf`), eliminating the need to sort `row_ids` on every rebuild.
  - Eliminated the `48,717`-row full-head cliff via `native_mmvq_indexed` (exact RDNA3 `q6k_indexed_kernel` + generic `Q6_K`/`Q8_0` indexed fallbacks), scoring request overflow rows `[48,717 .. 160,000)` straight from shared `head.weights()` with zero extra weight VRAM.
  - Extended opt-in `STRATA_NEXTN_HEAD_QUANT=q4_k|q5_k` to requantize the immutable `40,525`-row base head once at load while keeping exact `Q6_K` for delta/overflow rows (−18.3 MiB VRAM for `q4_k`).
- **Review (`@general` `d2be8fcc`):** PASS after fixing `-inf` scan admission and `tmp_dev` exception safety. Guarded RX 6700 XT harness passed 515/515 argmax launches (`n=1..248320`, `nb=1..128`) and 584/584 bitwise indexed MMVQ comparisons; host boundary tests passed across `base_rows = 376..160276` and all `capacity`/`160000` transitions.
- **Measured (`bench-p2a-run2`, `phoenix-nxm` `gfx1103`, ROCm 10.2, `low-power`, guard `[]`, 100% exact target IDs across all arms):**
  - **Exact `p2a_q6k_exact` vs Cutover 2 (`5eceb75f`):** 100% bit-identical target IDs AND exact draft `accept/offer` (`15/15`, `58/69`, `55/71`, `60/66`, `55/71`) on every prompt.
  - **50,025-row overflow cliff (`40,525 base + 9,500 non-base > 48,717`):** Cutover 2 fell back to 248,320-row full head (`3,549.7 ms`, `36.06 TG`) vs `p2a_q6k_exact` (`3,309.4 ms`, **`38.68 TG`, +2.62 TG / +7.3%**, exact `55/71` drafts and 128/128 target IDs).
  - **Opt-in `STRATA_NEXTN_HEAD_QUANT=q4_k` base (`−18.3 MiB` VRAM, 100% exact target IDs):** 196K `explain` `40.08 → 40.21 TG` (`58/69` = identical), `code` `38.41 → 39.57 TG` (`55/71 → 57/70`), `ru` `40.60 → 41.02 TG` (`60/66` = identical, `−0.48 ms/window`). Kept opt-in pending broader acceptance testing.
- **Cutover 3 (`8d9e90d3`, P2-A):** clean `8d9e90d3` build (ELF SHA-256 `072799bf839f49afe0afaefbf120226f6bdf94b09d54e03eb5220895c6303b56`) against the Cutover 2 ELF in one guarded prod/P2-A/P2-A/prod series (`agentops-gfx1103/step1`, guard `[]`): 32K `explain`/`code`/`agentops_edit`/`counting` and 196K `agentops_edit`/`code`, 128 greedy IDs each, plus 64 sampled IDs (temperature 0.7, seed 42). All IDs, all draft `accept/offer` counts and the 32K `SAVE` SHA-256 are identical across the four workers. TG without vocabulary overflow is unchanged within noise (32K `code` 43.68/43.65/43.49/43.46, 196K `agentops_edit` 41.97/41.94/41.82/41.82; the first request of each worker is noisy and is not compared). The overflow gain stays the `bench-p2a-run2` result above. Deployed as `qwen4-780m-agentops-8d9e90d3-q8-engram` (drop-in `99-q8-engram.conf`, rollback chain `5eceb75f` → `959ec59a` → `6e91abd5` written in the drop-in); live `smoke.py` passed (text `323`, vision `green`, text after vision, tool call, tool follow-up `FERN-29`), receipt `agentops-gfx1103/smoke-cutover3.json`. The running worker's `/proc/<pid>/exe` hash matches.

### Cycle 4 (P2-B/C) — Wider native verify windows: closed, not promoted

The P2-B/C prototype (width-neutral verifier up to W4, NextN self-chain `propose_extra()`, multi-row accept/reseal, prefix-aware suffix, native suffix W4, skip-NextN) kept exact IDs everywhere it was run, but no width policy is faster on real AgentOps generation. The code is not merged; the patches are kept in `agentops-gfx1103/p2bc-wip-8d9e90d3.patch` (original) and `p2bc-simplified-trace-oracle.patch` (self-chain removed, `STRATA_SPEC_TRACE=1` round trace, profiling-only oracle drafts).

- **Real AgentOps fixtures.** `build_fixtures.py` renders real OpenCode sessions (local `opencode.db`, any model) with the production Qwen4 template and tokenizer up to an assistant turn that calls `edit`/`write`, with tool outputs capped at 8,000 characters. Dev set: 6 cuts from 3 sessions, 34–61K tokens. A holdout set (8 cuts from 4 other sessions, 35–63K) was built but not needed for the decision. Each arm restores the same snapshot and generates up to 768 greedy IDs; most turns end at EOS after the tool call.
- **Native W2 already accepts 90–99% of drafts on these turns** (e.g. 377/383, 203/204, 160/164).
- **Suffix W4 (`--spec 4 --mtp-max-t 2 --suffix-draft 3`) is neutral:** pooled 42.38 → 42.28 TG over the same 3,035 IDs. The policy turned down 957 suffix proposals; the 53 W4 suffix windows it took accepted 146/159 drafts. Per fixture: −2.1% to +2.0%. Its +17.7% on the synthetic 32K `code` prompt comes from verbatim reproduction, which these real turns rarely contain.
- **NextN self-chain does not pay:** on the same fixtures (16 fresh tokens after the restored prefix), W3 chain is **−4.6% to −15.6%** and W4 chain **−25% to −27%** vs W2, same IDs. First-draft acceptance is 0.90–0.995, but the second chained draft is accepted only **44–59%** of the time after an accepted first draft (2.29–2.57 IDs per W3 round).
- **Measured round costs (`STRATA_SPEC_TRACE`, 32–61K):** W2 45.9 ms (NextN proposal 2.07 ms included), W3 66.7 ms, W4 80.8 ms. With oracle drafts (every draft correct, same 128 IDs): 32K W2/W3/W4 **43.6 / 46.3 / 52.0 TG**, 196K **43.2 / 43.8 / 49.4 TG**.
- **Why W3/W4 cost so much (rocprofv3, 32K, kernel ms per round W2 → W4):** routed gate/up `w2_role_lds_q8` 8.6 → `native_gu_multi` 22.8; dense Q5_K GDN `q5_gdn_pair_kernel` 8.8 → `kq_kernel<13,4,3>` 19.4; GDN commit without saved deltas +4.0; QSA multi-query select +2.1; Q6_K/down/Q8 about +4.5. Total kernel time 47.8 → 80.0 ms. The W2 kernels have no W3/W4 counterpart.
- **Upper bound for W3/W4 kernels at W2 efficiency:** a 52 ms W3 round at the measured 2.29–2.57 IDs per round costs 20.2–22.7 ms per ID vs 22.6–23.6 at W2. That is at most a few percent, so that kernel work is not justified with the current one-step NextN head. A wider window needs a drafter whose second token survives far more often than 44–59%.
- **W2 decode floor in the same profile:** dense weights (Q6_K 11.9 ms, Q5_K 8.8 ms, Q8_0 2.7 ms ≈ 23.4 ms) run close to the bandwidth measured for the Q6_K head (Q5_K about 79 GB/s for ≈ 0.69 GB per round); routed experts 13.3 ms; the rest is small kernels.

### Cycle 5 (P3) — Re-profile of the deployed ELF and Cutover 4

- **Where a W2 decode round goes (rocprofv3, 32K, oracle W2 windows, per round):** 47.8 ms kernel time in 1,475 dispatches for a 45.9 ms round. Dense Q6_K (`q6k_kernel<2>` 8.9 + `q6k256_rows` 1.9 + `q6k_pair` 1.1 ms), Q5_K GDN `q5_gdn_pair` 8.8 ms and Q8_0 pair 2.7 ms ≈ 23.4 ms. Routed experts: gate/up `w2_role_lds_q8` 8.6 ms, down 4.7 ms. 972 dispatches under 1 ms each add up to 10.3 ms. Q5_K runs at about 79 GB/s for ≈ 0.69 GB per round, near the bandwidth measured for the Q6_K head, so the exact dense part has little headroom left.
- **Medium appends of real tool output** (production ELF, `STRATA_PREFILL_TIMING`, restored base-q8 snapshots): 32K T=512/2048/4096 **1,248 / 4,242 / 8,434 ms**; 196K **1,575 / 5,427 / 10,752 ms** (≈ 380 tok/s). At 196K, QSA select takes **25.7% / 29.6% / 29.8%** of these appends; at 32K 7–9%. rocprofv3 at 196K T=2048: `p1_scan_collect_batch_kernel` 1,257 ms (160 calls), `p1_rescore` 167, prep 68, fallback 46, refine 30.
- **Cutover 4 (`b5a44102`):** both prefill block scorers launched key tiles as the fast grid index, so the CTAs resident together read different keys and every query tile streamed all keys from DRAM. Making query tiles the fast index lets L2 share each key chunk. Arithmetic and outputs are unchanged. Guarded ABBA against the Cutover 3 ELF (`qual-c4`, `check196`, guard `[]`): QSA select 196K T=2048 **1,573/1,577 → 1,429 ms**, 128K T=2048 **1,124 → 1,007**, 32K T=2048 **362 → 250**, 32K T=512 **88 → 63**. Prefill wall 196K T=2048 steady **5,415–5,436 → 5,248–5,277 ms (−3.0%)**. IDs (greedy and sampled), draft counts and `SAVE` SHA-256 are identical in every case; decode TG is unchanged. 64K appends use another scorer and are unchanged. Neither the chunk count (16–128) nor lowering the Q8 selector threshold below 64K changed the result. Deployed as `qwen4-780m-agentops-b5a44102-q8-engram` (ELF `d2f5dc1fdbc93c376764efb4a4b0c40cec48b8bef25d841ce1e88bb6b5bf2ee3`, verified from `/proc`); live `smoke.py` passed (`smoke-cutover4.json`); rollback chain is in the drop-in.
- **Not pursued (EST):** the [DFlash2 drafter for Qwen4-35B-A3B](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (395M parameters, 8-token blocks, aux states from five target layers). At the measured W4 80 ms and about +15 ms per further row, W4 needs more than 3.5 and W8 more than 6 accepted IDs per round to beat W2's 23 ms per ID. With W2-grade wide kernels the estimate is about +5–10%, against a port of about 4K lines of donor HIP/C++. A WMMA rewrite of the Q8 scan is possible but needs a new dot-error bound (`kQsaQ8DotGamma` is derived for the current 4+5-round reduction).
