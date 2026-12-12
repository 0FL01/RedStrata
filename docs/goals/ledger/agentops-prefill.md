# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## Phoenix Qwen4 AgentOps Performance (`gfx1103`, Dec 2026)

Hardware/baseline: `phoenix-nxm` (Ryzen 7 7840HS / Radeon 780M `gfx1103`, 27 GiB RAM / 4 GiB carve-out, Btrfs, ROCm 10.2, `low-power`), original split `UD-IQ3_S`, external `Q8_0` Engram, native W2, 200K physical `Q4_0` KV, `STRATA_QWEN4_GGUF_GPU_MIB=14900`, baseline `6e91abd5` (`4650af2b`).

- **196K repeated `RESTORE` livelock root cause & 16 MiB streaming disk `RESTORE` (accepted):**
  Non-streaming `session_file_read` materialized `1.58 GiB` of K/V into pageable `RssAnon` on top of `14.95 GiB` of HIP-registered GGUF `RssFile`, triggering Linux direct reclaim (`allocstall_movable=206`, `pgscan_kswapd=493,331`) and KFD MMU-notifier queue livelock (`61.2 s` read + hang in `SWAIT transfer 437`). Two-pass 16 MiB `O_DIRECT` streaming `RESTORE` (`session_file_read_streaming`, in-buffer `seek_aligned`, Pass-2 per-span digest verification, `STRATA_SESSION_STREAM_RESTORE=0` escape hatch) eliminates the livelock (`196K` × 3 restores at **`2,551 / 2,539 / 2,534 ms`**) and is faster with **−246 MiB** lower peak RAM at 32K (`618.2` vs `656.4 ms`, `VmHWM +103.6` vs `+353.6 MiB`, 64/64 exact IDs).
- **P0 bounded in-memory native session park (`NativeParkCache`, opt-in `STRATA_NATIVE_PARK_MIB`, accepted):**
  Replaces full-arena `qsa_state_zero()` eviction on unrelated auxiliary requests / session switches with COW prefix backup (`7,744 B/cell` page-aligned K/V + `idx_pooled`, hard `ConversationBuffer::allocation_peak` budget, safe UMA headroom `MemAvailable - registered_file_bytes >= min_free_bytes`, full-RAM LRU slots, 1-slot pre-faulted `recycled_ckpt_` pool). Cuts 32K aux-return TTFT from **`65.6 s` cold / `5.18 s` disk park → `377.8 ms`** (`17.35 ms` tail unpark; 64/64 exact IDs, byte-identical 322 MB `SAVE` SHA-256), 196K aux-return unpark to **`18.4–20.5 ms`** (TTFT `343–540 ms`, 64/64 exact IDs), repeat park to **`11.0 ms`** via checkpoint recycling, and preserves exact IDs + byte-identical `SAVE` SHA-256 across turn-rewind after aux, `STOP` mid-aux, and multi-session `A↔B↔Title↔A↔B`.
- **196K short-append phase profile (`T=8/32/128`):** revealed `qsa select` consumes `23 ms` (13.7%) at `T=8`, `32 ms` (11.7%) at `T=32`, and **`125 ms` (22.7%)** at `T=128` because prefill reads FP32 `idx_pooled` instead of `Q8_4x32`.
- **P1 exact short-append acceleration (`q8_narrow_row_kernel`, `qsa_select_phoenix_q8_bound_batch`, `mmq_narrow_r_kernel<1/2/4>`, accepted on `gfx1103`):**
  Three zero-spill exact kernels promoted to default Phoenix `gfx1103` dispatch (each with `=0` escape hatch): (1) scalar-broadcast `q8_narrow_row_kernel` (`T <= 256`, `62 VGPRs`) replacing 1-CTA `q8_narrow_kernel<4>` (−7.2 to −11.1 ms across all `T=2..256`); (2) batched bound-certified `Q8_4x32` prefill selector (`active_blocks >= 16384` = 64K+, reusing unused upper rows of `m.sel_scores`, FP32 `G=4` bounds, `106 VGPRs`, zero extra VRAM); (3) direct-register narrow-`r` routed MMQ (`RMAX in {1,2,4}`, `IQ3_S/IQ3_XXS/IQ4_XS/Q4_K`, `44–62 VGPRs`) eliminating `J=16` WMMA padding waste for the `53–86%` of active experts with `r <= 4` rows. Combined default-env wins (`qual-p1` + `qual-p1-def3`, guard `[]`, 100% exact 16/16 IDs at every `T`, byte-identical 32K `T=32` `SAVE` SHA-256 `b4bee2e2232af0d5`): **32K** `T=2..256` **−12.7 to −26.1 ms** (`T=16` `179.8→159.5`, `T=32` `241.6→219.9`, `T=64` `332.7→306.6 ms`); **196K** `T=2..256` **−13.8 to −94.4 ms** (`T=8` `159.0→129.4`, `T=16` `222.8→172.1` / `1.29×`, `T=128` `594.4→551.2`, `T=256` `984.9→890.5 ms` / TTFT `−104.5 ms`); **cold 8K `T4096` PP** `15,766.3 → 15,312.0 ms` (`520.1 → 535.5 tok/s`, **+3.0%**).
- **Closed P1 short-append hypotheses (rejected / removed):** `mmq_narrow_r_kernel<..., 8>` (`85 VGPRs`, lost to `RMAX=4` at every `T=2..256` and cold 8K because WMMA `J=16` wins at `r=5..8`); `q8_small_t_kernel` (scalar `sudot4` lost `+6..+81 ms` vs WMMA `Q8_0` on `hc_down` `N=256`); `q8_narrow_small_t_kernel` (8-lanes/row shuffles lost `+8..9 ms` at `T=32..64`); `STRATA_PHOENIX_ATTN_PREFILL_X1` (flat/slower vs `X8=1m` at `T=2..16`); `p1_scan_collect_i8_kernel<4/8>` (`+33..+502 ms` at 196K `T=32..256` from 166 VGPR spills/occupancy + looser INT8-Q error bounds forcing `P1_CAP` fallback).
- **P2-A incremental `DraftVocabulary` & indexed overflow MMVQ (`native_nextn.cpp`, `native_mmvq_indexed`, `argmax_rows_global_id`, accepted):**
  Gathers the `40,525`-row immutable base vocabulary once at load, uses prefix-aware `O(|delta|)` incremental delta gather with exact `(score, -global_id)` tie-breaking (`argmax_rows_global_id`), and replaces the `48,717`-row full-head cliff with `native_mmvq_indexed` up to `160,000` rows (zero extra weight VRAM). Preserves 100% exact target IDs and exact draft `accept/offer` (`515/515` argmax + `584/584` bitwise MMVQ checks on RX 6700 XT, `@general` PASS); cuts 50,025-row overflow decode from `3,549.7 ms` (`36.06 TG`) → **`3,309.4 ms` (`38.68 TG`, +7.3%)** on `gfx1103` (`bench-p2a-run2`, guard `[]`). Opt-in `STRATA_NEXTN_HEAD_QUANT=q4_k` on immutable base rows saves `−18.3 MiB` VRAM and gains `+0.13 to +1.16 TG` on 196K `explain`/`code`/`ru` (`−0.48 ms/window` at equal `60/66` Russian acceptance).
- **Cutover 3 (P2-A deployed, `8d9e90d3`):** ELF `072799bf…` matches Cutover 2 in IDs, draft counts and `SAVE` SHA-256 in a prod/P2-A/P2-A/prod series; TG unchanged without overflow; live smoke passed. [Receipt](../H-qwen4-uma-agentops-gfx1103/README.md#cycle-3-p2-a--incremental-draftvocabulary-indexed-overflow-mmvq--lower-bit-immutable-base-head).
- **P2-B/C wider native windows (rejected on real AgentOps, E2E + TRACE):** on 6 real OpenCode edit/write turns (34–61K), native W2 accepts 90–99% of drafts; suffix W4 is neutral (pooled 42.38 → 42.28 TG), NextN self-chain W3/W4 loses 5–16% / 25–27% because the second chained draft survives only 44–59%. Round cost W2/W3/W4 45.9/66.7/80.8 ms; even with oracle drafts 43.6/46.3/52.0 TG at 32K. W3/W4 fall back from the W2-only gate/up, Q5_K-pair and saved-delta GDN kernels (47.8 → 80.0 kernel ms per round), but W2-grade W3 kernels would gain at most a few percent at the measured yield. Revisit only with a stronger multi-token drafter. [Fixtures, traces, profile](../H-qwen4-uma-agentops-gfx1103/README.md#cycle-4-p2-bc--wider-native-verify-windows-closed-not-promoted).
- **Cutover 4: QSA prefill select grid order (accepted, deployed `b5a44102`, E2E):** both prefill block scorers (`p1_scan_collect_batch_kernel` at 64K+, `block_scores_phoenix_grouped_kernel` below) now use query tiles as the fast grid index, so L2 shares each key chunk. Arithmetic and outputs are unchanged. QSA select 196K T=2048 1,573 → 1,429 ms, 32K T=2048 362 → 250; prefill wall at 196K −3.0%; identical IDs and `SAVE` SHA-256. At 196K, select is still about 26% of medium appends; the remaining scan cost is issue-bound, not DRAM. [Profile and receipts](../H-qwen4-uma-agentops-gfx1103/README.md#cycle-5-p3--re-profile-of-the-deployed-elf-and-cutover-4).
- **Evidence:** [Goal report](../H-qwen4-uma-agentops-gfx1103/README.md).

### H-phoenix-native-prefill-k123 — direct FP16 WMMA is useful; sparse union is not a causal recipe

- **Verdict:** K1 and K3 positive screening, not qualified; U4 rejected in its tested form.
- **Conditions:** `gfx1103`, ROCm 10.2, low-power, split UD-IQ3_S, W2, Q4_0 200K, Q8_0 Engram.
  Candidate `c14126d9`, fixed K1 + U4 in K3 ABBA; no claim against the deployed C7 ELF in that series.
- **Result:** **MICRO/E2E** K3 real-weight ragged leaf <0.07% relative RMS (FP64 oracle), retile
  bit-identical; 5,889 fresh **643.7 → 683.7 PP** with equal IDs; 4,096 fresh **621.0 → 657.0 PP**
  with first cross-policy mismatch at ID 48. U4 loses to U1 at 32K/T2048 (534.5 vs 544.6 PP).
  Its 64-cell union partitions can change a query's FP16 probabilities using later queries' selections;
  correct membership alone does not ensure causal independence. Do not promote that implementation.
- **Follow-up:** **E2E** deployed C7 vs R1 (K1+U1+K3) improves 32K/T2048
  **492.3 → 606.7 PP** and 196K/T4096 **473.9 → 577.3 PP**. A same-policy R1 state hash
  differs at 32K/T2048; a retained rerun reproduces both hashes and localizes the whole
  payload delta to one unconsumed K/V cell (both heads, all target layers and draft). All
  committed state matches; separate lifecycle checks still needed. The earlier immutable
  candidate's live dev quality was **7/24** vs **8/24** C7.
  **R2 follow-up:** the R1 saves resume through the dirty padding slot with equal IDs and
  resulting SAVE. The mixed-only canonical writer passes 8,551 snapshot assertions on gfx1103.
  High-effort dev gives **10/24 each**, one gain and one loss, all eight tool cases pass;
  both arms truncate eight coding and four reasoning cases at the original caps. Scope this
  to a budget-limited dev comparison. Neither the dev tasks nor paired PP establishes release readiness.
  R2 actual ABBA: 32K/T2048 **487.3 → 599.9 PP**, 196K/T4096 **470.2 → 570.7 PP**;
  all 977 repeated IDs per policy and four full SAVE pairs match, including the R1 failure
  fixture. 4K/T16 and 32K/T32 have R2 timing spikes, and C7 has a 32K sampled T512 spike;
  keep paired arms and resolve these separately. The separate clean lifecycle guard passed
  after correcting the harness env: implicit-on buffered vs explicit-on streamed restore,
  C7 exact-off byte parity, incompatible SAVE rejection, greedy/sampled STOP/retry and
  unpark at 196K, and two STOP-during-prefill shapes with full retry SAVE parity at 32K.
  This verifies the tested boundaries, not arbitrary replanning or task quality.
- **Revisit:** use U1 or share K/V traffic without altering each query's causal reduction boundaries.
  Qualify K1/K3 on live tasks, own-policy long prefixes, short tool appends and adverse input ranges.
- **Evidence:** [Campaign and receipts](../H-qwen4-uma-agentops-gfx1103/README.md#k1k3-screening-and-independent-review).

### H-phoenix-native-wmma-roof — FP32 sums; no generic barrier or INT4 win

- **Verdict:** measured roof; reject the tested LDS-only and split-INT4 dataflows as priorities.
- **Conditions:** Radeon 780M `gfx1103`, low-power, ROCm 10.2; real Q5_K/Q6_K dense and Q4_K
  routed-down weights, K3 H for the INT4 probe; register roof timed separately.
- **Result:** **MICRO** register FP16→FP32 16.115 TFLOPS, BF16→FP32 15.565, FP16→FP16 14.919;
  IU8 15.616 TOPS, IU4 29.005 TOPS. K1 single→ping-pong LDS / 4→8 waves did not systematically
  improve T2048 across eight variants (462,622,720 comparisons, zero differences). T257 BN64
  does help deep-K GDN out **0.8798 → 0.8144 ms** and QSA out **0.9976 → 0.8613 ms**.
  Routed W4A8 split IU4 **0.3981 ms** vs IU8 **0.3864 ms**, bit-identical including quantization;
  direct W4A4 **0.3849 ms** with 14.05% relative RMS vs FP16. Compute roof is not operator throughput.
- **Revisit:** narrow/ragged tiles with numerical parity, BF16 where range matters, or new INT4
  packing/affine amortization. Do not repeat the LDS barrier sweep or switch to FP16 sums for speed.
- **Evidence:** laptop `rdna3-native-recon-ZGSFmqvI/REVIEW.md`, `peak.s`, `*-guard/command.log`.

### H-phoenix-certified-qsa-lm-cutovers — exact C5–C7 control

- **Verdict:** deployed. Certified QSA scan + layout shortcuts improved 196K/T2048 steady prefill
  from roughly 389 to 467 PP. Certified Q3_LM64 target screening improved 196K AgentOps Edit
  41.98 → 44.19 TG and left sampled decode unchanged; keeps the exact Q6_K argmax contract.
- **Conditions/evidence:** [C5–C7 guarded ABBA, lifecycle and live receipts](../H-qwen4-uma-agentops-gfx1103/README.md#cutovers-57--deployed-exact-reference).

### H-phoenix-effective-prefill-admission — a requested flag is not an execution identity

- **Verdict:** R2 qualification remains scoped to the pinned configuration; source audit
  identifies broader admission gaps. R4 fences them off; pinned state checks passed.
- **Result:** a prefill CPU future vetoes K3 despite boot admission, and its automatic share
  depends on timing. Message cuts can change batched versus verifier routing for the same
  text and short-read limit. Presence-based GDN diagnostic switches may bypass quad2c;
  the `NOY` consumer pack has different signed-zero semantics. Keep the CPU verifier
  fallback, but do not admit CPU **prefill** share or non-mapped prompt workers under the
  mixed recipe. The legacy message and role cuts are inert on the admitted native MTP
  worker: it disables `o.prompt_cache` after capturing the native prefix option.
  Check actual dispatch before treating a requested setting as a different policy.
- **Evidence:** [Effective policy review after R2](../H-qwen4-uma-agentops-gfx1103/README.md#effective-policy-review-after-r2).

### H-phoenix-native-prefill-phase-budget — one leaf cannot close the 900 PP gap

- **Verdict:** estimate from recorded measurements, not a speedup or a hardware limit.
- **Conditions:** two qprep-on `6d6c5ba1…` arms, original weights, low-power gfx1103,
  32,976/195,880 retained and +2,048/+4,096 fresh; separate R2 pad counts remain
  a different recipe.
- **Result:** +4096 needs **344/894 ms** less wall time to reach 700 PP and
  **1,644/2,194 ms** less for 900 PP (32K/196K). At 196K, subtracting the entire
  measured routed phase would still leave only **742 PP**. Its useful math per
  measured second is 6.71 TF/s; the GDN projections account for 7.40 (QKV+Z)
  and 4.97 (out), versus a register-only FP16 roof of 16.115 TF/s. These are not
  kernel-issue rates and savings cannot be added across experiments.
- **Revisit:** use same-recipe shape and route evidence; price changed dataflow
  including staging and downstream work. Leave the throughput and AgentOps quality
  gates independent.
- **Evidence:** [Routed work and budget](../H-qwen4-uma-agentops-gfx1103/README.md#routed-work-and-router-membership-on-fixed-inputs).

### H-phoenix-native-static-dataflow-triage — no device spend on these layouts

- **Verdict:** static opportunity screens, **not** measured losses. Do not book
  latency or extrapolate a platform limit.
- **U1 raw PV LDS:** local staging leaves global V unchanged. LDS stores
  **32 → 9 KiB** per query/head/rank64, but B-fragment decode moves behind the
  wait; modeled extra issue **4.1–5.3 ms** per deep L9 versus an illustrative
  **5.4 ms** of saved peak-rate LDS service. No ~50 ms append case without
  evidence of an occupancy step or exposed V LDS stalls.
  `U1-pv-raw-local-price-v1.md` (private artifact).
- **U1 canonical rank128:** same K/V and WMMA work with query-local arithmetic,
  **165 → 68** CTA fences at width 2051 (52 with additional overlap), LDS
  **17,760 → 17,408 B**. For 125 ms deep attention savings the modeled
  exposed saving per removed fence arrival is ~119–130 wave-cycle equivalents
  (102–112 with overlap); not corroborated by the paid rank64 ISA alone.
  Reopen if measured stalls/residency can cover the gap.
  `U1-rank128-static-price-v1.md` (private artifact).
- **K3 token-major Dm:** incumbent compact combine already preloads slot IDs;
  D128 striping reduces pages per combine wave **8 → 1** but fans out expert
  down stores **64 → up to 512 pages/panel**. It saves no mandatory bytes; the
  favorable modeled saving is <1 ms/layer. Price an actual stalled consumer
  first, not another scattered epilogue based on the old generic combine.
- **GDN out fixed split-K:** same S128 math/loads/decode/WMMAs, no added resident
  waves; two independent 8-wave CTAs become one 16-wave CTA with **33,792 B**
  vs 16,896 B LDS and ~64 MiB more logical LDS at T4095. The favorable
  ownership-only estimate gives **0%** at T4095, before the final reduction.
  Reopen only on proven exposed dependency stalls and a viable schedule.
  `gfx1103-gdn-khalf-static.N2IP8jiN/README.md` (private artifact).

### H-phoenix-native-deep-dispatch-budget — actual bottlenecks after QK2 and interval

- **Verdict:** live dispatch attribution only. Profiling adds ~582 ms to
  prefill wall and does not price a candidate.
- **Conditions:** `da2570cd…`, low-power gfx1103, own 195,880-token root,
  +4,096 fresh, all 16 greedy IDs and W2 7/7 match the untraced control.
- **Result:** split-IU8 collect alone **668 ms** (320 dispatches, 144 VGPR),
  qk2 attention **753 ms** (10). K3 GU and down **795/400 ms**; GU128's
  measured exact layer format covers only 8 of 40. HC D4 writer already
  avoids the proposed global FP16 round trip, and the stock Q5 GDN out
  still spends **274 ms** in 30 nonresident calls. The S128 leaf's measured
  delta extrapolates to just ~11 ms before integration.
- **Static stop for direct Q6 K16 A8:** even granting free A8 setup and full
  ISA issue, per-K16 scale reconstruction cannot be shared across the Q
  and out operands. The most favorable L3 Q+out extrapolation is ~279 ms
  with ~132 ms of unchanged WMMA issue and over 3.47B added issue slots.
  No HIP run. Reopen only if scales can move out of K16 without the routed
  K256 failure mode, or materially less work is needed.
- **Evidence:** [native dispatch trace](../H-qwen4-uma-agentops-gfx1103/README.md#native-near-cap-dispatch-trace-after-the-qsa-stack).

### H-phoenix-native-wave64-wmma — no compute advantage; FP16 lattice is not exact

- **Verdict:** no wave64 rewrite based on compute alone. The integer-lattice
  exactness premise for FP16 WMMA is contradicted on gfx1103.
- **Conditions:** one ELF, equal useful tiles and four unique FP32/int32
  accumulator chains, actual wave-size ISA, warm low-power gfx1103 ABBA/BAAB.
- **Result:** register-only FP16 **14.53→14.41 TF/s**, signed IU8
  **13.84→13.82 TOP/s**. From zero C, both FP16 wave modes differ in **113/256**
  integer-valued results despite exact FP16 operands; −9 comes back as
  `-0x1.1ffffcp+3`. IU8 and output guard words are exact. This does not price
  native tensor delivery or constrain the accuracy of other FP16 operators.
- **Revisit:** show a useful dataflow benefit for wave64; for a certified selector
  use an independent rigorous error bound, not ideal FP32 lattice accumulation.
- **Evidence:** [device counterexample](../H-qwen4-uma-agentops-gfx1103/README.md#wave64-wmma-and-the-selector-integer-lattice-counterexample).

### H-phoenix-native-pmc-banks — large QK2 and IQ3_S conflict signals

- **Verdict:** scoped layout leads, no speedup claimed. Low-power gfx1103,
  native combined 195,880 +4,096. Split-IU8 collect has no LDS; sparse
  QK2/PV and IQ3_S GU report ~41% and ~24% bank-conflict events, versus
  ~0.53% for IQ4_XS GU. Some counter payloads are missing and the parser
  failed a wave-count assumption; these are not fractions of kernel time.
- **Revisit:** change only the proven same-policy LDS layout and price the
  whole leaf uninstrumented. Do not retry failed raw PV staging or a rank
  policy based on a counter ratio.
- **Evidence:** [counter controls and limits](../H-qwen4-uma-agentops-gfx1103/README.md#native-memory-counters-test-the-existing-lds-layout-not-a-new-arithmetic-tier).

### H-phoenix-native-reset-package — deep paired gain, not an absolute PP record

- **Verdict:** accept this measured R&D package point, not a serving cutover or
  proof of 700 PP. Two-digit QK/interval with paid LDS skew, BF16 HC bridge and
  wider direct Engram scheduling measured together, not summed leaves.
- **Result:** same-ELF guarded gfx1103 ABBA, own restored roots, 195,880/+4096
  **595.9 → 623.5 PP**; PP wall −285/−324 ms, TTFT −577/−324 ms. 32K wall
  pairs split. Attention phase −92/−94 ms deep; combine includes host PLE wait.
  The absolute near-cap value is lower than the historical 634.8 PP run. Same
  recipe IDs/W2 repeated; minimum free VRAM 2,428.8 MiB; no quality claim.
- **Warm-worker ABBA:** same ELF/roots/flags, 32K ahead of both deep requests:
  near-cap **639.1→654.9 PP** first-at-depth, **634.1→650.2 PP** same-tape
  repeat. Wall −99/−212 and −113/−206 ms respectively. Deep TG is 2–3%
  lower with 7/7 W2 unchanged. 32K B **690.4 PP**; one slow A leg prevents
  a typical percentage claim. Guard `[]`, min free VRAM 2,427.6 MiB. This is
  the new measured native landmark, not a cutover or 700 PP.
- **Evidence:** [fresh-worker package](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#paid-package-deep-pairs-win-prior-absolute-best-still-stands),
  [warm-worker frontier](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#integrated-warm-worker-frontier-6549-pp-at-196k).
