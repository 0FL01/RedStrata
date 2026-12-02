# Phoenix compact SWA and hot replay: measurements

Private artifacts on `phoenix-nxm` under `~/.cache/opencode-tmp/opencode/polystrata-runs/`. Preserve the same `cf7071304157` engine, GSQ-RCO-IQ3_S, Q8_0 KV, context 200,000, batch 2048, W1, 8 CPU threads, no swaps, 3072 MiB reserve, packed MMQ signs and global H2 prestaging. Time untraced legs; use traces to check which path ran. The host applies the recovery-aware GPU guard and the shared service lock.

## P1: existing worker, compaction only

Fresh 4K/8K A/B/B/A, untraced, same installed binary. The existing prefill harness used `PREFILL_CONTROL_ENGINE` pointing at the installed worker, `PREFILL_OUTPUTS=64`, `STRATA_RDNA3_MMQ_IQ_SIGNS=1` and `STRATA_RDNA3_H2_PRESTAGE=1`; only B set `STRATA_INKLING_COMPACT_SWA=1`. All untraced legs and the 4K B trace had the same 64 greedy IDs as their length's control. Placement reported **2670 mapped resident + 402 mapped UMA experts** in every leg, no swaps. Raw logs and IDs: `rdna3-native-prefill/swa-p1-first-01/`.

| Fresh prompt | Prefill A → B, tok/s | Decode A → B, tok/s | Cold TTFT A → B, s |
|---|---:|---:|---:|
| 4,096 | 282.90 → 281.70 | 17.74 → 17.78 | 14.480 → 14.541 |
| 8,192 | 266.70 → 267.10 | 17.84 → 17.86 | 30.717 → 30.673 |

Two legs per arm, arithmetic means. No supported throughput improvement; the variations are small relative to run-to-run spread. H2 prestaging is ineligible at these lengths.

**Physical residency and initial parity screen:** `rdna3-swa-hot/p1-short-01/`, native GEN 4,096 with a mark at 4,000, 32 greedy output IDs, SAVE; change a prompt ID within the final 64 and repeat. Both arms reused exactly 4,000 on rollback and matched all 64 IDs. Compaction logged 3071→1024 rows and a **6,715,136 B** contiguous stage borrowed from `input_[0]`. DRM worker GTT at READY **11,091,692 → 10,917,696 KiB**, after GEN **11,090,180 → 10,916,100 KiB (−170.00 MiB)**; after branch the same GTT delta held. Post-GEN VRAM was **13,656 → 13,668 KiB**, shared GTT **7,944 MiB** in both, anonymous RSS **409,160 KiB** in both. Host `MemAvailable` improved by 154 MiB at this end sample; it moves with unrelated desktop processes and file cache. Neither run took a major CPU fault between READY and GEN. GPU GTT, RSS and `MemAvailable` are not disjoint allocations and must not be added.

**Do not call the first A/B byte-exact.** Fresh SAVE first differed at file byte 600,445 (1-based), inside convolution state. The incomplete work counts in `DONE` differed (15,399 vs 15,348 for first GEN, 15,675 vs 15,656 for branch), consistent with the adaptive CPU/GPU split. These are not expert identity or complete placement counters. Independent A/A and `--cpu-share 0` diagnostics distinguish adaptive arithmetic from a compaction defect. Stock SAVE→compact re-SAVE and compact SAVE→stock re-SAVE were each byte-identical to their own input, so changing the ring modulus did not invalidate the disk image.

**Fixed-placement control:** `p1-short-02/`, [native driver](run-p1.sh) `short`, with `--cpu-share 0` for both GEN legs. Full checkpoints after the fresh GEN (`2dcb1ca6ac22…`) and branch (`2c884638e8ef…`) matched; cross-layout re-saves also matched. All 32+32 greedy IDs and the 4000/96 reuse/read split matched; initial GEN reported identical 12,282/12,288 expert hits/lookups. The [layout, conversation memory and hot cache host tests](../../../CMakeLists.txt) passed. This is separate from the uncontrolled prefill timing legs.

A fresh repeat with the stock layout and adaptive sharing (`p1-repeat-02/`) differed from the first stock SAVE, too: first unequal byte **440,701**, count 15,344 vs 15,399. Do not treat free-running adaptive SAVE differences as a compaction regression when fixed-share files match.

The first long attempt rejected the existing fixture before transfers: its disk identity encodes context **67,584**, not 200,000. The retry matches the fixture's geometry and retains **growing** KV (no `--kv-whole`), batch 2048 and the production W1 placement policy. It is not a near-cap 200K measurement.

**64K restore and append, untraced A/B/B/A:** `p1-long-03/`. 63,488 restored + 2,048 read, 128 identical greedy IDs in every run. Mean prefill **153.32 → 155.02 tok/s**, wire decode **13.40 → 13.41 tok/s**, request-to-first-token **13.383 → 13.234 s** after RESTORE (RESTORE itself **2.330 → 2.329 s**). No clear throughput gain; the second control was slower than the first. Both arms logged the 264 MiB H2 workspace at the long append. After GEN, GTT **11,092,804 → 10,918,724 KiB (−170.00 MiB)**. At this different context limit, all arms placed 2677 resident + 395 UMA experts, not 2670 + 402.

**64K trace, fixed CPU share:** `p1-trace-03/`, [kernel-count gate](trace-p1.py). Each arm launched **eight global H2 prep plus eight prestaged consumers** (6.287/6.274 s total). Only the compact arm launched **40 SWA gathers + 40 commits**, 2.50 + 2.77 ms summed GPU duration. Sampled resident GTT peak **11,059.21 → 10,889.21 MiB**, resident VRAM peak about 13.49 MiB in both. The 50 ms samples include transient workspace residency but are not an allocator high-water mark. All 32 greedy IDs and full canonical SAVE (`7312b2b2cd72…`) matched; guard stop lists empty.

**Speculative partial keep:** `p1-keep-01/`, [relinked driver](run-keep.sh) on the same engine objects with the Phoenix DFlash2 Q4_K-mixed draft fixture. Actual target verifier width 8 at 1,028 / 3,068 / 3,090, keep 1 / 7 / 3, write a distinct suffix, restore pre-window state, and check independently against full W8, then cancel a marked read, restore and replay. Target SWA ring 3071→1031. All verifier/replacement FP32 words, convolution states and SWA tails in the two tapes were identical (SHA `ac3a29b805f6…`). This probe does not change the live W1 policy.
