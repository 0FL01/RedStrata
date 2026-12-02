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

`p1-keep-02/` added all committed dense global rows after each replacement, required all three wrap/keep pairs in both arms, and matched **806,050,928 B** (`4a6eafed833d4…`). The relink used the Release build whose `strata-poly` matched the installed ELF.

**P1 rollout:** evidence and runner pushed in `d83e5b7e`. `deploy-p1-01.guard/` checked real activation → rollback → activation, three different serving child PIDs with the **same** qualified `cf7071304157` ELF and original packed-signs/H2 flags. Port 8080 remained loopback only. `/health` loaded with context 200,000; HTTP answered `4` and then ran 4,128 input / 128 output tokens, 10 reused. This is a smoke, not a paired HTTP benchmark. Rollback config `~/.config/strata/inkling2-mini/strata-inkling-2-mini.json.before-swa-compaction-cf7071304157` is private (0600). [Rollout driver](deploy-flags.sh).

## P2: SAVE and RESTORE including file I/O

[`run-p2.sh`](run-p2.sh), `p2-timing-01/`, all runs retain compact SWA and the previous prefill flags. Restore then immediately SAVE on the same worker; fixture bytes and position matched all outputs. A is stock; B enables `STATE_PACK` but not `DIRECT_STAGE` (async per-plane global copies, state serializer unchanged); C enables `DIRECT_STAGE` but not `STATE_PACK` (no borrowing on disk path); D enables both (actual packed state and global rows in borrowed expert stage). With UMA experts enabled, `DIRECT_STAGE` does not start the separate background GGUF registration for staged weights.

| Fixture | Arm | RESTORE, s | SAVE, s |
|---|---|---:|---:|
| 4,127 (157.1 MiB) | A, two runs | 0.477 / 0.424 | 0.394 / 0.406 |
| | B / C, one each | 0.452 / 0.480 | 0.400 / 0.405 |
| | D, two runs | 1.197 / 0.426 | 0.372 / 0.362 |
| 63,488 (1,142.8 MiB) | A, two runs | 2.449 / 2.333 | 1.891 / 1.944 |
| | B / C, one each | 2.213 / 2.266 | 1.971 / 1.915 |
| | D, two runs | 2.265 / 2.283 | 1.614 / 1.704 |

Long combined mean **4.308 → 3.933 s (−8.7%)**, long SAVE **1.917 → 1.659 s (−13.5%)**. Short SAVE won both times; short RESTORE cannot be called faster. The short D outlier spent **1.013 s before `SWAIT transfer`**, versus 0.237 s in its repeat, while transfer itself was 0.183/0.189 s. It did not take major CPU faults, and process read bytes were the same; storage/parse phase, root cause not isolated. Long RESTORE took ~299k minor faults per worker; only one D leg took five major faults. Approximately 1.18–1.20 GB real reads and writes per long operation; do not infer file cost from HIP event times.

**Stage and copy witness:** `p2-trace-01/`, [trace analyzer](trace-p2.py). For the same long image A→D host-directed copy count/duration **2,273 / 78.67 ms → 69 / 48.38 ms** on RESTORE; **2,320 / 107.63 ms → 69 / 61.76 ms** on SAVE. The tracer does not report D2D in this CSV; D still recorded about 2,340 async API calls in each phase, plus stream fences. SAVE host time spent inside copy API calls dropped **410.64 → 146.98 ms**. RESTORE also spent **65–73 ms in `hipMemCreate`** plus `hipMemMap`, and checksum/validated parsing occupied most of the full operation. B cut host blocking on RESTORE but did not cut copy count or improve long SAVE. `p2-infer-01/` did an actual same-snapshot 2,048-token continuation: all 64 greedy IDs and resulting complete 65,599-row SAVE matched (`d31c66e6e854…`); A/D post-GEN SAVE took **1.903 / 1.652 s**.

**Mapped ownership leaf:** `p2-mapped-01/`, [HIP source](mapped-rows.hip), built with `hipcc --offload-arch=gfx1103 -std=c++20 -O3`, guarded at 963 and 4096 rows. Compared a synthetic dense Q8 global block, eight visits × four planes, warm buffers, five alternating rounds; both directions include a visibility fence, and committed plus untouched bytes compared after each round. At 4096 rows/68 MiB, median SAVE / RESTORE: pageable planes **3.98/3.59 ms**, pageable pack **5.00/4.94 ms**, pinned planes **3.33/3.33 ms**, coherent mapped owner **2.09/2.07 ms**, mapped bounce to/from a pageable owner **28.32/13.18 ms**. Creating/mapping the pinned owner cost **65.23 ms** at 68 MiB (16.91 ms at 963 rows). The owner win does not pay for a CPU bounce or justify pinning every `Spill` block. Keep disk owner, reclaimable hot blocks and format unchanged; revisit only with a budgeted reuse design that displaces the actual allocation or copy, not a separate mapped bounce.

**P2 rollout:** `0eace435` pushed, same `cf7071304157` worker and W1 config. `deploy-p2-01.guard/` checked the pair on→off→on, exact `/proc/$pid/exe` hash and loopback listener. HTTP smoke returned `4`; 4,128 input and 128 generated tokens traversed packed prompt checkpoints. The rollback config `.before-packed-state-cf7071304157` retains P1. No GPU fault stop.

## P3: parking and exact SWA replay

**Initial 4K protocol pilot:** `p3-4k-02/`, private authenticated loopback server and controlled OpenCode-style request tape, not the OpenCode client. Compact and both packed switches in all arms. Two ~4K sessions sharing 2,299 prompt IDs, a tool call and result, a 640-output `A.extend`, title, rollback and branching; checkpoints=8, parking slots=4, floor=3584 MiB. Both parking arms request 4096 MiB; hot L2=2048 MiB, D=256. One run per arm; title and task grades are not successful in this pilot. The model followed the tool invocation but did not produce visible answers within the specified budgets, including the long reply. The template discarded those empty assistant turns, so this pilot **does not** demonstrate reuse of the long output or a D-interval advantage.

| Policy | Input reused / fresh | Wasted prefill (estimated floor) | Cold A TTFT | Return A TTFT | Rollback TTFT | B return TTFT | Total HTTP fixture |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parking off | 23,571 / 15,026 | 8,428 | 16.605 s | 18.688 s | 9.180 s | 7.619 s | 122.95 s |
| Legacy parking | 32,061 / 6,536 | 0 | 15.875 s | 1.292 s | 0.675 s | 1.101 s | 89.47 s |
| Hot D256 | 32,061 / 6,536 | 0 | 15.753 s | 1.154 s | 0.751 s | 0.979 s | 87.36 s |

Exact server token counts show **8,490 fewer fresh rows** than parking-off. The cache reused 4,654 on A's return (17 new), 4,094 at rollback (1 new), and 4,089 on B's return (10 new). Hot reported five in-VRAM SWA fast rollbacks. Global-only restore log A / B **88.0 / 2.1 ms**, versus legacy **312.0 / 306.4 ms**. Total process write bytes 0.43 MB hot vs 1,135 MB legacy, which spilled parked blobs. Max worker anonymous RSS 718 / 1,004 MiB respectively, end worker GTT ~10,660 MiB unchanged, min host `MemAvailable` 14,097 / 13,720 MiB. No time-to-success claim. The first attempted test server port was already in use; the runner now chooses a free loopback port and does not touch the other service.

**Native exact replay:** `p3-native-exact-01/`, [relinked driver](run-hot-probe.sh) using real model/prompt IDs, compact W1, P2 flags and known committed output IDs. After an unrelated 96-ID title, it resumed all **2,880** IDs (23.7 ms park, 3.4 ms global restore), forked at a pinned **1,536** and resumed original 2,880 again. A decode edit at **2,831** resumed from **2,815**, incrementing the in-VRAM SWA fast-rollback counter exactly once. Full conv+SWA and all global bytes matched their pre-switch/rollback captures at all four boundaries. Three initial worker settings and the native test are hardware evidence; the smaller explicit pin is distinct from HTTP's automatic `sys_at` at ≥2048.

**Graded 4K cold/hot trajectory:** `p3-4k-graded-01/hot/`, [`run-p3.sh`](run-p3.sh). With low effort and a 48-token thinking cap the tool task solved, and **11/11** receipt grades passed. Cold A TTFT **15.486 s**, parked A return **5.025 s**, late-tail edit **4.664 s**, root rollback **0.751 s**, B return **1.267 s**; **36,606 reused / 7,949 fresh**, time to the correct tool answer **11.842 s** after first A response. The long assistant text did not all come back in the same native tokens: return A reused 4,651 and read 721, and the edit reused 4,651 and read 673. HTTP count cannot prove raw output token identity; native exact full-tip is measured separately.

**Actual OpenCode v2.2.5**, isolated database and loopback provider, `p3-4k-graded-01/opencode/`, [runner](opencode-probe.sh). Both A and B used the real Read tool and returned their expected codes. The client generated unrelated title requests. B's first agent call took 930 cached + 27 fresh; A's later return **1,079 cached + 22 fresh**, correct answer again. Native timing for the return was **718 ms prompt + 1,950 ms decode**. These agent prompts are about 1K, not the controlled 4K fixtures. No private histories were collected.

For an initial short-context rollout keep total parked/L2 at measured **4096/2048 MiB**, four slots, 3584 MiB minimum host headroom, D=256 and eight prompt checkpoints. This is a startup allocation budget and per-capture admission, not a hard cap on all process RAM/GTT; active-prefix blobs are outside part of the parked tally and later KV/H2 can still allocate. The production `/var/tmp` is Btrfs and supports nameless spill files. No claim about 128K/near-200K spill or optimal intervals follows from this pilot.
