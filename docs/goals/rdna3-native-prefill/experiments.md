# Phoenix prefill experiment receipts

All named run directories are on `phoenix-nxm` under `~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-native-prefill/`. The parent directory `rdna3-prefill-next/` contains the user's source RECON and its input hashes. Use unique run names, the existing service lock and `run_guarded.py`. The production model is GSQ-RCO-IQ3_S, TheRock 7.13, Q8_0 KV, W1, 8 CPU threads, no swaps and batch 2048. The host remained on AC, `low-power` ACPI profile and TuneD `powersave`. The SSH session is not authorized by PolicyKit to hold another profile; there is no clock-controlled or high-power result in this series.

## Exact and native WMMA global attention

Use the `restore-baseline-01/` SAVE reflink, `rdna3-780m/prompt-65536.ids` and the [restore driver](run-restore-profile.sh). Every valid run restored 63,488 tokens and read exactly 2,048 new tokens. It emitted 32 greedy IDs. The control in each row is from the same screen, not the best baseline from another screen. Traces are separate and slow down the run. The original trace measures 6.908 s across eight global H2 launches and 0.613 s across 40 SWA launches.

| Trial / host directory | Control → pilot, fresh tok/s | Global attention trace | Disposition |
|---|---:|---:|---|
| Chunk-major H2, 4,096 keys/launch (`h2-chunk-screen-02`) | 145.82 → 143.46 | 6.990 s | Same tile order/32 IDs. Extra scheduling and intermediate state traffic do not repay cache locality. |
| Three waves, FP16 WMMA on bias-free K16, H2 relative/causal tail (`h2-far-screen-01`) | 142.61 → 133.41 | 7.234 s far + 0.117 s tail | 256 VGPRs, 23,552 B LDS. Matches the 32 IDs on this restore; not an attention-quality qualification. |
| Six waves, parallel QK, LDS softmax, FP16 WMMA on K32 and same H2 tail (`h2-pair-screen-01`) | 147.57 → 124.66 | 8.731 s far + 0.113 s tail | 184 VGPRs, 34,816 B LDS, no scratch. Cutting per-wave PV accumulators did not offset more LDS and barriers. 32 IDs matched here. |
| 32-token H2 workgroup, share one K/V tile across two prior query blocks (`h2-wide-screen-01`) | 140.84 → 142.38 | All attention 7.636 s vs original 7.521 s | 168 VGPRs, 11,776 B LDS and 256 threads. One untraced pair is inside observed spread, trace does not support a win. 32 IDs matched. |
| Original 16-token H2 with packed Q8→half staging (`h2-packed-screen-01`) | 140.84 → 144.65 | 6.891 s global + 0.620 s SWA | Same 176 VGPRs and 32 IDs; total attention unchanged. Single untraced pair is not sufficient. |

The first chunk run `h2-chunk-ab-01` did not have its candidate flag set: the environment import loop cleared it on EOF. This was caught by `general`, fixed in the driver, and the valid run above has a trace containing `flash_h2_kernel<true, false, true>`. The other pilot traces likewise contain their actual new kernels. The generated HIP and `build.py` are in `h2-{wide,packed,far}-*/`; `h2-chunk-01/inkling_attend_h2.cu` is the generated chunk source. Use `PREFILL_SCREEN_ONLY=1` with [`run-restore-profile.sh`](run-restore-profile.sh), the corresponding ELF, `PREFILL_EXPECT_KERNEL` set to the relevant trace symbol, and the flag printed in that run's `candidate.env` to replay the screen. These pilots do not change production dispatch.

## MMQ width calibration

`mmq-width-01/` applies J16/32/48/64/96/128 hints to the pinned MMQ using the actual first matching GGUF tensor for each type and K, 128 compact-expert weights, generated inputs and 128 samples from the captured histogram. All 1,024 timed products (five samples reported by median, warmup excluded) match the reference float output byte for byte. Not all requested hints are available and the stock selector can keep its own tile. Use `run-mmq-width.sh` on the host; the copied `mmq-width-leaf.hip`, SHA manifest and both guarded arm logs are in the run.

The first pass through a shape can be much slower than repeating the *same* J later (e.g. 7.47 → 3.74 ms on capture 166, both IQ4_NL J64). Do not use the first control or their mean to claim gains. Against the last control, IQ2_XXS large cached J96 is 1.05–1.25×, IQ3_S small cached J16 is 1.29–1.31× and IQ2_S staged J48 is 1.05–1.13×. Most cohorts are flat and the largest IQ4_NL resident shapes do not improve reliably. The few local wins are small relative to total prefill and this was not used to fit a production table.

## Ordered FP32 relative projection

`rel-f32-screen-01/`: route only `2304→384`, rows ≥512, through the existing tiled FP32 FMA kernel instead of rocBLAS. Same-day fresh 4K **268.7 → 266.7 tok/s**, all 32 IDs equal; 8K **254.1 → 255.7**, first difference at output **5** (`150721 → 161554`). The changed projection took **605 → 704 ms** over 96 launches at 4K. Using FP32 alone does not establish the rocBLAS arithmetic contract. Reject. Pilot source and `build.py` are in `rel-f32-01/`; reproduce the screen with `PILOT_REL_F32=1` and [`run-ab.sh`](run-ab.sh).

## MMQ activation feeding

`mmq-paired-y-screen-01/`: keep weights, K256 step, CTA shape and the ordered `vec_dot` helpers; stage both K128 activation panels before the first barrier. The tested arm only changed stock J96+ calls and used the rectangular grid, so it is not the compact-map experiment. At 4K **269.3 → 210.9 tok/s**; 8K **254.5 → 200.7**; all 32 IDs match on each. Replaced 533 calls, and all MMQ went from **8.422 to 12.766 s** in traces. Q6_K J128 alone **1.297 → 2.942 s** on 238 calls. The double panel adds ~18 KiB LDS for J128, and changes global→LDS scheduling. The trace proves a loss; it does not isolate residency, compiler scheduling and LDS as independent causes. Artifacts `mmq-paired-y-01/`; flag `PILOT_MMQ_PAIRED_Y=1`.

`mmq-gather-screen-01/`: the joined routed gate/up quantizer generates one D4/DS4 row per original token, not per expert selection; the stock row map selects its panels into the existing single-Y LDS design. This removes most duplicated activation bytes but trades coalesced reads of consecutive rows for indirect reads. 4K **268.7 → 240.5**, 8K **254.8 → 230.5 tok/s**; all 32 IDs match at each length. At 4K activation quantization **0.566 → 0.347 s**; MMQ **8.422 → 10.469 s** with 384 indirect calls. There is no weight-copy or engine scratch savings in this prototype. Keep expanded contiguous panels for this schedule. Artifacts `mmq-gather-01/`; flag `PILOT_MMQ_GATHER=1`.

`mmq-situ-screen-01/`: fuse SiTU with the IQ4_NL/Q2_0 D4 quantizer. Traced 4K changed 192 separate SiTU launches (272 ms) + all 767 MMQ quantizers (566 ms) into 192 fused launches (262 ms) + 575 remaining quantizers (436 ms). No permanent buffer sizes change. Untraced 4K **272.5 → 272.4**, 8K **258.2 → 259.5 tok/s**; 32 IDs match at each length. The 139 ms summed saving did not produce a repeatable prompt win. Artifacts `mmq-situ-01/`; flag `PILOT_MMQ_SITU=1`.

`mmq-swizzle-screen-01/`: retain the RECON compact list and group four output tiles across adjacent token tiles of the same expert, to retain weight lines in L2. Same binaries and `RECON_COMPACT=1` on both arms; only `RECON_TILE_SWIZZLE=4` in the candidate. Fresh 4K **272.7 → 271.8**, 8K **258.5 → 259.4 tok/s**, all 32 IDs match. No supported cache-schedule win. `mmq-swizzle-01/` contains the exact compact schedule and build command.

## Packed signs for batched IQ2/IQ3

The stock HIP loader makes two masks and bytewise subtracts them from the XORed grid. For the five tested strictly positive codebooks, the mask selects the complemented byte; adding one to selected bytes can never carry into the next byte. The result is the same signed int8 fragment and then exactly the old WMMA/FP32 epilogue. `general` checked every grid and all 256 sign bytes. The separately generated instantiations need the pinned bit encoding and launcher ABI; custom header fingerprints that do not match skip this feature, not the normal build.

Prototype `mmq-signs-screen-02/` changes only those five loader bodies. Fresh 4K **272.4 → 280.2** (~2.9%), 8K **257.4 → 266.8 tok/s** (~3.7%). All 32 greedy IDs match on each. Traced per-format sums on Phoenix:

| Type | Calls | Stock ms | Packed ms |
|---|---:|---:|---:|
| IQ2_XXS | 64 | 710.39 | 594.73 |
| IQ2_XS | 48 | 603.95 | 516.47 |
| IQ3_XXS | 112 | 1194.52 | 1058.49 |
| IQ3_S | 80 | 893.02 | 777.85 |
| IQ2_S | 56 | 760.34 | 644.30 |

Clean `release-ab-01/` versus the installed `4bdda283484c` ELF, one fresh process per leg, same placement and flags except the packed path:

| Prompt | Prefill A1 / B1 / B2 / A2 (tok/s) | Mean TTFT A→B | Mean decode A→B | Greedy IDs |
|---|---|---:|---:|---|
| 4K | 266.4 / 280.4 / 278.8 / 268.1 | 15.327→14.649 s | 18.06→18.03 tok/s | 128/128 |
| 8K | 257.2 / 265.9 / 265.8 / 255.6 | 31.952→30.817 s | 17.79→17.80 tok/s | 128/128 |

The off witnesses are 267.5/255.7 tok/s and match the original IDs. Peak RSS ranges overlap at ~10.53 GiB at 4K and ~10.72 GiB at 8K when rounded to 0.01 GiB; minimum free DRM VRAM is 2,430–2,446 MiB. No new temporary activation or weight buffers. In the clean 4K trace total MMQ **8.422→7.913 s**, with **360** `poly_iq_packed_mul_mat_q` calls (3.611 s, vs 4.162 s for their stock types). The extra build guard changes no ELF bytes for the pinned input: SHA256 `d6e53b3420640352c06a53cc248b512ab0bbc8801d6792f56b03ab6b6640dd8a` after the reviewed recompilation. Both `poly_mmq_tiles_test` and `poly_inkling_attend_test` passed from that build. [`check-iq-signs.py`](check-iq-signs.py) checks 69,632 packed words against bytewise negation across the five real codebooks.

## Phoenix geometry and hardware ceilings

`roofline-lowpower-02/`, same user profile on AC, [`run-roofline.sh`](run-roofline.sh): synthetic register-fed matrix instructions sustained **14.48 TOP/s signed INT8** and **13.01 TFLOP/s FP16** (both count multiply and add separately). Contiguous vector copy of 128 MiB read + 128 MiB written measured **65.45 GiB/s device-to-device**, **67.55 GiB/s pinned-mapped-to-device**. These are best-case issue/copy probes, not evidence that real routed UMA weights are faster than device weights. The 48-visit 4K MoE workload is nominally ~25 tera-operations before decode/scale overhead, so several-TOP/s real MMQ is well below isolated issue throughput. No separate power or clock changes were made.

- `geometry-3072-01`: 8K, installed ELF: `(batch,reserve) (2048,3072) → (3072,2496)` held **2670** resident experts. Prefill **259.4 → 255.6**, TTFT **31.58 → 32.06 s**, decode **17.99 → 17.85**; all 32 IDs match. Thus lower residency alone does not explain the earlier large-batch result. This compares counts, not a byte-for-byte proof of identical placement IDs.
- `geometry-reserve-01`: 8K, batch 2048, **3072 → 2432 MiB** reserve increased resident experts **2670 → 2886**. Prefill **257.3 → 258.3**, TTFT **31.84 → 31.72 s**, decode **17.93 → 18.05**; all 32 IDs match. One pair inside the observed drift; do not lower production reserve for this result.

## Production qualification and rollout

Continued on the same clean ELF against the original `4bdda283484c` under the GPU guard. The fresh 32K pair kept 2670 resident experts + 402 UMA; the restore ABBA held 2311 + 761 with a 67,584-token capacity and `--kv-whole`. Restore reused 63,488 tokens from a reflinked SAVE and actually read the next 2,048. Times exclude initial load/restore.

| Workload | Prefill A → B, tok/s | TTFT A → B | Decode A → B, tok/s | Peak RSS A → B, GiB | Greedy IDs |
|---|---:|---:|---:|---:|---:|
| Fresh 4K, ABBA | 267.25 → 279.60 (+4.62%) | 15.327 → 14.649 s | 18.06 → 18.03 | 10.53 → 10.53 | 128/128 |
| Fresh 8K, ABBA | 256.40 → 265.85 (+3.69%) | 31.952 → 30.817 s | 17.79 → 17.80 | 10.72 → 10.72 | 128/128 |
| Fresh 32K, one pair | 221.5 → 227.0 (+2.48%) | 147.968 → 144.333 s | 15.57 → 15.64 | 10.97 → 10.97 | 32/32 |
| Restore + 2K, ABBA | 142.06 → 144.47 (+1.70%) | 14.443 → 14.202 s | 14.39 → 14.38 | 11.34 → 11.34 | 128/128 |

Peak process RSS and minimum free DRM VRAM were within leg-to-leg spread (32K and restore around 2,430 and 2,429 MiB free, respectively). In the restored trace (`release-restore-01/candidate-trace`), 180 packed calls took 1.829 s, total MMQ **4.197→3.991 s**, eight full-context H2 visits **6.908→6.962 s**, and 40 SWA H2 visits **0.613→0.625 s** against `restore-baseline-01/trace`. At this context the arithmetic win does not reach the dominant global attention time. CLI raw runs: `release-ab-01/`, `release-32k-01/`, `release-restore-01/`, with `release-results.txt` generated by [`summarize-release.py`](summarize-release.py).

On Phoenix, [`deploy-iq-signs.sh`](deploy-iq-signs.sh) installed `.local/libexec/strata/dcfd1b5994f8-gfx1103/strata-poly`. The worker in `strata.service` had PID 652950 at rollout; `/proc/652950/exe` was byte-identical to the qualified ELF, SHA256 `d6e53b3420640352c06a53cc248b512ab0bbc8801d6792f56b03ab6b6640dd8a`, with `STRATA_RDNA3_MMQ_IQ_SIGNS=1` in its environment. `/health` confirmed loaded `inkling-2-mini`. HTTP inference returned `4` in the smoke and completed a 4,128-input/128-output request. One HTTP elapsed sample per binary was **23.488→22.879 s**, not an HTTP throughput benchmark (10 reused tokens, includes decode). No service exposure or draft setting changed. Rollback config: `~/.config/strata/inkling2-mini/strata-inkling-2-mini.json.before-prefill-iq-signs-dcfd1b5994f8`. Receipts: `deploy-dcfd1b5994f8/`, `deploy-dcfd1b5994f8.driver.log`, `http-original-02.guard/`. SAVE copies remained independent reflinks; Phoenix does not have the unprivileged `polystrata-dedupe` wrapper or `duperemove` installed.

## Packed IQ4_NL LDS staging

`iq4-packed-lds-02/`, [generator](build-iq4-packed-lds.py): retain the pinned MMQ schedule and feed the consuming wave raw nibbles from LDS instead of expanded signed bytes. Compare stock, packed, and the same packed shader with unused LDS padding up to stock; original tile selector, cached launch geometry, nonidentity scatter, actual down GGUF bytes and seeded D4 data. At I64/J64 the dynamic LDS calculation is 28.25→20.25 KiB. All 20 captured shapes match stock bitwise in both arms. Representative cached J64 captures **36/62/63: 9.16→12.39 / 8.18→12.76 / 10.21→15.56 ms**; padded arm also slower at **12.99 / 12.38 / 16.08 ms**. Several larger-J cached calls gained (capture 76 **11.18→10.30 ms** vs **11.83 ms** padded), but not enough to outweigh slower calls. Initial stock runs of staged-shape controls sometimes ran markedly slower than the final stock repeats; no positive claim from them. The result rejects moving the decode to every consuming wave as tested; it does not independently attribute stalls to occupancy or decode. No engine integration. Run receipt `iq4-packed-lds-02/replay.guard/command.log`.

## Q6_K packed centering

`mmq-q6-center-screen-01/`, [generator](build-mmq-q6-center.py): with packed IQ2/IQ3 signs on in both arms, only the Q6_K WMMA instance changes. Each unsigned code is 0–63, so adding packed 96 cannot carry between bytes; flipping bit 7 then represents signed `q - 32` instead of saturating per byte. All 32 IDs match; fresh 4K **281.9→280.1 tok/s**, traced 4K **272.4→272.2**. The 238 Q6_K calls only **1.299→1.277 s** while the unchanged packed-sign kernels also fluctuated **3.608→3.595 s**. Do not ship a new instance for this change.

## Far H2 workspace

Same Q8_0 restored 63,488 + 2,048 inference with packed signs enabled in both arms. Test output of a per-visit tile conversion rather than changing the resident cache. The consumer keeps the original scores, online FP32 softmax and ordered `fdot2` numerator; the tail still loads the original Q8_0. A `general` review independently checked the element mapping, bit rounding and far-to-near transition for these runs. Matching greedy IDs do not measure raw attention error.

- `h2-prestage-screen-01/`, `h2-prestage-ab-01/`: prestage both K and V into a 264 MiB device allocation after initial placement, 256 MiB filled per visit. Single pair **150.00→150.49 tok/s**, net traced global H2 **6.882→6.458 s** including eight conversion launches (0.117 s). In ABBA, **143.99 / 150.05 / 153.56 / 146.94** tok/s (means **145.46→151.80**, +4.36%); TTFT **14.106→13.515 s**, decode **14.37→14.40 tok/s**, 128 identical IDs across untraced and traced legs. Trace globally **7.095→6.129 + 0.117 s**, eight visits both arms; broad run-to-run spread means this GPU sum is not a guaranteed wall-time gain. Stock and consumer used 176 VGPRs and 10,432 bytes LDS; the consumer additionally lists 48 B/thread scratch. The first longer consumer from the single screen did not reproduce in ABBA. Peak RSS stayed around **11.34 GiB**; the explicit workspace size is separate from the DRM min-free and process RSS readings.
- `h2-prestage-v-screen-02/`, `h2-prestage-v-ab-01/`: V-only workspace (132 MiB; K remains Q8). Screen **147.88→149.50 tok/s**; ABBA **147.61→150.16** (+1.73%) with **128/128** IDs. Net traced global **6.833→6.533 + 0.060 s** in ABBA. Smaller but lower-payoff than the two-plane arm, with no change in decode outside spread. This does not distinguish memory traffic from footprint alone; K decode work also changed relative to the two-plane arm.
- `h2-wmma-score-screen-02/`: native FP16 WMMA QK only on bias-free tiles, four queries × three grouped heads in a Wave32. The original FP32 max/denominator and packed `fdot2` PV remain. Changes the far dot-product rounding, not the Q8 cache. **141.29→135.48 tok/s**, traced global **6.994→8.304 s**; 32 identical IDs on this prompt do not qualify the new arithmetic. 256 VGPRs, 140 B scratch/thread versus stock 176 VGPRs, no scratch. Reject this fused variant.
- `h2-wmma-score-lds-screen-01/`: stage Q for the same score-only tile in LDS instead of keeping the eight fragments resident per lane. This eliminated the listed private scratch but still used 256 VGPRs. The eight global visits grew **6.881→9.899 s**; untraced append **141.46→118.01 tok/s** with 32 identical IDs. Reject this layout too; private spills were not the sole cause of the register-fed loss, and adding LDS-fed Q cannot be counted as an occupancy win.

Prototype generator: [`build-h2-prestage.py`](build-h2-prestage.py), each run preserves its exact copy as `build.py`. `h2-prestage-01/` is the two-plane relink. `h2-prestage-03/` preserves both controls (modes 2 and 3); `h2-prestage-04/` preserves the LDS-Q control (mode 4). Both control builds include LLVM metadata for gfx1103.

`release-h2-restore-01/` was a **dispatch miss**, not a comparison of staged H2. It had zero preparation kernels: server `GEN` reads the last prompt token alone, so the 2,048 new tokens are a 2,047-row wide call plus W1. The source guard now admits both 2,047 and 2,048 rows. The new workspace also ends with the eligible batch, not the engine lifetime, so later KV growth does not compete with unused H2 storage. Both changes require a fresh integrated dispatch witness with all eight calls.

### Scoped H2 release qualification

`release-04/` contains the qualified clean gfx1103 build, SHA256 `287fd03b8c45781e71ee1b71195df7be507e48fde6eb200136f5f6a6012a31d9`. The engine allocates 264 MiB only for an eligible dense Q8_0 H2 batch, after checking that at least 2 GiB will remain free, and releases it after that batch's ordered readers. No cache backing format, placement policy or decode dispatch changes. The independent review caught the original lifetime issue; the shipped path does not hold the workspace during decode, subsequent KV growth, or other requests.

The guarded [bit comparison](h2-prestage-check.hip) passed with zero differing float bit patterns in 6,288,384 outputs at `(pos, rows) = (63488, 2047)` and 6,291,456 at `(63491, 2048)`. This is a separate synthetic aligned/unaligned tail test. The guarded `poly_inkling_attend_test` passed on the same release. The real GSQ-RCO-IQ3_S restore ABBA on this ELF, signs on in both arms, measured H2 off/on **143.86→149.85 tok/s** (+4.16%), TTFT **14.262→13.698 s**, decode **14.38→14.39 tok/s**, max RSS **11.34→11.34 GiB**, 128 identical IDs. Eight prep kernels (0.116 s) plus eight consumers (6.122 s) took **6.238 s**, vs **6.911 s** for stock global H2. Neither prep nor staged kernels appear in the flag-off trace. `release-h2-scoped-restore-01/` has both traces and all legs.

Measured directly against original `4bdda283484c` on the same low-power Phoenix, not by multiplying independent gains. Fresh uses 2670 resident + 402 UMA experts; fixed 67,584-token `--kv-whole` restore uses 2311 + 761. W1, batch 2048, production Q8_0 KV.

| Workload | Prefill A → B, tok/s | TTFT A → B | Decode A → B, tok/s | Peak RSS A → B, GiB | Greedy IDs |
|---|---:|---:|---:|---:|---:|
| Fresh 4K, ABBA | 263.15 → 277.10 (+5.30%) | 15.568→14.781 s | 17.97→17.97 | 10.53→10.53 | 128/128 |
| Fresh 8K, ABBA | 255.40 → 264.65 (+3.62%) | 32.074→30.950 s | 17.74→17.75 | 10.72→10.72 | 128/128 |
| Fresh 32K, one pair | 219.9 → 227.0 (+3.23%) | 148.993→144.360 s | 15.60→15.21 | 10.97→10.96 | 32/32 |
| 63,488 restored + 2,048 fresh, ABBA | 140.01 → 152.69 (+9.06%) | 14.658→13.435 s | 14.37→14.36 | 11.28→11.33 | 128/128 |

H2 prestaging is ineligible for all three fresh lengths above. The single 32K pair did register a decode loss of 2.50%; it is not a repeated result (the sign-only build measured 15.57→15.64 tok/s). Sampled free DRM VRAM remained around 2,429–2,446 MiB; that sample and process RSS do not include an explicit accounting of the short-lived 264 MiB device allocation. The winning 4K trace still has **7.978 s** of MMQ (3.632 s packed IQ2/IQ3, 1.869 s IQ4_NL, 1.324 s Q6_K); the winning cumulative append trace still has **6.269 s** of global H2 including prep, vs **4.335 s** of MMQ. Raw data: `release-h2-scoped-{fresh,32k,cumulative}-01/`; summaries: `release-04/{qualification-summary,incremental-restore,exact-h2-summary}.txt`.

### Final rollback and rollout receipt

`cf7071304157d6b51108d120a31b41cd7cb77c87` was pushed to `origin/main` before installation. On `phoenix-nxm`, the active `strata.service` worker `/proc/691094/exe` pointed at `~/.local/libexec/strata/cf7071304157-gfx1103/strata-poly` and matched SHA256 `287fd03b8c45781e71ee1b71195df7be507e48fde6eb200136f5f6a6012a31d9`. Both `STRATA_RDNA3_MMQ_IQ_SIGNS=1` and `STRATA_RDNA3_H2_PRESTAGE=1` were in that worker's environment. The live listener remains `127.0.0.1:8080`; `/health` says the model is loaded, the HTTP smoke returned `4`, and the 4,128-input/128-output request completed in 22.708 s (one HTTP smoke sample, not the prefill comparison). The guarded restore test above exercised H2; the HTTP smoke did not replace or restore the live conversation. Receipts: `deploy-cf7071304157/` and `deploy-cf7071304157.driver.log`. Rollback config: `~/.config/strata/inkling2-mini/strata-inkling-2-mini.json.before-prefill-h2-cf7071304157`.
