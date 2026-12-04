# Original-shard intake on Phoenix, 2026-12-04

The original intake and 4K/32K timings below used FP16 K/V and mmap for PLE. They are historical after the
[operator's Q8_0 and direct SSD requirement](request.md#follow-up-kv-storage-and-engram-io). To repeat the
original FP16 smoke use the original `fb1eb432` build. On the new build pass `--kv q8_0 --ple-io direct`
and compare W1 and W2 on that same storage configuration.

## Text smoke and how to repeat it

Build `strata` with `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1031`
on the working TheRock 7.13 SDK. This checkpoint used `-DSTRATA_PREFILL_MMQ=ON` and the existing ggml pin.
`SHARD1` is the original UD-IQ3_S file ending `-00001-of-00002.gguf`; its other shard is found by name.

```sh
python tools/iq_pack.py --gguf "$SHARD1" --out "$PACK"
python tools/make_profile.py --no-base --n-layers 40 --n-expert 256 --out "$PROFILE"
python rdna2-rnd/scripts/run_guarded.py --output "$RUN" -- "$BUILD/strata" \
  --pack "$PACK" --native "$SHARD1" --expert-profile "$PROFILE" --expert-cache 3072 \
  --spec 2 --mtp-max-t 1 --suffix-draft 0 --adapt-every 0 \
  --max-context 4096 --prefill 32 --ple-io mmap --max-new 22 --eos-ids 248046 --stats \
  --tokens 248045,846,198,3710,369,220,16,22,2942,220,16,24,30,21134,25899,13,248046,198,248045,74455,198
```

`--spec 2` allocates the native verifier; `--mtp-max-t 1` makes the one-shot driver actually use W1. The
prompt asks `What is 17 times 19? Answer briefly.` Target-only greedy, 20 prefilled prompt IDs plus one anchor,
4,096 capacity with FP16 KV, 3,455 filled slots (4.87 GiB, sized by bytes), no adaptive swaps. With original
Q6_K output, 1,283.86 MiB native trunk matrices and a 14.45 GiB expert arena, it answered **323** and stopped at
EOS, 20 output IDs. In one run: PP **32.43 tok/s** (616.7 ms), TG **34.72 tok/s** (576.1 ms), TTFT **809.4 ms**,
R4 cache hits **2,106/4,461** as reported by the driver. This is a startup/short-text smoke, not a prefill load
test, a tuned profile or an MTP result. Local log: `run/guard-redstrata-w1/command.log`.

```text
248068 16 22 23985 220 16 24 283 220 18 17 18 13 248069 332 18 17 18 332 248046
```

## Target-only W2 accept/reject check

With the same prompt and placement profile, run W1, use its output IDs as `--spec-oracle`, then run once with
those drafts and once with `--spec-corrupt 1`. `--spec-oracle` supplies draft inputs, not forced target output.
Adaptation remains off; the default native PCIe share is 0.55. No built-in MTP is active in any arm.

- W1: 20 IDs through EOS, 0/0 drafts. It reproduced the IDs above on a second guarded run.
- W2 given the W1 IDs: 10/10 accepted, all 20 output IDs match W1.
- W2 corrupting every supplied draft: 1/16 accepted (the changed draft matched once). First different output
  is index **14** (0-based): W1 ID `332`, reject ID `18`. The reject arm still answers `323` but ends at 18 IDs.

The default placement fails the rejection gate. A fixed resident table is not fixed expert placement: the
PCIe/CPU planner sees a different miss mix when a second row is present. With `--pcie-frac 0` and
`STRATA_IQ_MT_MIN=1`, all three arms produced the same **18 IDs through EOS**, with 9/9 accepted in the
accept arm and **0/17 accepted** with corruption. This qualifies the short fixed-placement ID witness, not
logical state equality or the default mixed-placement policy. Local evidence:
`run/guard-redstrata-verify-w2/command.log` and `run/verify-{w1,accept,reject}.log`.
Fixed placement evidence: `run/verify-fixed-misses/guard/command.log`.

A guarded follow-up used a **2,050-ID** code excerpt plus an arithmetic question (`--prefill 512`), again
with the fixed miss policy. In the first corrupt W2 window, the anchor at position 2050 sees 2,051 cells and
the discarded row sees 2,052, the first pool discard. W2 rejected all **21** offers and matched all **22**
W1 IDs. The per-window hash covers all computed rows, not the live state, so this is a token-ID witness
only. W1 first response took **7.41 s** with **284.34 PP tok/s**; the timing trace attributed 29.5% to expert
gate/up GEMM, 13.0% to expert dequantization and 12.8% to HC reads. These are elapsed phase shares, not
predicted improvements. Local files: `run/token-pool-boundary.txt`, `run/verify-pool-boundary/`.

## Isolated PLE gather

On the same desktop, tokenize 4,096 source-code IDs, hash with shard 1's PLE metadata, and gather all rows of
the original shard 2 using the existing `PleTable`. Direct mode used 32,768 row slots (~2.25 MiB raw row
payload capacity); mmap was unlocked. Two Direct/Mmap legs in D-M-M-D order, each repeating the same IDs three
times, with no system cache flush. All gathers matched byte-for-byte as FP32 output.

| Path | Opening pass across new handles | Two immediate repeats per handle | Faults on opening pass |
|---|---:|---:|---:|
| Direct | 218.5–302.7 ms | 38.2–40.9 ms | 1,862–4,301 minor, zero major |
| mmap | 100.7–373.8 ms | 54.1–55.7 ms | 31,033–33,366 minor, zero major |

Direct opened with 0% row-cache hits and ~141.3 MB of SSD reads. Peak process RSS was 93 MiB after the first
Direct leg and 223 MiB after the first mmap leg; it is a cumulative high-water mark, not a full model budget.
Do not treat the opening passes as cold or select an inference default from this isolated run. Follow-ups
need memory pressure, TTFT and the actual prompt and per-token access pattern. Local evidence:
`run/ple-gather.cpp`, `run/ple-code-4096.txt`, `run/ple-gather.txt`.

## Native NextN input projection preflight

The original shard's `blk.40.nextn.eh_proj.weight` is Q4_K, 4,718,592 bytes. An isolated gfx1031 probe
read that matrix as-is, used the original Q5_K embedding row for ID 198, and gave the four synthetic hidden
streams different amplitudes and offsets. It applied per-stream RMS with the stored gammas and `[e | h]`
column order. RedStrata's Q8_1 activation plus MMVQ had **0.4721% relative RMS** against a local scalar
FP32-activation Q4_K dot. All **8,192** outputs of the four-row MMVQ matched four individual launches bitwise.
HIP events measured **71.0 → 38.2 µs** for quantization plus MMVQ, 100 repeats per arm after warmup. This
excludes norm, concatenation and the rest of the draft, and repeated weights may already be cached. Use the
four-row call in the first native drafter; don't claim draft speed from this leaf. Local evidence:
`run/nextn-eh-probe.cpp` and `run/guard-nextn-eh-probe/command.log`.

## Native NextN W2 first runtime

Add `--native-mtp --spec 2` for greedy one-shot text. The drafter reads the original `blk.40`, its own
indexed K/V, the original token embedding and the same full Q6_K head as the trunk. W1 with the draft state
maintained uses `--native-mtp --spec 2 --mtp-max-t 1`. For the verification oracle in this series, set
`STRATA_IQ_MT_MIN=1`, `--pcie-frac 0`, `--adapt-every 0` and the same resident profile/slots in every arm.
No draft candidate is written into draft state before acceptance. There is no legacy pack or requantization.

On the short arithmetic prompt, all four arms had the same **18 IDs through EOS**. Native W2 took 7/9
drafts; forced-accept took 8/8 and forced-reject took 0/16. One-shot smoke only, no SAVE/RESTORE or STOP.
Files: `run/native-nextn-smoke/verify-*.log`.

In one guarded three-arm series on Phoenix, 4,096 input IDs (code + an arithmetic question), `--prefill 512`,
8,192 context capacity, FP16 K/V, 3,455 filled slots, unlocked mmap. All **25** generated IDs matched
through EOS; decoded answer was **323**.

| Arm | PP tok/s | TG tok/s | TTFT | Drafts kept/offered |
|---|---:|---:|---:|---:|
| Target W1, no draft state | 289.70 | 37.05 | 14.324 s | 0/0 |
| W1, native draft state maintained | 271.38 | 36.65 | 15.242 s | 0/0 |
| Native W2 | 275.19 | 45.47 | 15.035 s | 11/12 |

W2 held **486.30 MiB** of additional device allocations including draft K/V. W2 kept **1.79 IDs/window**;
proposal 2.14 ms each (13 calls, one terminal draft not offered), append/seal 8.08 ms total, verifier wait
17.18 ms/window, CPU pool 16.38 ms/window, commit 0.030 ms/window. These timing counters can overlap;
do not sum them as a critical path. Driver hit rate was **2,868/8,320**. The prefill callback accumulated
884 ms of serial draft K/V ingest. Expert GEMM and dequantization were still the largest prefill phases
(29% gate/up, 13% dequant, 8.9% down); reducing draft cost alone cannot meet a prompt target. For a cold
short-answer task the decode gain did not make up the slower prompt. Evidence: `run/native-nextn-4k/`.

## 32K W1/W2 at matched draft residency

One guarded pair on Phoenix with 32,768 input IDs (code plus arithmetic), 36,864 capacity, `--prefill 512`,
the same FP16 K/V, fixed 3,455-slot cache and CPU miss path as the 4K series. Both arms maintained native
draft state. The preceding 4K W2 leg on the updated build matched the earlier 25 IDs. The 32K legs
matched all **36 greedy IDs** through EOS and gave **323**.

| Arm | PP tok/s | TG tok/s | TTFT | Window p50/p90 | Kept/window | Drafts kept/offered |
|---|---:|---:|---:|---:|---:|---:|
| W1, draft state maintained | 270.05 | 38.03 | 121.50 s | 25.50 / 26.80 ms | 1.00 | 0/0 |
| Native W2 | 269.90 | 44.40 | 121.57 s | 40.15 / 43.34 ms | 1.80 | 16/18 |

W2: 19 proposal calls (42.0 ms total); 12.1 ms append/seal; 4,091/12,160 resident expert lookups.
The draft uses 545.94 MiB, total sampled minimum free GPU memory across the series was 2,266 MiB, and
the W2 process peaked at 16.03 GiB RSS (96 major faults, no process swaps). System-wide memory PSI full
increased 2.58 s across the entire series, not a per-arm measurement. W2 prompt callback used 6.94 s;
GPU timeline phases include 28.6% expert gate/up GEMM, 13.3% dequantization, 8.7% expert down GEMM and
1.1% QSA selection. No cold disk cache was imposed. These measurements do not establish warm agent
latency or a budget for 128K+. Evidence: `run/native-nextn-32k/{guard,time-*.txt,verify-*.log,pressure-*.txt}`.

## Q8_0 and direct SSD baseline

The `q4_lite` build uses `--kv q8_0` (`--kv int8` is an alias on this build). Each 32-value group stores
signed int8 codes and an FP16 delta in separate planes. Codes round against the pre-FP16 delta, on both
the prompt writer and decode/MTP writer. One layer uses **1,088 B/cell**, before the indexer and paging
metadata. Flash-Next keeps the old 64-value int8 groups and its old default. The inherited matrix prompt
readers that assume 64 values per scale do not consume Q8_0; gfx1031 uses the existing FP32 attention.

Embedded NextN requires `--ple-io direct`, with a ceiling of 1,048,576 cached rows. A 32,768-row cache
holds at most **2.25 MiB** of 72-byte row payload (plus small cache metadata). At 256 in-flight reads the
I/O slab is **2 MiB**. The reader unmaps its header reader before opening the direct file and does not
preload, lock or retain a mapping of the full 10.73 GiB table.

On gfx1031 both HIP builds passed the checked KV writer, gather, streamed-window, batched-attention,
QSA/TopK and conversation snapshot/validation tests (10 per build). In a short real-model four-arm run,
all **20 IDs** matched W1 through EOS. Native W2 took 8/10 drafts, forced accept 9/9, forced reject 0/19.
On a 4,096-ID code prompt, 8,192 capacity, fixed 3,455-slot cache, `STRATA_IQ_MT_MIN=1`, `--pcie-frac 0`,
matched loaded draft state: W1/W2 gave **36 identical IDs**. W2 accepted **16/18**, 1.80 kept/window.

| 4K arm | PP tok/s | TG tok/s | TTFT | Window p50/p90 |
|---|---:|---:|---:|---:|
| W1, draft state maintained | 273.05 | 39.78 | 15.155 s | 24.67 / 25.16 ms |
| Native W2 | 265.84 | 45.65 | 15.561 s | 39.31 / 43.07 ms |

W2 used 478.80 MiB for native draft weights/scratch/attention state and peaked at 15.29 GiB process RSS.
The 4K W2 engram report counted 44,377 direct reads (184.9 MB), 21.3% row hits and 279.3 ms blocked;
its capped cache held 31,404 rows. Draft prefill callback remained 879 ms. This is one guarded pair;
the FP16/mmap runs are not an isolated comparison with either Q8_0 or direct I/O. Local evidence:
`run/q8-ssd-short/{guard-parity-final,guard-parity-bounds,guard}` and `run/q8-ssd-contexts/`.

At **32,768 input IDs** with **36,864 capacity** and 512-row prefill chunks, both arms again emitted the
same **36 IDs** and answered **323**. Native W2 took **16/18** proposals (1.80 kept/window).

| 32K arm | PP tok/s | TG tok/s | TTFT | Window p50/p90 |
|---|---:|---:|---:|---:|
| W1, draft state maintained | 268.69 | 37.50 | 122.123 s | 26.06 / 27.00 ms |
| Native W2 | 271.36 | 45.33 | 120.914 s | 39.65 / 41.33 ms |

One guarded pair in W1→W2 order, not enough to claim a prefill or TTFT gain. W2 used 512.19 MiB for the
draft, 15.31 GiB peak process RSS, no process swap, and 88 major faults. The guard sampled **2,666 MiB**
minimum free VRAM over the full 4K/32K series. Whole-host memory-stall PSI `full` rose by 2.51 s over
that series; it is not attributable exclusively to the engine. W2 read **1,025.5 MB** directly from the
engram (246,400 reads, 41.8% row-cache hits, 1.51 s blocked). Target expert cache hit rate during decode
was 33.8%; draft prompt append took **6.83 s**. Proposal and append/seal in decode took 42.0 and 11.6 ms
total. Evidence: `run/q8-ssd-contexts/{guard,verify-32k-*.log,time-32k-*.txt,pressure-*.txt}`.

At **65,536 input IDs**, 69,632 capacity, same fixed expert profile and 512-row chunks, W1 and W2
matched all **36 IDs** including EOS and the answer 323. W2 accepted **16/18** (1.80 kept/window).

| 64K arm | PP tok/s | TG tok/s | TTFT | Window p50/p90 |
|---|---:|---:|---:|---:|
| W1, draft state maintained | 266.22 | 37.03 | 246.332 s | 26.55 / 27.05 ms |
| Native W2 | 262.21 | 44.70 | 250.094 s | 40.08 / 42.26 ms |

This was one guarded sequential pair; W2 had 15.33 GiB peak RSS, 766 major faults and no process swap.
Minimum sampled free VRAM over both arms: **2,070 MiB**. W2 used 550.34 MiB for the draft, 14.13 s in
its prompt callback, and 2,032 MB of direct engram reads (3.13 s blocked, 42.5% row hits). The guard's
1,536 MiB floor leaves only 534 MiB above it at 64K. The nominal 11-layer K/V plus pooled index growth
alone is about 13,376 B/cell, so keeping the same placement at 200,000 adds about 1,663 MiB; re-budget
expert residency before a large-context run rather than dialing up the limit. Evidence: `run/q8-ssd-64k/`.

At **131,072 input IDs**, configured capacity **200,000**, downsize `--expert-cache` from 3,072 to **2,048**
(2,303 resident slots, 3.25 GiB). Same Q8_0 and direct PLE, 512-row chunks, fixed miss routing. W1 and W2
matched all **64 IDs** to the output cap; W2 accepted **30/33** drafts (1.88 kept/window). The correct number
323 appeared, but neither reply finished at EOS within the cap. This is a parity and capacity witness,
not an uncapped completion-quality result.

| 128K arm | PP tok/s | TG tok/s | TTFT | Window p50/p90 |
|---|---:|---:|---:|---:|
| W1, draft state maintained | 259.56 | 34.53 | 505.153 s | 28.61 / 29.52 ms |
| Native W2 | 251.64 | 39.29 | 521.194 s | 45.64 / 48.63 ms |

The guard sampled at least **1,950 MiB** free VRAM with the full configured capacity allocated, versus
its 1,536 MiB floor. W2 used 702.15 MiB for the draft, 15.35 GiB peak RSS, 2,789 major faults and zero
process swaps. Whole-host memory-stall PSI `full` rose by 4.99 s over the series. W2 direct engram reads
were **4,165.5 MB** (6.35 s blocked, 41.3% row hits); the draft prompt callback was 28.15 s and the decode
expert hit rate was 23.0%. The pair does not isolate prefill effects from temporal variation. The
near-limit prompt still has to exercise the resident allocations as well as the longer sparse scorer.
Evidence: `run/q8-ssd-128k-prod-budget/`.

## Near-limit authenticated serving at 200,000 cells

On Phoenix, the isolated HTTP candidate reported **200,000** context in `/props`. The original weights
ran with Q8_0 K/V, direct SSD PLE and 32,768 cached PLE rows, 2,303 resident experts (`--expert-cache 2048`),
512-row prefill, fixed placement and `reasoning_effort: high`; the client set seed 45 but no sampling
or effort overrides. The **198,028-input-ID** code-plus-arithmetic request answered **323**, emitted 24 IDs
through normal stop and accepted **11/12** native drafts. The engine reported **252.6 PP tok/s**,
**40.7 TG tok/s**, and 784.015 s in prompt processing. The non-streaming client received the completed
answer in **784.729 s**; this is not a streaming TTFT measurement. This is a single W2 run, not W1/W2 parity at 198K.

The next HTTP request on the same engine used the original F16 projector (100 total input IDs), correctly
described the green swatch and accepted **39/50** native drafts over 90 generated IDs. The run did not use
the production unit or require whole-table PLE residency. The guard sampled **2,134 MiB** minimum free VRAM;
peak child RSS was 15.39 GiB, with 381 major faults and zero process swaps. Host memory PSI `full` rose
1.83 s over the series. No guard stop. The engine used its original direct SSD path in both requests.

The long prompt's profiled GPU timeline split was 27.4% expert gate/up GEMM, 8.4% expert down GEMM,
12.4% dequantization, 10.1% GDN, 8.3% HC read, 5.5% QSA projections, 5.0% wait copy, 5.0% QSA selection,
and 3.3% QSA attention. The host's draft/progress callback took **42.47 s** (it is not a separate GPU-timeline
percentage). This is a production-capacity reference, not a prefill improvement. Evidence:
`run/native-nextn-198k-http/{guard,engine.log,long.json,result.json,time.txt,pressure-*.txt}`.

## Phoenix production cutover

The existing user `strata.service` is active on `127.0.0.1:8080` with the `6a5bbf49` Qwen4 build in
an isolated deployment directory. The 200,000-cell limit, `high` reasoning effort, six Thinking sampling
defaults, Q8_0, direct SSD PLE and original F16 vision all remained in effect. An unauthenticated models
request was refused. Authenticated requests at the default settings returned `323` with **8/8** drafts
accepted and recognized the green swatch with **39/50** native drafts accepted. The long-context result above
used the isolated candidate rather than repeating the 13-minute request after the switch.

Only the launcher's `server.env` pointer changed. Keep `~/.config/strata/server.env.pre-qwen4` and the
original Inkling deployment for rollback. To restore the previous state, stop the user unit and restore
that environment file; its pre-cutover state was inactive and disabled. No enablement change was made.
Evidence: `run/production-candidate/{production-smoke.json,guard-cutover/}` and the local service journal.
The deployed engine's engram descriptor was `0o140000` (`O_DIRECT`), with no shard map, zero `VmLck`
and zero `VmSwap`; the guard sampled at least 2,205 MiB free VRAM during the short smoke.

### Target-only disk continuation with Q8_0

The first `SAVE` without a draft failed with `conversation snapshot: invalid K/V extent`: the disk
path addressed the unloaded Flash-Next draft as if it were present. The writer, read limits and restore
now agree that the draft slot is optional, as in the RAM snapshot path. The file format and behavior for
the existing Flash-Next draft did not change. Both gfx1031 builds passed snapshot/validation (2/2 each).

Guarded original Qwen4, 2,050 input IDs, `--max-context 4096`, target-only W1, Q8_0/direct PLE:
saved a **2,071-token** live prefix to a **157,571,568-byte** file in **202 ms**, ran a continuation, then
detoured by editing ID 32 and restored in **146 ms**. Both continuations reused 2,071 IDs and ingested
24 more. Both produced all **18 identical continuation IDs** through EOS and had the same live GDN,
PLE, QSA tail/completed pools/spare/dead and Q8_0 KV hashes. This run covers trunk state only, not a
server restart or native draft persistence. At readiness and after restore, Linux `/proc` showed the
original shard 2 held by an `O_DIRECT` descriptor, no retained mapping of it, no locked RAM and no swap
for the process. Evidence: `run/q8-ssd-serve/{guard,guard-fixed,protocol.log,engine.log,result.json}`.

### Rejected pool completion with Q8_0 and native W2

At anchor cell **2050**, the kept row sees **2,051** cells and the forced candidate sees **2,052**.
The verifier already restored/replayed the raw index tail, but the rejected completion could leave its
pooled key in the live spare and move the cursor. The q4-lite commit now copies the `dead` key back to
the spare and rewinds the cursor only when a rejected row completed a pool. `qsa_parity` on both HIP
builds matched the serial live pools, tail and cursor bit-for-bit with no, linear and YaRN scaling.

Guarded original Qwen4 with `--native-mtp`, Q8_0/direct, fixed miss routing and a 2,050-ID prompt:
the actual two-row verification at cell 2050 rejected the candidate; **0/20** forced offers were
accepted overall and all **22 output IDs** matched W1. The window hashes identify the exercised window,
not the complete live state. Evidence: `run/q8-ssd-pool-boundary/{guard,hash-*.txt,verify-*.log}`.
