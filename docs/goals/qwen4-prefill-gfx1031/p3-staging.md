# P3: expert staging and residency

## 512 rows: deeper copy-ahead does not pay

The 32K gate-off trace uploads **419,721** expert blobs by DMA, with **99,231** resident visits and
zero CPU prefill experts. `wait copy` is **6.118/124.630 s** of prompt wall, including gaps on the
compute stream, not total DMA service time. At 512 the routed-only walk is active (default stream-all
threshold 1024). Its 24 MMQ layers use the 32-slot grouped staging buffer but submit at most eight
actual pending copies. The other 16 layers use the fallback's eight slots. Increasing
`STRATA_PREFILL_RING` alone cannot deepen this walk, and the host stager cannot improve all-pinned DMA.

A private ABBA raised pending credits to **16** only for grouped MMQ. The in-flight copies plus at most
15 unreleased group slots fit the existing 32 slots. Same profile, 2,303 resident slots, 261 borrowed,
Q8_0/direct SSD PLE and native W2. All arms at 512 moved **51,694** expert blobs and produced the same
36 greedy IDs. Grouped-MMQ wait **576/572→573/570 ms**, fallback wait **168 ms** in all arms. PP
**267.65/272.19→263.91/253.93 tok/s**. Do not retain the private patch. Measure DMA queue idle/bytes
before trying earlier submission; more credits alone failed. `run/prefill-p3-staging/{stage-credit.patch,4k-?.log}`.

## 1024 rows: one promising but non-isolated configuration

Switching only the chunk cap to 1,024 admits stream-all DMA, changes the MMQ row sizes, and increases
the borrowed region **261→764** slots (0.37→1.08 GiB, restored before decode). Same 4K tape and 36/36
output IDs. It moved **33,820** vs **51,694** blobs and improved PP to **373.57 tok/s** in one diagnostic
arm (512 controls **267.65–272.19**), TTFT **11.125 s** vs **15.203–15.460**. Wait fell to **148 ms**
combined. This is not a copy-credit gain or a proven long-context default. Require matched longer
prompts, warm append and tool-return evidence because the resize changes batching and borrowed residency.
`run/prefill-p3-staging/4k-1024.log`.

At 32K the larger chunk again sped up cold prefill, **270.23→367.40 tok/s**, first-ID time
**121.308→89.240 s**, wait-copy bucket **6.072→0.657 s**. Warm append (491 fresh) and tool return
(121 fresh) already fit one 512-row chunk, and were essentially flat. All three tasks still answered
correctly. The cold tape differs first at index **12**, **2942→23985**, and at indices 30 and 34;
the warm and vision outputs match. Do not select 1024 for the exact production rollout. The next
separate scheduler question is whether more overlap at **fixed T512 and fixed placement** can save
wall time without changing batching/rounding. `run/prefill-qualification/screen/32k.json`.

## Remove pinned duplicates without changing prefill placement

`--resident-experts` builds a page-locked CPU complement rather than a copy of every original expert.
4K, 512 rows, same 2,303 slots and all **261/261** lendable experts covered in the complement. The two
arms produce the same 36 IDs and transfer the same **51,694** blobs. **14.45→11.57 GiB** persistent
expert backing, but peak process RSS **15.36→22.58 GiB**, 0→315 major faults, no swaps. The maximum
RSS includes loading and a file mapping; it is not the resident/pinned steady-state count. The complement
took 16 s to build. PP **252.11→273.61 tok/s** (one pair), first-token time including initialization
**16.401→31.625 s**. Do not market this as prefill throughput, or change the service based on pinned
bytes alone. To revisit, sample `smaps_rollup` after READY and under warm pressure; price startup and
throughput separately. `run/prefill-p3-staging/res-{arena,complement}.{log,time}`.
