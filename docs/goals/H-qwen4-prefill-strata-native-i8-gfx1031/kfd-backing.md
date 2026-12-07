# Phoenix execution tails: queue pause, backing, and the next discriminator

2026-12-07 · RX 6700 XT (`gfx1031`, `0000:2d:00.0`), Fedora 45,
`7.2.15-300.fc45.x86_64`, ROCm 10.2. Receipts and private source are in
`~/.cache/opencode-tmp/opencode/polystrata-runs/phoenix-kfd-backing-01/`
unless stated otherwise. The 1,536 MiB guard, both GPU locks and inactive
production state were preserved. No other GPU or global settings changed.

## What the actual driver says

The loaded `amdgpu` ELF build ID `ff4e0db7290771020303c54886bc5672886aa2df`
matches the installed RPM and running boot. The
[Fedora SRPM](https://kojipkgs.fedoraproject.org/packages/kernel/7.2.15/300.fc45/src/kernel-7.2.15-300.fc45.src.rpm)
(SHA-256 `590cb51efeac146821e774d00838f679d0cf10cffcda93b8a9c1da5dba6e1dbf`)
contains `linux-7.2.15`; the Fedora patch does not touch the paths below.

- **SVM:** [`svm_range_cpu_invalidate_pagetables`](https://github.com/gregkh/linux/blob/v7.2.15/drivers/gpu/drm/amd/amdkfd/kfd_svm.c#L2660-L2697)
  handles MMU intervals: `RELEASE` is ignored, CPU `UNMAP` takes a separate path,
  other invalidations advance the sequence. [`svm_range_evict`](https://github.com/gregkh/linux/blob/v7.2.15/drivers/gpu/drm/amd/amdkfd/kfd_svm.c#L2024-L2070)
  quiesces for a mapped range if XNACK is off **or** `GPU_ALWAYS_MAPPED` is set;
  otherwise it unmaps for GPU fault recovery. CPU unmap of a queue-vital range
  can quiesce separately. The eviction tag alone proves neither page migration
  nor XNACK mode.
- **USERPTR:** [`amdgpu_hmm_invalidate_hsa`](https://github.com/gregkh/linux/blob/v7.2.15/drivers/gpu/drm/amd/amdgpu/amdgpu_hmm.c#L103-L118)
  declines a nonblockable callback. The MM core then returns its own `-EAGAIN`;
  this is not a recorded restore retry. A blockable callback bumps the notifier
  and BO counters; [`amdgpu_amdkfd_evict_userptr`](https://github.com/gregkh/linux/blob/v7.2.15/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L2509-L2540)
  stops queues on the first invalid BO. The delayed worker, not the notifier,
  fetches host pages, validates the BO and GPU PTE/PD updates, then confirms
  the invalidation generation. It can reschedule on reservation/validation
  failure, stale sequence, HMM `-ENOMEM`, or a new invalidation despite `rc=0`.
  The fetch loop intentionally clears `-EFAULT` rather than keeping all queues
  blocked forever. HMM internally retries page-walk `-EBUSY`; an invalidated
  snapshot returns `-EBUSY` to AMDGPU, which translates it to `-EAGAIN`.
- **Restore is not resume:** [`svm_range_restore_work`](https://github.com/gregkh/linux/blob/v7.2.15/drivers/gpu/drm/amd/amdkfd/kfd_svm.c#L1927-L1989)
  and the [USERPTR worker](https://github.com/gregkh/linux/blob/v7.2.15/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L2839-L2886)
  both emit the same `a … R` for validation reschedule (nominal 1 ms delayed
  work). It has **no worker identity or errno**. Once `kgd2kfd_resume_mm` is
  called, neither memory worker retries a hardware resume error there.
  [Evict/restore SMI endpoints](https://github.com/gregkh/linux/blob/v7.2.15/drivers/gpu/drm/amd/amdkfd/kfd_process.c#L1965-L2044)
  are before their DQM calls, and DQM depth is reference-counted. The event
  union is an estimate based on driver notifications, not a count of inactive
  CU cycles. Legacy 9/a has silent FIFO loss; successful pairing, low receive
  lag, and no SDK drop record cannot certify an exhaustive negative.

Installed TheRock `9a27442c` (HIP `7.17.26434`, ROCr `1.21.0`) uses
[`rocm-systems` `43fa692e`](https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10).
The wheel manifest and actual runtime library hashes match. Its hotswap-default
patch does not alter memory placement. In this source:

- [`hipHostMalloc`](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/hipamd/src/hip_memory.cpp#L393-L501)
  uses a fine-grain/system CLR allocation and HSA CPU pool access. The
  [Linux thunk](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime/libhsakmt/src/fmm.c#L3013-L3084)
  may back it with USERPTR, SVM, or GTT. `Mapped` and `Coherent` do not mean
  non-migratable. The ordinary pool allocator does not request `AllocateNonPaged`;
  explicit [CPU-pool VMM handles](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/hsa_ext_amd.cpp#L1985-L1993)
  do.
- [`hipHostRegister`](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/hipamd/src/hip_memory.cpp#L1394-L1466)
  wraps the existing CPU pages. ROCr locks/maps through the thunk, which
  [tries SVM before USERPTR](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime/libhsakmt/src/fmm.c#L4953-L5056).
  [`hipHostUnregister`](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/hipamd/src/hip_memory.cpp#L1469-L1509)
  synchronizes device streams; for an SVM range with no thunk BO,
  [deregister does not revoke access by default](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime/libhsakmt/src/fmm.c#L5451-L5502).
  Removing register/unregister from the hot path can eliminate a host wait but
  is not sufficient to stop background invalidation of already-mapped pages.

## Controlled cause and natural tails

**Controlled MICRO.** The same six compute dispatches on the same compute stream
ran while a CPU-only `MADV_DONTNEED` discarded a 4 MiB test range, never used by an
in-flight GPU operation. There were two interleaved repetitions of 56 rounds
for registered and unregistered anonymous memory and for the read-only original
GGUF mapping. All 448 operations started with the last HIP event pending.
`repeat/`: registered ranges gave **224/224** SVM evict/restore pairs exactly
inside the CPU syscall/refault bracket, totaling **540.88 ms** suspended, and
unregistered controls gave no observed queue events. HIP event p50 was **2.38–2.39 ms**
in all arms; p95/p99 went from **2.40–2.42 / 2.44–3.14 ms** unregistered to
**5.07–5.24 / 5.37–5.73 ms** registered. This proves an unused GPU-visible
range can stall unrelated GPU work. It does not show that the engine calls
`MADV_DONTNEED` on its live arena or identify the issuer of spontaneous callbacks.

Two `hipHostMalloc(Mapped|Coherent)` create/free repetitions and two idle
matched arms showed no queue evictions here. In the fixed-range DMA screen,
a first-copy SVM pair on each arm preceded the timed window or fell outside
its recorded compute span; within that span, spontaneous USERPTR bursts still
occurred with pinned DMA (**6** events, **19.39 ms**) and ordinary pageable DMA
(**34**, **114.48 ms**), but not on the other repeat of either backing. All
compute/DMA checks passed. Do not rank DMA backings by one such burst. Receipts
`repeat/`, `dma/`, `summary.json`; minima **10,567.22 / 10,573.59 MiB**.

**Controlled USERPTR, including no GPU PTE.** Two repetitions test a 4 MiB
anonymous KFD `USERPTR` BO in the same process as the HIP compute queue. The
probe never passes the BO to a dispatch or copy. With the BO installed in GPUVM,
**64/64** isolated CPU discards caused a USERPTR start and restore; another
**64/64** did so with a live BO/notifier but *no* `MAP_MEMORY_TO_GPU` call.
Every start was inside its CPU discard/refault BOOTTIME bracket. Two plain-anon
controls with the same discards and two mapped-BO idle controls had no observed
queue events. All events were pending at the action, computed outputs matched,
and the guard minimum was **10,414.55 MiB**.

Six HIP timings per round give p50 **2.39 ms** throughout; idle/plain-anon
p95/p99 **2.39–2.42 / 2.40–2.53 ms** versus single-discard BO arms
**5.44–5.62 / 6.10–6.67 ms**. Single discards produced no restore retries. With
up to eight discard/refaults per round on the same mapping, two USERPTR arms
gave **235/234** starts (all inside syscalls/refault brackets), **17/18** retry
markers (all within their rounds' CPU action intervals), **726.75/763.29 ms**
of queue union and p95/p99 **21.43/23.23 and 22.70/23.99 ms**. Both redirty
plain-anon controls had no observed queue markers. This reproduces a retried
process-wide USERPTR stall without kernel memory access, VRAM exhaustion,
GPUVM PTE use, or a hot-path alloc/free. It does not assign an errno to a
retry or show that spontaneous engine tails start with `madvise`. Receipts:
`probe-userptr.hip`, `raw-userptr/`, `safety-raw-userptr/`.

**Natural QKV; no expert arena or PLE.** The original real QKV/T4096 replay ran
with raw own-PID SMI and no ROCprof in two repeats: total nesting union was
**238.35 / 165.46 ms**, with **109 / 37** reschedules and peak interval
**215.26 / 140.01 ms**. All three kernel arms and DS4/output/stride canaries
passed. The strace and ROCprof auxiliary arms also saw USERPTR and SVM; the
latter's entry bridge preceded SDK availability, so do not use that arm for
an independently clock-verified per-dispatch join. The earlier `0f1e0584`
126.575 ms leaf join remains valid. These new runs show the expert arena,
preload profiler queue interception, and engine PP→TG transition are not
necessary for the mechanism. They do not prove which runtime allocation was
invalidated. Receipt `real-qkv/`.

**Engine TRACE at c1792.** Same pinned-A ELF, real 32,745 fresh IDs, T4096,
Q8_0 and 200K capacity, native W2. The smaller budget is 2,010 physical expert
slots, **not** release c2560 (2,881). Guard minima **2,414.18 / 2,380.91 MiB**
for no ROCprof and ROCprof, respectively. Raw+ioctl instrumentation is still
present on both, so **1,129.80 / 1,113.77 PP** are single diagnostics, not a
speed A/B. The profiled run has two passing direct SDK BOOTTIME brackets and a
same-PID/node raw SMI join. For every dispatch ≥50 ms (all at the start of PP),
raw nesting spans cover the following:

| Dispatch | Path | Recorded ms | Overlapping SMI union ms |
|---:|---|---:|---:|
| 1051 | pinned dense MMQ | 76.727 | 70.369 |
| 2234 | pinned dense MMQ | 190.058 | 179.187 |
| 3162 | HC mix | 124.468 | 123.255 |
| 4229 | pinned dense MMQ | 114.383 | 113.537 |
| 4803 | GDN recurrence | 1,100.368 | 1,096.268 |

No captured KFD allocate, map, unmap, free, SVM-attribute or queue ioctl was in
any of those five spans. There are **44** `R` records in the last dispatch.
The arena's setup really did install a **15,520,628,736 B SVM range** with
`ACCESS_IN_PLACE`; stock host copies/runtime also installed many smaller SVM
ranges and USERPTR BOs. Neither a static arena allocation nor queue creation
is proof that one of those specific ranges triggered a timed callback. Overall
nested union (**4.38/6.86 s**) includes load and teardown; do not charge it all
to PP. During the 1.10 s tail, sampled busy drops from **99%** to mostly around
**23–25%**, SCLK is below its preceding **2,302 MHz**, GTT grows by **6 MiB**
and VRAM fluctuates. This is not a power-management-only stall. Receipt
`engine-{base,trace}/`.

**Clock order and migration.** In one repeat without ROCprof, a complete
SCLK read inside a **26.98 ms** SVM marker interval still reads **2,283 MHz**
(the pre-interval value); a later inside read is **214 MHz**. The clock drop
followed the eviction marker in that episode, not necessarily every tail.
Across two other long untraced QKV intervals (**76.68/37.37 ms**) the bracketing
system `pgmigrate_success` grows by **13,161/18,056** and `compact_isolated`
by **42,686/39,500**; several other pauses show zero migration delta. System
counters corroborate compaction in some windows, but neither an owner nor
invalidator stack. No process settings, THP or compaction knobs were changed.
`leaf-pinmin/`.

## Interventions and what they do not fix

- **`HSA_USERPTR_FOR_PAGED_MEM=0`: rejected on this SDK.** The second private QKV
  arm exits `out of memory` before parity or timing while idle VRAM is >10 GiB,
  with dramatically different startup BO creation. The guard stops the
  series on the failed command. This is consistent with the earlier full-model
  load failure; do not deploy, retry unchanged, or report its bursts as zero.
- **Raise only `GPU_PINNED_MIN_XFER_SIZE`: not isolated as a win.** Matched
  ABBA/BAAB on QKV kept **15 USERPTR BOs** per arm. The stock timed-batch unions
  were **0/0/76.68/65.36 ms** and the threshold arm **0/80.96/0/0 ms**. The
  threshold arm still had an observed 29 USERPTR burst; not removal of the
  backing, and not a qualified throughput switch. Keep all eight arms.
- **Own one stable GTT allocation: possible, not a process-wide cure.** A
  4 MiB DRM GTT BO with its own CPU map and HIP external-memory import failed
  with `invalid argument` on this stack. Direct `hsa_amd_interop_map_buffer`
  on the same dma-buf plus `hsa_amd_memory_async_copy` worked; CPU bytes and
  device-copy parity passed. GTT arms drew **29.23/184.55 ms** in-window SMI
  unions; matched pinned controls **2.45/51.12 ms**. Changing this one buffer
  does not prevent USERPTR on other allocations in the same process. No
  evidence that scaling this BO to the 14.45 GiB expert arena on this GTT
  budget will fix those tails or respect the existing HIP stream contracts.
  `gtt/`, `gtt-hsa/`.

## Engine backing intervention (ABBA)

Same wide-disabled pinned-A ELF, c1792/2,010 slots, T4096, native W2,
32,745 fresh IDs, Q8_0 and 200K capacity. In all four arms the pageable
copy threshold is 1 MiB and the same raw KFD/allocator tap is loaded; no
ROCprof or forced tensors. `--mmap-experts` selects the GGUF source instead
of the registered anonymous arena. It removes the 14.45 GiB SVM registration
but also changes expert staging and RAM residency. It is not a one-variable
intervention on the exact invalidating page.

| Arm | SVM / USERPTR evictions | Retry | Whole-process union / max, ms | PP | TG |
|---|---:|---:|---:|---:|---:|
| Arena 1 | 9 / 26 | 282 | 5,474.35 / 1,798.20 | 1,173.11 | 73.91 |
| GGUF 1 | 0 / 9 | 63 | 504.48 / 470.40 | 942.91 | 35.59 |
| GGUF 2 | 0 / 1 | 0 | 4.45 / 4.45 | 1,150.02 | 36.00 |
| Arena 2 | 13 / 299 | 190 | 16,003.60 / 7,073.63 | 1,131.87 | 73.86 |

All four emitted the same 64 forced IDs (1/64 differed from the current
argmax); this is not a free greedy comparison. Guard minima **2,253.76 / 2,240.20 /
2,295.16 / 2,309.77 MiB**, with all four commands completing. The unions include
load and teardown, not just prompt execution. No observed SVM tag in either
GGUF run, but both retain USERPTR, including a 470 ms interval. With the
registered arena, **76,776** prompt experts go by DMA; with the GGUF source,
**0** of **74,192** streamed experts do. That replacement does not improve
wall PP across repetitions and cuts TG in half. Do not ship it. The next
backing test should preserve the resident data and DMA path while replacing
its mapping, instead of selecting the file tier. Receipts:
`engine-{arena1,file1,file2,arena2}/`, `safety-engine-*`.

## Resident CPU arena + stable GTT prefill ring (ABBA)

Same private ELF and c1792 recipe as the previous backing screen, but the
candidate keeps the anonymous arena and its byte layout for CPU experts. It
omits the persistent arena `hipHostRegister` and uses the existing prefill
staging ring protocol, replacing the host slots with owned HOST-location VMM
GTT BOs. No runtime-wide policy or SDMA switch changes between arms. The ring
reuses a slot only after its existing DMA fence. This is not a replacement
for every process USERPTR allocation: startup, non-stager copies, adaptive
and mapped runtime buffers are untouched.

| Arm | SVM / USERPTR evictions | Retry | Whole-process union / max, ms | PP | TG |
|---|---:|---:|---:|---:|---:|
| Registered arena 1 | 7 / 8 | 79 | 4,940.78 / 3,126.14 | 1,172.53 | 74.42 |
| CPU arena + GTT 1 | 0 / 22 | 47 | 837.01 / 502.89 | 1,070.95 | 66.23 |
| CPU arena + GTT 2 | 0 / 36 | 184 | 2,273.48 / 423.12 | 1,084.72 | 66.29 |
| Registered arena 2 | 5 / 4 | 36 | 3,267.39 / 2,454.23 | 1,200.53 | 74.89 |

All 64 forced IDs and W2 **29/33** match (1/64 differs from argmax); guard minima **2,394.32 / 2,377.54 /
2,466.73 / 2,304.34 MiB**, with all commands completing. The whole-process
union and longest marker interval were smaller in both candidates. The
number of USERPTR starts is larger in both and validation retry counts vary
in both directions. PP is **8.7–9.6% lower** and TG **11.0–11.5% lower** in the
paired comparisons. The candidate must memcpy each miss from anonymous
backing to the GTT slots before HIP submission; the engine's direct-arena DMA
counter drops to zero (the staged path still copies to the card). This is a
backing-effect discriminator, not a way to preserve throughput or eliminate
USERPTR. Keep it private. Receipts `engine-stable-{0,1}-{1,2}/`,
`safety-engine-stable-*`, `kv-aperture/strata-stable-v1`.

**Clock-verified trace pair, supplementary to the ABBA.** Use raw 9/a with
verified worker SDK BOOTTIME brackets and retain the other SMI events in the
original log, not in the queue parser. The eight embedding/NextN triplets
(`4096/2624/1472`, tail `4073/2624/1449`) delimit the PP bracket from first trunk
embed to first T1 embed. Registered→stable was **759.82→129.72 ms** union
and **71→15** retries in that bracket, but **1→5** disjoint pause intervals.
Each arm still had one ≥50 ms dispatch: GDN **761.776 ms** (overlap **759.818**)
vs grouped IQ3_S **76.876 ms** (overlap **75.736**).

| Exact symbol and grid | Registered p50/p95/p99, ms | Stable p50/p95/p99, ms |
|---|---:|---:|
| GDN out norm, 524288×1×1 (240 each) | 0.537/0.563/0.608 | 0.537/0.575/0.602 |
| IQ3_S MMQ, 256×72×16 (165 each) | 0.596/0.777/0.873 | 0.874/1.336/1.706 |
| Q8 pre75, 8448×2×32 (10,230 each) | 0.367/0.370/0.399 | 0.367/0.370/0.388 |

Pooled PP p50/p95/p99 **0.075/1.009/5.183→0.068/0.933/1.842 ms** are
not apples-to-apples: runtime copy and kernel counts differ (73,899 vs
147,939 total PP dispatches). In the trace pair PP/TG fell **1,159.07/56.00→
1,057.05/54.37 tok/s**; a shorter suspension envelope did not make execution
faster. Neither the traced pair nor the unprofiled ABBA eliminates USERPTR.
Receipts `engine-stable-{0,1}-trace/`, `dispatch-compare.py`.

## Footprint probe, separate from the KFD fix

The guarded gfx1031/ROCm 10.2 VRAM VMM leaf reports the API supported with
4 KiB minimum granularity. Reserving 256 MiB of VA consumed none of the
reported HIP free budget; four 32 MiB physical allocations were mapped in
order. `hipMemSetAccess` spanning two adjacent complete mappings worked.
The device read every old and new word after each append without mismatches.
This proves stable addressing across append, not state compatibility, forced
parity, 200K capacity under pressure, or the absence of pauses at engine scale.
Receipts `safety-vmm/`, `vmm-alloc.log`, `vmm-raw.log`.

Cross-mapping HIP copies in both directions and async memset also succeeded
in a separate 128 MiB transfer leaf; every downloaded word matched the
cross-mapping device image. HOST-location VMM provided an 8 MiB CPU/GPU
mapping backed by a KFD GTT BO (`flags=0x94000002`, not USERPTR). Ordinary HIP
H2D and a GPU write read back by the CPU passed all bytes. HIP pointer query
classified its VMM address as device memory, so do not equate that result with
`hipHostMalloc` attributes or a proof of SDMA selection. No queue marker pair
was observed in this one short host-VMM test. Receipts `safety-vmm_transfer/`,
`safety-vmm_host/`, `vmm_{transfer,host}-alloc.log`.

**Private c2560 demand backing, first real parity.** Start resident Q8_0 planes
at 16,384 cells, retain original coordinates up to `--max-context 200000` and
commit before submission, without borrowing from or adjusting expert cache
slots. The 32K forced replay kept the **2,881** physical slots and **1,377-slot**
prompt loan. It grew from **230,686,720 B** to **507,510,784 B** at 40,960 cells
versus **2,445,279,232 B** of rounded VMM capacity, saving **1,848 MiB** against
that full-aperture backing. Targets, routes, sampled residuals and a 64-ID forced tape
(0/64 differ from argmax) match the full-backing `q5full-01-q5full-trace-a` receipt byte-for-byte; native W2
**29/33**. Guard minimum **2,940.23 MiB**, **1,172.21 PP / 80.01 TG** for this one
forced trial, not an untraced speed comparison. Growing into free VRAM is not
pre-reservation of physical headroom; growth near 200K still needs almost the
old budget. `engine-demand-32k2/`, `safety-engine-demand-32k2/`,
`kv-aperture/strata-demand-v1` (SHA-256 `fad46507a5140a3a662f3d80d2f39698b06edea3078a4457402a0751baf187d8`).

At **65,515** fresh tokens the same ELF grew to **73,728 cells / 922,746,880 B**
(880 MiB, saving 1,452 MiB against rounded full backing). Again residuals,
routes, and teacher-forced target logits match byte-for-byte, this time against
`q8-hc-release-retry03-64k-count-0`; W2 **30/32** and the 64-ID tape (1/64 differs from argmax). Guard minimum
**2,547.87 MiB**, **1,184.41 PP / 85.07 TG** with forced data and raw taps.
These are 32K/64K capacity and parity witnesses at matched placement, not a
near-200K physical budget guarantee or production timing. Receipt
`safety-engine-demand-64k1/`.


**Native state.** The first demand witness (`demand-state-1/`) reached `DONE`
then lost the next buffered `GEN` + `STOP` to the previous request's scope.
That failure was retained. Release STOP ownership before writing `DONE`:
`3908e14a` fixes this independently of VMM. With that fix, `demand-state-2/`
matched the full-backing c2560 32K live digest before and after the first W2
window, and a fresh RESTORE and read of one token gave the same 64 greedy IDs,
**29/33** and a matching post-window digest. Minimum free **2,679.34 MiB**.
The separately built main fix without any VMM experiment also passed the full
frozen STOP/rewind and SAVE/RESTORE witness (c1792, min **2,184.36 MiB**; same
64 greedy IDs, no comparison of post-window digests across placements).

## Wide Q5_K: untraced diagnostic, smaller cache

Same pinned-A ELF, c1792/T4096, 32,745 fresh IDs, Q8_0/200K, native W2.
ABBA then BAAB, no profiler, KFD preloads or forced tensor dumps; keep all
arms. RX 6700 XT, KFD guard minima **2,175.92–2,372.04 MiB**. Separate research
and desktop activity were not frozen. Do not equate this with production placement.

| Matched pair | Wide off PP / TG | Wide on PP / TG | PP change |
|---:|---:|---:|---:|
| 1 | 1,175.36 / 72.42 | 1,174.47 / 67.32 | −0.08% |
| 2 | 1,084.53 / 68.20 | 1,168.89 / 51.83 | +7.78% |
| 3 | 1,107.11 / 67.93 | 1,144.30 / 58.38 | +3.36% |
| 4 | 1,138.74 / 69.88 | 1,224.41 / 71.91 | +7.52% |

PP median **1,122.93→1,171.68** (+4.34%); three of four pairs improve PP,
three of four lose TG. All 64 forced IDs and native W2 **29/33** match
(1/64 differs from argmax). Useful reason
to retry at c2560 with the headroom prototype, not a production speed gate.
`safety-engine-wide-{0,1}-{1,2,3,4}/`.

## Queue priming: separate placement probe, not a KFD fix

Carnelian [`651ce016`](https://github.com/Niko1221/Strata/commit/651ce016bb7c4b7b244c203a98d3c6084f7ee532)
extends [`prime_hw_queues`](https://github.com/Niko1221/Strata/blob/5c573dd23524418730286f9490fb769655b53b2b/engine/src/program/generate.cpp#L3542-L3610)
to discrete RDNA3. Eager nonblocking streams and tiny synchronized memsets
change first use; observed AQL queue count does not reveal hardware-pipe
assignment. Test the donor's `nn` order separately on gfx1031, with no
RedStrata engine or change to the USERPTR policy. In ABBA then BAAB, the
median-of-run p50 for serial/parallel compute+compute is **9.337/4.742 ms** off
vs **9.338/4.745 ms** primed; compute+DMA **5.287/4.659** vs
**5.289/4.660 ms**. All eight arms opened five AQL and two SDMA queues. USERPTR
unions in the measured interval are **15.384/0/11.503/4.490 ms** off versus
**7.983/10.270/0/19.715 ms** primed, two retries per arm. PASS, minimum free
**10,498.34 MiB**. No measurable benefit in this workload and no conclusion
about per-pipe placement. Do not port this as a KFD remedy.
`probe-prime.hip`, `raw-prime-summary.txt`, `safety-raw-prime/`.

## Replace host owners without changing the registered expert arena

On the private c2560 demand ELF, move the native embedding, two PLE planes,
16 prefill expert staging slots and one cache-fill scratch buffer from
`hipHostMalloc` to nonpaged HOST VMM GTT. Keep the **14.45 GiB expert arena**
registered. This controls for placement and keeps direct transfer, unlike
`--mmap-experts` or the extra CPU copy in the stable-ring probe. The unprofiled
ABBA includes KFD and allocation taps:

| Arm | Peak live USERPTR MiB / BOs | SVM / USERPTR events | Retry | Whole-process union / max, ms | PP / TG |
|---|---:|---:|---:|---:|---:|
| Off 1 | 523.74 / 134 | 22 / 11 | 177 | 5,287 / 2,444 | 1,111.79 / 84.04 |
| GTT 1 | 98.68 / 114 | 115 / 193 | 646 | 9,283 / 2,034 | 1,117.42 / 81.28 |
| GTT 2 | 98.68 / 114 | 27 / 55 | 236 | 6,566 / 2,783 | 1,189.05 / 82.28 |
| Off 2 | 523.74 / 134 | 74 / 31 | 143 | 7,165 / 1,371 | 1,083.19 / 78.13 |

The allocation tap verifies **425.06 MiB / 20 BOs** move; 23 4 MiB USERPTR
allocations are still observed, not part of those owners. All four passed
(minimum **2,735.09 MiB**), same 64 greedy IDs and native W2 **29/33**.
Whole-process queue union includes startup and teardown.

Clock-joined ROCprof pair, first T4096 embedding to the first T1 embedding:
PP **29.055→29.204 s**, markers **10→9** disjoint intervals, union
**1,387.26→1,293.13 ms**, max **317.63→570.53 ms**. SVM/USERPTR/retry
**6/10/30→5/16/23**. Aggregate dispatch p50/p95/p99
**0.077/1.013/5.193→0.079/1.028/5.242 ms**; ≥50 ms dispatches **5→3**,
maximum **318.78→581.10 ms**. For unchanged GDN out-norm (240 each),
p50/p95/p99 **0.534/0.553/0.599→0.541/0.606/0.661 ms**. Raw non-queue
records in these two traces are prefetch migrations and CPU-UNMAP-tagged SVM
GPU unmaps, **none inside either PP window**. This does not exclude CPU
MM invalidations: the `b` event is emitted only in the GPU-unmap path, not
on every notifier or queue quiesce. It cannot identify the natural issuer.
Replacing this large fraction of USERPTR bytes is **not** a tail fix and
is not qualified for main. `engine-hostowned-*/`, `hostowned-dispatch.txt`.

## Whole packed GTT arena, without a second CPU copy

A separate single-BO private ELF leaves the direct HIP transfer path and
existing staging ring intact. Allocation tap confirms the same
**15,520,628,736 B** live span goes from SVM `ACCESS_IN_PLACE` to a nonpaged
GTT BO (`0x94000002`), not to a hidden retained SVM registration. Both arms
pass the same guard at c2560. Despite the `smoke` label, the IDs file was a
comma-separated tape: **both actually processed all 32,745 IDs**, with
**69,888 H2D experts** and **11,226 resident** in both. PP **1,105.06→1,105.06**,
TG **83.73→77.63**, 64 greedy IDs and W2 **29/33** exact. Whole-process
marker union/max **9.644/3.861→2.558/1.082 s**, while SVM/USERPTR/retry rise
**14/10/58→69/42/475**. Less union in one pair is not suppression;
independent repeats and the dispatch-window comparison are needed. Minimum
sampled free VRAM **2,964.23/2,987.80 MiB**. This probe reserves nearly all
current GTT; do not lower the separate GTT admission floor or the GPU guard
to repeat it. `engine-gttarena-{0,1}-smoke/`, `gtt-arena/`.

## Five-candidate stack on the c2560 demand prototype

Same gfx1031 q4_lite ELF (`a4d00d23706724f5cae5cc93d0f3f547f5ed6f76da0100a55dd3331406bced8d`),
Q8_0/200K resident aperture, T4096, 2,881 resident slots/1,377 lent, native W2,
installed HC norm fixed. Candidates: full-piece wide Q5_K DS4, exact HC
up→mix, Q8 paired selected attention, dense Q6_K dual, IQ3_S packed signs
only (not IQ3_XXS). All five separately switchable. This is not a change to
production backing or runtime defaults.

| Natural greedy 32K ABBA | PP | TG |
|---|---:|---:|
| Off 1 | 1,192.26 | 80.14 |
| All 1 | 1,272.22 | 81.90 |
| All 2 | 1,261.24 | 61.90 |
| Off 2 | 1,087.89 | 44.15 |

No profiler or allocation/KFD taps in these arms; no forced logits/route
inspection. The first pair gained 6.71% PP; the second gained 15.94% against
a slow control, not a stable estimate of effect size. All 64 greedy IDs and
W2 **29/33** match. Separate forced pair: routes, sampled residuals and target
logits byte-identical between off/all.

One untraced natural run apiece: wide Q5_K **1,174.41** PP, HC up→mix
**1,125.76**, Q8 pair **1,240.52**, dense Q6_K **1,112.51**, IQ3_S signs
**1,216.43**; later off runs **1,201.70/1,202.34**. All match the same greedy
stream and W2. These single runs cannot rank individual contributions or
show all five are needed. At 1,267 PP, the 32,745-ID request still needs
about **4.0 s / 9.5 s** less wall time for **1,500 / 2,000 PP**. A difference
in traced dispatch sums is not a demonstrated wall-clock saving. Receipts:
`engine-stack-*`, `safety-engine-stack-*`, `candidate-stack/build-receipt.txt`.

### 32K reverse order and measured engagement

The reverse BAAB run is **937.96 / 1,083.86 / 1,158.42 / 1,246.68 PP**
(all/off/off/all), and **81.44 / 80.23 / 70.29 / 66.58 TG**. All IDs and W2
match. Include the slow candidate: the combined four-pair PP medians are
**1,123.16→1,253.96** (+11.65%), but only three of four adjacent pairs win;
the loss is **−13.46%**, another pair gained **+15.94%** against a slow control.
Not a stable release estimate.

One separate clock-joined pair confirms 630 Q5, 70 Q6, 640 HC fusion,
2,976 IQ3_S permute calls and the Q8 chunk variant. The first-embedding to
first-T1 span reduces **30.116→27.726 s** even as in-window queue marker
union grows **1,013.47→1,958.63 ms** (11→9 intervals, 55→87 retry markers).
Aggregate dispatch p50/p95/p99 **0.085/1.104/5.366→0.075/1.002/4.504 ms**
and max **837.93→546.00 ms**, with **1→6** ≥50 ms dispatches. Dispatch mix
changes and raw sums contain suspension time; this establishes engagement,
not per-candidate contribution or KFD mitigation. `stack-dispatch.txt`.

### Held-out 64K and persistent state

Independent natural-greedy 65,515-ID tape, same untraced ELF and placement:

| Arm | PP | TG |
|---|---:|---:|
| Off 1 | 1,182.91 | 81.63 |
| All 1 | 1,258.92 | 87.94 |
| All 2 | 1,240.98 | 86.53 |
| Off 2 | 1,167.84 | 83.68 |

PP median **1,175.38→1,249.95** (+6.34%), minimum free **2,354.12 MiB**,
all 64 natural IDs and W2 **30/32** exact. Separate forced pair at 64K
matches full captured routes, sampled residuals and target-logit bytes
(`b66bbb13`, `f3e50dd3`, `721ea3b6` SHA-256 prefixes). Its 64 forced IDs
are not all greedy. The private state build also contains `3908e14a`:
at a 65,516-ID serve turn, on/off have identical committed KV, GDN and
NextN SAVE digests before request continuation (`52eac15d`) and after
(`245d4b4c`). Both reuse 65,515 + 1 fresh after STOP and after cold restore,
produce the same 64 IDs with W2 30/32, and pass the guard (≥**2,444.93 MiB**).
This verifies private CLI serve state, not HTTP, physical 200K capacity or
an E2E timing claim from the state harness. `stack-state64-{0,1}/`.

## L0 scheduling span with exact T4096 pieces

Private CLI build: first perform L0 of adjacent pieces A and B in order,
then complete A and B in order. Separate controls for stock, pair/no-bank
reuse and pair/bank reuse. Same R384 loan with **233 bank + 151 rolling**
slots in both pair arms; no changed tensor arithmetic or NextN subbatch.
The successful real 32K triple has three pairs and all eight original
NextN seams sealed. Canonical routes (normalized to chunk-major order),
sampled final residual and forced target-logit bytes match all three; 64
forced IDs/W2 **29/33** match. Actual bank reuse skips **681 H2D uploads**
(**659 routed**). The forced/tapped stock, pair-off, pair-on arms yield
**1,179.76 / 1,152.01 / 1,111.22 PP**, **71.74 / 75.32 / 48.45 TG**. They
are not a repeated untraced speed test and do not support promotion. The
first pair control refused the recipe without explicit group-copy and CPU
share 0; that guard failure is retained, not counted as a timing arm.
`piece-l0/`, `engine-piece-*-forced-r2/`.

## Critical-path envelope, not a sum of leaf wins

Scope: first embedding through final native seal, earlier pinned c2560
32K traces. Whole window / kernel union is **27.539/26.718 s** (production)
and **27.280/26.339 s** (HC norm release). For the c1792 original/stable
backing traces, expert H2D service is **4.655/4.649 s**, of which only
**0.197/0.195 s** is outside kernels. Host launch intervals cover **0.676 s**
in one trace, with only **0.089 s** outside kernels. Removing all visible
kernel gaps in the 27.280 s trace would recover <**0.95 s**; neither missing
host dispatch nor raw transport busy time alone closes the 1,500 PP gap.
Overlap is not proof of no contention. A 36.824 GB all-layer reuse estimate
would remove **1.47 s of link service** at 25 GB/s, not 1.47 s of wall time.
The offline ideal cross-piece J64 merge saves **8.4%** of padded rows on
three pairs (~0.45 s if proportional to the pre-stack **5.38 s** expert
kernel time). The pre-stack c2560 dense Q5_K/Q6_K footprint is **8.36 s** of
kernel time. Even at 1,300 PP, reaching 1,500 would need >18% of the combined
expert+dense budget if the entire visible gap could be removed; a route,
layout or dot-loop change needs to show a gain on the actual critical path.

The stack-on trace's embedding boundaries distinguish the eight trunk
pieces from the 16 NextN appends. NextN occupies only **0.719 s of 27.726 s**
wall, including append handoff and recorded pauses; the kernels started
inside those append brackets total **0.403 s** (0.140 s covered by recorded
KFD intervals). After the existing batched append there is no multi-second
NextN prompt budget left. HC up→mix is **1.287 s** and GDN recurrence
**0.954 s** of raw kernel spans; even removing either entire stage alone
would not take 1,350 PP to 1,500 PP. This is a mixed demand-backing trace,
not a clean production profile or a sum of independent savings.
`roofline-exact/kernel-budget.txt`.

In the later c2560 stack-off/on 32K trace, both arms record **69,888**
stream-3 H2D copies. Their union takes **17.41% / 17.52%** of first T4096
embedding to first T1. Excluding recorded KFD intervals and 10 ms after
resume, stratify one full wide QKV symbol and grid by whether copy overlaps
zero or at least 20% of a fixed, same-shape median-length window starting
at dispatch. Its medians are **8.875/8.901 ms** (112/29 calls, stack-on).
For the busiest sampled pinned Q6_K product grid in stack-off they are
**1.708/1.728 ms** (554/150 calls); smaller routed shapes move in both
directions. Natural scheduling confounds these strata; do not turn this
into a simulated savings or a proof that SDMA contention is absent.
`dma-natural.py`, `dma-natural.txt`.

## Live invalidator: background compaction in the real 32K prefill

On the exact running kernel, a temporary observer filtered by the worker's
`mm`, not by the CPU task triggering the callback. The guarded private c2560
CLI serve (2,881 resident slots, 1,377 lent, 200K virtual Q8_0 aperture)
processed the normal natural-greedy 32K tape. Use **request through DONE**
on BOOTTIME, not startup/teardown. This run completed at **1,194.7 PP /
81.4 TG**, native W2 **29/33**. Receipt `notifier-bpf/obs-natural.Cx8VBBaU/`.

- All **6,396** delivered in-request SVM and **458** USERPTR callbacks were
  blockable `MMU_NOTIFY_CLEAR` from actor 121, `kcompactd0`. The stack contains
  `try_to_migrate_one → try_to_migrate → migrate_folio_unmap → migrate_pages →
  compact_zone → kcompactd`. Anonymous rmap SVM subranges are contained in the
  live **14.45 GiB expert arena** registration. File rmap notifications match
  exact live USERPTR ranges: **398** to the 333.44 MiB native token embedding,
  **21** to a 32 MiB PLE BO, **29** to 4 MiB BOs, **6** to 1,703,936-byte BOs
  and **4** to a 585,728-byte BO. These are counts of delivered callbacks,
  not distinct BOs or pages. The observer lost **266** ring records in the
  full armed scope; no unreconciled records or stack failures. This is
  positive attribution, not an exhaustive account or proof of negatives.
- First recorded SVM invalidation at **854364205940547 ns**, KFD eviction at
  **854364205958877 ns** (**18.330 µs** later), then USERPTR eviction within
  the same **343.165 ms** union. A separate SVM interval adds **33.456 ms**.
  The first has **four** SVM validation returns `-EAGAIN` followed by matching
  restore retry records. The observed USERPTR retry has both phase `rc=0`;
  the inlined generation check is not directly traced and loss prevents a
  complete intervening-callback test. The last SVM attempt validates **32**
  times successfully before resume (the two workers overlap), and the
  recorded resumes return zero. Neither a hardware resume failure nor lack
  of GPU-local memory explains this episode.
- At **−19.8 / +5.2 / +30.3 ms** from the first eviction, SCLK is
  **2,264 / 2,040 / 131 MHz**, GPU busy **99 / 65 / 5%**. VRAM remains
  **9,317.75 MiB** to sampling precision; GTT dips **7.59 MiB** and returns.
  Over the first ~80 ms the system migrates **14,559** pages successfully
  and reports **2,579** unsuccessful migrations (global counters, not a
  count attributed to the worker). At **+380.2 ms** busy is **97%** and SCLK
  **2,257 MHz**. The first sampled low clock follows invalidation/quiescence;
  this cannot exclude an unsampled earlier transient. THP alloc/collapse
  counters do not move in those intervals, and the request that woke
  `kcompactd0` is unknown.

This explains the captured prefill pauses without an engine free, re-register,
cache swap or PP→TG transition. It does not back-attribute the original isolated
QKV or every historical stall to compaction. The separate controlled 4 MiB
USERPTR smoke (`obs-smoke.Rsie2CgV`) establishes a different sufficient trigger,
CPU `madvise`: 1,795 delivered records with zero observed loss, **256** blockable
CLEAR callbacks, and all **23** retry groups with phase results zero and a new
invalidation after update returns and before validation returns. The first
smoke's nested sudo failed before attach; its receipt is kept. The repeated
full-engine run `obs-natural-gtt-control.nrlpoQ7l` hit the observer's **32 MiB**
output cap. The engine finished, but the observer and guard returned failure;
keep the receipt without treating it as a valid comparator or a loss audit.

## Removing both large migration targets exposes a different copy path

Same-ELF c2560 32K ABBA, T4096, 200K virtual Q8_0 and unchanged 2,881 resident /
1,377 loaned slots. B changes both the full expert arena and the engine's
largest USERPTR owners to nonpaged HOST VMM GTT. Raw KFD and allocation taps
remain on; ROCprof and BPF are off. All four runs emit the same natural 64 IDs
and native W2 **29/33**. Guard minimum **2,815.80 MiB** on gfx1031.

| Arm | PP / TG | Whole-process marker union | Max | SVM / USERPTR / retries |
| --- | ---: | ---: | ---: | ---: |
| A1 | 1,205.77 / 81.97 | 7.857 s | 4,663.825 ms | 36 / 27 / 435 |
| B1 | 1,109.64 / 81.73 | 0.479 s | 18.756 ms | 3 / 136 / 8 |
| B2 | 1,114.52 / 82.21 | 0.303 s | 16.994 ms | 19 / 66 / 7 |
| A2 | 1,195.53 / 79.88 | 2.272 s | 809.787 ms | 11 / 10 / 92 |

B cuts long suspension intervals in both repeats; it does not eliminate
evictions, and PP loses **7.37%** by median. The whole-process union includes
startup and cannot be subtracted from PP wall time. Peak own mapped GTT goes
**426.15→15,646.90 MiB** against **16,002.50 MiB** total. This consumes almost
the entire GTT budget and is not a production backing choice.

A separate live B observation (`notifier-bpf/obs-natural-gtt-combined.D8mud2J3`)
starts before GEN and ends ~0.1 s before DONE. **580** residual USERPTR
callbacks still come from `kcompactd0`; no SVM callback in the attached span,
with zero observed loss. The **13** observed pauses total **35.478 ms**,
max **4.435 ms**. One USERPTR update returns `-EAGAIN`, before validate. This
contrasts with the registered arena and establishes that stable backing removes
the large invalidation targets in the observed phase, not KFD's process-wide
sensitivity. Allocation stack taps tie one recurring **585,728-byte** BO to
`hsa_executable_load_agent_code_object → LoadSegmentsV2 → RegionMemory::Allocate`
on first MMQ use. Runtime `VirtualGPU::ManagedBuffer::Create` stacks account
for 4 MiB allocations reached from stream/graph/lazy-copy setup. A smaller
CPU-only expert arena plus GTT stager and owners leaves these runtime BOs too;
its one timed arm yields **1,099.60 PP / 69.80 TG**, not a recovery.

Clock-joined same-ELF trace, first prompt embedding to first T1 embedding:
**28.413→29.765 s**, queue union **848.354→3.117 ms**, retries **30→0**,
recorded dispatches ≥50 ms **4→0**, max **343.526→36.964 ms**. Aggregate
dispatch p50/p95/p99 **0.077/1.014/5.182→0.056/0.980/1.658 ms** compare
*different* populations: **73,588→144,861** kernels. A has **71,404** copy
records (4.491 s duration sum); B has **131** such records and **71,530**
`__amd_rocclr_copyBuffer` shader dispatches (4.191 s duration sum). These are
not wall-time savings. B's `hipMemcpyHostToDevice` on HOST VMM is hitting CLR's
GPU buffer copy path, taking CUs from the compute stream.

The installed ROCm API supports `hipMemcpyDeviceToDeviceNoCU`; matching
[CLR source](https://github.com/ROCm/rocm-systems/blob/43fa692e/projects/clr/hipamd/src/hip_memory.cpp#L543-L693)
selects an SDMA preference for two known memory objects with this copy kind.
In a guarded leaf on the same GPU, two passes each of registered host, HOST
VMM ordinary H2D and HOST VMM NoCU copied a 1,600 KiB interior slice per upload
128 times, with stream event handoff and a GPU byte check after each upload.
All six runs pass parity. Ordinary HOST VMM emits **128 shader blits** and no
H2D copy records in each pass; NoCU yields **128 H2D records** and no upload
blits, same as registered host. SDMA copy median **63.92–64.04 µs**, versus
**60.04–60.28 µs** per ordinary HOST VMM blit. The chain wall timings scatter;
this proves transport choice and byte/order parity, not a leaf speedup.
Receipts: `engine-gttarena-*-combined-*`, `combined-dispatch.txt`, `nocu/leaf-*`.

## Selective SDMA on stable host memory

On the exact ROCm 10.2 CLR source, `hipMemcpyDeviceToDeviceNoCU` sets the
SDMA preference at submission. The private engine applies it only when the
upload source is a proven HOST VMM arena or stager slot, on the same stream
with the same slot-release events. Normal H2D and other copies are unchanged.

At c2560, a 16-slot GTT ring, CPU-only packed arena and GTT engine owners
use the same ELF in four 32K runs without BPF or ROCprof (low-overhead raw
allocation/queue taps retained, private Q8_0 demand). Only the copy kind
changes. All four generate the same 64 greedy IDs and native W2 **29/33**.

| Order | Copy | PP / TG, tok/s | Whole-process pause union / max, ms | Retries |
| --- | --- | ---: | ---: | ---: |
| A1 | HOST VMM blit | 1099.42 / 74.31 | 235.75 / 58.48 | 32 |
| B1 | NoCU | 1196.61 / 77.29 | 69.15 / 9.51 | 4 |
| B2 | NoCU | 1178.15 / 69.05 | 294.90 / 252.71 | 71 |
| A2 | HOST VMM blit | 1082.79 / 63.37 | 163.68 / 28.53 | 22 |

PP median **1091.11→1187.38 tok/s**, **+8.82%** against the **same backing
using CU blit**, not against the registered production baseline. Lowest
guard margin **3007.07 MiB**. The long pause in B2 rules out treating the
copy kind as an eviction fix. An initial run labeled `-trace` did not turn
on ROCprof; it is retained as a tapped fifth arm (**1094.07/54.08 PP/TG**),
not used as a trace or removed from the receipts.

With the separate whole-GTT arena + owner experiment, the first same-ELF
blit/NoCU pair measured **1114.44/83.17→1209.91/80.63 PP/TG**, same greedy
IDs/W2, while whole-process union and max got worse (**1137.49/262.76→
1921.62/1066.04 ms**). The next NoCU arm refused admission at **15,571.15
MiB** free GTT; required **15,600 MiB**, no engine started. Keep the failed
receipt and do not lower that threshold or treat one pair as repeatability.
Receipts `safety-engine-nocu-0-ring-*`, `safety-engine-nocu-1-combined-*`.

The matched ROCprof ring pair confirms actual execution: in the first
T4096 embed → first T1 embed bracket, exactly **67,304** stream-3 expert
uploads move from `__amd_rocclr_copyBuffer` to H2D records. Copy service is
**5.392→4.243 s** for those uploads (another 345 blits,
0.016 s, are unchanged and excluded).
Bracket **30.437→28.720 s** while raw queue union **36.009→210.506 ms** and
max **4.204→20.633 ms** increase. There is no ≥50 ms dispatch in either
trace. Compare like grids: QSA chunk p50/p95/p99 **0.367/0.370/0.430→
0.367/0.370/0.428 ms**, GDN norm **0.535/0.550/0.602→0.537/0.568/0.601 ms**.
Do not compare pooled p99 with ~67K upload shaders removed from its mix.

Against registered backing on the same ELF, lower PP noise does not make
this a product replacement. These natural 32K runs use c2560 (2,881
resident slots at decode), KV demand backing, raw taps and greedy decode.
The PP loan differs: **1,377 slots** for registered, **1,054** for the CPU
arena/GTT ring. It is not a matched PP-residency comparison:

| Order | Backing | PP / TG, tok/s | Whole-process pause union / max, ms | Retries |
| --- | --- | ---: | ---: | ---: |
| A1 | Registered | 1198.95 / 85.24 | 5300.53 / 3714.97 | 59 |
| B1 | CPU arena, GTT SDMA ring and GTT owners | 1191.47 / 72.76 | 265.62 / 99.90 | 45 |
| C | Same ring, original owners | 1194.63 / 76.10 | 477.51 / 170.77 | 26 |
| B2 | CPU arena, GTT SDMA ring and GTT owners | 1196.09 / 73.22 | 111.84 / 19.27 | 0 |
| A2 | Registered | 1108.59 / 80.55 | 5774.76 / 1302.39 | 128 |

B PP median **+3.47%** with one paired loss; TG **−11.95%**, two losses.
All five have the same greedy IDs and native W2 **29/33**, 17,090 cache hits
and 474 adaptive swaps. With the ring, the CLI adaptive tier takes **2.435–
2.535 ms/round** of host-side time against **0.061–0.082 ms** for the
registered controls; it now submits pageable source blobs. CPU expert
work is also slower in the sampled first pair (**5.360→6.780 ms/round**).
These counters are not additive latency. Long pause suppression repeats at
whole-process scope but does not compensate for the TG regression. No
production dispatch or rollout.
Receipts `nocu-ring-dispatch.txt`, `safety-engine-nocu-0-standard-32-*`,
`safety-engine-nocu-0-ring-sdma*32-*` and `*ring-*-r2-trace`.

## Long-term anonymous pin isolates compaction without a GTT arena

On the same GPU, fault two guard-separated anonymous 4 MiB ranges in
alternating page order, pin only one with `IORING_REGISTER_BUFFERS`
(`FOLL_LONGTERM`), then register both identically with HIP. In each guarded
15 s natural-compaction window, alternate the interior copies and verify all
bytes and destination canaries. Reverse which lane gets the fixed-buffer pin.
No CPU discard, induced compaction or global setting change in either arm.

| Fixed buffer lane | `kcompactd0` SVM migration CLEAR in pinned range | Same in control | Copy pairs | Max whole pair |
| --- | ---: | ---: | ---: | ---: |
| A | 0 | 104 | 60 | 7.114 ms |
| B | 0 | 106 | 60 | 6.597 ms |

BPF covers both windows with zero observed loss or stack failures. Both runs
pass byte parity; `VmPin` **0→4,096→0 KiB** and fdinfo confirm actual fixed
buffer pin/unpin. The first run sees **883 USERPTR** and **36 SVM** migration
callbacks outside the two probe ranges: the pin only removes one class of
migration target, not process-wide susceptibility. This validates anonymous
backing only. File-rmap USERPTR, 14.45 GiB-scale behavior and PP/TG effects
are separate tests. The normal worker hard memlock limit is **8 MiB**;
scaling requires a separate bounded per-worker limit and host RAM admission,
not global policy. Receipts `pin-probe/obs-pin-A.3M8Dngs8/` and
`pin-probe/obs-pin-B.iVyCezs4/`.

### Full in-place 14.45 GiB arena, guarded natural ABBA

One private gfx1031 ELF, c2560/T4096 with 200K VA and demand KV, unchanged
2,881 resident and 1,377 loaned experts. The control is the original
registered anonymous arena; the pin arm allocates base pages, loads once,
then long-term pins and HIP-registers the same bytes. This also changes the
registration ordering from the original sliced/overlapped load, not a pure
single-API comparison. The unprivileged transient worker had a 16 GiB
memlock limit and no swap; no host-wide change. Both pin runs measured
**15,520,628,736 B** of `VmPin` in 15 ranges; neither duplicated the arena nor
moved it to GTT.

| Order | Backing | PP / TG, tok/s | Whole-process pause union / max, ms | SVM / USERPTR / retries | Min available RAM, MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Registered | 1093.15 / 67.81 | 6232.67 / 1662.28 | 17 / 9 / 83 | 5879 |
| B1 | Long-term pin | 1159.58 / 84.25 | 2900.40 / 702.73 | 27 / 35 / 286 | 7478 |
| B2 | Long-term pin | 1155.22 / 82.38 | 1306.77 / 810.09 | 34 / 11 / 213 | 4873 |
| A2 | Registered | 1063.54 / 83.08 | 9796.00 / 5877.46 | 8 / 14 / 114 | 7383 |

PP median **1078.35→1157.40**, **+7.33%**; both adjacent comparisons win.
The original faster TG was **83.08**, against **84.25/82.38** with pin.
All 64 greedy IDs and native W2 **29/33** match. Lowest guard free VRAM
**2922.11 MiB**; the minimum pin-arm `MemAvailable` is **4873 MiB** under a
4 GiB stop and 20 GiB admission. Whole-process union and max fall in both
pairs, but retry and SVM counts rise. This is a material mitigation at this
placement, not proof of process-wide elimination or PP-scoped dispatch
quantiles. No BPF or ROCprof in these arms; no direct attribution of the
remaining events by allocation, no 64K/state or physical-200K claim.
Receipts `pin-series/`, `safety-engine-pinarena-{0-1,1-1,1-2,0-2}/`;
ELF `46f565224e313178b11b787cc5d854304d9b23eceff25826798ebc8f1d9f6d4f`.

### Isolating pin from deferred registration

A second same-ELF series defers HIP registration until after loading in
**both** arms. Only B pins the already-loaded anonymous backing with
`IORING_REGISTER_BUFFERS`; both use the same arena, host RAM admission and
HIP registration. Unprofiled natural greedy 32K, same c2560/200K VA demand
placement, raw KFD/allocator taps:

| Order | PP / TG, tok/s | Whole-process pause union / max, ms | SVM / USERPTR / retries | Min available RAM, MiB |
| --- | ---: | ---: | ---: | ---: |
| A1 | 1139.82 / 82.56 | 2670.09 / 961.81 | 9 / 37 / 116 | 8186 |
| B1 | 1208.18 / 83.71 | 1458.95 / 595.45 | 6 / 11 / 107 | 7830 |
| B2 | 1205.85 / 80.60 | 1843.32 / 1063.72 | 3 / 62 / 383 | 7512 |
| A2 | 1206.99 / 78.83 | 492.08 / 236.22 | 5 / 10 / 49 | 7443 |

All arms pass the guard (minimum **2819.70 MiB**), emit the same 64 IDs and
accept **29/33** drafts. PP median **1173.41→1207.02 (+2.86%)**. One paired
win and one loss; the fastest control matches both pin arms. Worst pauses
improve in one pair and worsen in the other. The earlier **+7.33%** is not
reproduced as a pin-only effect.

The independent clock-joined trace pair keeps the same **73,588** PP
kernels. First T4096 embedding to first T1 embedding: **28.998→28.393 s**,
pause union **1338.197→761.625 ms**, max **621.972→195.949 ms**, retries
**55→99**. No SVM start with pin inside that PP bracket (**7→0**); USERPTR
starts **8→39**, disjoint pause intervals **6→39**. Dispatch p50/p95/p99
**0.077641/1.018329/5.185527→0.077400/1.016570/5.214689 ms**. Max dispatch
**623.193→197.006 ms**, still **four** dispatches ≥50 ms in either arm.
For the same full QSA shape, p50/p95/p99
**0.366204/0.370604/0.416684→0.366364/0.372204/0.412524 ms**; max
**1.479→26.124 ms**. Pin removes the large SVM source in the sampled phase
but redistributes remaining USERPTR stalls; it is not a robust engine fix.
No range/issuer attribution from this trace pair (BPF off).
Receipts `piniso-dispatch.txt`, `pin-deferred/*.ram.jsonl`,
`safety-engine-piniso-{0-1,1-1,1-2,0-2,0-trace,1-trace}/`.
Private ELF `c926763421993b0bd319636e4b02f5f12c2933ea470c07abf985622df591c5bf`.

The 64K deferred control without pin passes STOP, rewind and SAVE/RESTORE;
canonical digests `52eac15d` and `245d4b4c`, 65,515 reused + one fresh, same
64 IDs. `MemAvailable` reached **4199 MiB** against the 4096 MiB stop. The
paired pin-intended process failed **before READY and before arena
registration/pinning**: amdgpu reports a gfxhub read page fault for that
worker (`0x7fda8ed17000`, PID 874518), the harness sees EOF and the guard
marks the run unsafe. No allocation join there to identify the BO; no
inference that pin caused it, and no pin state qualification. Keep both
`piniso-state64-{0,1}/` and do not retry an unchanged faulting arm. A later
independent run had to pass the guard's health probe before GPU work.

## Exact HC norm → D4, independent of backing

Same-ELF guarded leaf uses original GGUF HC weights and deterministic
residuals. It omits the intermediate FP16 write/reload while keeping software
FP16 rounding, RMS reduction, FP32 `xn` and D4 scale/layout. All active
`xn`, D4, both HC Q8_0 products, inactive bytes and bookends match at
T4096, T4073 and the edge fixture. ABBA/BAAB norm+quant medians are
**1.924→1.144 ms** at T4096 and **1.906→1.110 ms** at T4073; including both
products **3.369→2.549 ms** and **3.354→2.534 ms**. Across 640 pairs the T4096
estimate is **0.499 s**, not an E2E measurement.

On the five-candidate stack at c2560 Q8_0 demand, forced 32K off/on matches
all residual, route and target-logit bytes (`a5ad34ec`, `41227052`,
`54e45851`) and W2 **29/33** (PP **1257.03/1339.48**, no speed claim from
forced arms). The natural same-ELF 32K ABBA without raw taps or ROCprof:

| Order | Norm → D4 | PP / TG, tok/s |
| --- | --- | ---: |
| A1 | Off | 1316.82 / 84.07 |
| B1 | On | 1349.96 / 84.95 |
| B2 | On | 1352.21 / 81.04 |
| A2 | Off | 1116.91 / 84.69 |

Each generated the same 64 greedy IDs and W2; lowest free VRAM **2826.44
MiB**. There are two paired wins, but the **2.52%** gain over the faster
control better reflects the equal-shape leaf bound than the **11.03%**
median difference with a slow control. No production dispatch; holdout,
full physical KV and persistent state qualification remain separate.
Receipts `hc-norm-d4/guard-T{4096,4073,edges}-01/`, `safety-engine-hcd4-*`.

### Held-out 64K and two narrower leaves

HC norm → D4 off/on/on/off at **65,515** IDs: natural PP **1286.75 /
1250.94 / 1310.18 / 1261.50**, TG **85.23 / 87.63 / 85.03 / 86.22**.
One adjacent PP loss and one win; median +0.51%, not a stable held-out
speedup. Same 64 IDs (`47647e0dd670`) and W2 **30/32** in all arms, min
free VRAM **2452.05 MiB**. Separate same-ELF 64K STOP, continuation, SAVE
and new RESTORE match the committed state digests before (`52eac15d`) and
after (`245d4b4c`) W2, 65,515 reused + one fresh, 64 IDs and W2 **30/32**.
Guard minima **2392.99/2370.41 MiB** for the state pair. This validates
KV/GDN/NextN state in demand mode, not physical 200K on this ELF.
Receipts `safety-engine-hcd4-*-64k-*`, `hcd4-state64-{0,1}/`.

- **Exact HC Q8_0 inject:** On RDNA2 dense N4/K8192, avoid the padded
  N128 MMQ tile for four real rows. Keep original D4 with either producer,
  ordered per-K-block signed integer dot, scale multiply, and FP32 FMA.
  T4096/T4073 and extreme tagged Q8/D4 edges match all outputs, guards and
  inactive rows. T4096 inject **0.564→0.143 ms**, down+inject **1.527→1.105
  ms**; T4073 **0.564→0.141** and **1.529→1.105 ms**. About **0.270 s** at
  640 matching calls before engine timing. `hc-q8-narrow/guard-{4096,4073,edges}-01`.
- **QSA staged-score / local V partials:** No global `part_acc` in the
  timed candidate; keep original stripe order, FP32 rounding, masking, and
  math. Full 32K/64K operand tiles and both corner fixtures match all
  **4,361,216** partial/scratch and **131,072** merged words. Guarded late
  representative direct-Q/V2 + traced merge vs grouped V both-pass
  medians **331.74→313.23 / 332.99→313.59 µs**. Existing merge-V2 is faster
  still (**308.93/309.63 µs**) and also exact. The new dataflow fails the
  **36.53 µs** admission; no engine merge of it. Consider the existing
  merge-V2 separately. `qsa-dataflow/guard-{32k,64k}-{full,corners}/`.

### Narrow inject and existing QSA merge in the engine

On the exact HC norm → D4 producer and five-candidate stack, compare narrow
N4 Q8_0 and the existing QSA merge-V2 together, then separately. Same private
ELF `c9884a40`, c2560/Q8_0 demand, natural 32K ABBA without raw taps or ROCprof:

| Order | Narrow / merge-V2 | PP / TG, tok/s |
| --- | --- | ---: |
| A1 | Off / off | 1304.20 / 81.16 |
| B1 | On / on | 1322.40 / 82.94 |
| B2 | On / on | 1282.27 / 79.67 |
| A2 | Off / off | 1270.73 / 83.05 |
| Single | On / off | 1229.31 / 80.31 |
| Single | Off / on | 1267.40 / 84.74 |

All six exact greedy IDs and W2 **29/33**; lowest free VRAM **2706.60 MiB**.
Both-on forced residual/routes/target match both-off byte-for-byte, including
the established `a5ad34ec`, `41227052`, `54e45851` references. Adjacent ABBA
wins are **1.40% / 0.91%**; neither single beats both controls and they are
not repeated controls. No physical-200K or held-out performance claim for
these switches. `safety-engine-hcnarrow-*`.

Offline join of the all-stack profile and route tape matches **4,989** groups.
Only **6.195 s** of the stock/permuted MMQ spans are routed, with **1.081 s**
overlapping KFD; **3.878 s** of stock MMQ is non-routed. Of the issued columns
that enter the K-loop, **78.5%** are useful; another **16.014M** empty CTAs
return before K, so they are not padded dot work. A same-K terminal-tile
narrowing model projects **0.511–0.518 s** before extra costs, plus only
**0.051–0.064 s** in a separate empty-CTA model. No GPU measurement or
compiled FMA proof. `expert-shape-next/` has per-format counts, fits and the
host admission test; no new routed kernel on this evidence.

### Adaptive refill on the bounded NoCU ring

Hold the c2560 CPU-only arena, PP GTT ring/owners and Q8_0 demand fixed.
The on arms stage just the selected decode swaps in **32 × 1,703,936 B**
of independent HOST VMM slices, then submit NoCU copies on the existing
adaptive stream and keep its publication fence. Same ELF `63ebd837`, raw
queue/alloc taps but no BPF or ROCprof. ABBA PP **1197.78 / 1190.39 /
1189.81 / 1192.41**, TG **69.40 / 60.93 / 69.54 / 77.42**. All **474** swaps,
64 greedy IDs and W2 **29/33** match. The host part of adaptive refill grows
from **2.326/2.362** to **3.517/3.573 ms/round**, not smaller; this stages
on the critical host path. Whole-run marker union **802/73→422/163 ms** in
adjacent pairs, not a repeatable reduction, and the copy engine in these
arms is not separately profiled. Minimum free VRAM **2712.54 MiB**. Do not
promote this repair for the TG loss. `safety-engine-nocu-0-ring-sdma-adapt*-*`.

### Physical capacity with separate draft placement

The headroom lead is independent of compaction and compute. A private ELF
`4c9e08d1` keeps the full 200K trunk/draft Q8_0 KV allocation, exact draft
weights and the same trunk settings, with only `blk.40`'s original **432 MiB**
of routed weights placed in read-only HOST VMM. One arm lets the same kernel
read the mapped weights; the other requests NoCU to eight device slots
(**13.5 MiB**) on the original proposal stream. NoCU is not a measured copy
engine in this series. At **c1792**, adaptation frozen, T4096, 32,745 fresh IDs:

| Order | Draft weights | PP / TG, tok/s | 33 proposal times, total ms | Min. free VRAM, MiB |
| --- | --- | ---: | ---: | ---: |
| A1 | Resident | 1156.24 / 71.42 | 38.765 | 2144.18 |
| B1 | GTT with device slots | 1190.33 / 73.71 | 56.177 | 2560.72 |
| C1 | GTT direct | 1121.10 / 74.14 | 54.628 | 2619.83 |
| A2 | Resident | 1086.80 / 59.62 | 38.933 | 2189.02 |

All four emitted identical 64 greedy IDs and native W2 **29/33**. Each
kept **2,010** trunk experts at decode; PP counters match **76,776** staged
uploads / **4,672** resident. The draft proposal cost increases by roughly
**0.48–0.53 ms/proposal** vs resident. PP and TG vary even across the two
resident controls; no speed claim. This tests physical KV provision, not
near-cap use. Idle was **10,546–10,548 MiB**, so even recovering 432 MiB
leaves a ~290 MiB gap to the earlier c2560 rollout's **11,270.95 MiB**
prelaunch sample, before allowing for normal headroom variation. The current
HC profile passed from **11,350.84 MiB**; other receipts tripped the guard
from higher prelaunch readings. This is not a substitute for sustained
production headroom. `nextn-footprint/c1792-*-32k-*`.

64K persistent state also passes with resident vs direct draft weights, same
ELF/c1792/physical KV. STOP then SAVE before draft window gives the same
`52eac15d` canonical digest; continuation and RESTORE each reuse **65,515**
+ one fresh, emit the same 64 IDs with W2 **30/33**, and give `bdc00a50`
after the continuation in both arms. Decode placement is still c1792, so the
W2 offers and after-state claim are for these arms, not c2560. Guard minima
**2138.53 / 2569.68 MiB**. `nextn-footprint/c1792-state64-r2-{0,1}`; retain
the earlier harness-path failure (`c1792-state64-0`, no 64K tape read).

Near-cap **resident draft** CLI control: c1792, 200,000 cells physically
provisioned, 198,000-ID tape (`172d601a`), **197,999** fresh IDs / 49 chunks,
**1,109.04 PP / 61.91 TG**, 64 greedy IDs, W2 **31/32**. The prefill ran
with **1,367** lent slots, **470,253** staged (all DMA) and **28,826**
resident expert visits; 2,010 decode slots. The HIP health probe passed,
no guard stop, and minimum **2,189.14 MiB** free. This verifies using
near-full physical KV with native W2 at c1792, not production placement
or a performance comparison. `nextn-footprint/c1792-resident-198k-1/`.

A separate same-ELF diagnostic (`873fa8ca`) adds two independent draft-only
moves: the four full-size Q8_0 NextN K/V planes (**217,600,000 B**), not the
state metadata, and the original requantized Q5_K draft head (**92,663,296 B**),
not the **515.31 MiB** target head. Both use stable HOST VMM. Along with the
432 MiB direct expert planes, nominal payload moved off VRAM is **727.89 MiB**.
The 32K c1792 controls use identical 200K physical allocation and 2,010
trunk slots, with adaptation frozen. They all emit the same 64 greedy IDs and
W2 **29/33**.

| Order | Draft placement change | PP / TG, tok/s | 33 proposal times, total ms | Min. free VRAM, MiB |
| --- | --- | ---: | ---: | ---: |
| A | None | 1192.06 / 74.49 | 38.712 | 2190.46 |
| B | K/V only | 1193.50 / 74.91 | 42.519 | 2397.70 |
| C | Head only | 1084.54 / 64.87 | 153.476 | 2234.61 |
| D | Direct experts, K/V and head | 1187.80 / 64.06 | 172.660 | 2918.83 |

Moving the draft head adds **3.48 ms/proposal** in this screen; moving only
K/V adds **0.12 ms/proposal**. These samples are not a timed ABBA. The triple
move recovers **728.37 MiB** at the sampled minimum, but c2560 would have
only a few MiB of nominal startup headroom against the earlier 11,270.95 MiB
prelaunch reference at the observed 10,547–10,548 MiB idle. Do not treat
this as sustained headroom, unchanged draft placement, or a candidate for
rollout. The test fetches the same GGUF data and does not change KV format.
Receipts `nextn-kv-host/c1792-{control,kv,head,all}-32k-1/`.

The resident and triple arms also pass the same-ELF 64K STOP/rewind and
SAVE/RESTORE witness. All seven canonical state images match, including
`52eac15d` at the window boundary and `bdc00a50` after the continuation and
post-RESTORE window. Both replay paths reuse **65,515** + one fresh, emit
identical 64 greedy IDs and accept **30/33** drafts. Guard minima **2137.74 /
2868.13 MiB** and HIP health passes. `nextn-kv-host/c1792-state64-{0,1}/`.

### Near-cap draft K/V control

Same ELF, c1792, resident vs only draft K/V in GTT: both process the same
197,999 fresh IDs in 49 pieces with all 200,000 cells physically backed,
2,010 decode slots, 470,253 staged visits (all DMA), and 28,826 resident
visits. All 64 greedy IDs and W2 31/32 match. Minimum free VRAM rises from
2,181.79 to 2,390.60 MiB. PP/TG are **1,130.34/63.13 → 1,143.15/56.83 tok/s**; total time for 32 native proposals changes 41.616→45.534 ms
(+0.122 ms/proposal, not enough to explain the TG gap). One pair is not
proof of a repeatable regression or a throughput benefit. Do not count the
move as production headroom. Receipts `nextn-kv-host/c1792-{control,kv}-198k-1/`.

### Isolating overlapping DMA and queue ownership

On the exact pinned T4096 Q5_K QKV and SSM-out leaves, preallocated HOST
VMM NoCU uploads of 1,703,936 B overlap on a separate stream. Across six
condition orders and 72 unprofiled epochs per condition/shape, full FP32
outputs, DS4 and canaries match. Paired median unprofiled changes at sparse
/ saturated copy duty are **+0.27% / +1.36%** (QKV) and **−0.05% / +0.85%**
(SSM-out). The separate ROCprof run sees **18.32% / 18.52%** sparse duty,
fully hidden in each of 24 epochs, with product service **+0.22% / +0.11%**.
At **82.54% / 84.38%** duty product service is **+0.96% / +0.66%**, with median
copy trains ending **4.94 / 2.70 ms** after the product. Hidden DMA does not
cause a large service cost for these products at the tested dose; this is
not a bound for other shapes. Keep `dma-contention/{hip-01,rocprof-02}/`
and `rocprof-01/`, where interleaved stderr corrupted one timing line.

In a two-process probe, the receiver exports 4 MiB VRAM via HIP legacy IPC.
The uploader writes an interior 1,703,936-byte payload from registered
memory. Both processes keep a separate unused 4 MiB USERPTR mapping;
discard it in neither, in the receiver, or in the uploader. The receiver's
six compute dispatches read neither that mapping nor the copy destination.
All payloads, compute images and bookends match over six orders, 48
unprofiled rounds per condition.

| Invalidation owner | HIP train p50/p95/p99, ms | KFD starts/retries, receiver : uploader |
| --- | ---: | ---: |
| None | 14.322 / 14.343 / 14.351 | 0/0 : 0/0 |
| Receiver | 31.623 / 33.061 / 35.169 | 282/9 : 0/0 |
| Uploader | 15.064 / 15.350 / 15.391 | 0/0 : 301/8 |

Receiver discard overlaps the train by median 16.829 ms. The separate
profiled run confirms 144 async SDMA H2Ds (one per round) and no uploader
shader. Two profiled uploader-discard rounds also see receiver-side KFD
pauses; the raw records cannot identify the invalidator of those pauses.
Remote submit-to-first-SDMA wait grows **0.071→2.560 ms** by median
(2.342 ms overlaps the uploader queue pause), while median copy service
is **0.068/0.067 ms**. The host acknowledgment includes the discard loop,
so its ~19 ms is not DMA service. This separates independent work from a
remote eviction in the unprofiled probe, not the consumer of a delayed
expert upload. Do not promote an upload sidecar. Receipts and join
`ipc-sdma/{lane-01,lane-trace-01,analyze.py}`.

### Physically backed mixed-address leaf

Guarded gfx1031, ROCm 10.2: reserve one 16 MiB HIP VA; map 8 MiB DEVICE
and 8 MiB HOST backing adjacently (both granularities 4 KiB). Whole-span
memset, H2D, D2H and D2D in both directions succeed without split copies;
a single kernel mutating both halves yields exact bytes before and after
D2D round-trip. No guard stop, HIP health passes. `kv-physical-split/leaf-01/`.
This supports a bounded physical-capacity experiment, not a claim about
200K attention traffic, snapshots at model scale, or production placement.

### Mixed placement at c2560, including near capacity

Stock compute, private ELF `0bd956bb`, Q8_0 and T4096. Each of the ten
trunk QSA layers has a single stable address layout across 105,000 DEVICE
cells and 95,000 HOST VMM cells, allocated before the request. The four
planes together use **1,089.53 MiB DEVICE + 985.70 MiB HOST** across the ten
layers. The full NextN state, draft head and 2,881 resident expert slots
stay in VRAM. Both runs lend the same 1,377 expert slots as the stock
c2560 path. No reduction in physical capacity or change to KV rows/format.

| Fresh IDs | PP / TG, tok/s | Greedy output / W2 | Min. free VRAM, MiB |
| ---: | ---: | --- | ---: |
| 32,745 | 1,068.04 / 82.31 | 64 IDs (`3b510df9`), 29/33 | 2,249.39 |
| 197,999 | 830.85 / 66.83 | 51 IDs ending in EOS (`eea147af`), 23/27 | 2,392.97 |

HIP health passed both times, no fresh guard warnings or stops. At 198K at
least 92,999 positions went through the HOST suffix. That arm took 238.31 s
for PP, with W2 window p50/p90 24.90/29.75 ms. The earlier **1,109.04 PP**
full-backed run is c1792 with a different decode expert placement; the
historical c2560 HTTP result also has a different tape. Neither is a matched
timing control. This shows one c2560 198K use of physical DEVICE+HOST
capacity, not exact c2560 near-cap parity, sustained TG, or a rollout.
Do not treat the apparent PP gap as a measured KV-only penalty. Retain the
slow arm and test paid HOST traffic separately. `clean-qualification/c2560-split-{32,198}-01/`.

## Clean compute consolidation on physical 200K

Private ROCm 10.2/LLVM 24 HIP `gfx1031/q4_lite` ELF `eb11a2024`, no
experimental memory backing, trace preload or ROCprof in timing. On c1792
(2,010 decode slots) the six orders below all read the same 32,745 fresh IDs
in eight T4096 pieces, stream 76,776 experts by DMA and read 4,672 resident
ones, none computed by the CPU in prefill. Keep adaptation frozen and native
W2. A is stock HC norm, N is wide Q5_K DS4 + HC up→mix + Q8 paired attention
+ dense Q6_K + grouped IQ3_S signs, with exact HC norm→D4. C also includes
narrow HC inject and QSA merge-V2 during prefill. This tests the combination,
not additive gains from the extra two kernels.

| Order | PP tok/s | TG tok/s | Minimum free VRAM MiB |
| --- | ---: | ---: | ---: |
| A | 1,143.42 | 67.17 | 2,499.46 |
| N | 1,166.78 | 36.68 | 2,465.01 |
| C | 1,271.01 | 53.65 | 2,484.43 |
| C | 1,375.27 | 69.61 | 2,481.77 |
| N | 1,196.23 | 72.00 | 2,495.56 |
| A | 1,111.06 | 63.97 | 2,530.01 |

All 64 greedy IDs and native W2 **29/33** match. A/N/C PP medians are
**1,127.24 / 1,181.51 / 1,323.14**, C **+17.38%** against matched A. The
1,271.01 C arm is real; decode medians **65.57 / 54.34 / 61.63** do not
qualify TG non-regression. At 1,323.14 PP the same prompt needs another
**2.918 s** less wall time for 1,500 PP or **8.375 s** for 2,000 PP. This is
not a production c2560 baseline; c1792 changes where decode experts run.
Retain adaptation, 64K, state, forced-logit and service tests as separate
qualification gates. `clean-qualification/c1792-32-pack-1/`.

### Held-out 64K and teacher-forced parity at c1792

The same clean ELF, the same physical capacity and A/C/C/A order. These
65,515-ID runs all use 16 chunks, 153,552 DMA and 9,371 resident expert
visits, no CPU experts in PP. All 64 greedy IDs (`8bcf87eb`) and W2 30/33
match. HIP health passed; no new guard warnings. Minimum free VRAM was
2,433.63 MiB or more.

| Order | PP tok/s | TG tok/s |
| --- | ---: | ---: |
| A | 1,157.42 | 73.21 |
| C | 1,368.42 | 72.42 |
| C | 1,310.09 | 69.64 |
| A | 1,192.99 | 71.33 |

Wall PP median **1,175.21 → 1,339.26** (+13.96%); TG median **72.27 →
71.03** (−1.72%). Two arms each are not enough to distinguish a small
TG change from noise; do not promote by comparing the highest TG only.

Separate A/C teacher-forced arms were byte-identical across the whole
route, sampled residual, and 64×248,322 FP32 target-logit files at both
32K and 64K. Respectively: routes **94,305,600 / 188,683,200 B**,
residuals **16,781,312 / 33,562,624 B**, logits **63,570,432 B** per
arm at either context. Emitted IDs and W2 agree at 32K (29/33) and
64K (30/32). Keep the 64K forced arm at **38.35 TG** vs **72.72** for
its control: it is not an untraced decode result. These are matches within
c1792, not parity with the c2560 target verifier. Receipts:
`clean-qualification/c1792-{64-ac,32-forced,64-forced}-01/`.

### Clean bundle at c2560 with a fixed, physically backed HOST suffix

Private combined ELF `b2971368`: stock A and all-eight C share the same
2,881 decode slots, 1,377 lent slots, physical 105K VRAM / 95K HOST trunk
and unchanged resident NextN. Both prompts and continuations stay below the
105K boundary. Adaptation is frozen; these are untraced compute comparisons,
not qualification of HOST attention reads or the production placement policy.

| Order | 32K PP | 32K TG | 64K PP | 64K TG |
| --- | ---: | ---: | ---: | ---: |
| A | 1,072.13 | 80.66 | 1,167.81 | 86.31 |
| C | 1,254.71 | 84.36 | 1,204.05 | 83.23 |
| C | 1,370.21 | 82.79 | 1,367.64 | 83.20 |
| A | 1,104.17 | 81.37 | 1,197.15 | 85.41 |

32K median **1,088.15 → 1,312.46 PP**, **81.02 → 83.58 TG**;
64K **1,182.48 → 1,285.85 PP**, **85.86 → 83.22 TG**. Both slower C
arms are retained. The 64K decode difference (−3.08%) has the same sign
in both pairs; this series does not clear the no-regression gate. Both 64K
arms per mode have the same expert hit count (16,636/21,120), and the CLI
reports target CPU expert pool **5.33–5.51 → 5.88–5.93 ms/round** and
ring wait **11.40–11.77 → 11.68–11.80 ms/round**. The counters and equal
proposal counts do not identify a change to the verifier arithmetic or
establish causality for the shorter TG measurement. Within
each length, all 64 greedy IDs and native W2 match (32K `3b510df9`,
29/33; 64K `74bc5c9c`, 30/32). PP route placement counts agree: DMA/resident
69,888/11,226 and 139,776/22,509 respectively. All eight guards passed,
with at least 2,148.61 MiB free. Receipts:
`clean-qualification/c2560-split-{32,64}-ac-01/`.
Separate untraced 64K teacher-forced A/C replay at the same frozen
placement matches route and residual files and all 64 verifier logit rows
byte-for-byte. The earlier full-VRAM production capture has identical
routes, residuals and the first two logit rows, but uses adaptive expert
swaps (388 on that tape). Its later logit rows differ; it is not an oracle
for the frozen runs. Match adaptation as well as cache size when comparing
with production. `clean-qualification/c2560-split-64-forced-01/`.
The separate 64K worker witness checks STOP before verification, rollback
without advancing a cell, STOP after 8,192 of 12,288 fresh cells and exact
retry, and committed SAVE before/after 64 generated IDs. A and C match the
canonical trunk K/V, GDN/PLE and NextN state. A's cold SAVE restores in C
and both continuations reuse 65,515 cells with one new input ID, identical
outputs and identical canonical post-window state.
`clean-qualification/c2560-split-64-state-01/`.

The **adaptive** 64K teacher-forced A/C replay at the same fixed-split
placement matches all route, residual and target-logit bytes. The earlier
adaptive **full-VRAM** stock capture also matches these exact files (all
64 rows) once swaps are enabled on both sides. This is expected for a tape
whose referenced K/V are below the split; it does not qualify near-cap
HOST reads. `clean-qualification/c2560-split-64-adapt-forced-01/`.

The untraced adaptive C/A/A/C replay extends greedy generation to 256 IDs:

| Arm | PP tok/s | TG tok/s | CPU verifier pool ms/round |
| --- | ---: | ---: | ---: |
| C | 1,366.00 | 90.57 | 4.377 |
| A | 793.57 | 93.08 | 3.727 |
| A | 1,071.88 | 91.95 | 4.008 |
| C | 1,372.78 | 89.69 | 4.419 |

C median **1,369.39 PP** vs A **932.73 PP**; keep the slow stock arm, so do
not treat the relative difference as a kernel-speed estimate. All 256 IDs
match (`7b569f87`, little-endian i32), W2 accepts 115/139 over 141 rounds,
and all arms have 1,241 adaptive swaps and 77,418/89,600 hits. The bundle
still loses **2.58% TG** (92.52 → 90.13 tok/s) with the longer generation
and both pairs have the same sign. Ring time stays in 11.70–11.85 ms/round;
the measured CPU-pool difference is larger and worth isolating, but these
counters alone do not identify a causal component. All guards pass; min
free 2,047.85 MiB. `clean-qualification/c2560-split-64-adapt-long-01/`.

The single-opt-in ROCm 10.2 gfx1031 ELF (`629eff27…`) was separately tested
at all-VRAM c1792 on the 32K teacher-forced tape. The A and C files are
byte-identical and C also matches the original eight-path C files. The
single pair is **1,191.28 → 1,362.63 PP**, with a slow forced A decode
(**32.91 → 67.97 TG**); do not use that pair to claim a TG gain. The
narrow HC consumer is compiled out with unqualified FP contraction flags;
the verified gfx1031 ISA is unchanged in the normal build. Receipt:
`clean-qualification/prod-exact-c1792-forced-32-01/`.

An offline size screen separated Q8_0 codes and scale halves in the ten
committed trunk K/V planes of the 64K SAVE (30 samples of 16 KiB per
component). Code entropy is **7.60/7.56 bits per byte**. At 200K the
observed zstd level 1 ratios imply only **108.33 MiB** total savings;
LZ4 expands these samples. This is a sample estimate before metadata or
decode/read cost, not a physical guarantee. It cannot cover the observed
several-hundred-MiB gap even before those costs.
`clean-qualification/kv-lossless-64k.txt`.

### Failure-atomic demand backing, separate from the compute bundle

The private allocator in `kv-atomic` (`0c8ce5f1`) stages the new trunk and
NextN VRAM BOs together, then maps and zeros them before publication. A
clean refusal preserves the old committed prefix and addresses. A failed
unmap or uncertain device fence poisons the owner. CPU fault injection
passes 177 failure ordinals plus an undrained stream; CTest and ASan/UBSan
pass, and ROCm 10.2 gfx1031 `strata` links. This is not a GPU OOM, engine
RESTORE lifecycle or hard-200K claim. `KV_ATOMIC_HANDOFF.md` lists callers
and distinguishes per-frontier admission from physical reservation.

Private engine integration `5c063f61` pairs the trunk and NextN ranges before
`READY`, provisions a 256-cell cold prefix, preflights `GEN` including verify
slack, and admits the validated `RESTORE` prefix before writing it. A clean
allocation failure refuses the request; an uncertain rollback ends the
worker. The lab mode has no trim, parking, vision, or expert cache handoff.
Both normal and fault-enabled ROCm 10.2 gfx1031 executables linked. CTest
and the real-worker CPU CLI checks (**16 normal, 21 fault-enabled**) passed
without opening the model. The lab's `READY 200000` is only an addressable
limit. A fault-only hook refuses a chosen create ordinal rather than
provoking real GPU OOM; the guarded device witnesses below exercise that seam
and the map/access seams.

First guarded hardware receipts at c1792: stock worker, private demand with
synthetic create refusal in `GEN`, and private demand with synthetic create
refusal in `RESTORE`. Cold backing is **88 MiB** through the 1,047-cell
committed prefix. The refusals at create #2 preserve its canonical SAVE digest;
repeating the request admits **176 MiB** for the paired trunk/NextN pools.
The direct 9,024-cell retry or cold disk RESTORE, and subsequent continuation,
match stock committed SAVE and generated IDs. No guard stop. These faults are
injected before the selected allocation call, not real GPU OOM.
`clean-qualification/c1792-demand-{ctrl,gen,restore}-01/`.

The later gfx1031 fault build (`8bfa449d`) refuses `GEN` at map #42 and
`RESTORE` at set-access #41, after real mappings in **11** owned ranges
including NextN. Each transaction creates **44** handles and maps **41**;
**41 / 40** get access, respectively. Both rollback paths unmap all **41**
and release all **44**. The preserved 1,047-cell canonical SAVE matches
stock after refusal; the 9,024-cell retry or restore and warm append match
stock IDs and committed state. Both guards pass. These are synthetic errors
before the selected map/access call, not driver-failure or actual OOM tests.
`clean-qualification/c1792-demand-{map-gen,access-restore}-01/`.

The separate post-successful-RESTORE trim (`bd968108`) was exercised on gfx1031.
Restoring 9,024 → 1,047 → 9,024 cells released then reacquired **88 MiB**
of physical mappings (176 → 88 → 176 MiB), without changing either base VA
or the per-plane VA digest. The short and long canonical snapshots match the
fully backed stock oracle, including the 8-ID warm append and 24 emitted IDs.
The original guard passed. This is post-commit trim only; it does not lend a
freed BO to experts or guarantee that future regrowth can be admitted.
`clean-qualification/trim-02/`.

### Live-shaped work and the PP→TG boundary

The untraced adaptive c2560 split-backed A/C HTTP witness passed with the
original GGUF and W2 on both arms. The recorded text, reasoning, tool calls,
usage, finishing reason and cache-hit counts are equal, including the three
real AgentOps requests (54,601 cold → 81,055 with 54,600 cached → 136,901 with
81,054 cached), a named tool call containing the expected argument, its returned
value, the graded 1,024-token reasoning trajectory, and green→red→green vision
followed by text. Auth refusal and acceptance are checked by the harness. A/C
HTTP wall times on the three long requests are **47.182/50.247 s**,
**24.813/22.280 s**, and **64.336/54.673 s**. Do not turn one pair into a
throughput claim; the cold C request loses. Both guards pass, minima
**1,921.32 / 2,124.48 MiB**. `clean-qualification/c2560-split-http-adapt-01/`.

The 64K negative control restores the same A snapshot before each of three
256-ID generations in a worker; exactly **65,515** IDs are reused and one
fresh ID is appended. In A/C/C/A order the per-worker TG medians are
**80.39 / 90.18 / 90.90 / 84.09**; the individual runs span **69.19–93.24**.
All matching attempts have the same IDs, W2 counts and residency counters.
The fresh-prefill TG loss does not reproduce under this control. It does not
establish causality: disk RESTORE also omits the prefill loan/refill and its
thermal/working-set history. Fresh adaptive 64K attempts had an average
**73.25 ms** larger wall interval over 141 rounds in C, of which **63.24 ms**
is the inner native CPU pool dispatch interval (gate/up +0.300, down
+0.148 ms/round; intermediate quantization unchanged). This timer includes
worker publication, last-job wait and re-parking. The `wait-park` line does
not cover this native W2 path. No direct dispatch change is admitted in the
verifier and the prefill streams drain before refill. Counterfactual: timestamp
fresh arms and measure CPU APERF/MPERF and same-work dispatch; do not infer a
frequency change from these receipts. `clean-qualification/c2560-split-64-adapt-restore-tg-03/`.

Fresh same-ELF 64K A/C/C/A with unprivileged 200 ms APERF/MPERF sampling
on the eight pinned execution CPUs (same 105K physical VRAM prefix, native W2,
c2560 live adaptation):

| Arm | PP tok/s | TG tok/s | CPU pool ms/round | Ring wait ms/round | TG busy APERF/MPERF |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1,182.65 | 92.68 | 3.761 | 11.897 | 1.36572 |
| C | 1,364.70 | 91.26 | 4.067 | 11.876 | 1.36539 |
| C | 1,353.51 | 92.62 | 3.724 | 11.928 | 1.36513 |
| A | 1,163.46 | 93.01 | 3.681 | 11.913 | 1.36595 |

All 256 IDs match, with W2 115/139 and 1,241 adaptive swaps. Guard minimum
**2,226.11 MiB**. PP median **1,173.06 → 1,359.11** (+15.86%); TG median
**92.85 → 91.94** (−0.97%, both pairs lower, less than the previous −2.58%).
Pool time is still higher in one C arm but overlaps the A range in the other;
ring times overlap. The frequency ratio is measured in four interior
windows per arm around decode positions 64–128, not timed per pool task or
covering the first round. This gives no evidence of a sustained drop in CPU
clock in that interval; it does not resolve dispatch, cache/memory service,
or scheduling effects. This timing is separately sampled, not an ordinary
untraced production throughput arm. `clean-qualification/c2560-split-64-adapt-clock-01/`.

### Further footprint and dense compute controls

On the exact single-flag gfx1031 ELF, a **worker-local** ROCr scratch cap of
16 MiB replaces the observed 140 MiB physical BO with 16 MiB in both cap arms,
recovering **124 MiB** at fixed c1792, full-device 200K, T4096 and 32K/256 ID
work. ABBA PP is **1,353.96 / 1,324.15 / 1,251.32 / 1,354.15**; TG is
**76.61 / 76.33 / 79.21 / 78.73**, all W2 **103/152**. Caps lose both PP pairs;
these receipts include KFD allocation tracing, not stall attribution. This
is lab headroom, not a recommended runtime setting. Leaf ABBA independently
identifies the same BO from its device allocation. No global setting changed.
`scratch-reserve/leaf-01/`, `clean-qualification/c1792-rocr-scratch-01/`.

The wide Q5_K shared-X trial used I128/J128 across 16 wave32, sharing the
pinned X unpack between two 64-token halves. On actual padded QKV operands,
all outputs and canaries match. Product-only median **8.846 → 11.940 ms**
(+35.0%; all four pairs lose); quant+product **8.992 → 12.032 ms**. Do not
promote or sweep sibling sizes without addressing the execution cost of this
change. In contrast, the narrow HC residual write→norm/D4 leaf preserves
updated R, FP32 xn, D4 and canaries on T4096/T4073/T512. T4096 ABBA median
**2.064 → 1.787 ms** and T4073 **2.026 → 1.762 ms**. At 624 eligible pairs the
leaf delta is about **0.17 s**, not an E2E gain yet.
`dense-q5-sharex/guard-qkv-8200-01/`, `hc-write-d4/leaf-01/`.

The different W16 **shared-Y** dense Q5_K design reuses DS4 activations
across QKV and gate tiles rather than sharing X across token groups. The
real padded T4096 QKV + gate outputs (50,331,648 FP32 words) and 9,437,184
DS4 bytes match, including canaries. On gfx1031 its median two-product HIP
event time is **13.417→16.411 ms**; including quantization it is
**13.701→16.592 ms**. All four paired paid timings lose, including the
retained slow candidate at **23.996 ms**. Reject: less activation traffic
or no VGPR spill did not yield lower service time. `dense-reuse/guard-padded-01/`.

The write→norm/D4 fusion engages **624** full or tail HC pairs in the
actual 32,745-ID c1792 teacher-forced prompt. Its routes, sampled residual,
and all 64 verifier logit rows match C without the new fusion; W2 accepts 29/33
in both arms. PP **1,028.61 → 1,332.81** and TG **72.75 → 69.34** are a single
forced pair, with a much larger PP difference than the leaf budget. Keep the
slow control; neither metric qualifies the fusion on its own.
`clean-qualification/c1792-write-d4-32-forced-01/`.
Natural untraced c1792 ABBA (256 greedy IDs, exact `7aedd9eb`, W2 103/152,
min free **2,491.54 MiB**): PP **1,364.65 / 1,348.11 / 1,372.12 / 1,336.58**,
TG **78.13 / 79.02 / 77.37 / 79.37**. Median PP **+0.70%** and TG **−0.70%**,
both comparisons have different signs across the adjacent pairs. The PP
median spread is about **0.17 s** over eight chunks, consistent with the leaf
budget but not a reproducible stand-alone win. Leave outside the current
bundle. `clean-qualification/c1792-write-d4-32-timed-01/`.

The vision-safe lab ELF (`301f9e5b…`) omits only the unused native RoPE
angle table with the legacy table path disabled. At c1792/physical 200K/W2,
both guarded arms replay a projected non-square image and its 153-cell warm
continuation, SAVE/RESTORE/replay with exact committed state, a replacement
image with zero reuse and text with zero reuse; token IDs and proposal counts
match. State arena KFD BO **2,560,622,592 → 2,510,290,944 bytes**, a **48 MiB**
physical saving for 51.2 MB of logical table; the separate expert BO is
unchanged. Guard minima **2,489.00 / 2,537.04 MiB**. This is footprint and
parity, not a timed c2560 launch or qualification with `STRATA_ROPE_TABLE=1`.
`full-headroom-lifetime/guarded-vision-02/`.

### Paid HOST attention and a VMM remap warning

On real sparse QSA captures (selected cell IDs, step, nonzero K/V Q8_0 and
scales) compare fresh separate VRAM and mixed DEVICE/HOST allocations, each
held stable for its whole ABBA. Every live partial and merged output matches
the DEVICE reference; padding poison remains intact. For the 32-row pass
and a two-row QSA batch (not an entire production verifier), HIP event batch
medians of two arms, microseconds:

| Capture | Width | Selected HOST share | DEVICE → mixed |
| --- | ---: | ---: | ---: |
| 32K | 32 | 0 / 10.55 / 65.92% | 416.88→416.93 / 417.20→596.61 / 417.71→2,995.80 |
| 32K | 2 | 0 / 9.34 / 62.75% | 48.28→48.19 / 48.30→62.44 / 47.66→191.13 |
| 64K | 32 | 0 / 8.96 / 67.65% | 418.49→418.75 / 418.92→549.93 / 418.77→3,058.19 |
| 64K | 2 | 0 / 11.73 / 61.39% | 48.46→48.26 / 48.38→63.85 / 48.42→186.17 |

One separate chunks-only high-HOST 32K arm is slow (13.30 ms and 2.94 ms
on its sibling); retain it and do not infer a linear bandwidth law. These
untraced leaves do not measure other KV operations or E2E migration. At the
same 32K/64K selected VRAM rows the penalty is absent. `kv-split-attn/leaf-05/`.

An earlier A/B using repeated unmap and map was deliberately stopped on
partial/merged mismatches. A standalone guarded 14 MiB witness reproduces
an actual copy vs kernel visibility split after replacing two BOs at the
same reserved VA with a **13 MiB / 1 MiB** cut. The initial mapping passes
all four directions. On the second mapping, both mixed HOST tail and
pure DEVICE tail have their first copy-to-kernel mismatch at offset
**12 MiB**, before the cut. In the mixed case the HIP-copy readback reports
the uploaded bytes but kernels see zeros at the mismatch. GPU write then
GPU read matches; HIP-copy readback sees different bytes after that write.
All map/access/fence calls returned success; guards stopped on the deliberate
parity failure, with no reset or hang reported. Evidence of an unsafe
remap scenario, not yet a diagnosis of the driver, and not a failure of
the initial static mixed placement or the prior rounded demand witness.
Keep copy-vs-kernel checks on any later reserve/exchange implementation.
`vmm-remap-witness/{remap-01,remap-dev-13}/`.

The follow-up same-VA DEVICE **12 / 2 MiB** control passes all four
copy/kernel directions in four cycles. Freeing and reserving the **13 / 1 MiB**
range again does **not** make a distinct-VA control: ROCm returns the same
address and the failure repeats. Successful 2 MiB alignment so far is an
empirical bound, not a general HIP guarantee. Keep reservations simultaneously
held if a test needs truly distinct addresses.
`vmm-remap-witness/{remap-dev-12,remap-fresh-13}/`.
Holding four genuinely distinct VA reservations also passes all 16 checks
with the **13 / 1 MiB** layout and DEVICE/HOST/HOST/DEVICE tails. In the
same-VA aligned suffix control, the first three **2 MiB** DEVICE handles
stay mapped; the four suffix handles are destroyed and regrown three times.
All directions pass including the boundary and retained prefix. This limits
the observed failure to the tested same-address reuse with an unaligned
boundary; it does not prove a specific driver or runtime implementation
cause. Copy and kernel validation remain required for distinct-VA physical
handle handoff. `vmm-remap-witness/v2/{suffix-2-01,distinct-13-01}/`.

### Larger physical VRAM prefix at c2560

The same private ELF as the 105K tests, with **145K trunk cells in VRAM and
55K in HOST VMM**; all 200K physically backed, NextN unchanged, no HOST
attention rows on this 32K tape. T4096, 2,881 decode slots / 1,377 lent, original
GGUF and native W2. A/C/C/A uses live adaptation, 32 swaps at most per round,
256 greedy outputs, no profiling beyond the standard GPU guard.

| Arm | PP tok/s | TG tok/s | Guard min free MiB |
| --- | ---: | ---: | ---: |
| A | 1,168.31 | 84.67 | 1,815.77 |
| C | 1,353.43 | 87.26 | 1,814.89 |
| C | 1,350.96 | 88.68 | 1,815.07 |
| A | 1,187.85 | 80.64 | 1,815.80 |

Medians **1,178.08 → 1,352.20 PP** (+14.78%) and **82.66 → 87.97 TG**
(+6.43%) with exact 256 IDs (`0e2273605c2c93a8`), W2 **109/146** and **1,073**
swaps. Both paired comparisons favor C in this 32K series. This does not overrule prior 64K TG
losses or qualify near-cap HOST access and fully VRAM production placement.
With ~10,898 MiB idle, full-VRAM c2560 is still below the validated preflight
budget. The measured **48 MiB** table omission is not enough on its own;
ROCr cap saved a further 124 MiB but lost PP in both trials.
`clean-qualification/c2560-split145k-32-adapt-01/`.

The 64K holdout at the same split and settings (256 greedy IDs, `4f5424c8`,
W2 **115/139**, **1,241** swaps) gives:

| Arm | PP tok/s | TG tok/s | CPU verifier pool ms/round |
| --- | ---: | ---: | ---: |
| A | 1,158.89 | 90.37 | 4.066 |
| C | 1,359.75 | 91.72 | 3.847 |
| C | 1,359.97 | 92.92 | 3.704 |
| A | 1,190.26 | 93.18 | 3.575 |

Median **1,174.58 → 1,359.86 PP** (+15.77%) and **91.78 → 92.32 TG**
(+0.59%). PP wins both pairs; TG and CPU pool change in opposite directions
across the pairs. The loss of both C arms seen in earlier 105K series is not
reproduced; neither placement nor prior PP duration was isolated as a causal
TG variable. Guard min **1,814.47 MiB**. Do not equate this small TG shift
with a repeatable decode gain or an all-VRAM qualification.
`clean-qualification/c2560-split145k-64-adapt-01/`.

### 198K adaptive repeat on the same physical split

The 145K DEVICE / 55K HOST c2560 ELF has both A/C and C/A untraced
near-cap runs. Each starts from the original 198,000-ID tape, processes
197,999 fresh IDs in 49 pieces, and emits the same 51 greedy IDs up to
EOS `248046` (little-endian int32 SHA-256 prefix `892d8b11b872ec7d`).
All four accept W2 **23/27**, issue **428,064** staged transfers and
**69,211** resident visits, and commit **490** adaptive swaps.

| Arm | PP tok/s | TG tok/s | Guard min free MiB |
| --- | ---: | ---: | ---: |
| A | 986.87 | 68.56 | 1,861.67 |
| C | 1,125.62 | 71.14 | 1,979.27 |
| C | 1,129.97 | 69.67 | 1,960.79 |
| A | 950.12 | 30.33 | 1,808.38 |

PP improves in both pairs: median **968.50→1,127.80** (+16.45%). Keep
the last slow A: its 1,681 ms TG over 51 outputs is not explained by
small shifts in average CPU pool and ring waits. There is no independent
trace assigning that delay to KFD. Do not infer a production TG gain
from the two-number median on such a short continuation or compare
this to all-DEVICE 200K as if placement were unchanged.
`clean-qualification/c2560-split145k-198-adapt-{02,03}/`.
First attempt `-01` was refused before launch (the 198K driver requires
`--generation 64`, not `256`).

### Profile of the 145K DEVICE-prefix comparison

Separate ROCprof A/C pair on the same adaptive 32K tape (not the untraced
ABBA). From the first T4096 embedding dispatch to the first T1 embedding,
wall time **27.965→25.862 s**, kernel union **26.840→24.583 s**, and H2D
union **4.474→4.990 s**. Only **0.285→0.267 s** of H2D is outside kernels;
both arms issue **69,888** staged expert copies. The QSA partial kernel
changes from **0.3663→0.2805 ms** median, **3.640→2.787 s** summed across
10,240 calls. These device statistics are not additive wall savings.

The SDK records paired queue spans, but no raw queue-start or successful
resume records in this run. Paired union over that PP interval is
**338.695→1,527.427 ms**, while retry records are **38→21**. No SDK drops
were reported; missing raw transitions preclude assuming completeness or
separating SVM from USERPTR in this pair. In C, QKV at grid
`2048/512/1` has a median of about **8.86 ms** and a maximum of
**347.915 ms**, of which **337.943 ms** intersect the paired KFD spans.
A stock type-23 dispatch in C takes **405.216 ms**, **401.696 ms**
overlapping KFD. A dense Q6 dispatch takes **114.847 ms** but overlaps
only **22.418 ms**; do not ascribe the remainder to KFD. The SDK-relative
join does not have the independent BOOTTIME bridge used in the causal
receipt above. `clean-qualification/c2560-split145k-32-profile-01/relative-sdk-summary.txt`.

At the untraced median **1,352.20 PP**, 32,745 IDs take about **24.22 s**.
The 1,500 and 2,000 PP waypoints still need **2.39 and 7.84 s** off that
wall time. Neither removing only the measured directly exposed copies
nor pricing the worst profiled pause as a repeatable saving reaches 1,500.

### Sparse exact HOST row staging (GPU leaf)

Independent guarded runs replay both captured late-32K/64K selected-ID
tapes with fresh allocations and deliberately varied HOST ratios. The
stage clears, deduplicates selected HOST rows, scans, gathers to DEVICE
scratch, then reads by logical row ID; timed below includes those costs,
partial and merge. At high 62–68% selected HOST, width32 median paid
**2.995→0.787 ms** (32K tape) and **3.074→0.952 ms** (64K tape), versus
~**0.414–0.416 ms** all DEVICE. A 10,240-row stage covers all needed HOST
rows; capacity 4,096 is slower on these tapes, especially the 64K tape
with 9,527 unique HOST rows. At low 9–11% selected HOST, width32
**0.597→0.533 ms**, **0.551→0.520 ms**, respectively. The two-row PP
proxy improves at high share but **0.062→0.090 / 0.064→0.086 ms**
at low share. Do not apply a blanket stage to W2 verification.
All partial/output bytes, page remap, masks, short steps and canaries
pass. The runs do not establish the fraction of HOST rows selected by
actual near-cap 145K split workloads or an engine win.
`kv-host-row-stage/{stage-high-01,stage-low-01}/`.

### Scalar DS4 and dense workspace controls

Wave-uniform scalar DS4 loads on real full QKV/T4096 with padded `ld=8200`
remove Y LDS and leave the exact original X expansion and ordered FP32
sums. All **33,554,432** output words, DS4 bytes and canaries match,
including same-VA sign-flipped and restored DS4. Paid ABBA/BAAB median
**9.002→8.695 ms** (−3.41%, four paired wins), short of the 5% continuation
bar for this leaf. Useful direction for further LDS/occupancy work, not
an E2E result. At the observed QKV call count of 210, the single-shape
projection is only ~**0.064 s**. `dense-q5-scalar-y/guard-qkv-8200-01/`.

Separate same-ELF guarded shape replays test real T4096 QKV with `ld=8192`,
SSM gate with `ld=4104`, and SSM output with `ld=2056`. Direct quant plus
product timings (ABBA/BAAB; four paid paired wins per shape):

| Projection | Clean wide, ms | Scalar Y, ms | Delta |
|---|---:|---:|---:|
| QKV, 8192 × 2048 | 8.994 | 8.696 | −3.30% |
| SSM gate, 4096 × 2048 | 4.565 | 4.403 | −3.55% |
| SSM output, 2048 × 4096 | 4.658 | 4.290 | −7.90% |

All FP32 outputs, DS4 bytes, padding and address-reuse checks match. At
210 calls per shape the summed leaf delta is **0.174 s**, versus **2.39 s**
needed on the 32K critical path. Start with SSM output if testing whole-flow
engagement; do not treat the projection as a measured PP gain.
`dense-q5-scalar-shapes/guard-shapes-01/`.

Halving the X panel while keeping the same scalar Y and ordered reduction
is exact on padded QKV, including the sign-flip/restore control. It reduces
LDS to **18,496 bytes**, with **179 VGPR / 105 SGPR** and no scratch,
but needs two X-load/barrier epochs per original K256 panel. Paid median
clean wide / scalar Y / half panel **9.270 / 8.730 / 10.168 ms**; half panel
loses to scalar Y in all four pairs. Do not retry this mechanism based
on occupancy alone. `dense-q5-half-panel/guard-qkv-8200-01/`.

The private full-backed c1792 T4096 CLI dense scratch loan carves
37,783,808 bytes from a disjoint region of the existing loan and drops
the separate **39,845,888-byte (38 MiB) GPU BO**. Routes, residual dump
and 64 forced verifier logit rows are byte-exact, native W2 **29/33**.
PP/TG **1,278.55/73.57 → 1,360.90/71.23** are one forced pair, not a
throughput claim. Serving never admits this fixed carve: short prompt,
RESTORE and reloan change ownership. Don't add these bytes to the
qualified serving headroom. `clean-qualification/c1792-dense-loan-32-forced-01/`.

### Hard capacity by reassigning preheld BOs (CPU model)

Private `kv-hard-admission` (`d505a4b9`) charges actual BO ownership and spare
handles up front, checks that the full capacity is fundable before admitting
requests, and transitions whole fenced BOs (no late allocation). Clean
failure restores old KV and cache ownership; uncertain fences or cleanup
retire the worker. C++ and ASan/UBSan pass 171 clean failure/retry cases,
6 fence failures and 177 cleanup failures. This is a CPU ledger, not proof
of safe HIP VA handoff or a new production allocator.

Separate guarded gfx1031 hardware probes (`7fa9c143`) exercise physically
owned **whole 2 MiB DEVICE** handles in two expert and two target VA
reservations. Four explicit fenced expert→KV→expert moves pass both
kernel and HIP copy visibility, retain neighboring handles and rehydrate
canonical weights; four lifetime-fixed two-VA alias cycles also pass
in a separate process. No new handle is allocated between owners. The
alias result is not concurrent permission: there must be just one
writer/owner, and all outstanding kernels and DMA must be fenced
before changing it. This does not qualify engine-wide pool accounting,
slot-straddle eviction or arbitrary 13/1-style remaps.
`kv-hard-admission/build-hard-kv-handoff/handoff-{move,alias}-01/`.

With its modeled common 2 MiB BO grain, keeping all 2,881 c2560 experts
and backing all 200K Q8_0 K/V into DEVICE memory requires **6,492 MiB**
for just those two owners. At a **5,244 MiB** sub-budget, the modeled
elastic suffix preserves all 2,881 through 64K but only **2,020** at 200K,
while protecting the 1,377-slot PP loan. The corresponding fixed suffix
starts using ~**1,199 MiB** of HOST KV after ~84.5K but keeps the expert slots.
These are two different placement policies, neither reduces the backing
bytes by sharing VA, and neither is qualified for production.

A subsequent private adapter (`4f19ca4f`) uses real `ExpertCache`
admission, packed offsets and the live `host_res` after cache swaps. At the
5,244 MiB sub-budget the pledge is BOs `[467,1091)`, and gives up slots
`[642,1503)` including each boundary straddler at 200K. The layout preserves
all 2,881 slots through **90,112 admitted cells**, then starts exchanging
whole BOs. The 2,332 MiB of trunk and draft KV needs **542 dedicated + 624
pledged** 2 MiB handles. C++ and ASan/UBSan cover 999 release boundaries,
all 200,000 cell frontiers, rollback and uncertain-fence retirement. This
is not worker-scale HIP admission; copy segmentation, loan and graph
fences, and exact target behavior as slots drop are still open.

## Consolidation handoff to decode (2026-12-07)

The operator closed the search for new prefill candidates at the repeatable
1,350+ PP (32K/64K) and 1,125+ PP (198K) fixed-split result. Keep the eight-path
bundle together; don't require isolated timing wins from its small leaves.
1,500 PP is a future goal, not a condition for starting decode research.

- A clean single-opt-in gfx1031 `q4_lite` ELF at `2867a247` includes the NextN
  identity fix and no experimental KV backing (`3334a743…ae21`,
  `baseline-candidate/.artifacts/elf.sha256`). The new binary passes 53 CPU
  admission cases. All-DEVICE c1792 with physical 200K: 65,515 prompt IDs,
  exact routes/residual and all 64 forced target-logit rows, W2 30/32, guard
  passed. The forced pair is **1,183.63→1,341.01 PP / 31.48→37.59 TG**;
  the slow TG arms are kept, not a natural throughput estimate. Receipt:
  `clean-qualification/c1792-current-64-forced-01/`.
- The developer benchmark baseline at c2560 is **145K DEVICE / 55K HOST**
  with physical backing and the original draft weights. It preserves active
  GPU placements at 32K and 64K. It is not the installed all-DEVICE c2560
  production profile. The latest exact c1792 A/C arrived at **11,010/10,979 MiB**
  idle free, below the **11,271 MiB** all-DEVICE preflight. Do not waive that
  check, silently combine the placement and compute changes, or infer no TG
  regression from one near-cap run. Installed profile and rollback stay intact.
- With the same split and bundle, PP-only sparse HOST staging candidate
  `db6b7ac6` uses dead selector scratch instead of allocating a new payload.
  The diagnostic 198K pair considered **15,270** groups out of the exercised
  spans, staged **15,004**, bypassed **46,600** at the position gate and
  **266** at the occurrence gate. It gathered **76,059,624** rows for
  **465,896,606** HOST selections. The 197,999-ID tape yielded 51 exact
  greedy IDs and native W2 **23/27**: **1,139.04→1,260.90 PP**, but
  **69.28→66.80 TG**. Keep the count-enabled pair separate from untraced
  performance; this does not change all-DEVICE PP or qualify HOST placement.
  `kv-host-row-stage-engine/screen-01/`.
  The untraced 197,999-ID ABBA with that same physical split and 2,881
  decode slots held all four arms: PP **1,116.45 / 1,247.75 / 1,240.23 /
  1,139.24**, TG **68.91 / 72.35 / 70.68 / 71.68**. Median PP **1,127.85→
  1,243.99** (+10.3%); all 51 EOS-terminated IDs and W2 23/27 match, and all
  guards pass. Decode has opposite pair signs and each arm only emits 51
  IDs; do not infer a TG change. Useful for the split developer baseline,
  but not a reason to migrate production placement. Receipt:
  `kv-host-row-stage-engine/timed-01/`.
- A one-panel follow-up keeps half of X packed to hit **31,824 B LDS**
  without the previous extra barrier. It is exact on QKV T4096, but the
  paid three-arm clean / scalar / hybrid median is **9.085 / 8.893 /
  12.100 ms**. All four hybrid pairs lose; the compiler reports 31 SGPR
  spills (no private scratch). Leave both panel alternatives out. The IQ4_XS
  register loader leaf is only built: **−12.9%** static weighted instructions,
  not GPU parity or timing. Do not extend those prefill experiments in the
  decode round. `dense-q5-hybrid-panel/guard-qkv-8200-01/`, `iq4-reg-exact/`.
- The private aligned pool splice (`1d16f700`) builds a standalone gfx1031
  HIP executable with real ExpertCache and Q8 allocations, using synthetic
  expert data. CPU rollback, copy splitting and fail-closed checks pass.
  It is not a worker: bulk copies/device graphs, adaptive gating and actual
  combined VRAM above the guard margin remain separate requirements.
  The guarded gfx1031 cold boot now passed with **1,168 DEVICE handles,
  5,244 MiB physically held, 670 maps** and 2,881 expert slots at 256 cells.
  Free VRAM after this isolated allocation was **6,842 MiB** and teardown
  was clean. This is a separately allocated inventory, not the combined
  engine footprint or an inference/mapping-transfer result. Receipt:
  `kv-elastic-runtime/build-kv-elastic-runtime/boot-01/`.

## Bounded next decisions

- Separate backing ownership from system policy. The natural initiator is
  host compaction, but the process-wide suspension is contingent on live
  GPU-visible migratable CPU PTEs. The combined whole-GTT run cuts long tails
  but uses nearly all GTT and silently switches to CU blit. Selective NoCU
  recovers that copy path and part of the bounded ring's throughput loss,
  but not process-wide USERPTR exposure. Neither the bounded NoCU ring nor
  the pin-only engine ABBA passes the production gate: the ring loses TG and
  long-term pin needs a per-worker limit without consistently reducing tails.
  The temporary observer is not a
  prerequisite for a production worker. No global memory policy is changed.
- Carnelian [`STRATA_PF_PIECE`](https://github.com/Niko1221/Strata/blob/5c573dd23524418730286f9490fb769655b53b2b/docs/RX7900XTX.md#L323-L358)
  preserves an 8K arithmetic partition inside larger scheduling spans and
  reuses staged experts. It is not a smaller scratch allocation. Phoenix
  needs 4K arithmetic pieces, causal same-layer state, and separate native
  NextN appends/seals at each original 4K boundary (including original
  2,624 + 1,472 inner split). Once the trunk of piece 1 is ahead, do not
  publish piece 0 as reusable without its own matching checkpoint. A bounded
  prototype can share just an early-layer band across two full pieces without
  retaining weights first. One extra FP32 residual is **128 MiB**; the compact
  private MoE carve frees **176.93 MiB inside the loan**, not physical VRAM.
  Offline routing replay reconstructs all **69,888 H2D experts** and **11,226
  resident** on the exact c2560 32K fixture. Across three pairs of full pieces,
  L0 reuse saves at most **0.815 GB** of routed misses (650 transfers), versus
  **36.824 GB** (24,321) if all 40 layers reuse. L0 alone is an ordering and
  parity probe: reserve up to 233 of the existing R384 slots for its fixed
  bank and leave 151 for rolling uploads. Share that partition in the
  bank-off control. PLE starts at L1, so a first L0-only test preserves PLE
  order. The older T512 private span explicitly rejects T4096 and its bank
  is in the `!stream_all` branch, so it is not a drop-in path for Phoenix.
- Physical headroom is a separate constraint. The ~1.93 GiB prefill arena is
  already an expert-cache loan at c2560. Shrinking it alone does not return
  VRAM. A disjoint dense-MMQ slab in that loan could avoid **36.03 MiB** of
  separately allocated scratch, not the current ~550 MiB gap. The Q8_0 demand
  probe above measures a reduced 32K backing at c2560; at the 197K canary
  rounded demand can reach the full aperture. The private prototype has no
  physical reservation/trim, can leave partially mapped VMM runs after a growth
  failure, and RESTORE can continue after that error. The separate atomic
  implementation above fixes and tests clean refusals on the lab worker, not
  hard physical admission or production cache sharing. Do not promote the
  earlier prototype or qualify it against different capacity/placement.
