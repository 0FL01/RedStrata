# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## Placement, prefetch and transfers

### H-causal-placement — more hits need not repay map churn

- **Verdict:** rejected.
- **Conditions:** Tideglass v2.1 architecture RECON, 64K mixed and independent code holdout; fixed captured routes, same-byte budgets and explicit transfer debit.
- **Result:** **SIM** frozen causal-32 net **+0.36 ms/token mixed / −1.02 code**; free transfers still missed the ≥2 ms gate on each request. Future oracle could save **2.64 ms/token** after pack debit, but requires future routes. No candidate engine speedup was measured.
- **Why:** higher aggregate hit rate can leave costly simultaneous misses unchanged, or steal useful edge slots; copying replacements costs time. Debit was conservative/asymmetric and did not model live overlap.
- **Revisit:** a stronger causal predictor on independent requests, then arithmetic/state gates and real E2E. Do not deploy an oracle or describe missing candidate timing as a measured zero effect.
- **Evidence:** [placement replay](../arch-decode-recon/placement/README.md), [causal holdout](../arch-decode-recon/placement/causal-32-report.md), [independent review](../arch-decode-recon/review-placement.md).

### H-router-warming — useful cache hints can still slow the engine

- **Verdict:** rejected.
- **Conditions:** native donor RECON, Tideglass v2.1 W1, 65,600-row RESTORE, fully registered 8.1 GiB mapping and zero major faults during GEN. Live prediction/reading ran on the main host thread during router wait, without a separate helper.
- **Result:** **MICRO** packed predictor reduced ~37–40→6–7 µs; **EST** join-limited savings 0.65–0.76 ms/token from the CPU-only harness. **E2E** always-on ABBA **32.85/32.38/32.92/32.69 ID/s**, cross-orientation **−1.4%/+0.7%**, all 257 IDs equal; ~15.1 GB extra attempted cache-line reads per 256 steps, not measured memory-controller traffic.
- **Why:** the separate **MICRO** CPU-only experiment showed an early helper slowing the current CPU branch. The live schedule was different: its extra reads and mixed engine result do not establish why no consistent E2E gain appeared.
- **Revisit:** measured late-window bandwidth without producer interference; current result does not reject all CPU-late strategies or establish a cold-start benefit.
- **Evidence:** [predictor, registration and engine controls](../native-donor-recon/router.md).

### H-speculative-h2d — prediction, delivery and exposed wait are separate gates

- **Verdict:** partial.
- **Conditions:** native donor RECON, Tideglass v2.1 2K mixed W1 capture and HIP DMA leaves; no engine speculative-H2D integration.
- **Result:** **SIM on TRACE** replay of hypothetical previous-visit top-four cold hints gave **38.2% recall / 83.8% precision**, projected full payload **146.8 MB/token**, including 23.8 MB wrong—not actual speculative H2D traffic. **MICRO** batch DMA added **0.38–0.39 ms** vs native loop; packing 14 experts cost **3.04/4.19 ms** without/with CPU contention before DMA. **SIM** deadlines omitted bus contention.
- **Why:** donor Python-copy savings did not transfer to native C++; a follower with >21 ms slack does not expose the same critical wait. Better recall by filtering before top-K spent much more bandwidth.
- **Revisit:** show real late consumer wait and net overlap after false bytes, packing and RAM/PCIe contention, not only predictor accuracy or byte parity.
- **Evidence:** [capture, DMA and deadline replay](../native-donor-recon/transfers.md), [local/donor differences](../native-donor-recon/differential.md).

### H-reclaim-safe — KFD eviction mitigation is not a blanket throughput win

- **Verdict:** partial.
- **Conditions:** original Q4_0 upload-stall investigation; opt-in before HIP init sets `GPU_PINNED_MIN_XFER_SIZE=1048576` and `HSA_USERPTR_FOR_PAGED_MEM=0` without replacing explicit values. Separate Ablit49 replay is not the same incident.
- **Result:** **TRACE** USERPTR/SVM eviction retries overlapped long HIP waits; replay evictions **299→11**, retries **461→13**, longest wait **676→177 ms**. **E2E** cold 60,566 **71.05→70.98 s**, decode **17.84→18.12 s**. Frozen 72 IDs and full state matched; mitigation deployed opt-in.
- **Why:** both allocation policies mattered; removing USERPTR alone left SVM behavior. The exact **571.709 s** production outlier lacked a driver trace and was not reproduced; mitigation does not establish its complete cause or eliminate every stall.
- **Revisit:** driver-correlated waits under comparable pressure, not a generic faster-prefill claim. Ablit49 MMQ replay removed USERPTR allocations but total evictions could increase.
- **Evidence:** [eviction evidence and production verification](../2026-11-28-rdna2-expert-upload-stall.md#evidence), [separate MMQ incident](../2026-11-28-native-nvfp4-mixed-prefill.md#cold-and-hot-timeline).

### H-qwen4-arena-swap — the swapped expert arena is the Qwen4 verify timeout on RDNA2

- **Verdict:** accepted; deployment setting `MemorySwapMax=0` plus a startup warning (engine default unchanged).
- **Conditions:** RX 6700 XT, ROCm 10.2, Linux 7.2.15, 31 GiB RAM with 32 GiB swap and swappiness 150, Qwen4 v2 prod env,
  14.5 GiB `hipHostRegister`ed 4 KB arena, memlock limit 8 MiB.
- **Result:** **E2E** under a 14 GiB hog during decode, stock timed out 2/2 (longest KFD queue suspension 18.4 s, no
  recovery after it); with `MemorySwapMax=0`, 0 suspensions during decode and 84.06 tok/s (1 run). Without pressure,
  suspensions are short and mostly at load. `HSA_USERPTR_FOR_PAGED_MEM=0` breaks the Qwen load on 10.2.
- **Why:** restoring the queues requires the registered pages back in RAM; the swap-in under pressure outlasts the
  verify timeout.
- **Follow-up (same day):** with swap off, compaction and reclaim still move arena pages (~200K pages migrated per
  minute at ~1 GiB free) and a verify window timed out again. The engine now listens to its own KFD queue events and
  verify waits count only unsuspended time toward the 20 s hang limit (cap 300 s). Per-layer registration and a THP
  arena were measured and not kept (no consistent gain; THP worse).
- **Thinking budget re-read:** a STOP at the budget made the native-MTP engine drop its live session (finish `cancel`);
  the service now ends thinking passes by `max_new` for `StrataEngine`, and the wrap-up pass reuses the session
  (300-token probe: 349 of 368 reused vs 0). Interleaved side requests still evict the only native-MTP session.
- **Revisit:** a host where the arena can be pinned without moving (hugetlb, `vm.compact_unevictable_allowed=0` with
  mlock) would not see these suspensions at all; driver-allocated host memory was not tried (GTT limit 15.6 GiB).
- **Evidence:** [incident section](../H-qwen4-decode-roofline/README.md#production-incident-verify-timeout-while-the-expert-arena-was-swapped-2026-12-06).

### H-qwen4-phoenix-role-reclaim — mapped roles also need pressure telemetry

- **Verdict:** partial; no Phoenix deployment change. The RDNA2 anonymous-arena swap result does not transfer directly.
- **Conditions:** Radeon 780M gfx1103, Linux 7.3.6-300.fc45, ROCm 10.2, 14,800 MiB registered file-backed GGUF roles,
  native W2 Q4_0, 32,768 prompt IDs and 4,000 decode IDs, 64K test capacity; no load and one paired 128 MiB load.
- **Result:** **TRACE/E2E** all IDs and W2 counts identical, 0 decode KFD evictions/retries and 0 worker VmSwap in
  all three runs. Decode 37.90 / 37.86 / 37.73 tok/s (idle / stock / no-swap, one sample each). The higher ramp stopped
  at the memory watchdog, not the verifier; it does not qualify deep reclaim.
- **New symptom (Dec 12):** 200K HRA-fast dev saw two 60 s W2 stalls,
  one coincident with host reclaim and a 236 MiB rise in worker swap; the
  other reported zero swap. Both survived the report interval without
  progress. No KFD trace then, no grade. [Evidence](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#two-verifier-stalls-in-hra-dev-2026-12-12).
- **193K direct capture:** C7 had 32 queue evictions, 167 retries and
  37.189 s suspended over 455.8 s; the longest 12.698 s had no worker
  swap increase. A new C7 HTTP process hit registration `page_budget`
  fallback and refused RESTORE despite loaded health. Not a quality result
  or proof of the earlier 60 s exits. [Capture](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#mapped-role-queue-suspensions-on-a-193k-cold-prefix-2026-12-12).
- **Listener and placement:** the arena-only listener missed direct GGUF
  serve. With it active, smaller static cache and park limits keep the
  32K text SAVE payload, greedy IDs and W2 on fused HRA but change the
  image placement key. They do not eliminate queue suspensions.
  [Checks](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#listening-during-direct-role-serve-2026-12-12).
- **New 197K capture:** a W2 D1 instrumentation run stopped in a 126.579 s
  open KFD suspension (178 restore retries, 227 MiB swap) with 17581 MiB
  available. CPU pack/build overlap; not a controlled cause test. Do not
  treat available RAM alone as permission for concurrent preparation.
  [Watchdog receipt](../H-phoenix-agentops-wide/README.md#queue-suspension-during-instrumentation).
- **Revisit:** check actual 40-layer admission on each PID; measure pressure
  and queue intervals before changing service placement. `MemorySwapMax=0`
  cannot prevent reclaim of file-backed GGUF pages.
- **Evidence:** [Phoenix KFD comparison](../H-qwen4-uma-stabilization-cleanup-gfx1103/README.md#phoenix-kfd-queue-eviction-under-host-memory-load).

### H-donor-h2-dpp — exact leaf speed is insufficient without engine gain

- **Verdict:** rejected.
- **Conditions:** native scalar H2 fetch and Q4 DPP prototypes, actual staged dispatch, gfx1031; no production integration.
- **Result:** **MICRO** H2 direct ring **0.325→0.311 ms/visit**, compact V4 **11.266→11.419**; full H2 word/code checks matched. **E2E** scalar H2 **+1.0%/−1.3%** AB/BA, Q4 DPP timing deltas **+0.187/−0.087 ms/ID**, 161/161 IDs equal. Slab experiment won 0/70 pairs.
- **Why:** occupancy, VGPR/barrier costs and the actual staged shape erased selected leaf gains. Identical integer dots still require the original FP32 final FMA/tree.
- **Revisit:** a materially different deployed shape with enough exposed budget; synthetic four-row NVFP4 reuse is not automatically present in W1.
- **Evidence:** [kernel and ISA checks](../native-donor-recon/kernels.md).
