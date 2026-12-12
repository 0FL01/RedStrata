# Decode-speed experiments after the RECON (3 Dec 2026)

Continuation of the [RECON](recon.md) for the [decode-speed goal](../2026-12-03-rdna3-decode-speed.md).
Radeon 780M (`gfx1103`), TheRock 7.13, low-power profile (GPU ~2.37 GHz at ~30 W in decode), GSQ-RCO-IQ3_S,
production env. Leaves warm clocks for ≥1.2 s first; "dev" is `hipMalloc` (GTT system memory, as resident
experts), "map" is the same GGUF range registered read-only (UMA experts, 4K pages). Every exact variant is
compared bitwise with the stock kernel on real-weight launches. Probe sources: [`probes/`](probes/).

## Real routes

A private probe build (not committed; `probes/route_probe_patch.py` patches a copy of `engine.cpp`) logged
every W1 visit's picks at 4K: 3072 visits (64 IDs × 48), **86.9% resident, 13.1% mapped, no CPU**, mapped
share 5–24% per layer (layer 6 down 16.4%, layer 8 IQ3_XXS 10.5%). Its 64 IDs are a prefix of the reference
run. Mapped experts at load: 402; KV growth maps +333 by 64K and **+1028 (3.21 GiB) by 196K**.

## Routed expert slots (L2/L3)

| Experiment | Result | Verdict |
|---|---|---|
| Persistent blocks streaming 16-row groups through double-buffered LDS (down and gate/up), exact math from LDS | down load-only 225–429 µs, exact 301–523 vs stock 153; IQ3_XXS load 330, exact 430–537 vs 273 | **rejected**: one group in flight per block; loaded DRAM latency ≈4 µs needs ≳30 KB in flight per CU |
| Exact IQ4_NL down geometry sweep (rows/wave × waves/block) | dev 148–170 µs (r8w4 best −3%); map: r2 174–177 vs stock 190–195; real routes r2w8 155 vs 160 | small exact win (≈0.2 ms/token), kept for later |
| Engine's existing 2-rows down kernel (`STRATA_RDNA3_IQ4NL_SLOTS_R4` unset) | 159 dev / 201 map / 167 routes | slower than R4 and than the clean r2 copy |
| THP-backed registered copy of the same bytes | gate/up recovers most of the 4K-page loss (IQ2_XXS 282→240 vs 229 dev, IQ3_S 333→303 vs 283); down does not (191→188 vs 153) | gate/up penalty is translation; down's is its 2-byte loads on registered pages. A copy trades reclaimable page cache for pinned memory: not done |
| `hipMalloc` placement | +1166 MiB GTT for 1 GiB, carve-out VRAM +0 | "dev" baselines represent resident experts |
| IQ3_XXS attribution (exact copy 255 µs cold) | without activation loads 243; without weight DRAM 230; L2-hot 195–205 | **ALU-bound (~200 µs at 2.7 GHz)**, DRAM adds ~50 µs of imperfect overlap |
| Full-rate packed sign helpers (`v_perm` instead of 12 quarter-rate `v_mul_lo_u32` per pass) | library: IQ3_XXS 271.9→266.7, IQ2_XXS 230.6→219.8, IQ2_XS 224.6→217.7, IQ3_S 282.2→279.0; IQ2_S/IQ1_S flat; `iq_multi_parity` 0 failures | **shipped** (`8f89cab8`), E2E −0.2 ms |
| Kernel shell with the stock `vec_dot` (constant 72 calls, `kbx`/`iqs` in the loop) | IQ3_XXS −6.5% dev / −9% map; IQ2_XXS −10% map only; IQ3_S neutral; IQ2_S/IQ2_XS/IQ1_S 0–3% worse | compiler scheduling; per-format, kept for later |
| Dead `__vcmpne4` masks, `const int&` arguments, LDS allocation | no effect | not the cause of the shell difference |

`STRATA_PHOENIX_SLOTS2` in the library (production kernels, 8 random real experts, warmed): IQ3_XXS dev
266 → 250 µs, map 321 → 295; IQ2_XXS 221 → 206 / 274 → 244; IQ4_NL down 153 → 153 / 191 → 176; outputs
bitwise equal per launch, `iq_multi_parity` 0 failures.

## Dense MMVQ (L4)

The `rdna3_mmvq::kq_kernel` / Q5_K `segments_kernel` loaded each superblock's shared d/dmin/scales per lane
and every 8-byte quant pair as two dword loads (IQ4_XS: byte and halfword loads for its scales). The
`Uniform` variant makes the row wave-uniform (`readfirstlane`), takes the header as one 16-byte load and the
quant pairs as 64-bit loads; same math, same order. Leaf, real tensors, cold: **IQ4_XS 2304×3072 85→51 µs**,
Q4_K 61→56, Q5_K 68→65, Q5_K head 4170–4300→3940 µs; 0 differing outputs on every shape. Load-only per-row
16-byte reads of the head reach 91.6 GB/s (3480 µs), so the head has ~0.45 ms left.

Wave-private row staging (each wave reads its own row with 16-byte loads into an LDS slice, then the same
per-lane math reads LDS; no block barrier) recovers part of that for Q5_K only: head ~4030 → 3720–3760 µs,
2304×3072 65 → 62–64 µs, bitwise equal. Q4_K (55 → 56–57) and IQ4_XS (50 → 52–53, 8-byte rows) do not gain.
Packing the activations as `prepare_q5_head_x` does (one 16-byte load per lane) changed nothing.

## E2E receipts (untraced ABBA, same placement 2670/3072, production env + `STRATA_PHOENIX_BF16_EXACT=1`)

| Change | 4K p50 (128 IDs) | 64K p50 (32 IDs) | Parity |
|---|---|---|---|
| L1 BF16-exact (vs `main` before) | 50.30/50.41 → 48.47/48.41 | 66.00/66.27 → 64.42/64.35 | IDs, top-8 probs, 4K SAVE |
| L1 near-cap, 196,608 IDs, 24 IDs | 94.77 → 92.84 | | IDs, top-8 probs |
| sign helpers (vs L1) | 48.48/48.57 → 48.25/48.39 | | IDs |
| `STRATA_PHOENIX_KQ_UNIFORM` (vs L1+helpers) | 48.40/48.39 → 47.23/47.21 | | IDs |
| helpers + KQ (vs L1) | | 63.98/64.08 → 62.85/62.73 | IDs, top-8 probs, 4K SAVE |
| helpers + KQ near-cap (vs L1), 196,608 IDs | 92.76 → 91.48 | | IDs, top-8 probs |
| staged Q5_K rows (vs KQ) | 47.23/47.30 → 47.03/47.07 | (in batch below) | IDs |
| spin-polling the router event (vs KQ) | 47.32/47.30 → 47.52/47.42 | | rejected |
| `STRATA_PHOENIX_SLOTS2` (vs KQ + staged Q5_K) | 47.07/47.02 → 46.48/46.50 | | IDs |
| staged Q5_K + SLOTS2 (vs KQ) | | 62.79/62.74 → 61.93/62.01 | IDs, top-8 probs, 4K SAVE |
| staged Q5_K + SLOTS2 near-cap (vs KQ), 196,608 IDs | 91.48 → 90.55 | | IDs, top-8 probs |

<a name="host-round-trip-l6"></a>

## Host round trip and host power (L6)

Router → expert launch gap is a constant ~26 µs traced in every visit (7 µs in visit 0): 1.27 ms/token traced.
The host waits in `cudaEventSynchronize` before routing on the CPU and launching the expert kernels.

Flat `perf` profile of the host during 600 decode tokens (current best flags; `-g` is refused on this host, and
the guard blocks `perf`, so this one run was unguarded with the service stopped): ROCr
`AsyncEventsLoop` **49%** of samples, `BusyWaitSignal::WaitRelaxed` **17%**, `Inkling2::route` 1.6%,
`most_likely` 1.6%, malloc/free ~3%. The runtime already busy-waits; the host keeps ~1.7 cores spinning.

| Experiment (4K, 128 IDs) | Result |
|---|---|
| `hipDeviceScheduleBlockingSync` (interrupt waits) | 46.25/46.46 → 51.27/50.32 ms: **rejected** (wake-up latency on 48 waits) |
| `ROC_ACTIVE_WAIT_TIMEOUT=0` | 46.31/46.42 → 46.46/46.46: neutral |
| `HSA_ENABLE_INTERRUPT=0` | 46.44/46.44 → 47.22/47.18, placement 2671: **rejected** |
| Spin-polling the router event | +0.15 ms: **rejected** |
| IQ3_XXS slot leaf with 0/1/2/4 busy CPU cores | 250 / 264 / 268 / 281 µs, sclk 2.30 → 1.59 GHz |
| Decode (flags off) with 0/1/2 extra busy cores | 50.24–50.42 / 50.73 / 50.92 ms (≈ +0.4 ms per core) |

The APU shares ~30 W between CPU and GPU: host spinning costs GPU throughput. Device-side routing would
remove both the round trip and the spin; it needs a bit-exact port of glibc `expf` (the FMA variant runs on
this Zen 4), route-reading expert kernels, and a reworked `Engine::moe()` path.

Also measured: the end-of-token host gap (~360 µs traced) is not the argmax (`most_likely` 36–42 µs on the
pinned logits, copy+sync ~60 µs); the wave-level persistent IQ4_NL down kernel (registers one group ahead,
wave-private LDS) is slower than stock (188/195/194 µs dev/map/routes vs 152/190/160): **rejected**.

## Last round (4 Dec)

| Experiment | Result | Verdict |
|---|---|---|
| Runtime-thread probe: ~1086 tiny kernels a "token", no host waits vs a sync every 22 kernels | main thread 100% busy in both (it spins in the final sync); a runtime thread 80% of a core with no waits vs 9% with waits | device routing would not by itself quiet the host; with the RDNA2 negative it drops to "round trip only" (~0.5–0.8 ms) at large cost: **shelved** |
| Q6_K staged through the aligned 16-byte window around each 2-byte-aligned row | 71.0 → 94.5 µs (byte LDS reads); stock already 81.7 GB/s vs 85.3 per-row ceiling | **rejected** |
| Exact 4-row lane packing vs the shipped loop shell, under two busy CPU cores (engine-like clocks) | IQ3_XXS stock 288–294, packing 277, shell 273–276; IQ2_XXS 247 / 243 / 234–237; IQ3_S 297 / 314–316 / 292–295 | packing adds nothing over the shell: **rejected** |

Leaves at an idle 2.7 GHz understate ALU-bound kernels: with two busy cores (as in decode) IQ3_XXS stock takes
288–294 µs instead of 271.
