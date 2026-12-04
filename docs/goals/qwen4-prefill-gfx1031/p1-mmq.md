# P1: Qwen4 mixed-quant expert MMQ

## First guarded intervention: the existing K-quant gate

On RX 6700 XT using the deployed `6a5bbf49` binary, 4,096 input IDs, 200,000 cells, 512-row chunks,
2,303 resident experts, fixed placement, Q8_0, direct SSD PLE and native W2. Only `STRATA_MMQ_KQ`
changed. There was no Flash-Next, SDK or quantization change.

| ABBA arm | PP tok/s | TTFT ms | Wait copy ms | Dequant bucket ms | Gate/up ms | Down ms | IDs vs first off |
|---|---:|---:|---:|---:|---:|---:|---|
| off | 264.27 | 15,652.5 | 740 | 1,903 | 4,249 | 1,339 | control |
| on | 392.52 | 10,591.1 | 1,144 | 677 | 1,223 | 664 | 36/36 |
| on | 392.53 | 10,596.2 | 1,138 | 676 | 1,225 | 662 | 36/36 |
| off | 253.03 | 16,352.6 | 743 | 2,385 | 4,291 | 1,353 | 36/36 |

Median PP **258.65→392.53 tok/s (+51.8%)**, median TTFT **16.00→10.59 s**. This changed the stage
balance: the wait-copy bucket grew by about 0.4 s while batched gate/up, down and dequant/gather time
fell. The stage called `dequant` **also includes packed-weight gathers**, so its 676–677 ms with the flag
is not proof that there is still an FP16 fallback. The output tape is a short arithmetic continuation,
not evidence of unchanged logits or a reason to enable the flag on all models. Evidence:
`run/prefill-p1-kq-gate/{guard,result.json,*-off.log,*-on.log}`.

## Source trace and donor choices

- `moe_mmq.cu::supported` covers both IQ-only triples with the existing instances. HIP's compiled Q4_K
  requires `STRATA_MMQ_KQ=1`; `fits` also requires a tile that fits shared memory. `prefill.cpp::mmq_plan`
  combines gate/up and down admission for the **whole layer**. Without Q4_K admission the 16 IQ4_XS/Q4_K
  layers lose MMQ on gate/up as well as down. The packed gate/up and down products use separate
  activation buffers and GEMM geometry, 1024×2048 and 2048×512. The 24 IQ-only layers are eligible on
  shape/type; a separate instrumented request records actual layer routing and the expert row histogram.
- Strata `7d9b50dc` shows an address-only resident MMQ dispatch with arithmetic and grouping held fixed.
  RedStrata `tab_built()` explicitly returns false on HIP; switching `STRATA_MMQ_DIRECT=1` alone
  does not add a Wave32 kernel. GCN `e822ab5a` is gfx906 and hardcodes Wave64. Transfer address and bounds
  checks, not its scheduler or its 2560×640 down shadow.
- GCN `1114d87b` CPU role views remove materialization on admitted verifier misses; none of Qwen4's
  three exact triples are in its original allowlist. It is not a GPU expert prefill speedup. The latest
  GCN `aa2da68d` adds full-cache/refill evidence; MI50 `185c1440` points the research ledger to GCNStrata.
- The GCN direct path had 80 exact/canary cases and 40 exact model ABBA outputs, but saved only 25.72 ms
  on cached `append32` TTFT (1159.039→1133.324 ms), effectively flat parser-task time. Exposed gather was
  114.6 ms / 2.970 s (~3.9%) in that donor. Old MI50 slot guards changed expert placement, yielding the
  same seven ID divergences with gather as with direct. Keep placement, tile and output arithmetic fixed
  when pricing an address-only HIP trial. Measure resident gather cost before changing the scheduler.

## Next discriminator

### 32K and realized layer routing

One matched 32,768-input-ID pair at the same settings: **262.88→385.74 PP tok/s**, TTFT
**124.822→85.105 s**, TG **43.36→43.21 tok/s**. Both answered 323 and stopped after 36 IDs; the first
greedy difference was **index 12** (zero-based), **2942→23985**. That is not token parity. The 4K result
does not qualify a default switch. Wait copy rose **6.118→9.408 s**, gate/up fell **34.476→9.829 s**,
down **10.810→5.239 s**, and the dequant/gather bucket **17.651→5.423 s**.

A separate instrumented request captured the first 512 rows (4,096 routed rows per layer). With the flag
off the 8 IQ3_XXS/IQ3_S and 16 IQ3_S/IQ4_XS layers actually used MMQ; all **16 IQ4_XS/Q4_K** layers
fell back. With it on **all 40** used MMQ. Layer 0 and layer 8 mixed inputs, source rows and the first
group's down activations match bitwise across the flags. Layer 24 is a **sample**, not the first affected
layer. The original manifest places IQ4_XS/Q4_K at layers **16–31**, IQ3_S/IQ4_XS at **8–15 and 32–39**.
The first FP32 residual, mixed input and routed IDs that differ are all at **layer 17**, immediately after
the first changed layer. Its expert counts have an L1 difference of 32 assignments. Both same-mode
repeats match at all 40 layers. Holding the fallback scratch carve and group capacities fixed across the
flags leaves that result unchanged. This localizes the divergence to switching arithmetic on layer 16;
the intervention changes **both** products, so it does not isolate GU from down.
Evidence: `run/prefill-p1-kq-gate/{guard-route-32k,trace-*.log,32k-*.log,tape-*/,guard-layout,layout-results.json}`.

### Mixed-quant real-weight micro

Replay the first 16 real experts per group with recorded FP32 mixed input and the actual down activation.
Both arms use the **same input activations** and original packed rows. MMQ uses Q8_1; the alternate path
uses the existing FP16 dequant and FP16-input/FP32-output GEMM. Timings are device-event means over 30
hot iterations, not a cold staged latency or a whole-layer estimate. Gather copies packed gate/up and down
together; the MMQ product times exclude it and activation quantization. No H2D, routing or combine in the micro.

| Layer / roles | group rows / max | Packed gather µs | GU MMQ / dequant+GEMM µs | Down MMQ / dequant+GEMM µs | GU / down rel RMS |
|---|---:|---:|---:|---:|---:|
| 0 IQ3_XXS / IQ3_S | 393 / 76 | 64.03 | 260.34 / 2,888.21 | 134.82 / 1,035.22 | 0.599% / 1.035% |
| 8 IQ3_S / IQ4_XS | 213 / 82 | 60.65 | 289.67 / 2,783.11 | 119.78 / 1,009.02 | 0.490% / 0.910% |
| 24 IQ4_XS / Q4_K | 273 / 99 | 68.04 | 264.85 / 2,864.32 | 172.84 / 705.60 | 0.462% / 2.128% |

Q8_1 conversion cost 6.80–12.87 µs for GU, 4.36–5.03 µs for down. Profiler kernel trace saw
32×8 workgroups, J40/J48/J64 dispatch, 200–256 VGPRs and zero scratch for these products; the trace's
zero fixed LDS field does not establish zero dynamic LDS. The compiled gfx1031 code objects contain
`v_dot4c_i32_i8`, not WMMA. This is a credible register/row-tiling target: the observed 16-expert groups
mix 1-row experts with 76–99-row experts, and prices use the launch max, not the median. No evidence yet
that a pointer table beats the whole gather→GU→down chain. Evidence:
`run/prefill-p1-kq-gate/{mixed-micro.txt,guard-micro,rocprof/,isa/}`.

**Decision:** leave the K-quant gate opt-in and off in production. Keep the 40-layer result as a
measured speed/rounding alternative, not a byte-preserving baseline. Price the already-available dense
paths and exact draft-ingest opportunities independently; only revisit resident pointer-table MMQ if
the measured gather/copy critical path justifies it at fixed expert placement and arithmetic.
## FP32-out fallback pairs (no weight or activation requantization)

At T512 the first real chunk visits 2,764 experts across the 16 IQ4_XS/Q4_K fallback layers.
1,450 visits have T1–8; if sorted by identical row count, **695 disjoint pairs, 4,604 of 65,536
routed rows**, could batch. This is substantial by expert count, not by routed-row fraction.

A gfx1031 leaf uses actual routed activations and original layer-24 weights, with the **same FP16
dequantized operands and FP32 output** on both arms. Equal-T strided-batched GEMM (2–3 experts per
set) is byte exact for all six exercised products (T1, T4 and T6 for gate/up and down). Over the
repeated hot calls, gate/up **~396→193 / 268→160 / 269→162 µs** respectively; down
**~99→62 / 68→47 / 67→47 µs**. It excludes dequant, layout/sort and staging. Check the pipeline
with contiguous scratch only, then sort only, then batch at fixed placement; do not infer an engine
gain from the leaf. `run/prefill-p2-dense/expert-batched.log`.

**Private pipeline trial.** On gfx1031, same 512-row partition and 261 lent slots, packed scratch,
sorted placement within scratch and the paired call all match the control's 16 combined output
hashes on the first 512 real rows. Both paired products submitted successfully at T1–8 (695 pairs
on that chunk, 5,939 per 4K run). The 4K ABBA and sort-only control emit the same 36 IDs.
Gate/up **4.245/4.391→3.692/3.688 s**; sort alone **4.299 s**. Total prefill **278.84/244.52→
283.43/263.21 tok/s**; the whole-run intervals overlap, and different unrelated stage buckets account
for some of the long samples. Do not select a default from these times. The 64K follow-up below uses
the same 512-row partition, arithmetic and placement. No paired expert code was integrated.
`run/prefill-p1-f16-pair/{trial.patch,guard,hash-*,4k-*}`.

**Final exact leaves.** The FP16-in/FP32-out rocBLAS solution search used original layer-24 weights and
captured routed input rows at T1/2/4/6/8/16. The reported `-552` choice matches the baseline gate/up
bytes for 2–4 experts per width, **133–135→67–68 µs** per expert. The down product has no similar
gain. This is a leaf on one SDK/card; it does not qualify a solution table for service. The second
leaf merged the IQ4_XS gate/up and Q4_K down dequant launches with the same two scratch slots. All
16 input blobs give exact FP16 destination slabs, but dequant plus unchanged T1 GEMMs is slower:
**218.5–218.6→221.9–222.0 µs** per expert. Do not follow up that launch merger. Results in
`run/prefill-p2-dense/{expert-f32o-solution,iq-triple-probe}.log`.

**64K closeout.** One pair on gfx1031, same private executable and the deployed NextN/QSA flags in
both arms, 65,536 cold inputs at 200,000-cell capacity, T512, 2,303 resident slots, Q8_0 and direct
SSD Engram. All **36/18/2** cold, warm and vision-tool IDs match; answers are correct; prefix hits
and MTP acceptance (16/18, 8/8, 0/1) match. All **98,655** GU pairs and as many down pairs ran.

| Step | PP tok/s, control → paired | First native ID s | Complete engine answer s |
|---|---:|---:|---:|
| Cold 65,536 IDs | 269.21→281.58 | 243.485→232.796 | 244.310→233.616 |
| Warm 491 fresh IDs | 254.10→268.76 | 1.966→1.859 | 2.344→2.232 |
| Vision tool 121 fresh IDs | 126.78→139.18 | 0.990→0.903 | 1.035→0.947 |

Cold gate/up **70.641→59.949 s**, down **21.809→20.336 s**, dequant bucket **31.316→33.752 s**,
and decode **41.38→41.46 tok/s**. The vision turn including CPU projection was **2.708→2.938 s**;
the engine gain alone did not make that entire turn faster. Minimum sampled free VRAM **2,046 MiB**,
about **15.4 GiB** peak engine RSS, no process swap or guard stop. This is a promising **+4.6%**
cold PP observation, not a repeatable service gain: 4K wall intervals overlap, and 64K was one pair.
Round closed on the operator's instruction. The trial and harness remain outside source; it is
neither merged nor enabled in the service. `run/prefill-p1-f16-pair/{guard-follow-up-64k,expert-pair/64k.json}`.
