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

Capture a full actual 512-row chunk under both gates. Use identical input activations and original packed
expert rows from a recorded group for hot MMQ/FP16 microbenchmarks, separating gather, quantization and
matmul. Price the already-enabled path first, then decide whether a resident pointer table still matters.
Run the adjacent 32K arm pair without capture fences before considering a Qwen4-only production change.
