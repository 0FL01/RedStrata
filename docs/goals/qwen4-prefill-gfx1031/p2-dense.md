# P2: Qwen4 dense prefill on RDNA2

## Existing switches at fixed expert placement

Guarded 4,096-input-ID cold prompt on RX 6700 XT with the deployed binary, original UD-IQ3_S, 512-row
chunks, 2,303 resident experts, capacity 200,000, Q8_0 and direct SSD PLE, native W2. K-quant expert MMQ
was off; each candidate turned on just one dense flag. The two controls bound ordinary run spread.

| Arm | PP tok/s | TTFT s | HC read ms | GDN projections ms | QSA projections ms | Greedy output |
|---|---:|---:|---:|---:|---:|---|
| control first | 268.58 | 15.411 | 1447 | 1624 | 861 | 36 IDs |
| `STRATA_RDNA2_SGEMM=1` | 249.46 | 16.580 | 2930 | 975 | 675 | first change index 30, 220→2972 |
| `STRATA_HIP_PROMPT_F16=1` | 317.72 | 13.048 | 2170 | 559 | 498 | 27 IDs; first change index 23, 16→18 |
| `STRATA_DENSE_MMQ=1` | 270.21 | 15.316 | 1218 | 1584 | 835 | 27 IDs; first change index 23, 16→18 |
| control last | 245.55 | 16.933 | 1606 | 1620 | 1341 | 36/36 match first control |

The dense-MMQ screen actually enabled its dispatcher but left the two K-quant gates in effect: a matrix
needs a supported type (Q5_K/Q6_K require `STRATA_MMQ_KQ=1`) and safe full K tiles. A blanket SGEMM
switch saves GDN/QSA time but adds ~1.5 s of HC read time in this run; dense-MMQ's PP is within ~1% of
the better control. FP16 output is faster here but not an exact output replacement. Do not select any of
these as a default from this screen. Evidence: `run/prefill-p2-dense/{guard,result.json,*.log}`.

## Shape-local rocBLAS screen

Used `tools/hip/tune_rocblas.cpp` on gfx1031, rocBLAS `5.4.0.ad84daa81c`. These are **real Qwen4
shapes, synthetic inputs**. The tuner compares each FP16-in/out, FP32-compute candidate against the
default FP16-out solution within its tolerance and checks output stride padding. This is not a comparison
against the production FP32-out path. It does not qualify use on the real projector/model or across SDKs.

| T | Out × in, ldy | Role | Default → best ms |
|---:|---|---|---:|
| 512 | 256×8192, 256 | HC down | 0.7544→0.2229 |
| 512 | 4×8192, 4 | HC injection | 0.7462→0.0632 |
| 512 | 8192×256, 8192 | HC up | 1.0492→0.1344 |
| 512 | 8192×2048, 8192 | GDN QKV | 1.0210 (keep default) |
| 512 | 4096×2048, 4096 | GDN gate | 0.5829→0.5385 |
| 512 | 32×2048, 64 | GDN decay/update | 0.1840→0.0307 |
| 512 | 2048×4096, 2048 | GDN out | 0.7158→0.5949 |

The FP16 candidates show shape-specific headroom, especially HC up and injection, but the table
cannot fix loss from globally narrowing outputs to FP16. Keep the table in the run directory; if a leaf
with the production rounding contract becomes worth testing, replay captured activations and original
weights and measure that leaf before another engine sweep. No tuning table or mode was deployed.

## Native HC input conversion experiment

The original native HC path writes normalized FP32 and a 16-bit image, then casts the FP32 buffer
to the FP16 the GGUF projection expects. A private candidate wrote normalized FP32 and native
FP16 in one kernel. On a T512 replay repeating two real target residuals with original layer-24
gamma, both arrays match byte-for-byte; the leaf goes **129–139→70 µs**. Even all 80 HC reads per
chunk give ≤5.5 ms of benefit at that measured rate (well below 1% of baseline prompt wall).

The full 4K two-by-two original model comparison does **not** stay exact: first difference at output
index **30** (`220→2972`), then index 34 (`13→332`), reproducible across both candidates, with matched
control tapes. PP **273.97/272.04→276.30/276.57** and HC bucket **1468/1443→1405/1398 ms**.
The arithmetic change could be in the hardware cast versus the reference bit conversion or kernel
code generation; the small leaf alone does not localize it. Leave this variant unshipped; the
guarded command returned 1 for the deliberate ID comparison, not for a GPU fault.
`run/prefill-p2-dense/{hc-act.log,fused-hc-act.patch,fused-hc-*.log}`.
