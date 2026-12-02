# Zen4 + RDNA3 cooperative draft execution — request and initial plan

Use the Ryzen 7 7840HS and Radeon 780M `gfx1103` in `phoenix-nxm` as a single heterogeneous inference engine for DFlash2 and multi-token Inkling. Investigate compute placement, overlap, memory placement, cache locality and APU power. Use AVX-512 VNNI, BF16 and VBMI/VBMI2 where they pay; do not restrict the work to moving the entire drafter to the CPU. Review recent commits and prior goals before choosing experiments.

## P1 — Cooperative BF16 draft attention (start here alongside P2)

Geometry: five layers, eight query positions, 32 Q heads, eight KV heads, D=128, SWA=2048. User's five-layer leaf pilot: GPU FP32 **10.377 ms**, CPU BF16 four cores **5.875 ms**, eight cores **3.660 ms**, six CPU and two GPU KV groups with eight CPU cores **2.745 ms**; relative L2 error **0.0025974**.

Prototype: host-mapped coherent BF16 shadow KV; K group-major in physical ring order; V transposed BF16 pairs of neighboring key positions for VDPBF16PS. GPU publishes shadow on append rather than copying all KV per proposal. Persistent pinned Q and ephemeral K/V readback followed by a HIP event; GPU starts its GQA groups while CPU handles the rest. QK and PV use FP32 accumulators. Join before output projection; passive OpenMP and physical-core affinity.

User's 8K, 128 greedy IDs, same verifier and 2,468 resident experts: GPU A **17.87 tok/s / 148.27 ms p90**, CPU6/GPU2 **18.33 / 144.37**, CPU8/GPU0 **18.13 / 146.48**, GPU B **18.03 / 147.30**. Identical IDs and **78/144** acceptance across the arms. Proposal median **22.69–23.03 → 20.53 ms**, append about **0.75 ms**. Explore BF16 tiling and GQA reuse, YMM vs ZMM, vectorized softmax, threadpool/affinity, split, buffers and synchronization; compare GPU BF16/WMMA rather than requiring CPU offload. Donor: [ik_llama.cpp IQK at `02bc41b`](https://github.com/ikawrakow/ik_llama.cpp/tree/02bc41b191f2dddbfa8697b507304408956fb6c5/ggml/src/iqk), `fa/iqk_fa_128_128.cpp`, `fa/iqk_fa_templates.h`, `FlashQKbf16`, `FlashAttnBF16`.

## P2 — Full vocabulary head (GPU path first)

Reuse the target engine's `native_rdna3_q5_head()` in `src/poly/dflash2/runtime.hip`, with packed activation scratch. User's M=3, 200,058-row real Q5_K head: native GPU MMVQ **10.425 ms**, specialized GPU **6.244 ms**, all 600,174 FP32 outputs bitwise equal. CPU 12% / GPU 88% on four CPU cores **5.387 ms**, 47/48 top-16 candidates match. Then test small CPU partitions and local top-k merge; large CPU partitions lost. Investigate weight-stationary VNNI, CPU Q8_K vs GPU Q8_1, dynamic scheduling, shared bandwidth and numeric/selector effects.

## P3 — CPU VNNI small-M projections

User's all 45 backbones at M=8: **88.32/45.62/26.34/12.87 ms** at 1/2/4/8 CPU cores. At eight cores: Q4_K gate **0.455 ms**, Q6_K down **0.418 ms**, BF16 selector hidden **0.047 ms**. With `GGML_NATIVE=ON`, ggml-cpu already emits VPDPBUSD, VDPBF16PS and VPERMB. Look at weight-stationary decode-once GEMM, VNNI accumulation, packing, fused gate/up and CPU/GPU splits of independent Q/K/V and gate/up, not just whole CPU backbone. Use VBMI codebook kernels if trying IQ formats. Donors: [PolyStrata x86 quant at `6864a41`](https://github.com/simplexai-labs/PolyStrata/tree/6864a41cbb95146577f2d53c49c2542239256c46/engine/src/quant/x86) (`dot_avx512.cpp`, `dot_avx512vbmi.cpp`, `act_avx512.cpp`, `tmac_avx512.cpp`) and [`kq_avx512.cpp`](https://github.com/simplexai-labs/PolyStrata/blob/6864a41cbb95146577f2d53c49c2542239256c46/engine/src/kernels/cpu/kq_avx512.cpp); ik_llama.cpp `iqk_gemm_kquants.cpp`, `iqk_gemm_floats.cpp`, `iqk_mul_mat.cpp`.

## P4 — Cache-resident adaptive shortlist

Static shortlist lost acceptance. User's real 1,316-row, M=3 Q5_K decode-once prototype: native CPU **120 µs**, YMM VNNI **70 µs**, ZMM **44 µs**, relative L2 **9.49e-7**. Prior shortlist sizes 938/1,316/4,932 rows correspond to 1.49/2.08/7.81 MB. Test dynamic admission using context and earlier target top-k, L2/L3 locality, CPU top-k and selector correction. Preserve useful acceptance, not just faster logits. Replay full-head results before implementing approximate execution; do not use uncommitted target evidence.

## P5 — CPU-native draft and asynchronous execution

Study `rdna2-rnd/dflash2/reference/`, [ik_llama.cpp #2994](https://github.com/ikawrakow/ik_llama.cpp/pull/2994) and [llama.cpp #33073](https://github.com/ggml-org/llama.cpp/pull/33073). CPU-only is a control and may recover GPU allocation for target experts. Look at fusion/append, asynchronous KV preparation, mapped buffers, device publication and overlap with independent target work. CPU `fc.weight` M4 **0.493 ms** on eight cores; current append about **0.75 ms**, so do not optimize it alone without a new system-level hypothesis. Measure concurrent CPU/GPU bandwidth, energy, clocks, physical cores vs SMT, passive workers and cost-aware scheduling.

## Execution instructions and initial order

- Profile on the host while planning; write temporary C++/HIP and measure using real GGUF, draft activations and inference. Examine ISA, cache, shared bandwidth, CPU/GPU timeline, readbacks and synchronization. Donors are only one part of the evidence.
- Use `general` agents for independent investigation and review, at most three at once per follow-up. Start P1 and P2; progress from RECON to implementation. This plan is a GPS, not rails; gate later experiments on current results.
- Work autonomously: profile, hypothesize, prototype, measure, analyze, implement, E2E, commit/push a deterministic win to main, then establish a new baseline. Reprofile when bottlenecks move; record failures, revisit the explanation and change priorities freely. Keep this goal and the hypothesis ledger current.
- Initial order: P1/P2 reproduce hardware and clean control → specialized GPU head and P1 critical-path prototypes → fixed-placement E2E → new baseline → promising CPU splits or verifier/placement work → P3–P5 experiments guided by the measured bottleneck. Use throughput, acceptance, proposal/verify latency, prefill, long context and memory footprint.
- Build the production binary, commit/push to `origin/main`, deploy winners on Phoenix, verify the live worker binary and HTTP inference. Report measurements, failed approaches, bottlenecks and production state. Phoenix access was provided via SSH; do not store credentials in the repository.
