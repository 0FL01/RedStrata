# GOAL: H-qwen4-uma-prefill-roofline-gfx1103

Target: Radeon 780M (phoenix-nxm, Ryzen 7840HS, gfx1103, 32 GiB RAM, ROCm 10.2 / LLVM 24).
SSH: `ssh stfu@192.168.76.144 -i ~/.ssh/laptop`.
Baseline: original UD-IQ3_S, Q4_0 KV, 200K capacity, ROCm 10.2, native MTP, PLE direct SSD.

Milestones (not caps or stop conditions):
- Prefill: 400 -> 500 -> 700+ tok/s (from ~286 tok/s fresh 32K baseline)
- Decode: 40-45+ tok/s (from ~35-38 tok/s decode)

Scope:
- P0: RECON & current baseline (actual production ELF, config, dispatch paths, fresh 32K prefill without prefix cache, achievable compute roofline at current power profile).
- P1: UMA-native prefill (direct role-pointer MMQ on HIP, GGUF page registration before prefill, GPU-native expert grouping/routing, eliminate 120 GB logical expert copies & packed buffers, single backing across PP/TG).
- P2: Grouped IQ WMMA kernels (R9V, deepbeepmeep/kernels, Strata-rdna3, AaronWangTT/llama.cpp; weight-stationary grouped WMMA adapted to gfx1103 ISA; fused gate/up/SiLU/quant; eliminate FP16->FP32->Q8 intermediate passes; typed output).
- P3: QSA prefill (gfx1103 WMMA scoring, sparse attention, fused score->selection, grouped query rows, shared KV block reads, pfvalu/pfkeep/pfplanar/pfslice/pfq8).
- P4: GDN prefill (measure existing `STRATA_GDN_CHUNKED=1`, `STRATA_GDN_HEAD`, `STRATA_GDN_PP`, `STRATA_GDN_NOY`; WY-form chunked GDN, phased scan, register-tiled Gram stage, PR #8024, fused conv+SiLU+L2 norm).
- P5: Dense prefill, HC & MMQ tiles (upstream PR #8022/#8023, issue #8019, `wmma_gemm.cu`, small-row HC GEMV/inject, shared activation quantization).
- P6: PP->TG lifecycle & dynamic memory (re-evaluate prompt chunk size 4096/8192 after UMA-native prefill, batched native NextN prompt path, scratch reuse).
- P7: Transfer prefill R&D back to decode (few-token WMMA verifier, cheap W3/W4 marginal rows, weight reuse across speculative rows, target-anchored native MTP chain, offline predictive width selection).

Rules:
- Separate git worktree; never disturb parallel RX 6700 XT R&D.
- Commit and push verified gains to `origin/main`, build production binary, verify E2E (long context, native MTP, SAVE/RESTORE, HTTP), keep rollback deployment.
- Max 2 `@general` subagents concurrently; use `@general` for deep RECON, independent prototyping, and adversarial review.
- Separate exact vs approximate experiments; validate approximate with logits, NLL/KL, long-context retrieval, code/AgentOps, and native MTP acceptance.
