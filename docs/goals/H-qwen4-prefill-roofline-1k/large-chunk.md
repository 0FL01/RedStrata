# Large prompt chunks with MMQ arithmetic: ~900 tok/s without new code

## Change of route (2026-12-05)

The operator asked for aggressive prefill optimizations, with production back on Qwen4. The earlier
rounds held the chunk at T512 and the production FP16/FP32 arithmetic fixed. This round drops both
constraints and measures the two together. The engine already supports larger chunks: it lends
expert-cache slots to the prompt path (`plan_lend`) and returns them for decode.

Phoenix, RX 6700 XT `gfx1031`, Ryzen 7 5700X, PCIe 4.0 x16, deployed `96e246b9` binary unless
noted, original split UD-IQ3_S, 200,000 cells, Q8_0 K/V, direct SSD PLE, native MTP W2,
`--expert-cache 2048` (2,303 slots). Guarded, one pass per arm, service stopped. "Fast" means
`STRATA_MMQ_KQ=1 STRATA_DENSE_MMQ=1` (MMQ for the K-quant experts and the 550 dense products).

## Chunk size, 16K tape

The first 16,384 IDs of the 64K C++ tape (16,383 prompt rows, one verifier anchor), 32 new IDs.

| Arm | Chunk | PP tok/s | Prompt ms | Expert DMAs | Lent slots | Greedy IDs |
|---|---:|---:|---:|---:|---:|---|
| Production arithmetic | 512 | 288.70 | 56,747.9 | 209,057 | 261 | differs from fast at index 5 |
| Fast | 512 | 560.83 | 29,212.0 | 209,121 | 264 | reference |
| Fast | 2,048 | 884.28 | 18,526.9 | 71,096 | 950 (1.34 GiB) | same as fast T512 |
| Fast | 4,096 | **926.77** | 17,677.5 | 37,216 | 1,367 (1.93 GiB) | same as fast T512 |

The three fast arms give the same 32 IDs, and on the prose test below fast T512 and T4096 write
byte-identical first-window logits (248,320 floats). That is parity on these prompts, not a proof
for every chunk or internal state. Production T512 and T4096 differ (KL 1.87e-4 below); the cause
(for example rocBLAS solution choice by shape) was not isolated.

## 64K tape

| Arm | PP tok/s | Prompt ms | Expert DMAs | Greedy IDs (32) |
|---|---:|---:|---:|---|
| Production T512 ([P0](recon.md)) | 278.40 | 235,401 | 850,390 | reference |
| Fast T512 ([P0](recon.md)) | 548.93 | 119,388 | 850,761 | index 30 `220→2972` (also 34 in the 36-ID run) |
| Fast T4096 | **895.41** | 73,189.7 | 148,864 | matches the first 32 fast T512 IDs |

Fast T8192 did not finish: that chunk does not borrow slots, allocates its own buffers and took free
VRAM to 1,526.58 MiB, below the guard's 1,536 MiB floor (1,502.68 MiB at the final check). T4096 is the measured setting.
1,000 tok/s on this tape needs 65.535 s, i.e. 7.65 s (0.117 ms/token) less than T4096.

## Where T4096 spends its time (16K, rebuilt `main` 072b2694)

The `main` build has the same Qwen4 sources as `96e246b9` (later commits touch Inkling only) and
gives the same 32 IDs at 917.81 tok/s. `STRATA_PREFILL_TIMING=1` (906.16 tok/s with timing):

| Bucket | ms | Share of 17,376 ms GPU timeline |
|---|---:|---:|
| HC read | 2,789 | 16.1% |
| GDN projections / recurrence / out proj / conv+gates | 2,115 / 1,068 / 794 / 157 | 23.8% |
| QSA projections / select / attention | 1,155 / 316 / 2,015 | 20.1% |
| Expert gate/up / down / dequant / combine / gather | 1,871 / 1,010 / 514 / 322 / 49 | 21.7% |
| Router + shared | 998 | 5.7% |
| Embed + steps | 1,927 | 11.1% |
| `wait copy` | **21** | 0.1% |
| QSA indexer / host grouping / PLE | 1 / 42 / 213 | 1.5% |

The compute stream's `wait copy` bucket was 21 ms (0.12%) in the timed run: at T4096 each
nonresident expert of a layer is copied once per 4,096 rows instead of once per 512 (37,216 DMAs,
128.6 ms host staging). The host timer reports **2,509 ms** after each chunk, mostly the native
NextN prompt append; the phase timer carries marks across chunks, so part of that gap can also
appear in `embed+steps`. The same build without `--native-mtp` reads the
tape at **1,055.23 tok/s** (15,525.6 ms) with the same 32 IDs, so the NextN prompt path costs
~2.3 s per 16K rows (0.14 ms/token). `NativeNextn::append_prompt` batches the step setup but still
enqueues per-row work: embedding, norms, `eh_proj` and HC read as single-row MMVQ, then
`qsa_nextn` with no output, which returns after writing K/V and indexer keys. Batching that
remaining per-row work over the chunk is the next replacement.

## Quality checks against production arithmetic

The native pack never runs the token loop, so `--dump-logits` does not apply. Two diagnostics of
the deployed binary serve instead: `--spec-follow` forces a continuation through the verifier and
counts positions whose argmax differs from it; `STRATA_DUMP_FIRST_LOGITS` writes the first window's
logits over the state the prompt path left. The first window is T1 in every arm, before any
draft, so the KL column isolates the prompt state. The miss count does not fully: native MTP drafts
still decide the verifier window shapes before the forced IDs replace the output (code: 333 vs 335
rounds, 179/332 vs 177/334 drafts accepted).

| Text, prefix + forced continuation | Arm | Forced positions whose argmax ≠ text | First-window KL(prod‖arm) | max abs Δlogit |
|---|---|---:|---:|---:|
| Prose (`docs/`), 8,192 + 512 | Production T512 | 214/512 | 0 | 0 |
| | Production T4096 | 214/512 | 1.87e-4 | 0.555 |
| | Fast T512 | 214/512 | 2.93e-3 | 1.390 |
| | Fast T4096 | 214/512 | 2.93e-3 | 1.390 |
| C++ tape, 16,384 + 512 | Production T512 | 186/512 | 0 | 0 |
| | Fast T4096 | 182/512 | 2.57e-2 | 1.060 |

Top-1 on the prose first window: 0.9929 vs 0.9973; on the code first window (flatter, top-1
0.2814 vs 0.2771) the same token. Over 1,024 forced positions the fast path misses the text 396
times vs 400 for production under this speculative follow procedure. This is a top-1 proxy and two
KL samples, not a perplexity or graded task result, and it is not bit parity.

## Production

Deployed 2026-12-05 as `~/.local/share/strata-deployments/qwen4-pp1k-96e246b9`: the same binary
and files as `qwen4-prefill-96e246b9`, with `--prefill 4096`, `STRATA_MMQ_KQ=1` and
`STRATA_DENSE_MMQ=1`. The previous env is kept as `server.env.pre-pp1k-*`. After load,
2,821 MiB VRAM is free; the prompt path may borrow up to 1,367 slots (1.93 GiB), sized to the
segment. An HTTP request with 15,759 prompt tokens and 40 generated tokens took 18.16 s at the
client; the engine log reports 17,230 + 899 ms for its two phases.

Receipts: `polystrata-runs/qwen4-pp1k-20261205/{s1-16k,s2-64k,s3-16k,f-prose,f-code}` on Phoenix.
