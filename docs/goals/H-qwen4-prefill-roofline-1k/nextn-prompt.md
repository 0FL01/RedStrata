# Batched native NextN prompt append: past 1,000 tok/s at 64K

## What was slow

With MMQ and 4,096-token chunks ([large chunks](large-chunk.md)), the 16K tape read at 917.81 tok/s
with native MTP and 1,055.23 tok/s without it. The difference, ~2.3 s per 16K rows, was the NextN
block's prompt append. `NativeNextn::append_prompt` handled every prompt cell separately: token
embedding, two RMS norms, `eh_proj` and the HC read as single-row MMVQ, then `qsa_nextn` up to the
indexer append (prompt rows need no attention output, so it returned there). The opt-in
`STRATA_NEXTN_PROMPT_CHUNK=1` only grouped the step uploads and synchronized every 64 rows.

## Replacement

`Prefill::nextn_prompt` (commit `3d3285b1`) runs the same steps for a whole chunk with the prompt
path's batched building blocks, on its stream and idle scratch region:

1. Gather the chunk's token embeddings (image rows go up through the pinned ring).
2. The single-row RMS-norm kernel per token: one gamma row for the embedding, one per stream for the
   preceding target rows (the block's sealed residual for the first row).
3. `[e | h_s]` for each stream, one `eh_proj` product over chunk × 4 rows.
4. The trunk's HC read for native quantized weights, mixed input only (no inject or write-back).
5. K, V and raw indexer-key products, K norm and RoPE, `kv_append`, the batched indexer append.

`NativeNextn::prompt_begin/prompt_end` lend it the block's weights, state and residual. Both chunk
callbacks (CLI and serve) use it; the per-row `append_prompt` remains only as the fallback for a
decline (no scratch region or GGUF-form embedding). The staged 64-row loop and
`STRATA_NEXTN_PROMPT_CHUNK` were removed; the single-row path now always uses the existing pair pack
kernel instead of eight copies (documented as the same bytes; draft counts below are unchanged).

The products are MMQ instead of per-row MMVQ, so the NextN K/V and indexer keys differ slightly
from the old path and drafts can differ. Target tokens cannot: drafts are verified greedily.

## Results

RX 6700 XT `gfx1031`, original split UD-IQ3_S, 200,000 cells, Q8_0 K/V, direct SSD PLE, native MTP
W2, `STRATA_MMQ_KQ=1 STRATA_DENSE_MMQ=1 --prefill 4096`, guarded, the same build with the old path
selected by a temporary switch (removed before commit).

| Tape | New IDs | Old path PP | Batched PP | Target IDs | W2 drafts accepted (old / new) |
|---|---:|---:|---:|---|---|
| 16K | 256 | 916.82 | 1,028.87 | all 256 equal | 109/146 / 110/145 |
| 16K, final build | 256 | — | 1,008.34 | equal to old | 109/146 |
| 64K | 36 | 914.62 | **1,056.67** | all 36 equal | 16/18 / 16/18 |

The final build (old path deleted) repeated 16K at 1,008.34 tok/s; the 2% spread between the two
16K runs of the batched path is run-to-run. `STRATA_HIP_PROMPT_F16=1` also runs (801.37 tok/s, not
a candidate). A first version faulted on the GPU: `native_gr_rms_norm_weighted` reads one gamma row
per row, so the per-token norms must use its `_multi` form. An independent review then found three
defects (the BF16 low part on the FP16 path, pageable image uploads, no stream drain on error
exits), all fixed before the commit.

## Serving checks

Deployment `qwen4-pp1k-3d3285b1` (binary SHA-256 `31f338bc…`), HTTP on the same host:

- 15,759-token prompt: 16.07 s including 48 generated tokens; the same prompt later gives the same text.
- Warm appends with the generated reply sent back: 15,851 / 15,913 / 15,941 cached tokens; the last
  turn added 6,408 new tokens in 8.20 s including 65 generated tokens.
- A 64×64 two-color PNG: "Red and blue."
- SAVE 15,812 cells (277.8 MB, 3.0 s), an unrelated 7,034-token prompt, RESTORE (0.22 s), next turn.
- STOP by closing a streaming request 4 s into a ~25K prompt; the next request answers normally.

Receipts: `polystrata-runs/qwen4-pp1k-20261205/{n1-16k,n2-16k,n3-64k,n4-16k,v1-serve,v2-warm}`.

## Profile after the change (64K, `STRATA_PREFILL_TIMING=1`)

1,032.44 tok/s with timing on. GPU timeline 63,357 ms vs 63,393 ms wall: the prompt path is now
GPU-bound; the host spends 555 ms after chunks (the batched NextN append) and 359 ms waiting.

| Bucket | ms | ms/token |
|---|---:|---:|
| GDN projections / conv+gates / recurrence / out | 8,415 / 620 / 4,271 / 3,385 | 0.255 |
| QSA projections / select / attention | 4,759 / 2,087 / 8,481 | 0.234 |
| Expert gate/up / down / group gather ("dequant") / combine / gather+grouping | 7,457 / 3,995 / 2,059 / 1,165 / 369 | 0.230 |
| HC read | 11,023 | 0.168 |
| Router + shared | 3,769 | 0.058 |
| PLE / embed+steps / `wait copy` | 855 / 555 / 86 | 0.023 |

With MMQ on, the "dequant" bucket is the copy of each expert into the group buffers, not FP16
dequantization. Existing same-bytes knobs on the 16K tape, one pass each: base 1,048.94 / 1,041.41,
`STRATA_MMQ_DIRECT=1` 1,057.28, `STRATA_MMQ_GROUP_SORT=1` 1,063.38 tok/s, all with equal IDs. That
is within ~1–2% of a base spread of 0.7%; not adopted without repeats. The next candidates are the
HC read (two separate input quantizations for down and inject, FP32 and FP16 copies of the
normalized rows) and the GDN and QSA products, each about a quarter of the time.
