# P4: exact NextN prompt append

## First discriminator: stage immutable steps, retain single-row math

Instead of synchronizing after every draft cache append and every private residual copy, submit the
original cache-only operations on the same stream against immutable step and position records. Row `t`
consumes the current ID (or the projected image row) and the target residual for the preceding cell.
Only the final residual needs a private copy. Keep the stream fence before the callback returns and
never publish a partially written frontier. The decode, short verifier read and session v2 format are
unchanged. This is batching publication and synchronization, not yet batching the actual projections
or Q8_0 and indexer kernels.

On gfx1031, the first prototype (before combining the eight `[e | h]` copies) passed paired state/restore
tests. It matched full SAVE bytes and both live hashes at the first QSA discard boundary, frontier
**2,051**, and on an image tool return, frontier **149** with 60 projected rows straddling a chunk
boundary. The continuations emit the same 22 and 15 IDs, respectively, including after fresh-worker
restore into the other mode. The changed-image cache miss and STOP/reset witnesses passed.

| Cold prompt | Serial → staged callback | Serial → staged prefill | Greedy output |
|---|---:|---:|---|
| 4K | 2,183 and 874 ms → 734 and 735 ms | 223.89 and 272.25 → 268.27 and 266.04 tok/s | 36/36 on all arms |
| 32K (one pair) | 7.166 → 5.630 s | 258.72 → 269.27 tok/s | 36/36 |

4K wall times overlap with the good serial control; the first serial process is a slow sample. Do
not use the ABBA mean as a repeatable wall gain. 32K TTFT **126.810→121.853 s** is one pair and fell
more than the callback reduction; do not attribute its whole change to NextN. Both use the production
200,000-cell budget, fixed expert placement, Q8_0 and direct SSD PLE, with the K-quant MMQ gate off.
`run/prefill-p4-nextn-chunks/{guard-v2,state-results.json,time-*.log}`.

## Price the remaining host copies

The next experiment packs `[e | h]` via one device kernel during staged prefill only. Standalone
device-copy replay on gfx1031 used the FP32 buffer layout and recorded mixed activations as byte inputs,
not a full model forward pass. Over 8,000 repeated calls per arm, all **16,384 FP32 values** were bit
identical. Device-event span per row: **26.947/26.902 µs** for eight asynchronous D2D copies vs
**3.505/3.500 µs** for the packed kernel; host submission **20.062/20.028 µs → 0.887/0.961 µs**.
These events include the effect of queue feeding; this is not isolated bandwidth or a model speedup.
`run/prefill-p4-nextn-pack/pair-copy-probe.log`. Recheck model state with the packed version before
qualifying it.

## Packed prototype check

Both HIP geometries build; the four guarded q4-lite K/V, QSA and snapshot tests passed. The packed
prototype repeats both v2 state/SAVE and fresh-restore witnesses above, including the actual image tool
result and STOP/reset. The clean 4K ABBA still has 36/36 matching IDs. Callback **872 and 871 → 695 and
634 ms**; PP **253.31 and 226.66 → 271.75 and 224.43 tok/s**. PP spread overlaps, so this is evidence
of repeatable callback savings, not a 4K engine speedup. Run the final packed candidate on longer contexts
before changing production. `run/prefill-p4-nextn-pack/{state-results.json,guard,time-*.log}`.

A separate native-service task pair at 4K, starting from the same 200,000-cell settings, qualified the
outputs across cold math, warm follow-up and a replayed tool call with a new image from the original
projector. The cold and warm answers are `323` and `357`; the tool-return answer names green. Raw IDs,
finish/reuse and offered/accepted counts match on all three steps. Times are first native ID, not SSE
first visible text, and exclude loading the engine. A single pair does not bound wall variation.

| Step | Fresh / reused IDs | Serial → staged PP tok/s | Serial → staged first ID s | Time to completed answer s |
|---|---:|---:|---:|---:|
| Cold 4K | 4,096 / 0 | 269.65→278.76 | 15.237→14.742 | 16.023→15.525 |
| Warm append | 491 / 4,131 | 260.81→264.55 | 1.910→1.884 | 2.271→2.242 |
| Vision tool return | 121 / 4,639 | 128.06→128.52 | 0.974→0.971 | 1.016→1.016 excluding projector |

Image encoding alone (new CPU worker per arm) took 2.032/1.627 s; do not attribute its variation to
NextN. The short answer accepted no drafts in this particular tool turn (0/1 both arms); the separate
SAVE/RESTORE image witness did accept native drafts. `run/prefill-qualification/p4/4k.json`.

At 32K the final packed candidate saved **0.953 s** in the callback (**6.755→5.802 s**). One paired
cold PP was **270.23→270.74 tok/s**, first ID **121.308→121.080 s**. Warm append and image tool return
also matched all IDs and counters and answered correctly; native first-ID times **1.968→1.938 s** and
**0.980→0.973 s**, respectively. The callback win persists; this cold wall result on its own is flat.
`run/prefill-qualification/screen/32k.json`.

A separate real-weight MMVQ leaf compared two T4 products to T8 on the original 4,718,592-byte
`blk.40.nextn.eh_proj`. Inputs are two different target residuals read from the text and image SAVE
trailers, normalized with the original gamma and paired with real token embeddings. All **16,384**
FP32 values match; quantize+product **75.4–76.0→61.1–61.2 µs per two cells**. This prices one leaf, not
cache append or whole-model speed. T8 buys about 7 µs/cell there; move the whole path only if that can
pay for the extra input/KV staging and complexity. `run/prefill-p4-nextn-pack/eh-width.log`.

**Writer-only budget.** Using the same float inputs for both paths, the existing grouped Q8_0 and
indexer writes match the scalar cache codes, scales, pools, tail, dead and cursor bytes at 8, 32 and 64
cells starting at 0 and 2,048. Inputs are slices of captured real layer activations, not projected
draft K/V or complete draft state. At 64 cells, **495–496→86–97 µs** with the ordered index writer
and **14–18 µs** with the parallel index writer. This excludes projections and any new scratch or
copying; it does not qualify an end-to-end change. `run/prefill-p4-nextn-pack/kv-write.log`.
