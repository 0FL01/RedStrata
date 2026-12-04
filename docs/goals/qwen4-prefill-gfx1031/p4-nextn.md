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
