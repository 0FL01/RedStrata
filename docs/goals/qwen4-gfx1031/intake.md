# Original-shard intake on Phoenix, 2026-12-04

## Text smoke and how to repeat it

Build `strata` with `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1031`
on the working TheRock 7.13 SDK. This checkpoint used `-DSTRATA_PREFILL_MMQ=ON` and the existing ggml pin.
`SHARD1` is the original UD-IQ3_S file ending `-00001-of-00002.gguf`; its other shard is found by name.

```sh
python tools/iq_pack.py --gguf "$SHARD1" --out "$PACK"
python tools/make_profile.py --no-base --n-layers 40 --n-expert 256 --out "$PROFILE"
python rdna2-rnd/scripts/run_guarded.py --output "$RUN" -- "$BUILD/strata" \
  --pack "$PACK" --native "$SHARD1" --expert-profile "$PROFILE" --expert-cache 3072 \
  --spec 2 --mtp-max-t 1 --suffix-draft 0 --adapt-every 0 \
  --max-context 4096 --prefill 32 --ple-io mmap --max-new 22 --eos-ids 248046 --stats \
  --tokens 248045,846,198,3710,369,220,16,22,2942,220,16,24,30,21134,25899,13,248046,198,248045,74455,198
```

`--spec 2` allocates the native verifier; `--mtp-max-t 1` makes the one-shot driver actually use W1. The
prompt asks `What is 17 times 19? Answer briefly.` Target-only greedy, 20 prefilled prompt IDs plus one anchor,
4,096 capacity with FP16 KV, 3,455 filled slots (4.87 GiB, sized by bytes), no adaptive swaps. With original
Q6_K output, 1,283.86 MiB native trunk matrices and a 14.45 GiB expert arena, it answered **323** and stopped at
EOS, 20 output IDs. In one run: PP **32.43 tok/s** (616.7 ms), TG **34.72 tok/s** (576.1 ms), TTFT **809.4 ms**,
R4 cache hits **2,106/4,461** as reported by the driver. This is a startup/short-text smoke, not a prefill load
test, a tuned profile or an MTP result. Local log: `run/guard-redstrata-w1/command.log`.

```text
248068 16 22 23985 220 16 24 283 220 18 17 18 13 248069 332 18 17 18 332 248046
```

## Target-only W2 accept/reject check

With the same prompt and placement profile, run W1, use its output IDs as `--spec-oracle`, then run once with
those drafts and once with `--spec-corrupt 1`. `--spec-oracle` supplies draft inputs, not forced target output.
Adaptation remains off; the default native PCIe share is 0.55. No built-in MTP is active in any arm.

- W1: 20 IDs through EOS, 0/0 drafts. It reproduced the IDs above on a second guarded run.
- W2 given the W1 IDs: 10/10 accepted, all 20 output IDs match W1.
- W2 corrupting every supplied draft: 1/16 accepted (the changed draft matched once). First different output
  is index **14** (0-based): W1 ID `332`, reject ID `18`. The reject arm still answers `323` but ends at 18 IDs.

The default placement fails the rejection gate. A fixed resident table is not fixed expert placement: the
PCIe/CPU planner sees a different miss mix when a second row is present. With `--pcie-frac 0` and
`STRATA_IQ_MT_MIN=1`, all three arms produced the same **18 IDs through EOS**, with 9/9 accepted in the
accept arm and **0/17 accepted** with corruption. This qualifies the short fixed-placement ID witness, not
logical state equality or the default mixed-placement policy. Local evidence:
`run/guard-redstrata-verify-w2/command.log` and `run/verify-{w1,accept,reject}.log`.
Fixed placement evidence: `run/verify-fixed-misses/guard/command.log`.

## Isolated PLE gather

On the same desktop, tokenize 4,096 source-code IDs, hash with shard 1's PLE metadata, and gather all rows of
the original shard 2 using the existing `PleTable`. Direct mode used 32,768 row slots (~2.25 MiB raw row
payload capacity); mmap was unlocked. Two Direct/Mmap legs in D-M-M-D order, each repeating the same IDs three
times, with no system cache flush. All gathers matched byte-for-byte as FP32 output.

| Path | Opening pass across new handles | Two immediate repeats per handle | Faults on opening pass |
|---|---:|---:|---:|
| Direct | 218.5–302.7 ms | 38.2–40.9 ms | 1,862–4,301 minor, zero major |
| mmap | 100.7–373.8 ms | 54.1–55.7 ms | 31,033–33,366 minor, zero major |

Direct opened with 0% row-cache hits and ~141.3 MB of SSD reads. Peak process RSS was 93 MiB after the first
Direct leg and 223 MiB after the first mmap leg; it is a cumulative high-water mark, not a full model budget.
Do not treat the opening passes as cold or select an inference default from this isolated run. Follow-ups
need memory pressure, TTFT and the actual prompt and per-token access pattern. Local evidence:
`run/ple-gather.cpp`, `run/ple-code-4096.txt`, `run/ple-gather.txt`.
