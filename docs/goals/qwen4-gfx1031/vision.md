# Original F16 vision projector, initial RedStrata check

`tools/vision/qwen4_vision.py` runs on CPU using Pillow and NumPy/BLAS. The original
`mmproj-F16.gguf` is mapped read-only; F16 weights widen losslessly for FP32 arithmetic as each multiplication
uses them. It does not import or link a second language engine. The model's [official vision config and
processor](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920)
specify the patch/merge geometry and tower activation. The Qwen4 model inherits the Qwen3-VL spatial merge,
learned-position interpolation and axial image RoPE. The worker keeps that vision geometry separate from
RedStrata's text M-RoPE. This qualifies the real artifact and observed task, not cross-backend numerical parity.

Point the existing server configuration's `vision` section at the executable script and original projector:

```json
{
  "exe": "/absolute/path/to/RedStrata/tools/vision/qwen4_vision.py",
  "model": "/path/to/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
  "mmproj": "/path/to/mmproj-F16.gguf",
  "gpu": false,
  "threads": 8,
  "max_tokens": 300
}
```

Use the tokenizer directory with `chat_template.jinja` exported by `tools/iq_pack.py` from that same model.
For this template, the API keeps its `high` and `xhigh` distinct, maps `medium` to `high` (the template has
no medium), and lets the template order text-only tool results while preserving the original order of
image-bearing tool results. The same template is used by Chat Completions, Messages and Responses.
Thinking requests default to temperature **1.0**, `top_p` **0.95**, `top_k` **20**, `min_p` **0.0**,
presence penalty **0.0**, and repetition penalty **1.0**. Explicit request settings (including greedy
`temperature: 0`) still override defaults. This does not change Flash-Next or non-thinking requests.
Phoenix production sets `"reasoning_effort": "high"` at the top level of the Qwen4 run config, outside
`args` and `sampling`. The original template also defaults to `high` when no effort is passed. The configured
default renders `Reasoning effort is set to high.`, not `xhigh`; an explicit request can still override it.
Run `python -m serve.server --engine strata --host 127.0.0.1 --config PATH`; the vision section adds
`--vision` to engine args. For the cold-replay MTP path on one GPU use `--native-mtp --spec 2 --prompt-cache 0`;
`--mtp-max-t 1` is the matched serial control. Greedy and ordinary sampled requests can speculate. With
bias, active repetition/presence/frequency penalties or a draft probability floor, the server stays at W1.
Use `--prompt-cache 1` to reuse the complete live prefix and enable whole-live-prefix SAVE/RESTORE.
With [`--native-turn-cache`](../2026-12-06-qwen4-long-horizon.md), a changed last reply can also restart from
one verified prompt-end checkpoint, and a retry can reuse a committed prompt after STOP. This does not
support periodic checkpoints, parked conversations or batch slots. You can run the worker directly with
`ENC image.png output.sve` and `QUIT` on stdin.
For new engine runs use `--kv q8_0 --ple-io direct` in the engine's `args`; the original vision result below
predates that scope update.

## Checked on Phoenix

- 96×64 asymmetric RGB image with `--min-tokens 1 --max-tokens 64`: 24 raw patches, a **3×2** merged grid,
  six finite 2048-wide rows and **49,172 bytes** per SVE1 record. Two outputs matched exactly. Setup and two
  encodes took 2.13 s together, peak RSS ~1.01 GiB across the worker process. These are one fixture and one run.
- Guarded local HTTP test, RX 6700 XT target W1, fixed expert placement, original IQ3_S shards and F16 projector,
  320×192 color swatches, 40–64 image-token bounds. An image-only change with identical user text returned
  **green → red → green** (99 input IDs and two output IDs each). The two green requests' live GDN, PLE,
  pooled QSA and K/V hashes matched bit-for-bit; red differed. The reported trunk cache hit count was zero in
  all three requests. Wall times were 4.58 s, 2.61 s and 1.05 s including API preprocessing/execution; the
  third picture could reuse the encoder's file. This is not a cache restore or MTP result.

Local evidence: `run/vision-native/{asym.sve,projector.log,http-proof.py,responses.json,engine.log}` and
`run/vision-native/guard-strata/`. No alternate weights or runtime were used.

## Native W2 with projected rows (Q8_0 and direct SSD)

Guarded `GEN`/`GENI` on Phoenix with Q8_0, original engram via direct I/O, 4,096 context capacity,
fixed expert placement and 32-row prefill (forced batched prompt path). The original projector encoded
both 320×192 swatches as 60 rows on a non-square grid. Each 91-ID prompt split the image over chunk
boundaries. The draft uses the actual projected rows at those cells, not the image placeholder's token
embedding, with the same M-RoPE table as the trunk. W1 and W2 matched all **17** green and **40** red
output IDs. W2 accepted **6/9** and **16/22** proposals respectively. Green stopped at EOS; the red reply
hit its 40-token cap. The same image-pad tape with changed pixels produced a different color response.

Text and an edited arithmetic prompt also matched their W1 IDs. The server accepted in-flight STOP after
prefill progress and after the first decoded token; the next request's IDs matched the original control.
A seeded sampled request matched its W1 control with no draft offers in this initial check. This cold-replay
check deliberately does not claim warm prefix reuse, native restore or the 200,000-token production fit.
Local evidence: `run/native-nextn-serve/{guard,w1-protocol.log,w2-protocol.log,result.json,projector.log}`.

## Native W2 with Thinking Mode sampling

The greedy draft is a guess, not a new output distribution. The target uses the same sampler and
Philox draw keyed by `(seed, cell)` as W1; only exact ID matches are accepted. A rejected candidate's
following draw does not move the draw for the next committed cell. No penalty or temperature is changed.

Guarded same-binary W1/W2 on Phoenix, 4,096 context capacity, two seeds (45 and 237), actual Thinking
sampling values, two text and four image requests: **171/171 output IDs matched**. Text took **21/24**
drafts; images took **40/75**. The seeded active-penalty control stayed at W1 with **0/0** offers; both
images and edited text still passed greedy parity and the STOP witnesses repeated. End-to-end request time
on the four image pairs was essentially flat (individual deltas −70 to +20 ms, one pair per variant,
excluding vision encode); do not infer an image latency gain. Local evidence: `run/native-nextn-sampled/`.

A guarded authenticated HTTP request left sampling and reasoning effort at their defaults, set only the
seed, and sent the green image through the original projector. `/props` reported all six expected values.
The engine answered “Green. The picture is a solid bright green color.” with **21/28** native drafts
accepted, 100 input IDs and 50 output IDs. This was the isolated 4,096-context test server, not the existing
production unit. Local evidence: `run/native-nextn-sampled-http/{engine.log,result.json,guard}`.

## Native live prefix reuse

On the same RX 6700 XT with Q8_0 and direct SSD PLE, retaining the complete native live pair reused
**28/55** text IDs and **86/113** image-prompt IDs. The 18 generated IDs in each continuation matched
that continuation's cold reread. The live state **did not** hash identically to cold prefill: trunk
and draft digests differed when that prefix had previously been produced by decode instead of batched
prefill. These pairs demonstrate output parity for these requests, not byte equivalence between those
two arithmetic paths or disk persistence.

An edited or shorter prefix, `ckpt=0`, and changed image pixels with the same pad IDs and caller key
all caused cold reads. STOP after prompt progress and STOP immediately after `GEN` both cancelled;
the next request restarted cleanly with matching IDs. The opt-in `STRATA_STATE_HASH` adds a
`STATE_HASH_NEXTN` line with committed K/V, the draft index and the pending FP32 target residual.
Local evidence: `run/native-nextn-live/{guard,result.json,engine.log,protocol.log}`.

## Native SAVE/RESTORE across a worker restart

Disk v2 adds the indexed draft K/V entry and **34,820 bytes** for its raw index tail, dead key,
block cursor and pending target residual. The completed pools and their spare travel in the K/V entry.
The legacy v1 format and identity are unchanged. Restore accepts only a whole sealed prefix, not old
periodic checkpoints. The model, engine settings and resolved RoPE table mode must match.

The guarded RX 6700 XT test continued a **2,051-cell** prefix (one cell before sparse discard) and a
**149-cell** prefix containing a real projected image in a tool result. After restarting the worker,
the files re-saved byte-for-byte, the continuations reused all 2,051 and 149 cells, and all **22** and
**15** output IDs and live trunk/draft digests matched uninterrupted execution (stale cells excluded).
The continuations accepted 10/10 and 6/7 drafts. Changed pixels with the same caller key after restore
reused zero cells. A changed RoPE table mode was refused before transfer. The 89.3/65.1 MiB files took
557/237 ms for initial SAVE and 95/78 ms for fresh RESTORE, single observations at these extents.
Local evidence: `run/native-nextn-session/{guard,result.json,*.protocol}`.

## Live state after a real rejected QSA pool completion

In a guarded native server witness on Phoenix, a temporary driver changed the proposal at cell 2,050
to ID 198 without changing the verifier pick. W1 ran `T=1` and W2 ran `T=2`, keeping only row 0 in both.
The discarded row would have seen 2,052 cells and completed a new index pool. Both emitted
`[248068, 760]` and sealed at 2,051. All checked live state hashes matched: trunk GDN, PLE history and
previous IDs, Q8_0 K/V, QSA tail, dead key, completed pools and spare, plus draft K/V, index including
the cursor, and pending target residual. Speculative bytes outside the live frontier were excluded.
The injection and early stop are not part of the production binary. Evidence:
`run/native-nextn-pool-proof/{result.json,guard,witness.patch,*.protocol}`.
