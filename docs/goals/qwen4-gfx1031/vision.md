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
Run `python -m serve.server --engine strata --host 127.0.0.1 --config PATH`; the vision section adds
`--vision` to engine args. Keep `--native-mtp` out of this server config until its transactional state is
supported there. You can run the worker directly with `ENC image.png output.sve` and `QUIT` on stdin.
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
