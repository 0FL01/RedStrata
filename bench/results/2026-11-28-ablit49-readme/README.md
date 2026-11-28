# Tideglass OrcaRouter Ablit49, RX 6700 XT — 2026-11-28

RX 6700 XT (12 GiB, `gfx1031`), Ryzen 7 5700X, 32 GiB RAM, Linux and TheRock HIP 7.13.
`main` at `7a11b80d`; the Release binary SHA-256 is
`ef0063a0a7c15246376087f72fd43837126d0e8d5d23d8ea5193a2cf4e5f11a1`, the same executable as the
installed `0c929bae` worker. The last commit after the engine change is documentation only.

## Model

`Tideglass-OrcaRouter-Inkling-2-Mini-UD-IQ4_XS-Ablit49.gguf`, 15,940,078,688 bytes (14.8454 GiB),
SHA-256 `0b71de415cbed971e9648c5dff3958bbf0e484ef2a8a7b60dc0ec3eddf3f6c1a`, from
[MECHUK/Tideglass-Inkling-2-Mini-Unbound-v2.1-GGUF](https://huggingface.co/MECHUK/Tideglass-Inkling-2-Mini-Unbound-v2.1-GGUF).
It is a partial transplant onto [Unsloth's
UD-IQ4_XS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), not a v2.1 derivative: 24
`attn_output` tensors in Q8_0, 24 `ffn_down_exps` tensors (17 IQ4_NL, 7 Q5_1), and `token_embd` in
Q6_K come from [OrcaRouter's abliterated
Mix-16G](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated-GGUF); the joined gate/up
experts remain NVFP4 from the UD-IQ4_XS parent. The build imports abliterated tensors; its refusal
behavior was not evaluated.

## Workload

- One process per run. No HTTP, chat template, prefix reuse, disk sessions, tracing or drafter.
- The input is `git show 35c899cb:src/poly/main.cpp`, encoded with the Inkling tokenizer with
  `parse_special=False`. The first 2,048 or 16,384 IDs are `--tokens`; the immediately following
  256 or 128 IDs are `--follow` with `--max-new` and `--temperature 0`.
- Every forced run read and emitted the requested counts and emitted exactly the continuation IDs.
  The input checksums match the earlier [RX 6700 XT run](../2026-11-27-rx6700xt-inkling/README.md).
- Engine options: the production `args` with `--conversation-cache-mib 0` and no `--disk-sessions`,
  conversation cache, prompt cache or SWA-delta interval. The environment is the 28-flag production
  set from `inputs.json`; it includes the mixed W1, scratch alias, fitted stage and decode-stage
  opt-ins.
- Each run started a fresh process with a copy of the weight-specific expert profile seed. The
  profile seed SHA-256 was `2ac6c778228961d26632cfa06ba9fbd0ca1687bc10d69055fbb42b3e09d9d928`.
- One unmeasured 2K warm-up, then three measured runs per length, alternating the 2K/16K order.
- Every launch ran under `rdna2-rnd/scripts/run_guarded.py --warn-amdgpu-faults`. The guard recorded
  no warnings or stops in any run.

## Results

[Per-run rates](runs.csv), in tokens/s, include the warm-up for reference.

| Input tokens | Prefill, tok/s | Forced decode, tok/s |
| ---: | ---: | ---: |
| 2,048 | 879.8 | 48.28 |
| 16,384 | 999.9 | 41.38 |

These are medians of three runs. Rates are the engine's reported tokens/s, excluding model load and
startup. Decode timing excludes the first output token, which the engine picks during prefill. Each
run fitted 1,431–1,433 experts in VRAM (6.2 GiB) at load; decode used 86.9–92.6% of routed work from
VRAM and reported no experts left out. This measures throughput and token agreement on this
workload, not answer quality or HTTP latency.

## Inputs

- Binary: `strata-poly` SHA-256 `ef0063a0a7c15246376087f72fd43837126d0e8d5d23d8ea5193a2cf4e5f11a1`.
- Source: `35c899cb:src/poly/main.cpp`, SHA-256
  `80abfc8632d571730f48cea5e17f0d6f7710683d1065cd28cf7e4d48320b8708`.
- The input checksums below hash the comma-separated decimal token IDs with no trailing newline.

| Context | Prompt SHA-256 | Continuation SHA-256 |
| --- | --- | --- |
| 2K | `2ef214a7d142601ec402d757c1fe2eb70a8689e9e9c0f1431b366781270b14be` | `31b28c1a2fc13219eac6ac37a2f9a876c059fc767080a3ba85f8241c9001f95e` |
| 16K | `d50eb0f1049f2fe7cc42660b540e32597634735320bcedc950713eb9d39a29ed` | `417baa39612443fb31d7ed7c0a672a5155fe227095b7d6078e32772eb2889395` |

The local profile seed was not published. A different seed can change which experts start in VRAM
and affect throughput.
