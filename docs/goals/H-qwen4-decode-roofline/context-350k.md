# Qwen4 on Phoenix: 256K OpenCode compaction and 350K physical context

Status: deployed on Phoenix. The local production window keeps
64,000 output tokens and the existing 28,000-token compaction buffer.
This changes capacity, not the W2 throughput goal.

## Limits and footprint

The installed Qwen4-35B-A3B MTP-20261207 split records
`qwen4exp.context_length=1048576` in GGUF. Keep its original RoPE and
IQ4_NL direct SSD Engram. Strata needs `prompt + max_new + 8` physical
cells; OpenCode V2 compacts when its measured/estimated history reaches
`min(limit.input, limit.context) - compaction.buffer`.

| Limit | Previous | 256K compaction |
|---|---:|---:|
| Strata physical and OpenCode context | 200,000 | 350,000 |
| OpenCode input | 135,992 | 284,000 |
| OpenCode output | 64,000 | 64,000 |
| Compaction buffer | 28,000 | 28,000 |
| Automatic compaction | 107,992 | 256,000 |

The 350,000 cells leave 1,992 beyond full input, output and worker slack.
In `~/.config/opencode/opencode.jsonc`, only the local model's `limit`
changes; keep automatic local summaries, `background: false` and
`keep.tokens: 0`. The threshold applies to OpenCode's history estimate,
not the raw Strata prompt count. Do not raise only `limit.context`.
The 64,000 output value remains the configured maximum, not a guarantee
that OpenCode requests that much on every turn: it can reduce the
request for its estimated prompt size and headroom.

Set `providers.strata.models["Strata-local"].limit` to:

```jsonc
{ "context": 350000, "input": 284000, "output": 64000 }
```

Keep the global buffer at the integer `28000`. After applying the edit,
check the effective model from `opencode api get /api/model`; project
overrides can change the limits. Do not publish the user config or its
connection settings.

At Q4_0, the ten trunk attention layers and one indexed NextN layer
add 906 MiB of KV for 150,000 additional cells. Including their indexes,
shared RoPE table, score buffers and image position table gives about
1,149 MiB before the prefill scratch change. At the observed 1,982 MiB
free on production c3200 this would leave about 833 MiB, under the
1,536 MiB guard. c2560 historically releases about 1,040 MiB of expert
backing (2,881 vs 3,606 slots). Test full DEVICE backing rather than
raising only a logical cap or putting the extra KV in HOST memory.

## Paid AgentOps control

One guarded B/A/C series on RX 6700 XT / ROCm 10.2 used the same
mapped-combine ELF and renamed weights, live adaptation, and the same
54,601 / 81,055 / 136,886-input prompts. PP and TG are aggregate
worker prefill and decode rates through the three requests.

| Physical cells / expert cache | Slots | PP tok/s | TG tok/s | Expert hits | Min free VRAM |
|---|---:|---:|---:|---:|---:|
| 350,000 / c2560 (B) | 2,881 | 1,201.45 | 89.13 | 83.76% | 1,850.29 MiB |
| 200,000 / c3200 (A, rollback) | 3,606 | 1,107.09 | 90.44 | 88.16% | 1,916.73 MiB |
| 200,000 / c2560 (C) | 2,881 | 1,167.14 | 87.12 | 83.76% | 2,695.24 MiB |

B and C match all **372 raw IDs**, parsed SSE, prefix reuse, native
W2 offers/keeps (170/199) and hit counters. Capacity alone does not
change this trajectory. A and B have different expert residency: first
raw differences are at zero-based indices **65 / 26 / 9**, and the final
request produces one `grep` call in A versus two in B. Do not claim
identical output versus c3200, an inherent speedup from capacity, or
compare the differing trajectories as a controlled kernel timing.
Receipt: `context-350k-01/paid-01/report.json`.

## Long-context witnesses

On the RX 6700 XT with 350,000 physical all-DEVICE Q4_0 cells and c2560,
a synthetic **348,000-ID** cold read crossed 262,144 at
**1,061.34 PP tok/s**. Active W2 STOP,
SAVE and RESTORE preserved canonical state at frontier **348,019**.
Both continuations reused **348,009** IDs and read one
fresh ID; the **10** stopped IDs matched the prefix of
all **64** restored replay IDs. Minimum free VRAM:
**1,820.83 MiB**.

A fresh authenticated HTTP SSE request rendered and read all **284,000**
input IDs. With a **64,000-token** output ceiling passed through to the
worker unchanged, it returned the exact readiness code at the end of
the input in **262.57 s**, with **11**
actual output IDs. This tests admission and streaming, not the generation
of a full 64,000-token reply. Minimum free VRAM:
**1,839.21 MiB**.
Receipts: `context-350k-01/lifecycle/witness-01/receipt.json` and
`context-350k-01/http-01/report.json`.

## OpenCode boundary check

The installed OpenCode v2.4.5, isolated from the user profile and using
an OpenAI-compatible mock, resolved the new limits and requested up to
64,000 output tokens. After a real `read` call and streamed usage with
cached input counts, the next turn at an estimated **255,999** tokens
ran without compaction. At **256,000** and **256,001**, one automatic
summary completed before the next request. No overflow or manual
compaction triggered those summaries. This checks OpenCode's boundary
logic, not Strata or summary quality. Receipt:
`context-350k-01/opencode/mock-e7kan_sb/`.

With the retained `keep.tokens: 0`, the summary request saw the new
user turn, but the next model request saw that turn only in the
summary, not verbatim. This is the existing policy, not a change from
raising the context limit.

## Live rollout

Qualification commit `e8d83c9d` was pushed to `origin/main` before
switching Strata. The service uses drop-in `99-z-context-350k.conf` for
**350,000 all-DEVICE Q4_0 cells / c2560** on the unchanged ELF. The live
worker arguments, `/health`, auth gate, vision and IQ4_NL `O_DIRECT`
reader passed verification. OpenCode reports the new limits for this
repository; no compaction setting changed. Guarded service startup and
the short OpenCode request sampled at least **1,640.86 MiB** free VRAM.

An archived OpenCode session against the live service measured **247,254**
tokens without compaction. The next turn brought the estimated history
to about **257,000**; one automatic summary completed, and the next
answer retained the readiness code from the earlier prompt. A later
turn called `execute` for a pure calculation and correctly returned its
result along with the same code, without another compaction. Minimum
free VRAM during the live crossing was **1,820.95 MiB**. This confirms
live continuation, while the isolated test checks the exact threshold.
Receipts: `context-350k-01/live-02-guard/`, `live-opencode-01-guard/` and
`live-compact-01/{report,tool-report}.json` in the same run directory.

## Reproduction and rollback

The only engine arguments intended to change are `--max-context 350000`
and the qualified `--expert-cache` size. Use the same `f3c6ad26…e14c`
ELF, split weights, all-DEVICE Q4_0, native W2/T4096, vision, 1/32
adaptation and existing request policy. Qualify against 200K at both
cache sizes on the same AgentOps chain, and test a long HTTP stream and
STOP/SAVE/RESTORE above 262,144. Record the guard minima and any speed,
cache-hit or token-trajectory changes; do not infer them from capacity.

Deploy the worker first, retaining `99-w2-mapped-combine.conf` and its
profile. Verify the loaded worker and `/health` before changing the
OpenCode model limits. On rollback first restore the model limits to
`200000 / 135992 / 64000`. Then remove only `99-z-context-350k.conf`,
reload systemd, restart Strata and check that port 8080 reports 200,000.
`max_context` is part of the SAVE config fingerprint; retain 200K SAVE
files for the 200K profile. Existing
OpenCode conversations can render their history again, but the live
prefix does not survive the worker restart.
