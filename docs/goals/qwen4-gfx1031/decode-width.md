# Qwen4 native decode width on Phoenix

## Target-only ceiling

One guarded 4,096-input-ID code prompt asked the model to list integers; the output was capped at 121
IDs (T1 prompt anchor plus 120 IDs). HIP gfx1031, the original UD-IQ3_S, Q8_0 and direct SSD PLE,
2,303 resident experts, `--pcie-frac 0`, `STRATA_IQ_MT_MIN=1`, no adapt. The W1 output tape was the
only source of guesses for `--spec-oracle`; verifier picks were not overwritten. W1 and oracle arms
did not load the native tail. The native W2 arm did, including real draft proposal and sealed state.

| Arm | Accepted / offered | Rounds | TG tok/s | IDs vs W1 |
|---|---:|---:|---:|---|
| W1, target-only | 0 / 0 | 121 | 37.62 | control |
| Native W2 | 60 / 60 | 61 | 45.53 | 121/121 |
| Oracle target W2 | 60 / 60 | 61 | 48.02 | 121/121 |
| Oracle target W3 | 80 / 80 | 41 | 52.18 | 121/121 |
| Oracle target W4 | 90 / 90 | 31 | 55.89 | 121/121 |
| Oracle target W6 | 100 / 100 | 21 | 63.35 | 121/121 |

This gives a verifier ceiling with free, perfect draft IDs, not native wider acceptance or throughput.
The W4/W6 margin was large enough to price real autoregressive proposals, trial index rollback, and
the replay of accepted inputs against target residuals. Use an ordinary code-plus-answer prompt as a
second screen; the integer fixture is intentionally easy to propose. Evidence:
`run/native-nextn-width-screen/{guard-oracle,oracle-results.json,oracle-*.log,w1.log,native-w2.log}`.

## Real native width screen

In a private one-shot HIP prototype, each additional draft consumed the preceding draft's pre-head FP32
residual. The draft's index state was rewound to the anchor; every accepted row was then ingested using the
target residual. The prototype was never put in production. Placement and decoding settings matched the
ceiling screen. Each configured width was allowed to size its verifier; this was not a fixed-allocation
microbenchmark. The ordinary code/math prompt has 2,050 input IDs and a 22-ID limit.

| Native width | 4K integer list TG tok/s | Accepted / offered | Code/math TG tok/s | Accepted / offered |
|---|---:|---:|---:|---:|
| W2 | 43.09 | 60 / 60 | 43.48 | 10 / 11 |
| W3 | 45.75 | 78 / 82 | 40.28 | 12 / 17 |
| W4 | 44.14 | 85 / 102 | 36.16 | 13 / 22 |
| W6 | 29.94 | 85 / 169 | 28.87 | 13 / 32 |

Every arm matched W1's 121 list and 22 math output IDs. On the list, W4 and W6 both kept 3.36 IDs/window;
W6 did 169 proposals instead of 102, spent 377 instead of 213 ms in proposal and trial rewind, and
fell from 44.14 to 29.94 tok/s. On the math input W3/W4/W6 all lost to W2 even though W2 accepted 10/11;
high first-draft acceptance alone is not a safe signal for adaptive widening. These were one run per arm,
not evidence of a stable W3 win on list-like requests. A clairvoyant per-request choice on just these
two traces saves 163 ms of 3,314 ms of W2 decode; a real policy would have to find that choice early
without paying exploration losses on the ordinary request. No adaptive runtime or wide-window code shipped.
Reopen if per-depth confidence or lower-cost row sharing changes that trade-off. This check is output parity,
not a byte-exact state qualification for widths above W2. Evidence:
`run/native-nextn-width-screen/{guard-native,native-results.json,trial-wide.patch,trial-*.log,math-*.log}`.
