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
