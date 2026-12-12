# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger)

## LoopCD — native adaptive reference coda (goal stopped 2026-12-05, opt-in flag shipped)

### H-loopcd-adaptive — exact opt-in mode, no measured quality or speed gain at T 0.8

- **Verdict:** partial.
- **Conditions:** `STRATA_INKLING_LOOPCD=adaptive,omega=0.5` on `39e499af`, reference coda visits 48–53 on pass-1 state, paired Q6_K head; RX 6700 XT gfx1031, Ablit49 IQ4_XS, Q8 KV, production placement.
- **Result:** **EXACT** off = previous binary (366/366 IDs); strong logits = off and reference = one-pass oracle, 0 of 210.3M values differ up to 16K, warm tool reuse, SAVE/RESTORE, conversation switch. **COST** decode 48.1→43.1 / 43.1→38.1 tok/s (tool / 16K), prefill −11%. **E2E** 42 tasks, effort 0.7, T 0.8: stock 37/42 and 39/42 (seeds 1, 2), adaptive 37/42 (seed 1, 3 lost / 3 gained), tokens −4.6%, wall +8%.
- **Why:** stock seed-to-seed churn (4/42) equals the arm difference; the T 1 token cut (−22%, Q2) mostly disappears at T 0.8, below the ~11% per-token cost.
- **Revisit:** only with a target that can change the decision — a token cut above ~11% on the 9 long tasks (59% of time) or ~200 runs per arm for a ~5-point quality effect. Kept in production on the user's choice (2026-12-05).
- **Evidence:** [goal report](../2026-11-29-native-adaptive-loopcd.md), [engine flag](../../INKLING2.md).
- **Tags:** reference coda, contrastive decoding, sampling temperature, quality noise.


### H-loopcd-hidden — a local task signal, not a qualified warm policy

- **Verdict:** partial.
- **Conditions:** Tideglass v2.1, native pilot, Hidden α=.35 immediately before visit 42; two held-out billing seeds, frozen placement, no drafter, cold rebuilds with zero prefix reuse.
- **Result:** **E2E** all four billing runs naturally reached 118/118; READY-to-grade stock→Hidden **25.617→24.587 / 26.149→23.431 s**, final turns **382→354 / 378→309 IDs**. This is shorter successful output on two samples, not a higher pass rate or faster token step. Short JSON screen improved 4/5→5/5, but had initial stock/off drift.
- **Why:** **TRACE** on an identical 68-ID prompt, Hidden changed new KV/conv only at coda visits 42–47, including routes, despite the same next ID. A guided terminal row cannot silently become an ordinary interior prompt row.
- **Revisit:** explicit canonical replay/checkpoint contract for warm extend, SAVE/RESTORE and speculative rollback; then independent tasks and repeated time-to-correct comparisons. No such qualification is recorded here.
- **Evidence:** [native pilot, state and linked tools](../native-donor-recon/contrast.md#native-quality-state-and-proposal-test), [qualification](../native-donor-recon/qualification.md).
- **Tags:** pre-coda blend, terminal state, prefix reuse, policy change.

### H-loopcd-logits — a different target policy, not an exact decode speedup

- **Verdict:** partial.
- **Conditions:** native Skip-Coda Logits pilot reads weak hidden before visit 30, same Q6_K head/softcap, strong coda still runs; fixed α=.25, β=.1, adaptive α_eff=α(1−p_max).
- **Result:** **E2E** fixed/adaptive stayed at 4/5 in the short screen; fixed truncated on the frozen JSON repeat, adaptive answered at the cap. Tool-fixture off **34.43/34.69 ms/ID**, fixed **36.22/37.22**, adaptive **35.83/36.46**; single legs, not speed qualification. **TRACE** off/adaptive SAVE matched on one common history; later changed tokens need not preserve state.
- **Why:** logit contrast, Hidden and a canonical independent reference branch are different mechanisms. The native pre-restart readout does not prove equivalence to a donor reference-coda implementation. Adaptive here scales contrast, not draft K.
- **Revisit:** define the exact donor/operator contract and full-vocabulary normalization, then assess task outcome and total cost separately from serial-target verifier equivalence.
- **Evidence:** [pilot and APC boundaries](../native-donor-recon/contrast.md), [donor/local qualification](../native-donor-recon/qualification.md).
- **Tags:** APC, weak readout, policy identity, reference coda.

### H-paired-q6k-head — share the read before adding indexed APC

- **Verdict:** partial.
- **Conditions:** real GGUF Q6_K weights, surrogate weak activations, W1 HIP-event leaf; both normalized inputs ready. Includes quantization, stock softcaps and APC apply, not obtaining weak hidden, sampling or verification.
- **Result:** **MICRO** separate→paired heads **2.089→1.123 ms warm**, **2.557→1.692 ms** after 96 MiB eviction; all **400,116** raw scores matched separate W1 projections.
- **Why:** paired rows share head-weight reads. This is a better baseline than two independent projections, not a 2× decoder improvement.
- **Revisit:** start an integrated Logits comparison with paired dense as the simpler reference; measure task impact before adding indexed machinery.
- **Evidence:** [paired and indexed GPU proof](../native-donor-recon/contrast.md#a-cheaper-weak-readout-specific-to-skip-coda-logits).

### H-indexed-apc — skip only weak rows excluded by the strong mask

- **Verdict:** partial.
- **Conditions:** native dense APC reference, finite strong logits, β>0; shortlist from strong `z ≥ max(z)+log β`, global IDs and full strong denominator preserved; dense fallback and α=0/β=0 semantics required.
- **Result:** **MICRO** indexed vs paired saved **46/138 µs warm/evicted** (4.1/8.2% of the head); full **200,058-logit** vectors matched in 13 checks. **TRACE** β=.1 left 1–11 survivors on 229 archived strong rows, yet excluded up to **21.3% probability mass**.
- **Why:** weak scores cannot affect strong APC eligibility. Renormalizing adaptive p_max over survivors is wrong; a top-1 mask does not justify omitting weak values for logprobs or arbitrary sampler modes. Initial fused cap/apply was rejected for a 1-ULP difference.
- **Revisit:** only after integrated paired-dense guidance is useful; qualify changed histories, nonfinite inputs, reduction order and all downstream semantics. Leaf parity is not sampled-trajectory or donor parity.
- **Evidence:** [APC screen and exact GPU leaf](../native-donor-recon/contrast.md#a-cheaper-weak-readout-specific-to-skip-coda-logits).
