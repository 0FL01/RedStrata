# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger) · [Qwen4 AgentOps baseline](agentops-prefill.md)

## Qwen4 AgentOps · Tool turns and sessions

### H-phoenix-tool-replay-budget-wrap — a real high-effort call can lose all prefix reuse

- **Verdict:** accepted for opt-in tool replay; frontend cutover `e5109b54`, C7 engine unchanged.
- **Result:** real 196K tool reply began a fresh 197K reread and censored the 130 s
  attempt, although the common live prefix was 197,488. The 512-token answer-room wrap
  uses two native GENs, so the existing single-GEN replay has no receipt. The prior
  first divergent ID is before the saved mark; a count-only resume would be invalid.
  Separately, sibling requests can clobber the one live mark: parked counts are not
  evidence of an exact matching parent. Distinguish repaired exact appends, restored-parent
  diagnostic latency and natural cache-miss TTCC.
- **Fix:** accept only an actually wrapped, exact cumulative native GEN tape, with original
  continuity guards and no text stop, recovery or uncheckpointed state. Matched dev probe
  restored reuse of 197,521 cells: +34 fresh / 275 ms, correct at 18.08 s. Prior test timed
  out at 130 s; this is one case, not a production TTCC distribution.
- **Evidence:** [Frontend receipt](../H-qwen4-uma-agentops-gfx1103/README.md#fixed-tool-replay-production-c7-engine-unchanged).

A replay receipt must also still be current **under the generation FIFO**.
The old frontend could select it before queuing and send a stale 238-ID tape
instead of the canonical 216-ID prompt after an intervening DONE. Commit
`2a1468a6` fixes that scheduling gap and covers disconnect and late context
refusal in deterministic HTTP tests. Deployed on December 11, with the original C7 ELF,
200K health, text/vision/tools smoke and a restart check. No wrong-state native reuse was observed.

### H-phoenix-native-prefill-live-ttcc — paid prefill is not a service-quality proxy

- **Verdict:** faster verified tool-result prefill on five dev pairs, mixed TTCC;
  not quality qualification. Both C7 and R4 solved 5/5 at high effort, seed 0.
- **Conditions:** same deployed replay frontend, real source reads, 32K/196K matched
  warm parent with explicit RESTORE charged to TTCC, Radeon 780M low-power.
- **Result:** 32K/3,278-fresh prefill **6.856 → 5.660 s** while TTCC
  **13.15 → 14.00 s**. The earlier tool call emitted **84 → 179 IDs**. At 196K,
  both short cases finished faster, but tool generation also got shorter.
- **Evidence:** [Live paired tool result](../H-qwen4-uma-agentops-gfx1103/README.md#real-tool-results-faster-prefill-does-not-always-improve-ttcc).

- **Measurement boundary:** the five-request C7 dev pilot joined each
  frontend-selected input with SSE counts, not worker commitment. Keep
  instrumented span validation separate from uninstrumented TTCC; report
  correct cold/miss paths rather than dropping them. [Scope and receipt](../H-qwen4-uma-agentops-gfx1103/README.md#live-tool-result-accounting-keep-the-evidence-levels-separate).

### H-phoenix-typed-result-first-gen — observed native admission, not inferred from HTTP

- **Verdict:** live short synthetic and real long multi-result dev evidence on the 780M;
  not a release sample.
- **Conditions:** one typed lookup, exact C7 streaming reader, private text-only
  `e5109b54`; answer-room splitting disabled only for the diagnostic. Six mock
  cases passed before live inference, including negative joins.
- **Result:** raw next HTTP body, actual typed result bytes, native owned first
  GEN/DONE and SSE join; `365 +49`, all 99 result bytes entirely fresh. The clean
  guard and an `admitted_synthetic_first_gen` receipt are separate checks. No change
  in production.
- **Real 128K repair:** C7 with the deployed reader, high effort, answer-room
  enabled. The passing repair’s first tool return retained **131,891** and
  read **3,384** IDs. Both dispatched payloads and their ordered envelopes
  were fresh. Five raw HTTP requests joined first GEN/DONE and SSE on one
  owned worker; no orphans. This does not price TTCC or show a wrapped
  multi-result turn. `repair-first-gen-live-v1-result/report.json`
  (`1dabe3bf…`), guard `[]`.
- **Loaded-case bridge:** exact cold root 131,897 IDs, verified result
  **131,989 +181**, both designated read and red test envelopes fresh, six
  joined requests, objective grade passed. Normal answer-room stayed enabled;
  none wrapped. `loaded-dev-live-v3-result/report.json` (`8b352e9e…`), guard `[]`.
  The mock controls reject later-wrap substitution and cross-attempt/worker
  mismatches. Use the same evidence chain in a future independent evaluation;
  no release-bank draw, population inference or perf claim. [Scope and receipt](../H-qwen4-uma-agentops-gfx1103/README.md#live-tool-result-accounting-keep-the-evidence-levels-separate).

- **Bounded wider batch, loaded paired repair:** both C7 reader and two-digit
  `018223df…` passed this 128K dev task with the common four-result limit. The
  first result-return tape matched exactly (**131,989 +181**). The later mixed
  three-result return (**132,344 +468**) was fully joined; no hidden dispatch
  on over-cap or malformed cases in seven laptop CPU checks. All 6/5 live
  requests joined and the owned worker logs proved the effective recipes.
  The earlier two-result run stopped at the harness limit and lacked a worker
  witness; do not score it as a model failure or treat its guard as clean.
  `loaded-dev-pair-v3-result/paired-dev.json` (`7943d54d…`), guard `[]`.
  One instrumented pair is not an independent sample or a TTCC comparison.

### H-phoenix-native-locked-v4 — faster dev tool prefill, no mean TTCC gain

- **Verdict:** descriptive only. On 28 paired high-effort dev attempts, C7
  passed 11 and native BF16 passed 13. Three candidate-only and one C7-only
  success, all structured. Both passed 8/8 tool loops but 0/8 raw diff and
  0/4 retrieval; the fixed sample does not qualify a release.
- **Conditions:** pinned C7 / native `c0d57332…`, production replay frontend
  `e5109b54`, locked V4 budget and four seeds per dev family, gfx1103 low-power.
  Neither arm exhausted the calibrated caps; no holdout was used.
- **Result:** mean tool-loop PP 364.4 → 444.8, mean correct completion time
  18.90 → 18.92 s. Record task correctness and generation length alongside
  prefill; more PP alone is not a service-quality win.
- **Evidence:** [Locked V4 dev pair](../H-qwen4-uma-agentops-gfx1103/README.md#locked-v4-dev-pair-c7-and-native-bf16).

### H-phoenix-batch-repair — price correctness after real tool returns

- **Dev only:** seed 0, cold 131,800 / 189,159 IDs, high effort, original model on
  gfx1103. Both workers solved both; C7 → native total TTCC **299.63 → 236.59 s**
  and **430.79 → 343.87 s**. Warm multi-result turns read 3,384 / 3,675 fresh IDs;
  offline whole-fresh ID hashes now bind both ordered results in each pair. The
  actual seed-0 warm GENs took **7.382 → 5.809 s** and **8.213 → 6.588 s** of PP;
  identical fresh IDs in each pair, not necessarily identical preceding state.
- **Counterevidence:** seed 42 native rejected a locale tool batch which C7 solved.
  C7 watchdog aborted retry prefill (no terminal usage), not a quality loss or a
  valid timing pair. No release inference. [Attempts and guard](../H-qwen4-uma-agentops-gfx1103/README.md#large-public-test-results-on-128k-and-184k-repair-packets).
- **BF16 repair ablation:** turning off U1 alone on `c0d57332` recovered seed-42
  locale and passed all four attempts. It cost about 60/48 s on locale/retry at
  seed 0 against the historical U1-on successes. Keep both success and TTCC:
  the faster attention setting is not a reliable winner across these dev tasks.

### H-phoenix-span-restore — reuse the running span digest only on explicit RESTORE

- **Partial:** on the same retained C7 196K file, CPU two-pass reader **1,868–1,888 →
  1,708–1,717 ms** across opposing quartets; 32K ranges overlap.
- **Paid full RESTORE:** 196K greedy **2702/2979 → 2442/2486 ms**, sampled
  **2670/3111 → 2370/2491 ms**. 32K noisy. IDs/W2/tape and committed state
  match; 32K cross-order whole SAVE differs only in the unconsumed cell and
  payload checksum (matched between A/B in each order). All eight corrupt
  file refusals leave the live full SAVE unchanged. Not normal warm-hit PP
  or graded TTCC.
- **196K lifecycle:** sampled STOP after 5 IDs, retry from the exact turn
  mark, unrelated cold diagnostic, then exact unpark at 196,992. IDs and
  W2 matched, and full SAVEs matched A/B and uninterrupted/retry/parked.
  Deployed the qualified one-file reader (`d4ed5996`, ELF `b6f8a4b7…`).
  Guarded live text/vision/tools passed; original C7 rollback and inference
  arithmetic preserved. [Receipts and limits](../H-qwen4-uma-agentops-gfx1103/README.md#paying-for-a-restored-parent-not-a-live-cache-hit).

### H-phoenix-native-gen-seam — boot policy keys do not make histories interchangeable

- **Verdict:** exact repeat on a fixed GEN schedule; different GEN cuts not
  equivalent on either current Dm policy.
- **Conditions:** same 512-ID committed prefix payload, fixed ID tape, pinned
  native `c0d57332…` on gfx1103, one traced `fresh−1` target panel per GEN.
- **Result:** FP32 Dm same-policy ABBA repeats match; one vs two GENs first
  changes real committed K/V at the extra verifier row (1535 for +2048,
  2559 for +4096). Final output differs from ID 0 on +4096. BF16 Dm changes
  K/V from cell 512 when admitted; FP32/BF16 agree below the gate on two
  +1024 GENs. Keys distinguish Dm, not the in-band GEN schedule. This is
  different from dormant serialized bytes and does not by itself diagnose
  any model-quality failure.
- **Internal-panel control:** for one +2049 GEN, one 2048-row panel vs two
  1024-row panels uses the same final verifier row. FP32 Dm matches ID and
  body; BF16 differs from the first appended cell/first generated ID. With
  two 1024-row panels both policies match, and no compact dispatch occurs.
  All four boot/precision recipes are separately keyed and reproducible
  on restored repeat. This only tests one tape above the U1 threshold.
- **Revisit:** treat a cross-GEN fix as a defined, versioned verifier/prefill
  policy change; remove or explicitly qualify the compact shape boundary
  separately. Do not infer general FP32 invariance from the two panel sizes. The
  first native target window commits the last *prompt* ID, not its sampled
  output. Simply batching that last ID would overrun the prompt lookahead
  in `sp.on_chunk` and would not supply the verifier head or pre-publish
  rewind state. Leave this mapping alone when testing internal panel cuts.
- **Single-GEN short tails:** after fixing BF16 Dm on all mapped panels,
  both this mode and FP32 still change the first committed tail cell for
  `2048+r` rows (r=1,15,16,31,32,63; caps 4096/2048). No differences at
  r=0,64,128. Test true short operator admission, not another storage cast.
  [Retained states](../H-qwen4-uma-agentops-gfx1103/README.md#bf16-on-every-admitted-k3-panel-the-tested-internal-cut-now-agrees).
- **Actual short admissions:** combined K1/HC/U1 opt-ins on all-panel BF16 restore
  full-vs-split SAVE payload and generation at r=16,63. At r=1,15 the four operator
  witnesses fire but K/V still differs from cell 2049. Do not equate admission with
  equivalence. Direct sub-16 BF16 GEMM admission also **fails** at r=1,15
  (`de5692df`); first differing committed K/V remains 2049 despite actual launches.
  Moving the first cut to 1984 instead of 2048 (same original `2939a36c`, no
  new kernel) closed all **nine** cap-4096 payload and generation comparisons.
  Actual borrow-256 scheduler (`ae002b99`) then matched all six small-root tapes
  including four formerly failing tails; off reproduced the old ELF, with four
  clean cross-key refusals. At 32,976 and 195,880 committed IDs, the move also
  matched the unsplit reference at r=1,15,63; unchanged r=64 and real +241
  controls matched (two restores each). The production cap-4096 move to **3840**
  then matched cap 2048 across five comparisons, including a 199,985-ID final
  state and first-layer ordered QSA selection. At the 32,976 root, mid-prefill
  STOP/live retry matched uninterrupted IDs/W2 and full SAVE at both caps;
  the subsequent native sibling rewind also matched. **Do not share v1 state:**
  on the same cap-4096 key, inactive legacy cadence 3968 vetoed the move and
  changed the second ID and committed body. No checkpoint was actually stored.
  `native-gen-tail-stop-native-v2/`, clean guard. Revision 2 ignores the inactive
  cadence: at a one-ID root and +4159 batched rows both intervals used 3840+319,
  identical IDs/W2 and full SAVE twice; v1/v2 refused each other without mutation.
  `native-tail-cadence-check-v2/`, clean guard. No separate-GEN or speed claim.
- **Evidence:** [Common-root GEN boundaries](../H-qwen4-uma-agentops-gfx1103/README.md#different-gen-boundaries-are-not-equivalent-even-with-fp32-routed-intermediates),
  [actual internal panels](../H-qwen4-uma-agentops-gfx1103/README.md#one-gen-with-different-boot-panels--compact-dm-changes-the-arithmetic).

### H-phoenix-archive-pp-ttcc — faster live prefill does not imply faster completion

- **Verdict:** native BF16 wins warm tool-result PP for +241/+3487 on this
  paired dev archive; not sufficient for TTCC or quality qualification.
- **Conditions:** one reused archive family, C7 vs native `c0d57332…`, same
  frontend, high effort, two seeds, low-power Radeon 780M, RESTORE charged.
  The result bytes match whenever both calls execute; generation can differ.
- **Result:** 10/10 warm returns each; at 32K/+3487 PP **478.8/495.9 →
  609.4/632.9**, +34 generally near neutral. Correct **9/10 vs 8/10**; all
  failures cite a wrong line. Seven joint successes have median paired TTCC
  **+1.83 s**; the native first turn emits about twice as many IDs at 32K.
- **Wider follow-up:** 65,536, 131,072 and a fit-limited 193,000 precursor.
  Native +3487 paired PP rises **24.5–29.4%** on the five warm pairs, but
  C7/native solve **14/14 vs 10/14** (three repeats of a 65,536 seed tool
  failure, one bad 131,072 final answer after warm return). Native conditional
  median TTCC **−3.41 s** on ten joint successes. This does not qualify
  native or contradict the 32K/196K median: trajectories and success sets differ.
- **Including failures:** using the existing 130 s deadline as the cap for
  time without a correct answer, mean C7/native is **25.81/37.82 s** on
  the first schedule and **21.54/49.80 s** on the wider one. This includes
  all scheduled wrong answers, not measured 130 s runtimes or retries.
- **FP32 Dm ablation:** disabling BF16 only on the same native ELF, including
  prefix creation, did not recover C7's 14/14. FP32 and BF16 each solved
  **10/14**, with six shared successes and four unique to each. In 12/14
  attempts the first query request already differed. Do not locate the cause
  at the final return or treat the three widths after a failed first action as
  independent quality losses. [Full-schedule ablation](../H-qwen4-uma-agentops-gfx1103/README.md#does-disabling-bf16-routed-storage-recover-the-wider-archive-tasks).
- **64K crossed public histories:** each prior warm message, submitted from
  empty to either Dm policy at seed 0, gives a real call, +241 fresh return and
  correct result (4/4). Does not reproduce the natural FP32 first-action miss:
  the public messages are not a substitute for the live warm GEN history.
- **Retained vs empty, FP32:** same 65,849-ID initial query wire, same public warm
  history. Live and freshly restored 65,738-ID frontiers both chose the wrong tool;
  the earlier zero-resume replay passed. RESTORE is not necessary for this miss.
  A subsequent same-wire capture differs at raw output index 1 (6171 vs 1156),
  but only the empty worker received STOP. A separate **no-STOP** test now
  reproduces that difference: both independent restores of the real parent produce
  all 512 live warm IDs with W2 236/274; the empty run produces 220 with W2
  104/115. With proposals disabled only during that query (zero offers on both
  roots), each full sequence and finish stays identical to its own default. The
  difference does not require query-time speculation; the saved history still used W2.
  A forced one-output priming GEN also changes the first two outputs
  versus empty on C7 and C0, but does not reproduce the full warm C0 generation.
  Separately, on two [long repair workflows](../H-qwen4-uma-agentops-gfx1103/README.md#two-long-context-repair-workflows-with-real-tool-returns),
  native BF16 passed both vs one for C7. Keep workflow grades and exposure separate.
- **One natural 64K trajectory, full factorial:** all four native FP32 Dm settings
  with U1 off and authentic C7 passed; all four with U1 on called the wrong
  tool, as did the `111` repeat. In `000` vs `010` the warm inputs/outputs and
  query GEN (65,738 reused + 111 fresh) match; the first query output already
  differs. Two other arms reread the prefix. This isolates an attention-policy
  effect on this task, not the responsible layer/row, an operator defect, or a
  population success rate. [Natural trajectories](../H-qwen4-uma-agentops-gfx1103/README.md#which-switch-changes-the-natural-64k-archive-outcome).
- **Warm vs query attention on the same tape:** the no-STOP replay reproduced
  both natural arms' warm IDs, retained frontier and first query ID; patched
  `00`/`11` also matched the complete original no-STOP endpoints. `00`/`01`
  begin with `6065`, `10`/`11` with `760` (bits are warm/query U1). Changing
  query U1 alone first changes ID 19 or 11, depending on warm policy. The
  first-ID change follows the policy used to build the warm state in this one
  case. No task grade, TTCC, layer attribution or release rule follows.
  [Controlled replay](../H-qwen4-uma-agentops-gfx1103/README.md#separate-warm-state-attention-from-query-attention).
- **Full restored archive, FP32 Dm and U1 off:** `101` recovered all four `111`
  misses at 64K/128K, but lost one 193K seed on symbol/evidence after a warm
  +3,487 return. Correct: C7 **14/14**, `111` **10/14**, `101` **13/14**.
  Mean 130 s failure-capped cost including RESTORE: **21.54 / 51.89 / 25.98 s**;
  historical controls, not timing ABBA. Test other workflows, not a depth cutoff
  fitted to this family. [Receipts and limits](../H-qwen4-uma-agentops-gfx1103/README.md#u1-off-on-the-full-restored-archive-panel).
- **Historical return matching:** C7 vs `101` matched result bytes and fresh width
  on 14/14 warm returns (51.039 vs 43.528 s summed prompt time), but no full public
  return request matched. Faster processing of those results did not remove the
  near-cap wrong answer. These records do not bind every native result span.
- **BF16 repair returns:** complete native suffix digests matched at seed 0 for
  both real repairs across C7 / `111` / `101`. U1 off was slower than on for
  +3384 (5975 vs 5809 ms) and +3675 (7027 vs 6588 ms), though faster than C7
  for both. Keep the seed-42 model failure and infrastructure abort in the record;
  equal suffixes do not prove equal prior state. `repair-101-paired-frontiers-v1.json`.
- **Wire check:** in a separate instrumented 196,608/one-line/seed-0 run,
  C7/native **FP32** Dm both consumed all 22 result IDs in a +34 fresh GEN
  (197521/197377 reused). Their prefixes differ; not state-byte or speed parity.
  [Pipe and DONE evidence](../H-qwen4-uma-agentops-gfx1103/README.md#live-tool-result-accounting-keep-the-evidence-levels-separate).
- **Revisit:** use distinct sealed families and report correct completion,
  cached/fresh, retrieval evidence and generated work, not only PP. Do not
  tune on this dev family's observed answers or attribute the changed behavior
  to BF16 staging alone without an arithmetic ablation.
- **Evidence:** [Live archive tool appends](../H-qwen4-uma-agentops-gfx1103/README.md#live-archive-tool-appends--higher-pp-did-not-lower-paired-ttcc).
  [Wider live matrix](../H-qwen4-uma-agentops-gfx1103/README.md#wider-live-archive-matrix--large-returns-faster-four-candidate-only-failures).

### H-phoenix-frontier-reclaim — deep outliers coincide with reclaim

- **Verdict:** partial, not causal. `rc1-g2-result` F with ring 32 on
  gfx1103 frees another 104 MiB at startup vs F. First/repeat 673.29/691.86
  PP; IDs match. Shifted 6529.3 ms first coincides with 129860 pages scanned
  by kswapd and 6 compaction daemon wakes vs zero on 6008.2 ms shifted
  first. No worker major faults on either; 123 MB read in each. 32 expert
  slots instead of 256 correctly reject the old root (`rc1-g-result`);
  do not use that change with these snapshots.
