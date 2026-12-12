# Calibrate high effort on deployed C7 dev

The historical C7 high-effort run under the original caps scored 10/24 on dev
tracks 1, 2 and 4 (eight tool passes, two structured passes); all eight track 1
attempts ended at the 960-token limit. That is a censored coding measurement,
not a failure of a candidate arithmetic policy. The reasoning-off comparison
is also not a qualification run. Do not select or change budgets using a
candidate, the fixed holdout, or the independent release sample.

Qwen4 renders `high` and `xhigh` differently. To test `xhigh`, give the
profile a new ID, set its `reasoning_effort` to `xhigh` and use
`--reasoning-effort xhigh` on both arms. Check the baseline dev budgets
again before using the holdout. The profile must match the request; neither
level may fall back to the legacy caps. Recompute the corpus fingerprint
with `python3 -m bench.agentops_quality.budget --fingerprint` for a new
runner revision. Keep old profiles and their matching runner for replay.

## Start with one guarded, baseline-only pilot

Verify the running worker is the deployed C7 ELF (`7c22533265f80d4cb6aaf11fe3ffdb38cdd0301962356734fd6c8927f0e980d6`),
using the matching loopback frontend, weights, 200K context, and normal serving
configuration. Save the verified identity and settings alongside the receipts;
`--arm-name c7` is a label, not a check. Keep server reasoning budget, automatic
answer-room, context handling, default sampling overrides and tool recovery
settings fixed for calibration and both qualification arms. Varied knobs here
are **only** the explicit per-turn/total completion tokens, turns, and deadline.

When checking prompt length offline, render the request the server receives:
use `json.loads(strict.dumps(payload))` before `openai_to_messages`, with
`strict` from this package. The HTTP client sorts JSON keys. A nested tool
schema rendered in Python insertion order can produce a different token
count even with the same request digest. Check against first-turn usage on
both workers; do not compensate with a fixed token offset.

From the integrated repository root on the authorized C7 operator host:

```sh
export C7_URL=http://127.0.0.1:18095           # already-running verified C7
export STRATA_TOKENIZER=/path/to/installed/model/tokenizer
export RUN="$HOME/.cache/opencode-tmp/opencode/polystrata-runs/c7-high-dev-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -m 700 "$RUN"
PILOT=bench/agentops_quality/c7-high-calibration-v1.json
python3 rdna2-rnd/scripts/run_guarded.py --output "$RUN/pilot-guard" -- \
  python3 -B -m bench.agentops_quality.runner --suite dev --tracks 1,2,3,4 \
  --seeds 0,42 --reasoning-effort high --budget-profile "$PILOT" \
  --tokenizer "$STRATA_TOKENIZER" --model qwen4-35b-a3b --url "$C7_URL" \
  --arm-name c7 --out "$RUN/pilot"
python3 -B -m bench.agentops_quality.budget --report "$RUN/pilot" > "$RUN/pilot-budget.json"
```

This is 14 attempts (seven dev tasks on two fixed seeds); short-only iteration
may use `--tracks 1,2,4` (12 attempts). Do not omit the 32K dev task from the final
all-track confirmation. The starting ceilings are **not measured adequate**:

| Track | Turns | Tokens/turn | Total tokens | Deadline (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 — diff repair | 1 | 4,096 | 4,096 | 240 |
| 2 — tool loop | 6 | 1,536 | 6,144 | 300 |
| 3 — retrieval | 1 | 2,048 | 2,048 | 1,200 |
| 4 — structured/diff | 1 | 4,096 | 4,096 | 240 |

Higher caps need not emit more tokens: ordinary stops do not pay unused
allowance. The two-seed pilot has a 61,440-token ceiling and a 5,520 s sum
of case deadlines, excluding orchestration. Schedule against actual receipts,
but don't reuse the historical 4,000 s wrapper timeout for the expanded
all-seed matrix: an outer timeout can interrupt the receipt before it covers
the declared schedule. Avoid multiplying the whole suite each time. Retain
every pilot or rerun receipt; never pool different profile IDs as one paired series.

## Escalate only where C7 dev shows pressure

1. Inspect **all** attempts, not just passes. Track terminal reason, per-turn
   charge, total, turns, elapsed and actual TTCC (correct completions only).
   Treat `length`, `deadline`, `token_budget_exhausted` and
   `turn_budget_exhausted` distinctly. An at-cap `length` is right-censored;
   a shorter `length` can be a server repeat/context cutoff, not proof that
   raising the request cap will help. Investigate it or infrastructure/accounting
   errors before concluding that limits are adequate. A clean `stop` with bad
   diff/answer, a bad tool call or a wrong edit is still a graded miss. Do not
   increase budgets just because an uncensored result is wrong.
2. For a binding limit or less than roughly 25% headroom on an otherwise
   complete dev attempt, make a **new** profile ID. For tokens, take the larger
   of `ceil(1.25 × largest complete observation)` and, if censored, `1.5 ×`
   the binding limit; round up to a 256-token step. For tools consider request
   and total ceilings separately (the last request can be smaller than the
   per-turn cap). For turns allow at least one spare after the most demanding
   complete loop or add two if turn-censored, up to 9, since prompt and grader
   still allow at most eight calls and two per turn. For deadlines allow roughly
   25% above the greater of observed elapsed and, if censored, the old deadline;
   round up to 30 s. Include prep, prefill, tools and grading. Re-run only the
   affected `(task, seeds)` in fresh receipts via `--tasks id[,id]` and `--seeds`;
   those selections are explicit in the manifest. Increase track defaults when
   the observation informs the unseen families; per-task overrides are dev-only.
3. Keep the larger coding envelope on track 4 as it also contains a diff case
   outside dev. Do not fit the 196,608-token retrieval fixtures separately; use
   the same Track 3 output budget for all depths. Before locking, check the
   server's 200K limit and context slack against **196,608 + measured dev
   chat/query overhead plus a conservative overhead margin + requested output**
   without running a holdout prompt. At 2,048 output tokens the C7 200K
   context minus its eight-token slack leaves 1,336 tokens for chat/query
   overhead and safety margin. Do not silently clamp or shorten context to
   make a budget fit. If there is no feasible envelope, record a blocker.
4. Confirm the final effective map on all seven C7 dev tasks and all four
   declared seeds (`0,42,1337,2026`, 28 attempts). An adequate confirmation
   has no unresolved deadline/length/turn/total censoring or accounting errors
   and useful headroom; record uncensored wrong answers unchanged. The C7
   frontend may auto-close reasoning to make answer room when `max_tokens >=
   1024`. Inspect raw SSE/server logs if the receipt flags the frontend's
   wrap-up wording; `stop` alone does not establish that the model finished
   reasoning naturally. The wording flag is a clue, not attribution. If a
   binding limit persists after a targeted escalation, investigate server
   policy/loops instead of repeatedly purchasing more tokens. Escalations are
   diagnostics, not substitutes for full confirmation or evidence of improved
   accuracy. If confirmation still cannot establish adequate limits, don't
   qualify or change the holdout; declare the missing evidence.

## Freeze and qualify

Copy the confirmed profile to a new file, with a new ID and `"stage":"locked"`,
keeping the effective map unchanged. Archive it and the C7 confirmation with
checksums. Only then run the locked qualification/holdout schedule, using this
exact file, paired server settings, and equal effort/seeds on C7 and candidate.
No subset of tracks/default seeds is accepted for locked holdout; no holdout
fixture or per-holdout-task budget override can be used to select the profile.
Use fresh guarded output directories and full run/receipt IDs. Paired scorer
refuses calibration receipts, identical run IDs, different case orders, and
mismatched profiles. For locked holdout scoring, pass the frozen JSON via
`--locked-profile`; the scorer checks the full ordered bank and the limits
recorded for each case. Do not reopen budgets based on candidate or holdout misses. Independent release samples remain a
separate evidence requirement.

Completed responses are charged `usage.completion_tokens` from Strata Chat,
which includes reasoning, tool-call syntax and stop IDs. `predicted_n`, when
supplied, must agree. Any `reasoning_tokens` breakdown is already included;
C7 Chat normally does not report it separately. The client never substitutes
visible text, incomplete ID lists, or the requested cap for actual tokens.
For an interrupted/unverifiable stream the case total is unknown; receipts
keep the verified subtotal from earlier complete turns. A partial streamed
call on `length` is never executed. TTCC is null on any miss; elapsed and failure
codes still appear, and the paired report includes all scheduled outcomes.

Optional later dev-only diagnostics (not changes to this bank): separate a
read-only two-turn lookup with an exact argument oracle and an exact final JSON
value from a no-tool diff case graded by typed outputs. A tool-only case should
fail malformed arguments even if final text is correct; a matching-schema but
wrong value should fail the independent value oracle. This distinguishes
transport/schema errors from code construction without relaxing the existing
red→edit→green loop or folding new cases into qualification.
