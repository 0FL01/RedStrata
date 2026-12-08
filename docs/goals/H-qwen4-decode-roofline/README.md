# Goal: H-qwen4-decode-roofline

Status: active; native W2 only since 2026-12-08 · [Operator request (verbatim)](request.md)

## Active scope: native W2 only (2026-12-08)

The operator removed W3/W4 from the active goal and stopped optimization
for them. Their worktrees and evidence are retained as history; do not
build, benchmark, tune or roll out wider windows. Keep normal W1 fallback
behavior, but optimize the installed native W2 path. The target remains
sustained **120+ TG** on Phoenix AgentOps, with the original target
execution, physical **200K Q4_0 all-DEVICE**, **c3200** and T4096 intact.

1. The [scoped W2 QSA selector](#scoped-w2-selector-removed) passed
   raw IDs and near-cap state and sped up the 136.9K turn, but did not
   improve the whole chain. Remove it from the main checkout instead of
   committing an opt-in. The installed ELF and rollback stayed unchanged.
2. The [selective verifier trace](#selective-w2-verifier-trace) used
   the then-installed original draft and legacy 1-window/32-swap policy.
   Use it to identify dispatches, not as paid timings. The operator has
   since retained only the renamed MTP graft split. The [graded comparison](#paid-time-to-a-correct-solution)
   on that **same** split did not show a Q8_0 Engram advantage. Keep
   embedded IQ4_NL in production and use it in the next W2 controls.
3. Prioritize reductions in paid W2 verifier work, and validate on real
   inputs with exact target IDs. On the tuned 136.9K paid W2 arms, 124
   IDs in 68 rounds cost a median **19.05 ms/round**, versus **15.20 ms**
   at 120 TG: **3.85 ms/round** still to remove. Even a free credit for
   all 67 offered drafts on that schedule gives **104.21 TG** at the
   same cost. This is bookkeeping, not a bound for a different schedule.
   Do not treat better acceptance alone as the route to 120.
4. The [mapped CPU row copy + combine](#w2-mapped-cpu-row-copy-and-combine)
   is now normal RDNA2 native W2 dispatch in `main`: 349 equal IDs and
   0.18–0.35 ms less decode per W2 round against the previous ELF. It is
   installed in production since 2026-12-08 (ELF `f3c6ad26…e14c`). The same-size [dense head fallback](#original-w2-verifier-wall-and-certified-target-head)
   is slower on W1 and W2, which closes the certified head. The
   [resident census](#w2-resident-gudown-payload-census) leaves room for
   a GU/down layout trial (719.6 MB per window, below the 833 MB screen).

Production now uses [350K physical Q4_0 and c2560](context-350k.md), with
a 256,000-token OpenCode compaction threshold and 64,000 tokens of output
room. Keep 200K/c3200 as the throughput reference and rollback. This
capacity change does not close the 120+ TG goal.

The previous W3/W4 route below is historical; where it calls for a
follow-up, that follow-up is closed by scope, not by a throughput win.

## Historical pause and resume

The operator stopped the campaign and asked to free the GPU. `strata.service`
and the benchmark scope were stopped, with both shared GPU locks free at
handoff. The c2560/all-DEVICE Q8_0 exact Prefill profile and its HC
rollback were preserved; no automatic service restore was left running.
The [Q4_0 cutover](#deployed-baseline-200k-q4_0-and-c3200) supersedes that
service state.

- The resumed 64K graft ABBA was stopped by the operator during the
  second arm. Only `01-old2` completed: **75.83 TG**, **116/138**
  first drafts and matching target IDs against the earlier 64K original
  arm. Do not combine this with the earlier partial pair as a completed
  ABBA. Receipt: `phoenix-mtp3-receipts/w2-graft-64-abba-02/`.
- Private `b09894fe` contains the HTTP fallback; its queued host-only
  relink was stopped during compilation and completed after resume
  (see the [200K HTTP witness](#live-cell-clock-http-witness-physical-200k)).
- The private Carnelian activation layout is in
  `mmvq-il-gfx1031/actual-iq3-resident-il.patch`, with source in
  `mmvq-il-gfx1031/actual-il-src/`. The opt-in block-major Q8_1 pack
  operates on ragged resident IQ3_S groups at W3/W4; singleton groups,
  SwiGLU, down, W1/W2 and prefill are unchanged. CPU comparison matched
  **57,344 complete gate/up outputs bitwise**; ROCm 10.2 syntax and
  isolated gfx1031 Wave32 code generation passed. The [GPU replay](#decode-leaf-evidence-nextn-plan-and-iq3-resident-reuse)
  later matched bitwise but did not meet the timing gate.

After resume, the streaming and state witnesses and live width comparisons
were run on the Q4_0 profile. The 120 TG target was not reached; the
operator then limited subsequent work to native W2.

## Objective

Speed up single-stream decode of the original Qwen4-35B-A3B UD-IQ3_S on Phoenix (RX 6700 XT
gfx1031 + Ryzen 7 5700X, 32 GB DDR4, PCIe 4.0 x16) as far as the hardware allows. The 39–45 tok/s
starting range gives way to 50 and then 60 tok/s waypoints, not ceilings. Primary test: 32K prompt; 64K is
the control. The original control uses 200,000 all-DEVICE cells, direct SSD PLE,
and native MTP. The operator changed production KV from Q8_0 to **Q4_0**
and assigned the recovered memory to experts. Earlier Q8_0 results are
historical controls, not this baseline.

## Deployed baseline: 200K Q4_0 and c3200

The operator selected Q4_0 for physical KV and asked to use the recovered
VRAM for more experts. In the 200K baseline deployment on RX 6700 XT /
ROCm 10.2, `strata.service` ran with **200,000 all-DEVICE cells, Q4_0 KV, c3200, native W2 and T4096**.
The original split model, native turn reuse, exact Prefill ELF
`3334a743…ae21`, and existing 1-window/32-swap adaptation are unchanged.
The Q8-only prefill branch does not run with Q4_0. The `/health` check
confirmed the loaded model, 200,000 cells, vision and API-key configuration.
The startup log confirms **3,606 of 3,606 resident/preloaded expert slots**
(5.08 GiB), up from **2,881** (4.06 GiB): **725 more slots**.

| RX 6700 XT profile | Idle VRAM (MiB) | Loaded free VRAM (MiB) | Expert slots |
|---|---:|---:|---:|
| Q8_0 c2560, previous live startup | 10,935.95 | 1,606.11 | 2,881 |
| Q4_0 c2560, guarded same-cache startup | 10,871.38 | 2,368.86 | 2,881 |
| Q4_0 c3200, guarded 64K worker | 10,896.39 | 1,682.24 | 3,606 |
| Q4_0 c3200, guarded live startup | 11,259.54 | 1,701.73 | 3,606 |

At c2560, correcting for the two different idle readings, total startup
VRAM use dropped **827.32 MiB**. This is a startup footprint comparison,
not an isolated allocation or an estimate from quantization ratios. The
Q4_0 c3200 worker processed **65,516 fresh prompt IDs and 128 greedy IDs**
at **1,159.64 PP / 92.89 TG** with **58/68** drafts accepted and **90.4%**
expert-cache hits. The guard sampled at least **1,664.75 MiB** free (floor
1,536 MiB); **1,703.25 MiB** were free after the request. This is one
code continuation, not a paired Q8_0 comparison or an AgentOps TG
qualification. The live startup was a separate guard and health check.

Only `98-q4-kv-experts.conf` selects the new config in
`~/.local/share/strata-deployments/qwen4-ablitv2-r102-rdna2-exact-05331a86-q4kv-c3200/`.
The executable still lives in the original exact-Prefill deployment. To
return to Q8_0/c2560, remove only 98, reload the user systemd configuration
and restart the service. The previous exact preset (97) and HC fallback
(96) are preserved. Q4_0 may change target IDs; don't assume Q8_0 cache
or SAVE portability. No graft or W3/W4 changes are deployed.

Receipts: `q4-kv-base-DosOau/{c2560,c3200-64k,c3200-live}/` and their
GPU guards.

### Renamed split and Engram comparison

The operator removed the old files and selected the split in
`~/.lmstudio/models/unsloth/Qwen4-35B-A3B-UD-IQ3_S-Abliterated-Multilingual-v2/`
with `-MTP-20261207-00001/00002-of-00002.gguf` shard suffixes. The
previous deployment section describes the earlier split. The retained
shard 1 contains the refreshed NextN block; its graft receipt records
byte equality outside that block. The renamed embedded IQ4_NL shard
matches the deleted file still open in the old worker by full SHA-256
(`419b9385…c4b4`). Change the native and vision model references for the
live, exact-Prefill rollback and HC rollback profiles to the surviving
split. This changes their draft block, not their binary, profile flags,
KV choices, or production Engram. Old model files were not recreated.

Test `Qwen4-35B-A3B-ngram-Q8_0.gguf` separately. The installed ELF can
read both tables. Both are one tensor `[128,160003584]` at byte 192,
with **72 / 136 B** per row and **10.73 / 20.27 GiB** payloads. In 184
paired rows, decoded cosine was **0.99704** median (**0.99573** min)
against **0.02262** for adjacent-row controls, evidence for matching
row order, not a proof over all rows. All 332 direct test reads per
file returned complete rows. Keep `--native-dense-gguf` explicit for
both real model shards in both arms: the external table advertises
`split.no=1` without the PLE-only architecture marker, so it must not
be appended to the native dense list. Change only `--ple-gguf`; both
variants use the model's same hash constants and direct SSD I/O.

#### Paid time to a correct solution

On the RX 6700 XT, the same deployed ELF `3334a743…ae21`, renamed
trunk/NextN split, Q4_0 all-DEVICE physical 200K, c3200 (3,606 slots),
T4096, SSD direct with a 32,768-row cache, and legacy 1-window/32-swap
adaptation were held fixed. Four fresh loopback workers ran in **BAAB**
order (B = Q8_0): paired seeds **42** and **79**, production `high`
sampling (temperature 1.0, top-p 0.95, top-k 20). Only the Engram file
differed. Each worker exposed the selected file as an `O_DIRECT` FD
without a persistent mapping and served real native W2. Across the four
arms, minimum free VRAM was **1,673.10 MiB** and no guard stopped a run.

Each arm ran seven cases: short logic, Python and JSON, two fixture-read
debug tasks, a billing repair with an 88-vector expression probe, and a
54,142-ID repository-background debug case. These are six distinct task
specs, not 14 independent problems per variant. The client returned
actual allowlisted results with the streamed call IDs, not canned next
assistant turns. Wall time runs from the first request through grading
of the terminal answer, including intervening tool dispatch and results,
excluding worker startup. Failures have no time to a correct solution.
The two earlier IQ4_NL-only pilots stopped on harness accounting (one
HTTP request can span multiple native generations and insert forced
wrap-up tokens); neither is included in the comparison.

| Paired task outcome | Embedded IQ4_NL | External Q8_0 |
|---|---:|---:|
| Strict task grade by deadline | 7/14 | 6/14 |
| Median time among that arm's strict successes | 0.939 s | 1.007 s |
| Correct content if one fenced answer with surrounding prose is also accepted (post hoc) | 13/14 | 13/14 |
| Native drafts accepted/offered | 1,701/2,120 | 1,927/2,472 |
| Aggregate native decode across the differing trajectories | 93.77 tok/s | 90.98 tok/s |

Across the **six pairs that both passed strictly**, all short non-tool
cases, Q8_0 was faster in **2/6**; the median paired ratio was **1.126×**
and the median difference **+0.114 s**. In the **12 joint passes** under
the separate fenced-answer check, Q8_0 was faster in **5/12**; median
ratio **1.125×**, median difference also **+0.114 s**. The 54K debug
task failed strict answer format on both sides; including its correct
fenced answers gives **50.32→48.76 s** (seed 42) and **48.90→57.00 s**
(seed 79). Correctness on billing was seed-dependent under that check;
only IQ4_NL solved seed 42, only Q8_0 solved seed 79. Do not rank
correctness or latency on the shorter, failed attempts, or infer an
intrinsic PP/TG difference from open-ended responses with different IDs,
cache reuse and tool steps. This pilot does not establish a Q8_0 win;
keep IQ4_NL in production. Receipt: `engram-q8-agentops-01/pair-03/`.

**136,691-ID repository holdout.** One additional pair (seed 123,
IQ4_NL then Q8_0) used pinned repository excerpts and required two
ordered replay-guard tool reads, a repair predicate and the first unread
native token ID. Both arms completed the real tool loop and reused more
than 136K IDs on the follow-ups. The 384-case bounded AST grader failed
both answers: IQ4_NL got the seam ID but accepted an invalid tool-result
role; Q8_0 failed strict answer format and, even when its fenced answer
was graded, passed the predicate but gave the wrong seam ID. Wall time to
**failed** answers was **147.79 / 136.50 s**; neither has a time to a
correct solution. Guard minimum **1,753.80 MiB** and production restored.
Keep this single held-out pair separate from the paired seven-case pilot.
Receipt: `engram-heldout-repo-cpu-01/pair-01/report.json`.

### Q4_0 near-cap continuation

On the deployed ELF, freeze adaptation after preloading the same c3200
profile so both branches see the same expert placement. The guarded
worker read **198,000** fresh IDs at **1,124.50 PP** on physical 200K
Q4_0, then STOPped before decode and saved at frontier **197,999**.
The greedy continuation and its RESTORE replay each reused 197,999 cells
and read one ID. All **64 emitted IDs**, **31/32** accepted drafts, and
the canonical sealed state at frontier **198,063** matched.

Free VRAM was **1,682.83 MiB** loaded and at least **1,673.52 MiB** in
the GPU guard. The historical warnings were from before the command;
the HIP health probe passed and the guard did not stop the run. The
service restarted with Q4_0/c3200 and passed `/health`. The two short
decode arms measured **32.66 / 75.43 TG** with identical output and
state; the timing difference is not attributed. This is a fixed-placement
state witness, not a live-adaptation or sustained TG result.

Receipt: `q4-kv-base-DosOau/nearcap-q4-01/{guard,witness}/`.

### Integrated Q4_0 width and checkpoint witness

Private `28177895` retains the exact Prefill bundle and full NextN
checkpoint identity. It checks the verifier stage count and resolved
tail-skip rank before allocating a wide verifier; an admitted W3
allocates three rows, not four. The fresh ROCm 10.2 gfx1031 `q4_lite`
ELF `0e01a227…5370` passed the window, adaptation, conversation file
and Q8 pair admission host tests. The device-code check found no
unexplained kernel-body or constant changes against the deployed ELF:
15 HIP bundles moved offsets around path diagnostics; the rest of the
instruction and data differences resolve to code or constant addresses.
The two fat binaries are not byte-identical.

In the guarded Q4_0 all-DEVICE 200K c3200 run, independently loaded
W1-cap and W4-cap workers started on the original 32K tape and the
same 3,606 preloaded expert slots. With the original NextN and an
8-cell/64-swap policy, explicit bias, seeded sampling and penalties
used W1; a predecode STOP made no swaps or state changes. The retry
ran **8 real W4 and 2 W3 windows out of 17** (15/31 kept drafts).
Across the four completed requests, all **128 raw IDs**, ordered
committed router rows, and cell boundary positions and swap counts
matched. Each cap restored the other's post-retry checkpoint at
frontier **32,873** with the same canonical sealed state. The final
W1 restore used a fresh worker with matching route and placement
history, not a dirty session. Minimum free VRAM was **1,666.63 MiB**;
there were only historical guard warnings and production was restored.

Receipts: `q4-kv-base-DosOau/mtp3-cross-q4-01/{guard,witness}/` and
`mtp3-exact-profile/.artifacts/device-identity-28177895/`. This proves
state and ID parity for these direct-worker requests, not HTTP/W4
rollout, near-cap W4, graft checkpoint interchange, or 120 TG.

### Integrated Q4_0 HTTP lifecycle

The guarded physical-200K Q4_0/c3200 worker used the exact-prefill
candidate `28177895`, graft weights, W4 cap and live 8-cell/64-swap
adaptation. The server used private frontend `e00f9533`, **not** the
stock parser. That patch handles the compact closing `</think>` after
a closed prose quote, which misclassified a correct `Green` as
reasoning in the earlier Q8_0 witness. This is separate from target or
vision state correctness.

Two bounded AgentOps turns ran with actual W4 (16/26 and 13/20
windows) and the second reused 32,233 IDs. Disconnect interrupted a
separate decode after draft work; retry reused 32,758 of 32,759 prompt
IDs and matched the completed turn's streamed reasoning, content,
finish, and tool calls. The named tool and actual tool result both
completed without offering drafts. The next long-thinking turn ran
280 W4 windows and returned the checked numeric answer. Vision
returned **Green / Red / Green**, then ordinary text completed. The
guard minimum was **1,674.95 MiB**, with only historical warnings.
The wrapper restored and checked the installed original W2 profile.

Receipt: `q4-kv-base-DosOau/mtp3-http-lifecycle-q4-01/{guard,witness}/`.
This passes the combined HTTP lifecycle with the private parser. It is
not a stock-frontend qualification, an exact HTTP raw-ID comparison,
or a SAVE/RESTORE check; the latter was measured separately on the
same-weight direct-worker path. It does not qualify W4 for rollout.

### Paid Q4_0 AgentOps baseline and width screen

RX 6700 XT / ROCm 10.2, physical 200K Q4_0 all-DEVICE, c3200 (3,606
slots), T4096. Each arm starts a fresh worker and serves the same live
AgentOps chain, **54,601 / 81,055 / 136,886 prompt IDs**, with 54,600
and 81,054 cached on turns 2 and 3. PP and TG divide total IDs by the
respective engine times across the three turns. This is one arm per
configuration, without phase timing, not a paired repeat series.

| Worker / placement policy | Draft | Cap | IDs | Offered / kept guesses | PP | TG |
|---|---|---:|---:|---:|---:|---:|
| Released `3334a743`, legacy 1-window/32 | Original | W2 | 343 | 186 / 154 | 1,159.31 | 88.70 |
| Released `3334a743`, legacy 1-window/32 | Graft | W2 | 349 | 186 / 160 | 1,200.45 | 92.78 |
| Integrated `28177895`, committed 8-cell/64 | Graft | W2 | 731 | 383 / 303 | 1,202.64 | 83.78 |
| Integrated `28177895`, committed 8-cell/64 | Graft | W3 | 731 | 591 / 376 | 1,126.58 | 74.09 |
| Integrated `28177895`, committed 8-cell/64 | Graft | W4 | 731 | 777 / 395 | 1,196.88 | 73.75 |

- **Weight-only arm by configuration:** the released pair varies only
  the alias. First-draft survival rises from **82.8% to 86.0%**, and
  total paid decode falls from **3.867 to 3.762 s**. Completion counts
  differ and parsed tool `pattern` arguments differ on the first two
  turns. Reasoning and visible text match on all three. No raw target
  IDs or task-grade equivalence; no weight rollout from this pair.
- **Fixed width caps with live placement:** all three completion counts
  (731 IDs in each arm) and streamed reasoning, content, finishes and tool calls reconcile
  across the integrated W2/W3/W4 arms. They reached their caps; the
  untraced release does not provide raw IDs or a paid width histogram.
  W3's first turn was **48.53 TG**; its cause is unknown. Dropping turn
  1 from all three leaves **84.32 / 83.51 / 72.94 TG**. The longest
  turn is **83.40 / 83.68 / 71.18 TG**, so the first-turn tail does
  not hide a demonstrated sustained W3 or W4 win. Do not compare the
  integrated W2 against the released W2 as a width effect: different
  adaptation policies and different emitted trajectories.
- The five complete guards passed (minimum free **1,649.46 MiB**).
  The integrated W1 arm stopped before its first completion at
  **1,508.14 MiB** under the unchanged **1,536 MiB** floor; it is not
  evidence of W1 performance or a W1-specific allocation problem.
  Production Q4_0/c3200 original W2 was restored and health-checked.

Receipts: `q4-c3200-agentops/{stable-q4-02,integrated-q4-02}/`.
Next: complete the missing control under the same floor and measure paid
round phases and raw ID equality separately. Before trusting a width
policy, find which costs keep the integrated W2 about **3.6 ms per
kept ID** short of 120 TG on this chain. Keep the release and rollback
unchanged until equal-target execution and a repeatable gain are shown.

### Q4_0 AgentOps raw IDs and round costs

On the same RX 6700 XT / ROCm 10.2 Q4_0 c3200 physical-200K profile,
private phase ELF `4cd39d48…1f11b` ran three independent graft arms at
8 cells/64 swaps. Each of the 54.6K, 81.1K and 136.9K HTTP turns had
one native phase group. All **731 raw IDs** (129/90/512) and streamed
payloads matched at W2, W3 and W4. The paid runs had the same SSE,
but no retained raw IDs. These logs do not establish equal router rows
or live slot tables across the full HTTP chain. All three diagnostics
passed the guard (minimum **1,681.44 MiB**, historical warnings only),
and restored production. No W1 arm in this series.

| Cap | Rounds | IDs/round | Actual cap: survival by depth | Diagnostic TG | Mean round / 120 TG budget (ms) |
|---|---:|---:|---|---:|---:|
| W2 | 428 | 1.708 | 303/383 | 67.10 | 25.45 / 14.23 |
| W3 | 355 | 2.059 | 217/274, 124/274 | 82.26 | 25.03 / 17.16 |
| W4 | 336 | 2.176 | 173/220, 100/220, 40/220 | 77.36 | 28.12 / 18.13 |

Do **not** read the diagnostic ranks as a width win. Three W2 verifier
windows on the last turn took **354.72 / 754.36 / 971.56 ms**; median
and p90 were **17.96 / 20.96 ms**. Excluding those three windows and
their five IDs takes that turn from **61.34 to 81.01 TG**; its separate
untraced result was **83.40 TG**. The slow windows are observed, not
attributed to HIP instrumentation, KFD, or a particular kernel. The
separate untraced W3 first-turn outlier likewise remains unattributed.

The 81.1K turn was tail-free by the same 100 ms cutoff. W2/W3/W4
paid **19.26 / 22.56 / 25.98 ms** per round there, with **2.72 / 3.37 /
4.89 ms** booked CPU drain, **0.52 / 0.62 / 0.66 ms** adaptation and
**12.53 / 14.18 / 15.29 ms** GPU-reach wait. Even subtracting the booked
CPU drain and adaptation leaves **16.02 / 18.58 / 20.43 ms** against
120 TG budgets of **14.42 / 17.05 / 18.29 ms**. This subtraction is not
a causal speedup prediction. It makes a reduced swap cap or CPU-only
leaf an insufficient primary lever. On the observed target tape, only
**10/731** IDs lie outside the configured 65,536+special draft head;
just **5/80, 4/158, 7/212** first rejections at W2/W3/W4 could not be
proposed from the prefix head. The shortlist is not the main observed
failure mode; this does not bound the effects of draft head quantization.

Receipts: `q4-c3200-agentops/diag-q4-01/{phase-report.json,*-graft*/}`
and `draft-head-breakdown/oov.py`. Keep production W2. Screen exact
GPU verifier savings and price any causal draft policy with untraced
holdouts, rather than choosing a wider default by diagnostic TG.

### Q4_0 follow-up screens

**Width and drafting:** The eight-cell block replay can choose any
of the *observed* cap trajectories after seeing each block's paid
costs. On the 136.9K turn, dropping the same three blocks in all arms
when any contained a verifier phase over 100 ms gives **88.66 TG** for
this hindsight replay, versus observed block rates **81.12 / 81.79 /
76.59** at fixed W2/W3/W4. It does not construct new intra-block paths
or prove that a mixed schedule has the same placement. It does not
offer a route to 120 TG on its own. A separate causal suffix-lookup
rule trained on two Q8_0 tool turns was not retuned on Q4_0. At
136.9K it kept **13/26** charged late IDs for W2→W4. On extensions
that rejoined a recorded W2 boundary it priced whole skipped rounds
at **99.41 ms**, against **98.89 ms** for extra verify columns and
reseals. Even offering only correct late suffixes in that model
saves **4.23%** of booked non-adaptation cost. Do not integrate lookup
for sustained AgentOps on these receipts. The short tool turns have
a different reuse rate.

**Acceptance alone, on the recorded schedule:** Reconcile diagnostic
round widths and kept counts with the untraced arms, then credit every
already offered position as kept without charging additional reseal or
changing time. On 136.9K this credits **579 / 678 / 803** IDs in the
recorded W2/W3/W4 time budgets, versus **737 / 735 / 864** required for
120 TG. The credited rates are **94.31 / 110.80 / 111.63 TG**. At W4,
recovering half the missing yield slots would still require **23.8%**
less paid decode time; crediting all would still require **7.0%** less.
Later slots behind a rejected draft are counted as missed yield, not
as individually tested guesses. This accounting does not predict a new
schedule, which can move the cell boundaries, placement, EOS and paid
rounds. It rules out claiming that raw survival improvements on the
same paid offers alone meet the target. Receipt:
`draft-head-breakdown/{yield-budget.py,q4-yield-budget.jsonl}`.

**Placement:** The CPU replay of the actual c3200 Q4_0 direct witness
reproduces the 3,606-slot start, all boundary/swap counts, hit totals
and committed route hashes. With Q8_0-calibrated CPU prices, smaller
caps can cut modeled exchange during the three short W1 fallbacks;
32 vs 64 is **0.007–0.016 ms/ID slower** on the W4 neutral retry
across the three pricing scenarios. Do not change the episode-wide
swap cap on this short replay. Overlap of ordered swaps with current
commit/reseal has a private host prototype `24935f16`; the resident
Q4_0/c3200 arena does not require outgoing D2H. The Q8_0 phase
ceiling is only **0.10–0.15 ms/round** before contention. This is
not a Q4_0 throughput or same-slot GPU result.

**Guarded gfx1031 kernel leaves, ROCm 10.2:**

- **QSA selector DPP plus ballot:** full score and selection bytes
  match stock for synthetic 54.6K/81.1K/136.9K W1–W4 and 2,055/200,000
  cell W1/W4 edge cases, including all-ties, padded and live-step
  checks. Warm captured pair at 136.9K W2: stock **196.44–198.06 µs**,
  candidate **96.70–114.47 µs**, both ABBA cuts win. The corresponding
  W4 ranges are **281.34–283.52 → 127.60–145.30 µs**. Retain the
  809.65 µs W3 candidate tail and slow 81.1K stock W4 arms; the cost
  of ten selector visits cannot be inferred by multiplying the best
  event result by ten. This is the leaf to try at full-engine scope.
- **Q4_0 packed V nibble pairing:** **120** synthetic full scratch and
  merged checks match, with a permuted physical-200K page table and
  up to 2,051 selected IDs. Combined chunk+merge W2 **58.01–58.43 →
  53.65–53.97 µs** in ABBA/BAAB; at ten trunk attention visits this is
  only roughly **0.04 ms/window** on the leaf. Do not advance it as a
  primary TG lever. No same-engine or real-operand claim.
- **Decode HC up→mix:** both fresh fused-and-packed variants match raw
  gate, product, mixed result and guards at W2–W4 after ordering the
  harness poison copies with the nonblocking stream. The synthetic
  80-read graph does not win: at W4 median **1.87 ms** stock vs
  **2.44 / 2.45 ms** for inline/extra-pack. Leave stock HC. This is
  not the shipped T4096 prefill fusion. GDN already shares recurrent
  state across verifier rows; its old traced conv service is only
  **0.074 ms/window** at W3, not a wide-state reread lever.

Receipts: `q4-c3200-agentops/diag-q4-01/cell-width-bound.json`,
`agentops-exact-lookup-cpu-01/`, `cell-placement-replay/q4-cross-replay.json`,
`mtp3-ordered-overlap/.artifacts/ordered-overlap/`,
`qsa-decode-exact/ordered-poison/`, `q4-attn-pair-decode/guard-abba-01/`,
`gfx1031-gdn-hc-private/ordered-poison/`. No changes to the deployment.

### QSA DPP and ballot in the paid Q4_0 engine

Same private gfx1031 ELF `e7be46fa…46c` in all four untraced arms.
Only the decode DPP/ballot flags differ. Physical 200K Q4_0 all-DEVICE,
c3200, T4096, graft W2 and live committed 8-cell/64-swap policy; this
is not the installed original-weight profile. The two candidate kernels
logged their first launch. The 731 completion counts, parsed SSE
payloads, speculative depth counters, prompt reuse and expert hit
counts match in all four arms. The paid ELF does not retain raw IDs.

| AgentOps input IDs | A1 stock TG | B1 tuned TG | B2 tuned TG | A2 stock TG |
|---:|---:|---:|---:|---:|
| 54,601 | 81.93 | 82.25 | 86.26 | 80.91 |
| 81,055 | 90.61 | 88.82 | 89.49 | 38.47 |
| 136,886 | 84.10 | 88.13 | 85.64 | 83.65 |
| Whole chain | 84.45 | 87.11 | 86.21 | 72.70 |

The 136.9K turn gains **4.79% and 2.38%** in the two opposite-order
pairs (median paid time **6,104.15 → 5,893.95 ms**). The 81.1K A2
tail has no established cause; B1 is slower than A1 on that turn, so
neither a large chain-wide percentage nor a universal shorter-turn win
is supported. Whole-chain PP medians by elapsed time are effectively
flat; the first turn loses **3.46%** while the last two favor B with
mixed paired signs. The normal prefill calls provide an active block
count and do not engage these kernels; repeat on the original release
with its original weights and legacy adaptation before any rollout.
Guard minimum **1,612.86 MiB**, historical warnings only; the original
Q4_0/c3200 service was restored healthy.

Receipts: `q4-c3200-agentops/selector-abba-q4-01/`, including
`paid-report.json`. Advance the selector to separate exact IDs and
production-profile tests and independent arithmetic review. It does
not imply a W3/W4 rollout or sustained 120 TG.

### Original-weight QSA comparison and exact graft IDs

A separate diagnostic same-ELF pair (`d151794a…9ec`) kept the graft,
W2 and the 8-cell/64-swap policy. Stock and DPP+ballot matched all
**731 raw target IDs** (129/90/512), parsed SSE and expert hit counts.
This instrumented pair is not paid timing. Both guards passed, with
**1,761.36 MiB** as the minimum sampled free VRAM.

The paid series uses a different, production-matched ELF (`1268ae49…8cb`):
only the selector object is overlaid on exact-Prefill `3334a743…ae21`.
Same original trunk and NextN weights, physical 200K Q4_0 all-DEVICE,
c3200, T4096, native W2 and legacy 1-window/32-swap adaptation in all
four arms. Only DPP and ballot are switched; the two kernels logged
first launch in B. The **343** completion counts (136/83/124), parsed
SSE and cache-hit counts match, but the paid runs do not retain raw IDs.

| AgentOps input IDs | A1 stock TG | B1 tuned TG | B2 tuned TG | A2 stock TG |
|---:|---:|---:|---:|---:|
| 54,601 | 90.20 | 87.78 | 93.25 | 87.41 |
| 81,055 | 92.13 | 86.39 | 75.26 | 70.45 |
| 136,886 | 90.24 | 94.94 | 96.52 | 91.71 |
| Whole chain | 90.67 | 89.88 | 89.18 | 83.95 |

Both longest-turn pairs gain **5.21–5.25% TG**, with median paid decode
**1,363.10 → 1,295.40 ms**. Shorter turns and whole-chain pairs have
mixed signs (whole chain **−0.88% / +6.24%**); do not claim a universal
win. Longest-turn PP is **−0.08% / −0.28%**, and whole-chain PP is
**+2.64% / −1.00%**. The first turn PP varies even more. The ordinary
counted prefill path did not select either candidate kernel. The guard
minimum was **1,786.74 MiB**, with only historical warnings; production
was restored healthy with the previous ELF. Keep dispatch qualification
separate from this broad private flag: the repeatable speed result is
for the long turn, not all contexts or production W4.

Receipts: `q4-c3200-agentops/{selector-diag-q4-01,selector-stable-abba-q4-01}/`.
Exact-ID and near-cap canonical-state checks on the original release
are separate from the graft diagnostic and untraced paid comparison.

### Original W2 raw IDs, near-cap state and selector admission

On the production-matched `1268ae49…8cb`, a separate wire-observed A/B
matches **343 raw engine IDs** (136/83/124), SSE and expert hit counts.
Neither paid ABBA needed this observation wrapper. Both wire guards
passed, minimum **1,740.62 MiB** free, and this is an equality witness,
not another paid timing pair.

Two independent workers on the same broad selector ELF restored the
read-only **197,999**-cell Q4_0 anchor with c3200 and frozen placement.
Both reuse 197,999, read one ID, emit the same **64 IDs**, accept
**31/32** proposals, and seal the same canonical **198,063**-cell state
as the original deployed-ELF receipt. Guard minimum **2,008.66 MiB**.
The two runs restored the original service. This does not cover
arbitrary sampled inputs or a new selector binary.

Offline audit of the actual paid source with ROCm 10.2 / LLVM 24 shows
matching normalized Wave32 stock and W1/W2 candidate instructions on
**gfx1030–gfx1036**; the GPU tested was **gfx1031** only. Changing FP32
contraction can change a score from `2^-46` to zero, and wave64 breaks
the intended grouping. Use the qualified build and a runtime Wave32
check; don't enable by RDNA2 name alone. The pending scoped candidate
must mark actual decode calls, separately from any prompt graph that
also omits an active-block count. Use a long-context-only gate, keep
existing stock overrides, and recheck IDs, state, PP and paid gain on
that exact ELF; the broad overlay is not deployed.

Receipts: `q4-c3200-agentops/selector-stable-wire-q4-01/`,
`qsa-decode-exact/selector-nearcap-q4-01/`, and
`qsa-selector-gate-cpu-01/HANDOFF.md`.

### Scoped W2 selector removed

Private `bc7a00c8` (`46a54f54…1258f`) scopes DPP + ballot to actual
native W2 verifier/proposal calls with physical 200K all-DEVICE Q4_0 at
131,072 committed cells or later. This cutoff defines the tested scope,
not a measured crossover. gfx1030–gfx1036 code checks and the gfx1031
HIP build passed. On gfx1031, the scoped build matched all **343 raw HTTP
IDs**, parsed SSE and expert hit counts. The near-cap STOP/RESTORE
pair matched **64 IDs** and canonical state; one-row and seeded W2
follow-ups passed.

In the separate untraced paid pairs, 136.9K TG was **90.76/87.83 →
93.86/92.19** (+3.41%/+4.96%), but overall chain TG was **87.85/89.56 →
84.97/87.53** (−3.28%/−2.26%). The candidate did not dispatch at 54.6K,
so the slowdown there is not attributed to the selector. Neither broad
overlay gains nor the 131K dispatch limit qualify a whole-chain win.
The staged patch was removed from the main checkout; no opt-in was
committed or deployed. Receipts: `q4-c3200-agentops/selector-scoped-{paid,wire}-q4-01/`
and `qsa-decode-exact/scoped-nearcap-q4-01/`.

### Selective W2 verifier trace

On the original-draft tuned W2 diagnostic ELF `600c6ef5…afe9`, the
selective gfx1031 trace of **12 actual W2 calls** (ordinals 13–24) in
turn 136,886 matches **343 wire IDs**, SSE, hit counters and all three
turns' round trajectories. All 24 boundary markers join to BOOTTIME
within **±40 ns** with no clipping, and graph membership and both
selector kernel counts passed. Guard minimum **1,790.91 MiB**; the
original production worker was restored after the trace.

The sampled verifier phase is **20.83 ms** versus **16.96 ms** in the
matched historical diagnostic (median per-cell inflation **3.92 ms**).
Inside `Verifier::run`, elapsed dispatch/copy union is **15.47 ms** and
uncovered time **5.13 ms** (**5.07 ms internal**, **0.014 ms** after the
last kernel). Inclusive category unions per sampled round:

| Resident/routing | Q5 dense | GDN/QSA | HC | Shared | Head | Mixed wait/copy | Other |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.716 | 2.310 | 2.108 | 1.296 | 1.251 | 1.472 | 1.719 | 2.734 |

These are overlapping intervals in ms, not pure GPU execution time or
costs to subtract from the paid baseline. **1.226 ms** of the **1.385 ms**
`wait_copy_i32` time is at layer 0; **1.214 ms** overlaps the host graph
launch annotation. The wait ends just **11.0–15.6 µs** after that launch
returns. All subsequent plan waits together cover **0.159 ms** per
traced round, including copy and fences. Internal uncovered wall is
spread over short graph edges (main-queue median **3.80 µs**), not a
few long pauses. Do not treat either figure as a production CPU stall or
combine it with separate KFD evidence. Timing further CPU plan rewrites
is not supported by this receipt. Reproducers: `w2-verifier-service-cpu-01/profile-01/01-tuned/service-report.json`
and `w2-host-handoff-cpu-01/handoff.py`.

### Original W2: verifier wall and certified target head

The BOOTTIME diagnostic overlaid only the host generation object on the
original-weight QSA test ELF, using the exact release command line and
legacy 1-window/32-swap adaptation. It matches all **343 raw engine IDs**,
parsed SSE and expert hit counts against the separate wire receipt.
This is one tuned diagnostic chain, not a second paid comparison.
`STRATA_VERIFY_PROFILE` stayed unset. The guard passed on gfx1031, with
**1,959.92 MiB** minimum free; the original service was restored.

| AgentOps input IDs | IDs / rounds | Proposal | Verifier | Seal | Adaptation | Total | 120 TG budget |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 54,601 | 136 / 74 | 1.17 | 18.66 | 0.47 | 0.15 | 20.46 | 15.32 |
| 81,055 | 83 / 47 | 1.17 | 17.11 | 0.45 | 0.11 | 18.85 | 14.72 |
| 136,886 | 124 / 68 | 1.28 | 17.66 | 0.48 | 0.14 | 19.57 | 15.20 |

Times are mean ms per actual round; output delivery and other booked
costs are omitted from the component columns (at most 0.011 ms/round
combined). At 136.9K the normal host counters report **12.69 ms** waiting
for GPU reach and **2.85 ms** draining CPU work inside the verifier. These
are wall brackets, not additive kernel-service estimates. The slowest
verifier was **22.27 ms**, unlike the multi-hundred-ms outliers in the
older graft diagnostic. Even removing all measured work outside the
verifier leaves **17.66 ms**, versus the **15.20 ms** total budget. Removing
only the recorded CPU drain from rounded total leaves **16.72 ms**. Use
these cost deletions to prioritize the verifier, not as predictions that
either cut is achievable. Receipt: `w2-release-phase-01/phase-01/01-tuned/`.

**W2 bandwidth budget, not a measured roofline.** The original GGUF has
**692.1 MB** of GDN Q5_K projection weights, **103.2 MB** of shared expert
weights and a **540.3 MB** target head. In the 136.9K turn, 39,280 of
43,200 routed owner rows hit VRAM across one one-row and 67 two-row
windows. Two owners can share one resident weight group within a layer.
Allocating the hit count within the actual 8/16/16 layer classes gives
**433–891 MB/round** of logical resident weight payload before cache
reuse, from maximal possible grouping to no grouping. The listed GPU
weights total **1.77–2.23 GB/round**. At a hypothetical flat **337.8 GB/s**
(the historical 12 MiB streaming test), those bytes alone would take
**5.23–6.59 ms**. This excludes HC, QSA/KV, other projections and
control/CPU work; the rate is not a measurement for the grouped kernels.
The **12.69 ms** GPU-reach bracket cannot be priced as either bytes or
kernel service from this budget. Get current per-queue service and
actual resident group counts before choosing a weight-layout or
scheduling change. Reproducer: `w2-byte-budget/budget.py`.

An isolated **certified target-head** leaf now passes on real original
W2 operands captured at cells **198000, 198001 and 198003**. Unlike a
fixed approximate top-R, it reads the high signed nibbles of the
same-size Q8_0 re-layout, bounds the low-nibble residual and stock FP32
rounding, and exactly scores all rows that could tie or win. It kept
**78 / 12 / 29** distinct rows across 248,320 candidates. On gfx1031 the
replay matches **1,489,920 stock FP32 logits** on its full exact path,
checks as many upper bounds against those logits, and matches both picks
per window including forced overflow. The median stock and candidate
prices were **1.467→1.027 / 1.480→1.035 / 1.469→1.029 ms** per W2 head,
including activation packing, selection, sparse rescore and tie handling.
Both sequence orders save **0.439–0.461 ms**; the separated-Q8 exact
control is slower (**1.530–1.538 ms**). These are hot leaf timings on
three nearby code windows, not engine timings or a general fallback
qualification. Check actual AgentOps operand coverage, full-logit and
nonfinite fallback, head ownership and stock prefill before integrating.
Leaf receipts: `draft-head-cert/private/gfx1031-w2/guard-01-{0,1,2}/`;
operand receipt: `draft-head-cert/private/nearcap-w2-01/`.

The original-weight observer then matches **343 wire IDs**, SSE and cache
hits in a fresh AgentOps chain. The first eight actual W2 verifier
windows of its 136,886-ID turn (cells 136886–136899) leave **71–845**
distinct survivors. All **3,973,120 logits and bounds**, both picks per
window, and forced overflow pass the guarded replay. Stock/candidate
medians are **1.472–1.483 / 1.028–1.034 ms**; the paired cuts save
**0.435–0.472 ms**. Capture drops no tokens but adds GPU copies and is
not a paid end-to-end comparison. The observer guard minimum was
**1,856.67 MiB** and the installed service was restored. Receipt:
`draft-head-cert/private/agentops-head-q4-01/`.

**Keep the head leaf private.** The same-size nibble layout cannot alias
the raw head read by stock W1, prompt and NextN loading paths. Keeping
raw weights plus just the high plane adds **242.5 MiB**; do not trade
expert slots or guard headroom for the screen. The measured screen only
returns greedy picks; it cannot drive the default `high` HTTP sampler.
The AgentOps witness used explicit temperature zero. Other consumers
still need dense logits. Full real-weight CPU pack/unpack is exact,
but the dense materializer on the nibble layout was not timed, and the
other planar dense control lost. Revisit with a screened path over stock
storage or an exact same-size layout that first preserves dense fallback,
prefill and sampling. No target-head code or profile change.

**Sampled W2 exact top-20 (CPU).** Without bias, penalties or a
full-logit consumer, the existing sampler tail only needs the ordered
20 `(ID, FP32 logit bits)` pairs and the original Philox seed/cell.
The strongest exact Kth seed tuple can set a threshold; keep all rows
whose bound can reach it and rescore the two-column union with the
stock FP32 tree. A bounded oracle-row probe matches 320 tuples, but is
not a survivor-rate test. The complete scan across the eight archived
**greedy** 136.9K W2 operand pairs bounds all **3,973,120 logits**.
With 20 center-ranked seeds per column, the actual union is
**4,565–23,510** rows; **8/8** exceed the tested greedy leaf's 4,096 cap.
Even 64/128 seeds leave **4,382–21,940**. Do not truncate or infer
sampled GPU speed from the greedy leaf. A larger cap or tighter bound
must pay the sparse reads, and same-size dense W1, prompt and NextN
fallbacks still need qualification. Receipt:
`draft-head-cert/private/integration-w2/sampled-tuples/full-archived-01/`.

**Same-size dense fallback misses its speed gate.** A standalone gfx1031
leaf linked to the release library ran stock raw Q8_0 MMVQ (A) and the
nibble layout (B) in one 540,344,320-byte allocation. Both widths pass
13/13 cases with every FP32 word, nonfinite flag and greedy ID equal
(sampled IDs checked on two fixtures per width), including ties, Inf/NaN scales and signed zeros. The W1 operand is
a column of a W2 capture, not an actual W1 record. In ABBA BAAB visits of
24 timed evaluations each:

| Mean of four visits | A (ms) | B (ms) | B slower in |
|---|---:|---:|---:|
| W1 projection | 1.4829 | 1.4915 (+0.58%) | 3/4 pairs |
| W1 projection + greedy/nonfinite | 1.5301 | 1.5303 (+0.01%) | 2/4 pairs |
| W2 projection | 1.4916 | 1.5167 (+1.68%) | 4/4 pairs |
| W2 projection + greedy/nonfinite | 1.5249 | 1.5363 (+0.75%) | 2/4 pairs |

The gate needs a paired candidate-minus-stock estimate at or below zero
for both widths; neither passes. A one-copy packed head would make the
measured dense projections slower, and keeping raw weights plus the high
plane costs 242.5 MiB of VRAM the profile does not have spare. With sampled top-20 overflowing the cap on 8/8
operands, the certified head stays out of the engine. Receipts:
`draft-head-cert/private/integration-w2/dense-fallback/guard-{W1-replay,W2}-cached-01/command.log`.

**Zen 3 singleton cold gate/up (no integration).** Three no-expansion
AVX2 approaches for IQ3_XXS, IQ3_S and IQ4_XS preserve the release's
Q8_K activation bytes, FMA order and SwiGLU. The hardware test passes
**400,896 bitwise FP32 checks** using real weights from 27 historical
W2-route experts and generated activations. Combining the private leaf
measurements with historical format shares and the 136.9K singleton
census gives only **0.010–0.016 ms/round** at ideal eight-way scaling
and full exposure, versus a **0.35 ms** gate. This is a work estimate,
not a measured CPU/GPU critical-path delta. Guessing one next cold expert
per layer from the previous W2 visit covers only **3.7–7.8%** of next
singleton bytes and adds **31.7–39.2 MB** of unused reads per modeled
round. No CPU dispatch or speculative prefetch change. Receipts:
`cpu-cold-gu-zen3/{HANDOFF.md,parent-timing-yk3OQN/roof.txt}`.

### W2 mapped CPU row copy and combine

The released verifier can fold the ready wait into the mapped CPU row
copy, then run a separate combine that adds resident GPU rows. A private
Wave32 leaf reads the same mapped CPU rows in the combine, after the same
flag and system fence, and bypasses the zeroed hit-row buffer without
changing the `+0` add, first product or ordered FMAs. The guarded gfx1031
leaf matched **983,040 FP32 values**, including signed zeros and a delayed
producer. For K8/N2048, the 128-thread candidate takes **0.247/0.261 ms**
versus **0.492/0.488 ms** over 40 graph pairs with one/two CPU misses per
layer; this clears the **0.18 ms** leaf gate. It does not time the live
producer or the shared-expert queue join. No main dispatch change from the
leaf. Receipt: `w2-row-combine-01/guard-01/command.log`.

**Paid native W2 on the renamed split.** In guarded ABBA on the same
private gfx1031 ELF `907f56e1…11f6`, with IQ4_NL Engram and the live
200K Q4_0/c3200/T4096 profile, all four arms match **349 raw HTTP IDs**
(145/80/124), SSE, reuse, draft counts and expert hits. These are fresh
controls with the surviving weights, not the historical 343-ID tape.
The candidate removes one node per routed layer and retains the
shared-queue join and CPU publication. Only B records its W2 capture.

| Paired change (A → B) | First pair | Reverse pair |
|---|---:|---:|
| Whole-chain TG | 89.03 → 93.76 | 92.71 → 93.76 |
| Paid decode change per actual W2 round | −1.063 ms | −0.227 ms |
| 136,886-ID turn TG | 91.99 → 98.47 | 96.92 → 98.67 |
| Whole-chain PP | 1095.5 → 1176.6 | 1201.3 → 1190.9 |
| Sum of three SSE request wall times | −6.83% | +0.81% |

54.6K decode loses **0.192 ms/inferred round** in the reverse pair;
both 81.1K and 136.9K turns gain in both pairs. The prefill and first
control timing move too; do not attribute the entire first-pair gain to
a decode-only change. Guard minimum **1,793.53 MiB**, production restored.
The paid screen is not rollout qualification. Receipt:
`w2-row-combine-01/wire-paid-01/report.json`.

**Near-cap lifecycle on the renamed split.** The installed worker read
198,000 IDs at **1,132.34 PP**, stopped before decode, and saved frontier
**197,999** with frozen placement. Its two continuations matched. From
the same read-only anchor the private stock and mapped arms both stopped
an active W2 decode at **198,009** with matching state, then restored and
matched the independent installed-worker receipt: **64 raw IDs**, **30/32**
accepted drafts, and the same sealed canonical state at **198,063**.
The two-ID one-row path and 32-ID seeded W2 follow-up matched too. The
minimum over both guards was **1,918.78 MiB** and production was restored.
The short state witnesses are not timing controls. Receipts:
`w2-row-combine-01/nearcap-renamed-{control,mapped}-01/comparison.json`.

**Repeat BAAB on the private ELF.** The same chain and profile again
match **349 raw IDs**, SSE, reuse, draft counts and hits in all four
arms. Control 02-A's 54.6K turn decoded in **2,573.5 ms** versus
**1,575.2 ms** in its paired candidate; the other three controls took
1,582–1,645 ms on that turn. Its engine log counts 79 KFD queue
suspensions (4.52 s over the whole request, not decode-only) and the
guard recorded no fresh incident. The receipts do not identify the cause;
that turn is treated as an outlier.

| Paired change (A → B) | 02-A → 01-B | 03-A → 04-B |
|---|---:|---:|
| Decode saved per W2 round, whole chain | 5.505 ms (0.235 without the stalled turn) | 0.309 ms |
| 136,886-ID turn TG | 95.17 → 97.03 | 93.85 → 98.58 |
| Whole-chain PP | 1166.5 → 1188.6 | 1134.2 → 1172.9 |
| Sum of three SSE request wall times | −2.59% | −3.23% |

Across both private series every pair saves **≥0.227 ms per W2 round**
over the chain. B loses decode in single turns (−0.192 ms at 54.6K in
the first reverse pair, −0.511 ms at 81.1K here). The one pair with
slower PP and chain wall (ABBA reverse, −0.86% PP / +0.81% wall) is a
prefill difference. The changed code runs only in two-row W2 decode
windows, and stock PP alone ranged 1095.5–1201.3 across controls.
Guard minimum **1,664.1 MiB**. Receipt:
`w2-row-combine-01/wire-paid-baab-02/report.json`.

**Promoted to main dispatch (RDNA2, native W2).** `Verifier` now calls
`native_moe_combine_multi_hits_mapped` instead of
`copy_rows_from_mapped_after` + `native_moe_combine_multi_hits_added`
when the resident W2 owner8 path is on, the GPU is RDNA2, the group is a
two-row native W2 window without device plan, PCIe lane, remote helper,
profiling or LFUSE gate, and the folded row wait and combine hits would
have run. Every other path is unchanged. An unchanged-source rebuild with
only this diff (gfx1031, ROCm 10.2, `q4_lite`, ELF `f3c6ad26…e14c`)
was compared with the installed `3334a743…ae21` in guarded ABBA:

| Installed → main | First pair | Reverse pair |
|---|---:|---:|
| Raw IDs / SSE / reuse / hits | 349, equal | 349, equal |
| Whole-chain TG | 93.50 → 95.15 | 93.88 → 94.75 |
| Decode saved per W2 round | 0.349 ms | 0.184 ms |
| 136,886-ID turn TG | 98.06 → 99.22 | 97.73 → 99.11 |
| Whole-chain PP | 1179.2 → 1202.1 | 1195.2 → 1208.9 |
| Sum of three SSE request wall times | −1.89% | −1.12% |

From the 197,999-cell anchor both ELFs stopped an active W2 decode at
**198,009** with matching state and then matched the installed-worker
receipt: **64 IDs**, **30/32** drafts and sealed state at **198,063**, plus
the one-row and seeded W2 follow-ups. Guard minima **1,878.1 MiB** (ABBA)
and **1,915.1 MiB** (near-cap); production was restored after each run.
The speedup is about 1–2% of chain TG, well short of 120 tok/s.

**Mapped-combine rollout (2026-12-08).** The service switched to `f3c6ad26…e14c` from
`strata-deployments/qwen4-ablitv2-r102-rdna2-exact-2585e5ad-q4kv-c3200/`
through drop-in `99-w2-mapped-combine.conf`, with the same argv, KV,
c3200, T4096, native W2, adapt 1/32 and IQ4_NL Engram. The later
[350K deployment](context-350k.md) keeps this ELF and retains this
200K profile for rollback. At the mapped-combine rollout, health, auth,
worker ELF, argv and open model files passed the production check; a
160-token chat request decoded at 98.9 tok/s. To roll back the older
ELF change after returning to 200K, remove `99-w2-mapped-combine.conf`,
run `systemctl --user daemon-reload` and restart the service. The previous
`3334a743…ae21` deployment and its drop-in are unchanged. Receipts: `mapped-main-01/{main-abba-01/report.json,nearcap-02/comparison.json}`.

### W2 resident GU+down payload census

A private observer in the paid serial W2 loop recorded the actual
resident plans (expert, slot, arena offset, owners) of W2 windows 13–24
in the 136,886-ID turn: **480 layer plans**. The three turns match the
control `wire-paid-01/01-A` in **349 raw IDs**, SSE, reuse, keeps and
hits. Per window the resident GU+down logical payload is **620–787 MB**
(mean **719.6 MB**), below the **833 MB** level at which the historical
3.07 ms GU+down kernel time leaves under 0.60 ms at 337.8 GB/s. Streaming
719.6 MB at that rate would take **2.13 ms**. That is an estimate against
kernel times from different trace cells, not a measured saving. Weight-layout work on
the resident GU/down kernels is therefore not excluded; it still has to
be measured before the join on real plans. The census parser first
rejected 1,549 of 5,692 groups by bounding offsets at 3,200 MiB; sampled
slots end at up to 5,196 MiB in the 5.08 GiB arena of 3,606 slots, and
the fixed bound uses the arena size from the startup log. Guard minimum **1,791.7 MiB**. Receipt:
`w2-owner8-budget-cpu-01/census-01/{price.txt,01-census/plans.json}`.

### W2 HC-up TSUM did not reach its leaf gate

Stock Q6_K SiLU/up does eight Wave32 reductions for four rows and two
columns. The private S26 TSUM variant preserves the additions in each
reduction and shares lane moves. On gfx1031 with the 80 original trunk
matrices rotating through a captured graph and **proxy** activations,
all gate, product, mixed and bookend words match (plus three edge cases).
TSUM raises registers **35→53** in this build, keeps **576 B LDS** and
**8 resident blocks/CU**, and neither arm spills. Including unchanged
mix, stock→TSUM is **1.245→1.068 ms** (ABBA) and **1.246→1.071 ms**
(BAAB) over 80 pairs. The **0.176–0.177 ms** savings miss the **0.20 ms**
screen; no live capture/replay or engine integration. Receipt:
`w2-hc-up-tsum-cpu-01/replay-01/guard/command.log`.

### Two wider verifier discriminators

**Raw Q5_K shared-Y:** in eight guarded real-weight GDN layers on
gfx1031, the prototype loads each stock Q8_1 fragment and derives its
integer compensation once for both existing output rows. No prep kernel
or new resident backing. W3 and W4 match **344,064 / 458,752** FP32 words
and bookends; the source activation capture is from T4096, not an actual
decode round. W3/W4 median leaf savings **2.59 / 19.22 µs/layer** project
**0.078 / 0.577 ms** over 30 layers, both below the **1.00 ms** gate. The
large W3 static instruction drop did not translate to a material gain.
No integration. Receipt: `q5-lane-reuse-cpu/guard-W{3,4}-shared-01/`.

**Certified target head (CPU, no GPU performance claim):** QEngine's
fixed INT4 top-R can omit the exact winner. A separate prototype for
v2's 248,320×2,048 Q8_0 full head rescored all rows whose outward-rounded
bound could beat an exact incumbent, including ties. No violation on
**28,672** checked stock-tree scores with real head weights. On two archived FFN
Q8_1 proxy windows, the 4-bit bound leaves **74.80% / 8.72%** distinct
survivors (W3/W4); 6+2 box leaves **48 / 22** of the 4,096 sampled IDs.
These are not actual target-head activations or full vocab rates. At the
old **1.455 ms** head price, 4-bit + eight norms needs at least **0.781 ms**
of first-pass bytes at the historical bandwidth, before scan, queue,
and sparse re-read. Do not build fixed top-R or assume an exact 4-bit
win. Capture actual **W2** head Q8_1 and stock logits, then price 6+2 or
progressive prefix refinement without a duplicate packed head. Preserve
the full logits path for sampling and unsupported dispatch. Receipt:
`draft-head-cert/private/README.md`.

## Native MTP3 and refreshed weights (2026-12-07)

New operator target: **120+ TG** sustained on Phoenix single-stream AgentOps
(150+ as a research target), without giving back qualified PP, physical 200K,
or target correctness. First qualify prefill with the original GGUF; keep
checkpoint identity, draft weights, verifier width, and KV backing as separate
changes. After W2 old/new, compare W1–W4 and test adaptive widths only if saved
rounds cover measured cost. Include 32K/64K continuations and a near-cap canary:
per-depth unconditional acceptance and conditional survival, IDs/round,
round latency, ms/emitted ID and p90 delivery. W4 must handle every accepted
prefix, including all rejected or all accepted, while preserving streamed
commit/STOP, live adaptation, prefix reuse and SAVE/RESTORE.

[Qwen update](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)
and [Unsloth notes](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/400b9113d44de8dfb8541a690aebbeaf8f597d3b/MTP/README.md):
reported unconditional depth rates **0.87/0.49/0.16 → 0.85/0.68/0.54**,
W4 yield **2.51 → 3.07**. The first-depth figure is not a forecast of W2
improvement. With these yields alone W4 could afford about **1.66×** new W2
round cost (3.07/1.85); at 120 TG the round budget would be **25.58 ms**
for W4 versus **15.42 ms** for W2. These are scenario bounds, not gfx1031
measurements. Reuse the saved `w3-chain-plus-lazy.patch` as a one-shot reference,
not a serving implementation. Prioritize a correct cheap chained NextN
transaction and a wide verifier reusing weights (Carnelian MMVQ_IL donor).
DFlash2 remains a separate follow-up, not part of this comparison.

The local transplanted Abliterated Multilingual v2 GGUF is already present;
`MTP-GRAFT-RECEIPT.json` describes all 30 replaced tensors, unchanged trunk and
Q8_0 target head, and BF16-exact routers. Native NextN opens `o.native_shards`
independently of the trunk pack. In the actual CPU regression, both original
and graft shard sets share the previous sample fingerprint `403ecd39663cc342`.
The new full loader-view digest is `fd70b618106dc739` vs `daaff8eb164393b1`
(32 views include the fused HC splits). The reader accepts the same identity
and refuses the graft before restore admission. Sample-only Native NextN
sessions are likewise refused, not silently rebuilt or accepted. No change
to the disk format or to identities without native NextN. No inference
qualification of the graft is implied by this regression.

The ROCm 10.2 gfx1031 worker also verifies this at c1792 with physically
backed Q8_0 200,000 cells. Private symlinks with the pack's old basenames
resolve to the new shards; the untouched `native_experts.txt` pack loads.
The saved model IDs are `06ce578b22fdea30` (old) and `1e510e1f3f19d39a`
(graft), with identical config ID `ad6b9e23b923b78c`. Both same-model
SAVE→RESTORE round-trips are byte-exact in canonical state. The graft
worker refuses the old checkpoint (`SERR invalid 0`) before reading payload;
a fresh SAVE proves the refused restore did not change its live state.
Both original GPU guards passed. Receipt: `phoenix-kfd-backing-01/native-nextn-identity/real-01/`.
This check uses a short original tape and is not a throughput or acceptance result.

### Campaign handoff

The operator moved the primary goal to decode after the repeatable prefill
bundle results; 1,500 PP is not a prerequisite. Keep the
[prefill qualification limits](../H-qwen4-prefill-strata-native-i8-gfx1031/kfd-backing.md#consolidation-handoff-to-decode-2026-12-07)
visible in every comparison. The first fixed-width old/graft contrast uses
one compute-only ELF, physical Q8_0 200K, c1792 and the same frozen placement.
The width study reuses private `native-mtp3` `91ab6328`, with the standalone
checkpoint patch cherry-picked as `423c38ed`. Its earlier 200-window and
120-adaptation CPU cases are not a serving GPU result. Compare real depth
rates under the same placement and then checked live swaps; staged backing,
MTP weights and target window width are not one variable.

### Graft-only W2 contrast: 32K

On RX 6700 XT / ROCm 10.2, the same compute-only ELF `3334a743…ae21`,
physical Q8_0 200K all-DEVICE, c1792 (2,010 slots), frozen placement,
32,746 repo-code IDs and 256 greedy outputs. The guard passed each arm.
Only the Native NextN shard paths change (same trunk pack and target head).
These are worker-protocol results, not HTTP or c2560 live-adaptation rates.

| ABBA arm | Drafts accepted / offered | IDs/round | Mean ms/round | ms/ID | TG | Pipe p90 gap ms |
|---|---:|---:|---:|---:|---:|---:|
| Original | 103/152 | 1.6732 | 22.34 | 13.350 | 74.91 | 24.43 |
| Graft | 104/151 | 1.6842 | 21.67 | 12.867 | 77.72 | 23.97 |
| Graft | 104/151 | 1.6842 | 22.88 | 13.588 | 73.59 | 25.42 |
| Original | 103/152 | 1.6732 | 22.62 | 13.517 | 73.98 | 25.01 |

All 256 target IDs match in all four arms. Single-depth survival moves
**67.76%→68.87%**, saving one round; the measured yield moves only **+0.66%**.
Thus no reproducible W2 speedup (pair signs disagree). At that yield,
120 TG needs **14.04 ms/round** on this workload, against the measured
**21.67–22.88 ms**. The wider-window experiment needs its own paid
break-even: this result cannot infer either higher-depth acceptance or cost.
The per-request KFD union ranges from 0.42 to 1.46 s and includes prefill;
do not subtract it from decode wall time. Receipt: `phoenix-mtp3-receipts/w2-graft-32-abba-01/`.

### 64K W2 interrupted control and width build

The matching frozen c1792/all-DEVICE 200K 64K series completed only its
first pair, with the same 65,516-ID code continuation and 256 generated
IDs. The IDs match exactly. Original: **116/138**, 1.8286 IDs/round,
**24.39 ms/round**, **74.98 TG**, pipe p90 **27.95 ms**. Graft:
**113/141**, 1.7902 IDs/round, **24.07 ms/round**, **74.37 TG**, pipe p90
**27.48 ms**. The first pair does not show a W2 graft benefit. At the
observed 64K graft yield, 120 TG needs **14.92 ms/round**. The third arm
was stopped during prefill: VRAM fell from **2,678 to 299 MiB** between
samples (default floor 1,536 MiB). Health probe passed; there were no
fresh kernel-fault warnings in this receipt. The fourth arm did not
start. Keep the two completed arms and the guard failure separate from
a complete ABBA or a kernel regression. Receipt:
`phoenix-mtp3-receipts/w2-graft-64-abba-01/`.

Private width worker `d5938c15` also refuses file-slot reassignment or
GGUF device roles when provisioning W3/W4: the former can change
placement in flight, the latter cannot guarantee the W2 fallback
verifier layout. Both admission checks reject before model load. The
ROCm 10.2 gfx1031 `q4_lite` ELF `ac8c6c1b…95d13` linked and passed
`native_mtp_window_test`, `native_mtp_adapt_test` and
`conversation_file_test`. The first full-200K width attempt did not
start the worker after the guard stop. These are not W3/W4 GPU state or
serving results. A separate bounded instrumentation build captures
actual committed target logit rows by source cell for W1–W4; the first
post-prefill logit alone tests only the W1 anchor. Its timings must not
be used as untraced throughput.

### First actual W4 target-logit witness (32K, bounded lab)

The full model would not admit at the available idle VRAM. A separate
lab-only pair kept Q8_0 and all-DEVICE placement, with **36,000 physical
cells**, c1536 (**1,717 frozen slots**), T4096, the graft and 32,746
input IDs. This is not a reduction of the 200K production requirement.
The shared GPU guard passed both arms. Against W2, W4 matched **all 64
FP32 target logit rows bit for bit** (248,320 logits per row) at the same
committed source cells, including **60 rows actually computed in W4**,
3 in W3 and the initial W1 anchor. The 64 emitted IDs also match. This
is not merely a first-anchor comparison.

| Graft width cap | Windows | Kept drafts by depth (accepted/offered) | IDs/window | 120 TG budget |
|---|---:|---|---:|---:|
| W2 | 35 | 29/33 | 1.8286 | 15.24 ms |
| W4 | 24 | 19/23, 14/23, 7/22 | 2.6667 | 22.22 ms |

W4 had 22 full W4 rounds, one W3 and the W1 anchor. It kept 0, 1, 2 or
3 drafts in **5/5/7/7** rounds respectively (includes the anchor in the
zero class). Survival conditional on reaching the depth was **82.6%,
73.7%, 53.8%**; rate per offer was **82.6%, 60.9%, 31.8%**. The first 64
outputs favor W4 yield, not necessarily performance: it can afford
**1.46×** the matched W2 cost, but the instrumented/noisy round costs
were 81.51 and 139.78 ms. Neither those costs nor their ratio are an
untraced throughput qualification. Request-wide KFD union was 3.69 and
4.34 s; it cannot account for or be subtracted from the verify time
without a decode-aligned trace. Receipt:
`phoenix-mtp3-receipts/lab-round-32-c1536-01/committed-contrast.json`.

### Untraced frozen width screen (32K, bounded lab)

Same graft, ELF and fixed c1536 placement (1,717 expert slots), 36,000 physical
all-DEVICE cells, 32,746 actual input IDs. All five guards passed and all 256
greedy IDs matched across W1–W4 and the repeated W2. Keep the slow arms:

| Arm | PP tok/s | Rounds | IDs/round | ms/round | TG tok/s | Pipe gap p90 ms | 120 TG budget ms/round |
|---|---:|---:|---:|---:|---:|---:|---:|
| W2 | 600.8 | 150 | 1.7067 | 101.23 | 16.86 | 119.73 | 14.22 |
| W4 | 667.2 | 118 | 2.1695 | 36.77 | 58.99 | 39.61 | 18.08 |
| W3 | 436.2 | 126 | 2.0317 | 123.04 | 16.51 | 199.25 | 16.93 |
| W1 | 678.0 | 256 | 1.0000 | 66.65 | 15.00 | 116.82 | 8.33 |
| W2 | 443.8 | 150 | 1.7067 | 93.57 | 18.24 | 146.22 | 14.22 |

Actual W4 accepted **78/117, 43/116, 17/116** per offer; conditional rates
were **66.7%, 55.8%, 39.5%**. Full keep histogram was 40/35/26/17 (includes
the anchor in the zero class). W4 can spend only **1.27×** W2's round cost
on this longer tape, not the **1.46×** from the first 64 IDs. W4's single faster
arm is not a timing result: fresh PP and GPU-reach wait also varied widely.
At fixed placement it used **16.09 ms/round** in the CPU jobs counter versus
10.53/11.09 at W2; these counters overlap and cannot be summed as wall time.
The existing timing report prints zero for native draft because it starts
its draft clock after commit; actual native proposal runs before verify.
Do not treat that zero as cost evidence. Use warm same-worker comparisons and
separate proposal from verify and reseal. Receipt:
`phoenix-mtp3-receipts/lab-width-32-c1536-01/`.

### First live committed W4 HTTP turns and request fallback blocker

The gfx1031/ROCm 10.2 graft worker at **36K physical**, c1536, legacy
committed window-clock adaptation (`--adapt-every 1 --adapt-swaps 32`) served
two SSE AgentOps turns with real repository/tool text shortened to fit.
The first processed 32,234 prompt IDs and emitted 64 (22 W4 of 24 rounds,
40/66 drafts kept, **57.6 TG**). The second processed 32,759 prompt IDs,
**32,233 reused**, and emitted 42 (13 W4 of 15 rounds, 27/39 kept,
**77.1 TG**). The engine retired 27.5 and 25.4 swaps/window. These are
first-request observations, not a paired W2 comparison or sustained rates.

The next request, a named tool call, was rejected before decode by the
committed adaptation worker. The HTTP frontend primes the call by appending
prompt tokens; the non-thinking Qwen4 sampling preset passes presence
penalty 1.5 and `penalty_last_n=64` even at temperature zero. The refusal
also covers explicit `logit_bias`, but the error does not identify a field.
The scope failed on the request error, not GPU admission; the HIP probe
passed and no new kernel diagnostics were recorded. This run did not reach
STOP/retry, vision or SAVE/RESTORE.

Private `b09894fe` caps these requests at W1 on either committed clock,
without disabling the sampler, NextN seal or route retirement. The next
eligible request can use W3/W4 again. Host native-window, adaptation and
bias checks and 21 frontend tests pass. See the [live rerun below](#live-cell-clock-http-witness-physical-200k); placement-matched sampled parity is still required.
Receipt: `phoenix-mtp3-receipts/lab-http-live-32-c1536-01/`.

### Live cell-clock HTTP witness, physical 200K

On resume, private `b09894fe` linked for gfx1031 q4_lite / ROCm 10.2
(ELF `d6c2a3b17543052c3197061d005fd963e35af825370f66d6da2bb1a8ebaf73ab`;
HIP fatbin unchanged). The first bounded AgentOps run used graft, c1792
(2,010 slots), physical 200K Q8_0 all-DEVICE, T4096, W4 cap and live
swaps at absolute eight-cell boundaries (up to 64 swaps). It did not
include the production exact Prefill bundle. The first two turns emitted
53/49 IDs at **45.8/78.3 TG**, with 15/13 actual W4 windows and 32,233
cached prompt IDs on turn two. This is not a matched timing comparison.

The named tool returned the requested slot; its tool result returned
`AMBER-961`. Both requests had zero drafts. A subsequent eligible
reasoning request drafted again. Green/red/green vision and the following
text request passed. The trace shows 167 adapt boundaries, all multiples
of eight, and 10,469 swaps. The first disconnect reached the worker's
completion and the server logged `disconnect, cancel=True`, but the
harness accepted only `cancel, cancel=True` and exited before retry. The
health probe passed and warnings were historical only. That failed scope
is not a STOP/retry or SAVE/RESTORE pass.

A second run observed cancellation and worker completion, then retried
using **32,758 of 32,759** cached prompt IDs: 49 output IDs by count, 42
drafts offered, and equal streamed reasoning, content, finish and tool
payload to the pre-disconnect turn. It passed both fallback tool checks
again but the long-reasoning canary reached its 1,024-ID output limit
before the final answer repeated the correct number. Do not count this
as a green combined lifecycle scope. The first run reached vision and
the second reached retry; neither checked exact ID or checkpoint parity.

Run `-03` passed retry, tool fallback and the longer reasoning canary,
but the third vision request had no final text and failed the green check.
These three runs are partial HTTP evidence, not a green combined lifecycle.

A separate guarded direct-worker comparison on the same c1792/Q8_0
physical-200K profile used fresh W1-cap and W4-cap workers with the same
profile, prompt tape and committed-cell clock. All **128 raw target IDs**
matched across explicit bias, seeded sampling, penalties and a neutral
retry. Ordered committed route rows, boundary positions and swap counts
matched. STOP before decode preserved the canonical frontier; each worker
restored its own anchor and the final states matched. The neutral retry
ran **14 W4 windows and kept 11 guesses** in the W4 arm. There was no
cross-cap restore, live slot-table dump, or integrated exact-Prefill test.

Receipts: `phoenix-mtp3-receipts/cell-lifecycle-32-physical-{01,02,03}/`,
`b09894fe-direct-parity-01/`. Use separate, unbounded AgentOps turns for
W1–W4 phase timing.

### Physical 200K: same-frontier width screen and paid AgentOps rounds

**Worker, frozen placement:** RX 6700 XT / ROCm 10.2, graft, c1792
(2,010 slots), physical 200K Q8_0 all-DEVICE, T4096. One worker stopped
after the prompt, saved its 32,745-cell frontier and warmed each width.
Every measured arm restored it, reused those cells, read the final prompt
ID and emitted the same 256 greedy IDs. All nine canonical end-state
hashes match (trunk and native NextN). No state or per-round logit dump
was enabled during the timed decode. W3 and W4 genuinely ran (129 W3
windows per W3 arm; 117 W4 and one W3 per W4 arm).

| Fixed cap | Measured arms | IDs/round | Mean round ms, range | TG, range | Pipe p90 gap ms, range |
|---|---:|---:|---:|---:|---:|
| W1 | 1 | 1.000 | 17.55 | 56.99 | 19.61 |
| W2 | 4 | 1.684 | 20.71–21.42 | 78.61–81.33 | 22.98–23.88 |
| W3 | 2 | 1.954 | 26.66–26.82 | 72.87–73.31 | 28.21–29.07 |
| W4 | 2 | 2.133 | 32.76–32.92 | 64.80–65.12 | 34.90–35.23 |

W1 ran last (one arm). Interleaved W2/W4 and W2/W3 comparisons agree in
sign. W4 needs **17.78 ms/round** at its measured yield for 120 TG.
This qualifies frozen-state width parity on this fixture, not live
placement, non-greedy fallback, or a wider default.
Receipt: `phoenix-mtp3-receipts/warm-32-physical-01/`.

**HTTP phase diagnostic, separate workers:** same model, hardware, c1792,
physical capacity, frozen placement and T4096. Three untruncated real
AgentOps repo turns used **54,601 / 81,055 / 136,886** prompt tokens
(directory name `32` does not describe the HTTP lengths). Both caps
reused **54,600 / 81,054** on the later turns. Both emitted 102/161/233
IDs by reported count, with equal reasoning, content, parsed tool calls
and finish reason. The HTTP comparison does not expose raw emitted IDs.
The deferred BOOTTIME diagnostic reconciles all reported output counts
and instrumented phase sums; neither arm had new guard warnings.

| Cap | Paid rounds | IDs/round | TG, all three | Mean verify ms/round, per-turn range | Proposal ms/round | Seal ms/round | SSE p90 gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| W2 | 274 | 1.810 | 65.36 | 25.95–26.12 | 1.16–1.24 | 0.45–0.46 | 30.75–31.74 |
| W4 | 197 | 2.518 | 55.73 | 40.98–41.41 | 3.20–3.47 | 0.60–0.64 | 48.31–51.16 |

W2 accepts **222/270** first drafts. Among the 191 actual W4 windows,
**149/191, 97/191, 52/191** survive depths 1, 2 and 3 unconditionally
(conditional **78.0%, 65.1%, 53.6%**); all four W4 accepted-prefix
lengths occur. W4 saves 77 rounds but raises wall time by **17.3%**.
At this yield, 120 TG needs **20.98 ms total** or about **17 ms verify**
with the measured proposal and seal. Verify in this frozen case spends
**23.0–24.0 ms** draining CPU expert work versus **12.4–12.7 ms** at W2;
GPU-reach wait also grows (W2 **10.8–11.7**, W4 **14.3–15.9 ms**). The
host and GPU categories are not independent removable costs. Frozen
W4 hit rate is only **47.9–51.6%**. First measure the same HTTP chain
with matched committed-cell adaptation and its actual residency/swaps;
only then size the GPU kernel and cache-policy opportunities. Faster
NextN alone cannot close the gap. This diagnostic is not a timed live
ABBA and does not qualify W4. Production c2560 all-DEVICE native W2 was
restored and passed `/health` after the series.
Receipt: `phoenix-mtp3-receipts/phase-http-32-physical-01/`.

### Live AgentOps width costs, physical 200K

On RX 6700 XT / ROCm 10.2, the `b09894fe` candidate with deferred
BOOTTIME phase/ID logging (`3aa68c9b…4984`) served the unbounded real
54,601 / 81,055 / 136,886-ID AgentOps prompt chain. Each arm started a
new worker, with graft, c1792 (2,010 slots), physical 200K Q8_0 all-DEVICE,
T4096, eight-cell boundaries and at most 64 swaps at a boundary. This
binary does not include the exact Prefill bundle. Each width cap ran once;
all four guards passed, with historical warnings only. Turn 3 reused
81,054 cached IDs; turn 2 reused 54,600. Each HTTP turn reconciled one
native phase/ID group with its usage and SSE payload. All **815 emitted
IDs** and streamed reasoning, content, finish and tool calls matched
across the four caps. The phase logs do not prove per-layer route or slot
identity. This is diagnostic timing, not an untraced release ABBA.

| Cap | Paid rounds | IDs/round | Mean paid ms/round | TG, all three | 120 TG budget, ms/round |
|---|---:|---:|---:|---:|---:|
| W1 | 815 | 1.000 | 19.09 | 52.39 | 8.33 |
| W2 | 472 | 1.727 | 23.18 | 74.50 | 14.39 |
| W3 | 396 | 2.058 | 28.33 | 72.65 | 17.15 |
| W4 | 372 | 2.191 | 34.37 | 63.75 | 18.26 |

Among actual W4 windows, **196/241, 110/241, 54/241** drafts survived
depths 1–3 (unconditional); all accepted-prefix lengths occurred. On
actual W3, **247/300, 136/300** survived depths 1–2. W3 took about
**2.5%** more paid time than W2, W4 **16.9%** more. W4's first turn
has a 26.32 ms mean GPU-reach wait versus 14.11/15.31 ms later; the
cause is unestablished. Even excluding the first turn from every arm,
W2/W3/W4 give **75.10 / 73.28 / 68.37 TG**. The longest turn gives
**76.22 / 73.77 / 68.41 TG**, with CPU expert drains **5.69 / 7.94 /
9.33 ms per round**, GPU-reach waits **12.44 / 13.85 / 15.31 ms** and
adaptation **0.82 / 0.96 / 1.00 ms**. The measured cold leg on that
turn is substantially smaller than in the separate frozen screen.
Removing only the booked CPU drain and adaptation, with the other
buckets unchanged, would still leave **15.96 / 18.43 / 20.59 ms** there
for budgets **14.27 / 16.80 / 17.63 ms**. This subtraction is a cost
check, not a causal counterfactual: placement also changes GPU work.

Keep W2 as control. W3 is closer to break-even and the first place to
price an exact kernel win; do not make W4 unconditional or forecast 120 TG
from acceptance alone. Optimize both exposed CPU misses and the GPU
verifier per column. Receipt: `phoenix-mtp3-receipts/cell-phase-http-physical-01/`.

### Live cold-expert follow-ups (Q8_0 control)

- **Committed-cell cap:** CPU replay at c1792 reproduced all 32 observed
  boundaries and swap counts, eight hit totals, and committed route hashes
  from the direct W1/W4 fixture. Cutting 64 to 32 swaps at stride eight
  reduced modeled adapt time from **15.29 to 8.45 ms** on the W4 retry, but
  made modeled exposed work plus exchange **0.114 ms/kept row slower**.
  Sensitivity spans 0.015 ms faster to 0.191 ms slower; the held-out CPU
  model error is larger than the policy delta. Short W1 fallback turns
  favored 32 in the model. Keep 8/64 as the *Q8_0 lab control*, not a
  production recommendation; reprice at Q4_0/c3200 before selecting a
  live policy. Receipts: `cell-placement-replay/`.
- **AVX2 cold down reuse (private):** share weight unpack across owners
  without changing Q8_K activations or FP32 accumulation order.
  Standalone Zen 3 two-owner down is **83.98→53.26 µs**;
  four-owner **167.59→82.60 µs**. Exact against ggml across Q4_K,
  IQ3_S and IQ4_XS, including the full native CPU expert pipeline.
  Only **366/2,006** cold groups have multiple owners across 16 actual
  W4 IQ4_XS layers; an eight-worker scheduling replay projects about
  **0.20 ms/round**, not an engine measurement or a path to 120 TG on
  its own. Receipts: `cpu-cold-down-zen3/HANDOFF.md`.

### Decode leaf evidence: NextN plan and IQ3 resident reuse

- **On-stream NextN K8 plan (`43577c22`, private):** removes an ID D2H,
  host routing fence and plan H2D from a serial proposal. Guarded gfx1031
  fixture: all 19 plans, flags, expert parts and FP32 ordered combines
  exact, including every invalid-ID rank and status reset. The original
  traced seam is **50–53 µs** per proposal; eliminating all three would
  save at most **~0.15 ms** per full W4 round under those traces. This is
  a plausible small optimization, not a way to close the throughput
  budget. Receipt: `nextn-onstream/.private/guard-plan-01/`. Actual model
  and untraced improvement still unmeasured.
- **IQ3 resident sign predecode (MMVQ_IL-inspired, private):** guarded
  same-ELF W2/W4 layers 0/8/16. Original quantized weights and real W2
  route IDs; estimated residence, four-row grouping is a replay proxy,
  and Q8_1 activations are generated. All gate/up, SwiGLU Q8_1 and down
  bytes match. W2 IQ3_XXS and IQ3_S hot gate/up already lose to the raw
  control before charging fill (L0 **33.27→37.28 µs**, L8
  **34.67→41.30 µs**). At W4 L0 the hot decode is faster
  (**312.90→278.23 µs** vs raw-specialized), but one paid fill costs
  **315.85 µs**; W4 L8 raw-specialized **66.93 µs** beats the hot
  predecode **70.52 µs**. Do not extrapolate the L0 hot-only number:
  this W2/W4 ABBA proxy does not meet the **0.45/0.8 ms**
  exposed round gates, and expanded backing also costs **304/208 KiB**
  per IQ3_XXS/S slot. Keep resident weight reuse as a direction, not
  this cache-fill layout. Receipts:
  `mmvq-il-gfx1031/guard-route-w{2,4}-02/`.

- **Actual Carnelian activation IL (rejected at leaf gate):** on gfx1031 / ROCm
  10.2, captured device Q8_1 and resident plans for 12 real W3 and 12 real
  W4 decode rounds from the 32K tape, each over 16 IQ3_S layers with c1792
  frozen and physical 200K Q8_0. There were **705/1,818** W3 and
  **940/2,220** W4 multi-owner groups. With the original weights, both
  IL schedules match original full gate/up, SwiGLU Q8_1, routed down
  and inactive sentinels bitwise. In same-ELF HIP-event ABBA, including
  pack + gate/up + SwiGLU + down, the sums of per-layer savings over
  both cuts were **−0.092/−0.091 ms** (W3 R1), **−0.116/−0.295 ms**
  (W4 R1), **+0.010/+0.014 ms** (W3 R2), and **+0.045/+0.045 ms**
  (W4 R2). Gates were **0.60/0.80 ms**. Do not integrate this
  pack-and-dispatch schedule; a different reuse design must amortize
  the pack or remove it. These are isolated service sums, not exposed
  verifier time. Receipts: `mmvq-il-gfx1031/{actual-qil1-32-01,replay-qil1-32-01}/`.

- **Dense Q5_K correction panel, W3/W4:** in the saved gfx1031 trace
  QKV, gate and SSM-out rise **2.512→4.329 ms/round** from W2 to W3;
  share the exact integer compensation in an activation panel and reuse
  one pack across QKV and gate. The guarded same-ELF leaf matched
  **344,064 / 458,752** FP32 words at W3/W4 plus canaries, with original
  weights from 8 layers and real L0 prefill activations. Price both pack
  launches: first noisy W3 paired median projects **+0.68 ms/round**
  over 30 layers, but only 5/8 positive pairs and dropping the single
  best pair reduces projection to **+0.11 ms**. W4 projects a
  **0.55 ms loss** (2/8 positive). W3 timing remains inconclusive;
  this is not a clean W4 verifier improvement. Receipts:
  `wide-dense-verifier/guard-W{3,4}-01/`.

## Initial plan (clay, not rails)

1. **P0/P1 RECON + profile.** Measure the production binary on a 32K prompt with a long decode.
   Split the round into GPU ring wait, CPU expert pool, NextN proposal, append/seal and commit.
   Read the decode call chain and donors (Strata, PolyStrata, llama.cpp, ik_llama.cpp).
2. **P2 residency.** Check the uniform profile/22% hit hypothesis; trace routing; simulate placement
   policies (frequency, online LRU, prompt-informed); try the existing adaptive tier; then target
   the exposed per-layer CPU critical path, not just the hit rate.
3. **P3 verifier kernels.** Once the CPU path shrinks, GPU kernel time dominates. Profile per-kernel time
   (rocprofv3) and compare with a bandwidth model. Candidates: multi-row reuse in W2 GEMV, Q6_K head,
   GDN/QSA decode, launch count, and handshakes.
4. **P4 native MTP.** Two D2H syncs + one H2D plan per proposal (2.18 ms); GPU-side expert plan.
5. **P6/P7.** Independent arithmetic review by a `general-purpose` subagent; integrate, rebuild
   production, re-profile.

## Measurement setup

- Production `qwen4-pp1k-3d3285b1` (source = `main` `1c0d12e1`, docs-only after `3d3285b1`).
  Flags: `--expert-cache 2048 --adapt-every 0 --pcie-frac 0 --spec 2 --native-mtp --max-context
  200000 --prefill 4096 --kv q8_0 --ple-io direct`, `STRATA_IQ_MT_MIN=1 STRATA_MMQ_KQ=1 STRATA_DENSE_MMQ=1`.
- Tapes: `gen32k` = 32,700 IDs from the 64K RedStrata-source tape + an open "explain and rewrite"
  request (32,746 IDs); `gen64k` (65,516) is the same request after 65,470 IDs. Greedy, 256 new IDs.
  The earlier "17 times 19" tapes stop after ~36 IDs and are too short for decode.
- Guarded with `rdna2-rnd/scripts/run_guarded.py`; runs in
  `~/.cache/opencode-tmp/opencode/polystrata-runs/H-qwen4-decode-roofline/`.

## Results so far

### P1 baseline (32K, production, 256 IDs)

| Arm | TG tok/s | Round ms | GPU ring wait | CPU pool | Hits | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| W1 | 36.79 | 27.2 | — | 11.46 | 24.4% | — |
| W2 | 42.12 | 41.9 | 18.30 | 19.00 | 24.4% | 111/144 |

W2 round: NextN proposal 2.18 ms, append/seal 0.54 ms. Per layer, the CPU handles 9.75 distinct
experts per round (12.06 routed misses) at 31.5 GB/s. W1/W2/routing-dump IDs are identical.

### P2 residency

- **Hypothesis confirmed.** The production `expert-profile.bin` is byte-identical to
  `profile-uniform-40x256.bin`, which ranks experts in ID order. The global prefix of 2,303 slots holds
  experts 0..~57 of each layer, giving a 24.4% hit rate at 32K.
- **Routing is concentrated within one request** (decode trace, 289 rows × 40 layers). Effective
  experts per layer are 40–118 out of 256. A profile from the first half gives an **85.9%** hit rate on
  the second half; per-layer LRU at 57 slots gives **84.6%**.
- **Existing adaptive tier (E2E, arithmetic change):**

| Arm | TG tok/s | Hits | CPU pool | Ring wait | First ID diff vs W2 prod |
|---|---:|---:|---:|---:|---:|
| `--adapt-every 4` (96 swaps) | 53.50 | 74.8% | 6.79 | 20.94 | 61 |
| `--adapt-every 1 --adapt-swaps 32` | **54.64** | 74.3% | 6.95 | 20.76 | 118 |
| `--adapt-every 2 --adapt-swaps 64 --adapt-min-gain 1.1` | 53.92 | 77.6% | 6.03 | 21.27 | 84 |

  Moving an expert between CPU (Q8_K activations, ggml dot order) and GPU (Q8_1) changes its
  rounding, so the greedy tape diverges after 61–118 IDs. This is not an exact optimization; it
  needs a quality measurement (KL/teacher-forced), as the MMQ prefill change did. After this
  change the GPU ring wait (~21 ms/round) is the largest term.
- **Quality of placement (teacher-forced, `STRATA_VERIFY_LOGITS`, 256 positions at 32K):** W1 and W2 logits
  are bitwise identical. Adaptive vs production placement: mean KL 3.65e-3 (median 1.7e-3), top-1 96.9%,
  dNLL +0.0075 ± 0.0034 on production's own text and +0.0050 ± 0.0036 on the adaptive arm's own text. The
  control (same 22% GPU share, experts in reversed ID order) gives the same KL (3.3–3.6e-3) and a larger dNLL
  (+0.0136/+0.0085), and a static high-hit profile +0.0126/+0.0098. Placement changes are inside the
  perturbation floor of any reshuffle; production's ID-order placement simply scores lowest on these texts.
  `--prefill 2048` vs 4096 gives bit-identical logits (not a jitter arm).
- **Prompt routing does not predict decode routing:** a 2,303-slot profile ranked by the 32K prompt's routing
  hits 24% of decode lookups (= ID order); only the last 128 prompt tokens reach 47%. Decode-trained profiles
  generalize within a task type (code explanation 32K↔64K: 86–87%) but not across (math, Russian: 35–62%);
  leave-one-out mixtures 55–72%. E2E with adaptation: uniform 74.3%, math+ru profile 80.8%, code+math+ru 82.5%
  hits; a static code+math+ru profile alone 69.3%. Window p50 moves only ~1 ms: pool time falls, ring time rises.

### P3 verifier kernels and graph size

- An empty graph node costs ~2.8 µs (STRATA_DUMMY_NODES=40: window p50 32.80 → 37.25 ms for 1,600 nodes).
  The W2 window graph had 3,130 nodes (~8.7 ms); rocprofv3 showed 3,329 kernels/round, `wait_flag` (GPU idle on
  the CPU pool) 5.7 ms/round, the Q6_K HC-up GEMV at ~54 GB/s, and the head read twice (verify + draft).
- Committed, all bitwise exact (window hashes, W1/W2 IDs, independent reviews with differential tests):
  - `ab5f4faa` native HC read per window (`gr_read_quantized_multi`): 4K fixed placement window p50
    41.26 → 38.15 ms; 32K with adapt 54.60 → 60.06 tok/s.
  - `a8fcea67` Q6_K n_in=256 kernel using every warp: 38.78 → 36.83 ms (4K, back-to-back).
  - `a3204266` window router for 256×8 (one BF16 GEMV + one top-k).
  - `698b2832` fused post+norm+Q8_1 and SiLU+Q8_1, HC down+inject in one launch; 2,332 → 2,014 nodes.
    The first version was not exact: HIP contracted the norm's output product into the Q8_1 sum reduction
    (even `__fmul_rn` lowers to `fmul contract`); `#pragma clang fp contract(off)` fixed it (reviewer ISA check).
- Combined, 32K, decode-trained profile + `--adapt-every 1 --adapt-swaps 32`, same binary, ABBA, all 256 IDs
  identical: window p50 30.50/30.61 → 25.84/24.71 ms, TG 44.25/41.60 → 61.47/63.82 tok/s (CPU contention from
  other processes in the off arms; split approximate).

### Measurement hazards found

- Other agents on the host compile (`rustc`) or run CPU prototypes (`guardtax`, `census-walk`); one core busy
  costs ~15% at 32K because the CPU pool is on the critical path. `bench.sh` now waits until the 1-min load is
  below 2.5 and no foreign process exceeds 40% CPU, and logs the load per arm. A 64K run under `rustc` load fell
  to 15.55 tok/s (CPU pool at 7.8 GB/s): discarded.

## RECON notes

- Decode call chain, handshakes and kernels (general-purpose subagent, file:line): per layer the
  GPU mixer + router publishes IDs through a mapped doorbell; the host splits hits and misses,
  publishes the GPU plan (A), runs the CPU misses, then raises the final flag. The GPU runs the shared
  expert, then the hits, then waits for the flag and combines. The next layer depends on that join. One HIP
  graph per window width covers all trunk layers and the head. Native packs support adaptive same-layer
  swaps; `--kv-grow` is rejected with native MTP (no HIP VMM). Each NextN proposal makes 2 D2H syncs and
  1 H2D plan; its 256 experts are all resident.
- Donors (commits: Strata `f60fcb31`, PolyStrata `df2c3ff3`, llama.cpp `4066b9d4`, ik_llama.cpp
  `22b378fe`): Strata's interleaved-activation MMVQ falls back on HIP in both trees. llama.cpp's
  indexed MoE MMVQ has no cross-token weight reuse. ik's R4/R8 CPU repacks share activations
  across rows but do not cut bytes. PolyStrata's `q4_gdn_decode_fused` (8→3 launches/layer) is
  absent locally. The donors rank placement as the top lever, then CPU gate/up fusion, then Q6_K
  head reuse across W2 rows.

### Wave 1 tail (committed after the record above)

- `41854924` opt-in `STRATA_NEXTN_HEAD_ROWS=R` (draft head scores IDs < R plus the control tail): 32K proposals
  2.25 → 1.35 ms at R = 65,536, acceptance unchanged on code (107/147); target output untouched by design.
- `59d8a119` `STRATA_FUSE_HITS` / `STRATA_FUSE_WAIT` / `STRATA_LFUSE` default on for RDNA2 (bitwise; mean window
  ~24.5 → ~23.7 ms at 32K). `195fffcd` shared expert on its own stream on RDNA2/Linux: window p50
  21.90/21.94/22.72 → 20.61/20.62/20.52 ms (three ABAB pairs, hashes unchanged).
- `64d8d769` half-warp rows for n_ff-512 IQ expert downs: kernel 61.5 → 24.8 µs per call, window p50
  22.85/23.03 → 22.10/22.02 ms (bitwise for finite inputs; NaN payloads may differ).
- Rejected: fewer pool workers (3/5 worse), `--pcie-frac` 0.25/0.5 (no gain), arena THP (load fine, pool 28.8 GB/s,
  slower), `STRATA_ARENA_THP` load needs compaction. CPU read ceiling on this host: 42.5 GB/s (4 threads), 40 GB/s
  (8); the pool reaches 31–33 GB/s, ~45 µs per missed expert + ~10 µs per layer.

## Wave 2 (living plan, 2026-12-05 evening)

Request: [wave 2](request.md#wave-2-verbatim-2026-12-05-evening). Donors cloned into the goal's donors dir:
QEngine `e836bdd`, GCNStrata `9ea8f0f8`; two general-purpose RECON reports (MTP lifecycle/vocab; kernels/VRAM).

Plan (clay): P1 target-anchored chain → measure acceptance and cost; P2 NextN lifecycle; P3 ranked draft vocab;
P4 router chain; P5 Q6_K/head; P6 QSA/GDN; P7 VRAM. Order follows the measured critical path, not the list.

### Wave 2 results so far

- **Critical path model (32K, W2, ~20.7 ms window):** per layer GPU pre-work (HC, mixer, router) ≈ 200 µs, then
  max(CPU misses ≈ 125 µs, GPU resident experts) and the combine; plus head 1.3 ms and NextN 1.9 ms per round.
  Dense GEMVs run within 10–15% of a measured streaming ceiling (338 GB/s at 12 MB, 287 at 4 MB, 376 large).
- **P1 target-anchored chain (prototype, not committed):** conditional acceptance by depth at 32K —
  W3 main 0.71 / 0.47, W3 pre 0.70 / 0.49; W4 main 0.71 / 0.56 / **0.55**, W4 pre 0.70 / 0.51 / 0.21. The chain
  fixes draft 3 as in the donor; draft 2 is unchanged. Cost: window p50 20.7 (W2) → 26.1 (W3) → 33.5 ms (W4);
  ms per token 12.0 / 12.7 / 14.4. Per extra row: dense multi-column GEMVs +2.3 ms (18.4 → 25.7 µs per call: ALU-bound
  at 3 columns), CPU wait +1.3, experts +0.7, QSA +0.3, second proposal +1.35. Break-even needs the W3 window
  ≤ 24.5 ms, W4 ≤ 27.9 ms. Deferred until per-column GEMV cost and the proposal fall. Patch kept in the run dir.
- **P2 NextN lifecycle:** removing the seal/append host waits (lazy fences) saved 0.04 ms per round and raced
  (mapped QSA step staging reused by the host): NextN is GPU-bound, not host-bound. Not pursued.
- **Device-side hit plan (own hypothesis):** exact (warp kernel, after the doorbell) but neutral — the GPU's wait
  for the host plan is not on the critical path; it then waits for the CPU rows instead. A first single-thread
  version placed before the doorbell cost +4.7 ms (it delayed the CPU pool). Not committed.
- **Fused pre_gated + Q8_1 of `mixed` (native QFUSE):** exact, 1,894 → 1,814 nodes, no measured gain; reverted.
  Node count no longer maps to time once the shared expert runs on its own stream.
- **LDS-staged two-row gate/up:** exact, slower (2.23 → 2.58 ms per round). Reverted.
- **Residency:** `--expert-cache 2560` (2,881 slots): 32K 512-ID ABAB window p50 20.79/20.49 → 20.08/19.88 ms, p90
  23.8/22.8 → 21.8/21.4, TG 77.4/80.9 → 81.2/85.3 tok/s, min free VRAM 2,043 MiB. Larger caches move the
  critical leg to the GPU's resident experts (2,800: pool 2.9 ms, rings +1.4 ms). Q4_0 KV + 3,000 MiB cache
  (90% hits): p50 −0.27 ms vs Q8_0/2,048 — not worth its quality change at this point.

### Candidate deployment and 64K control

`~/.local/share/strata-deployments/qwen4-decode-59d8a119` with the `195fffcd` binary: mix-6 decode-trained profile,
`--adapt-every 1 --adapt-swaps 32`, `--expert-cache 2560`, `STRATA_NEXTN_HEAD_ROWS=65536`; `~/.config/strata/server.env`
points at it (previous env kept as `server.env.pre-decode-59d8a119`; the service was stopped before this goal and is
left stopped). 64K: production 41.01 tok/s (p50 41.73 ms) → candidate 73.39 / 81.84 tok/s (p50 20.63 / 20.51 ms);
min free VRAM 2,001 MiB. Serve smoke (long prompt, warm turn, image, SAVE/RESTORE, STOP, Russian): all pass; Russian
400 IDs at 73.2 tok/s served.

### Wave 2 continuation (2026-12-06): node cuts, queue placement, RDNA2 defaults

All on the RX 6700 XT (gfx1031) with the candidate config (mix-6 profile, `--adapt-every 1 --adapt-swaps 32`,
`--expert-cache 2560`, `STRATA_NEXTN_HEAD_ROWS=65536`, Q8_0 KV, 200K capacity), 32K gen tape, 512 tokens, window
p50 per run. Every change below: 4K-tape window hashes identical on and off, and all 512 IDs identical in every
32K run. The host was shared with other agents' builds, so single pairs move by ±0.3 ms; each figure is ABAB.

| Commit | Change | 32K window p50 (off → on) |
| --- | --- | --- |
| `65d01b2c` | no empty PCIe-lane nodes at `--pcie-frac 0` (CLI default; serve `STRATA_NO_PCIE_LANE=1`) | 20.01/20.56/19.97 → 19.43/19.82/19.34 ms |
| `1b30d2a9` | IQ3 signs and IQ4 tables through `v_perm` on RDNA2 (HIP emulated them byte by byte) | −0.19 ms; IQ4_XS gate/up 55.8 → 39.0 µs, IQ3_S 53.4 → 46.3, IQ3_XXS 52.1 → 47.5, downs 30 → 24 µs |
| `1f72297a` | top-k and residency doorbell in one launch (`STRATA_ROUTE_DOORBELL`) | 19.39/19.41/19.07 → 19.16/19.02/18.95 ms |
| `feeb8a09` | experts' q8_1 rows captured before the forked shared expert (`STRATA_EXPERTS_FIRST`) | 19.79/19.20/19.60 → 19.27/19.14/19.22 ms |
| `b5f5f094` | RDNA2 arch defaults: `STRATA_TSUM=1`, `STRATA_RDNA3_IQ_W2_OWNER8=1` | 19.16/19.02/18.95 → 18.80/18.66/18.49 ms |
| `7d6b7e49` | HC read's SiLU + q8_1 inside the Q6_K up projection (`STRATA_HC_SILU_UP`), 80 launches fewer | 18.66/18.67/18.57/18.58 → 18.49/18.56/18.53/18.57 ms |
| `f7750436` | verify and NextN greedy picks over many blocks on RDNA2 (`STRATA_MULTI_BLOCK_ARGMAX`) | 19.13/18.73/18.64/18.61 → 18.55/18.65/18.56/18.48 ms |

Session start 19.4 ms / ~86 tok/s; after rebasing everything: **18.47 ms p50, 89.96 tok/s** (32K, 512 IDs). The
three commits `1f72297a`..`b5f5f094` together against all three off: 19.15/19.31/19.11 → 18.98/18.70 ms.

Why the expert chain moved: HIP's graph scheduler keeps a node's first child on the parent's queue and starts the
others on new queues. The shared expert was captured first, so it held the main queue and the routed-expert chain
(the critical one) paid a cross-queue start; rocprofv3 showed the gate/up, down and row-copy kernels on queue 2.
After `feeb8a09` they run on the main queue; median router-end to first expert kernel 24.0 → 15.9 µs per layer.

Round breakdown after these commits (host timers, untraced, 32K): 19.1 ms per round = window launch-to-sync
~16.9 ms + ~0.4 ms in `run()` before the graph launch + NextN proposal ~1.33 ms + NextN append/seal ~0.55 ms. The
proposal is GPU-bound (its syncs return in 15 µs): the 65,536-row Q6_K draft head alone is 437 µs at ~250 GB/s.
In rocprofv3 traces layer 0's plan wait looks like 0.9 ms per round, but untraced the host waits 160 µs for that
ring: a profiler artifact. Traced CPU-row waits (`copy_rows_from_mapped`) are median 6.6 µs, p90 153 µs.

Measured and not adopted:

- `--spec-split` (one token per group at W2): 29.2 ms p50, dense weights read twice.
- `HSA_ENABLE_INTERRUPT=0`: 18.58/18.55 vs 18.68/18.48 ms (neutral; it was slower on the 780M).
- `STRATA_Q6_PACKED=1`: exact, +398 MiB VRAM and slower (18.88/18.89 vs 18.48/18.51 ms).
- Saved-delta GDN commit (`STRATA_GDN_SAVE_DELTA=1`, admitted on RDNA2 for the test): exact, neutral
  (18.43/18.45/18.38 vs 18.43/18.48/18.46 ms): the commit runs beside the NextN work, off the critical path.
- Several rows per block for the one-column Q6_K head: exact, slower (485 µs at 4 rows, 440 at 2, vs 437 µs).
- Owner8 alone, one-row and RPW gate/up variants, expert cache 2,800 (same as 2,560) / 3,000 (stalls) / 3,400
  (OOM), HIP launch knobs, threaded graph launch (the host spends 0.13 ms per launch; the 1 ms gap seen in a trace
  was rocprof's), gfx1151's decode switches other than TSUM: no gain.
- PLE gather at layer 0: 51 µs per window on average (9% above 100 µs); it delays layer 0's CPU flag but is small.

Node cuts pay about 1 µs per node, not the ~4 µs gap a trace shows between dependent kernels (80 fewer HC launches:
−0.08 ms). The next levers are the NextN proposal (head bandwidth, per-call launches) and the CPU-row tail.

## Wave 3 (2026-12-06): ROCm 10.2 / LLVM 24

Request: [wave 3](request.md#wave-3-verbatim-2026-12-06-rocm-102--llvm-24). 7.13 stays as the control baseline and
rollback only.

### P1 migration (done: 10.2 is the baseline)

- **Install:** `rocm[libraries,devel,device-gfx1031]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` (the
  stable `repo.amd.com/rocm/whl/gfx103X-all` index stops at 7.13.0; nightly `whl-next` has only 10.xa builds) into
  its own venv `~/.local/share/strata-sdk/rocm102-gfx1031/.venv` (6.6 GB, Python 3.13). AMD clang 24.0.0git
  (`bdc35841`), HIP 7.17.26434, ROCr 1.21, rocBLAS 5 (142 gfx1031 files). [tools/](tools/): `env102.sh` (only the
  10.2 lib dir on the path), `build102.sh` (the 7.13 build's CMake flags, only the SDK root changed).
- **Build:** commit `f7750436` builds unchanged on 10.2 (warnings only: `nodiscard` on `hipGraph*Destroy`).
  RUNPATH and `ldd` name only 10.2 directories.
- **No SDK mixing:** `bench.sh` now records each run's `/proc/<pid>/maps`; every 7.13 arm maps only the 7.13 venv,
  every 10.2 arm only the 10.2 venv. The live 10.2 serve engine: 135 ROCm mappings, all from the 10.2 venv.
- **32K ABBA (A=7.13, B=10.2, same commit, same forced continuation `--spec-follow` so both arms walk the same
  tokens), A B B A ×2:**

  | | 7.13 | 10.2 |
  |---|---|---|
  | window p50 | 18.46 / 18.37 / 18.40 / 18.38 ms | 17.68 / 17.62 / 18.04 / 17.74 ms (−0.63 ms, −3.4%) |
  | decode | 90.9 / 91.0 / 91.3 / 90.4 tok/s | 89.3 / 95.1 / 92.5 / 94.2 tok/s |
  | prefill 32,745 | 1,049 / 947 / 1,070 / 1,060 tok/s | 976 / 1,047 / 1,046 / 998 tok/s (same range) |
  | CPU pool | 3.17 / 3.20 / 3.19 / 3.13 ms/position | 2.90 / 2.79 / 3.28 / 2.84 ms/position |
  | acceptance (forced) | 218 / 292 drafts | 216 / 294 drafts |

  rocprofv3 (each SDK's own): decode GEMVs 2–6% faster (4-row 39.9 → 38.3 µs, head 1,224 → 1,198 µs, Q4_K down
  32.8 → 30.8 µs); slower: `block_topk_wide` 35 → 37 µs, GDN commit 326 → 373 µs. Traced gaps unchanged.
- **Numerics:** the 10.2 build's own picks differ from the 7.13 tokens at 17 of 512 positions (4K: 3 of 96). Not the
  runtime: the 7.13 binary on 10.2 libraries is identical to 7.13 (0 of 96); the 10.2 binary on 7.13 libraries keeps
  the 3. Hybrid links (10.2 build with single objects from the 7.13 build, `tools/hyb.py`) isolate one object:
  `src/prefill/kernels.cu` (prefill element-wise kernels). Decode kernels are bit-identical across the compilers. ISA
  review (general agent, 55 kernels): no FP32 contraction/reduction change; the prefill RoPE calls OCML's precise
  `cosf`/`sinf` (this file is not built with fast math; decode RoPE is, and uses the hardware instructions), and the
  10.2 OCML moved its range-reduction guard; FP16 signed zero `0 → -0` at four sites. With the float64 angle table
  (`STRATA_ROPE_TABLE=1`) on both builds the difference drops to 1 of 96. Teacher-forced at 32K, 256 positions:
  KL mean 5.0e-3, median 2.2e-3, top-1 96.9%, dNLL +0.0033 ± 0.0037: the placement-reshuffle floor of this model
  (3.65e-3 / 1.7e-3 / 96.9%), not a quality change.
- **Release:** `~/.local/share/strata-deployments/qwen4-decode-f7750436-r102` (10.2 binary, `lib_dirs` = 10.2 only,
  `STRATA_NO_PCIE_LANE=1`); serve smoke (long prompt, warm turn, image, SAVE/RESTORE, STOP, Russian 400 IDs in
  4.53 s) passes; `~/.config/strata/server.env` points at it. Rollback: `server.env.pre-r102` → the 7.13
  `qwen4-decode-f7750436` deployment (same commit, smoke passed); the service is left stopped as before.

### P2/P3 on 10.2 (living log)

- **LLVM 23 → 24 ISA (general agent, 519 matched gfx1031 kernels):** no spills on either side; LDS, `v_dot4` and
  `v_perm_b32` counts unchanged everywhere (the hand-written perms are not in the way of LLVM 24). Grew:
  `block_scores_multi` (VGPR 47 → 61, SGPR 42 → 90, 486 → 744 instructions), `block_topk_wide` (SALU 163 → 314),
  `attn_chunk_pre75` Q4/Q8 (+6% / +3%), `bf16_f32_mmvf_multi` (SALU +50%). Shrank: IQ4_XS gate/up multi (2,762 →
  2,533), owner8 IQ3_S (VGPR 74 → 68, 12 → 14 waves). Register pressure moved both ways in the multi-row GEMVs
  (Q3_K 55 → 111 VGPRs, Q4_K 91 → 43). Dumps and tables: run dir `isa/`.
- **One-column Q6_K draft head through the multi-column kernel** (opt-in experiment): 434 → 446 µs, slower; dropped.
- **Draft-head prefix on the forced 32K continuation:** 65,536 / 49,152 / 32,768 rows → drafts accepted 216 / 212 /
  209 of ~294; window p50 within noise. 65,536 stays.
- **More CPU pool workers:** 11 / 15 workers (pinned onto the same 7 cores) 18.63–19.18 / 20.86 ms vs 17.82 ms with
  the default 7. Rejected.
- **Graph launch cost on 10.2:** `cudaGraphLaunch` of the ~1,600-node window takes ~140–280 µs of host time per
  window (steady state; `DEBUG_HIP_GRAPH_CLASSIC_PATH=1`: 1.8 ms and window p50 20.5 ms, so the new launcher is part
  of the migration gain). `DEBUG_HIP_GRAPH_BATCH_SIZE` 64/1024 and `_SEGMENT_SCHEDULING=1`: no gain.
- **Early gated launch (prototype, dropped):** launching the next T2 window on a helper thread right after the
  commit, held by a first-node wait on a mapped flag that `run()` raises after staging, to hide the launch behind the
  NextN proposal. Exact (same window hashes at 4K without the adaptive tier), but a graph that waits on the device
  blocks its HIP hardware queue: NextN's stream sync and the residency-table upload deadlock behind it (gdb: main
  thread in `hipStreamSynchronize` of the NextN stream). `GPU_MAX_HW_QUEUES=8` still hangs; `=16` runs with 90 ms
  windows (queue oversubscription). Not viable on gfx1031 with this runtime.
- **Pinned host staging for the NextN proposal's copies and the residency-table upload:** exact (same hashes),
  neutral to slower at 32K (17.85 / 17.87 / 18.16 vs 17.67 / 17.93 / 17.90 ms). Reverted.
- **Where the round goes now (10.2, forced 32K):** window p50 ~17.7 ms (mean ~18.5 with the tail), of which the
  NextN draft is ~1.9 ms GPU-bound (draft head 434 µs) and the graph launch 0.14–0.28 ms. 100 tok/s at 1.73 tokens
  per round needs ~17.3 ms mean: about 1.2 ms more. Next candidates: one-graph NextN proposal with a device-side
  expert plan (fewer launches and host round trips), the round-time tail (mean − p50 ≈ 0.8 ms: CPU-miss-heavy
  windows), QSA scoring/top-k codegen on LLVM 24 (`block_scores_multi` scalarized), wider verify only if the
  three-column GEMV cost falls.

### Production: Abliterated Multilingual v2 weights on ROCm 10.2 (2026-12-06)

- The v2 GGUF (`Qwen4-35B-A3B-UD-IQ3_S-Abliterated-Multilingual-v2`) differs from the original only in
  `output.weight`: Q8_0, 540 MB (merged adapter) instead of Q6_K, 417 MB. Native NextN refused any head but Q6_K
  (speculation off, ~half the decode). `52559479` accepts a Q8_0 head and adds `STRATA_NEXTN_HEAD_QUANT`: the draft
  head's scored rows requantized at load; drafts only, emitted tokens are the target's (static placement: 256/256 IDs
  identical with the copy off / q5_k / q4_k; original weights: window hashes unchanged).
- Head cost per round (rocprofv3): verify head 1,204 µs (Q6_K) → 1,455 µs (Q8_0, at the ~372 GB/s streaming
  ceiling); draft head 442 µs (Q6_K) → 528 µs (Q8_0) → **368 µs with the Q5_K copy** (acceptance on a forced 32K
  continuation 213/297 with and without it; q4_k 208/302, q6_k 212/298). Net per round vs the original weights:
  about +0.18 ms (~1%), all of it the larger verify head. 32K window p50 old / v2: 17.59 / 17.84 vs 17.90 / 17.99 ms.
  One- and two-column Q5_0/Q4_0/Q5_K draft variants were slower or lossier.
- Deployment `~/.local/share/strata-deployments/qwen4-ablitv2-r102`: binary `ad4f8dcf…` (tree `eb658aab` + the
  NextN change, ROCm 10.2, `lib_dirs` 10.2 only), pack rebuilt from v2 by `tools/iq_pack.py` (80 exact conversions),
  v2 `mmproj`, env `STRATA_NEXTN_HEAD_ROWS=65536 STRATA_NEXTN_HEAD_QUANT=q5_k STRATA_NO_PCIE_LANE=1`, API id unchanged
  (`qwen4-35b-a3b`). Serve smoke passed; `strata.service` started; live `/proc`: this ELF, the v2 GGUF, 135 ROCm
  mappings all from 10.2; HTTP reply with 24/24 drafts accepted. Rollback: `~/.config/strata/server.env.pre-ablitv2`
  (original weights on 10.2), then `server.env.pre-r102` (7.13).

### Production incident: verify timeout while the expert arena was swapped (2026-12-06)

- Journal: a 15.5K-token thinking reply ended with `verify: timed out at layer 24; its GPU waits were released but the
  GPU did not finish within 5 s (#267)` and the server killed the engine (exit -15). Host state: 31 GiB RAM, 12 GiB of
  32 GiB swap in use, `vm.swappiness` 150, `RLIMIT_MEMLOCK` 8 MiB, no `MemorySwapMax` on the unit.
- Mechanism: the 14.5 GiB expert arena is anonymous 4 KB memory registered with `hipHostRegister` (not hugetlb, not
  mlocked). When the kernel swaps registered pages, KFD suspends the process's queues (SMI `QUEUE_EVICTION`, USERPTR
  and SVM triggers) and restores them only after it has faulted the range back; GPU DMA reads do not age the pages,
  so the arena looks cold to reclaim.
- Reproduction (RX 6700 XT, ROCm 10.2, prod-v2 env, `gen4k` tape, 4,000 tokens, KFD SMI events through an
  `LD_PRELOAD` listener, a 14 GiB anonymous hog started at the first decode line):
  - stock, twice: `verify: timed out` at layer 1 and at layer 23. Run 1: 17 suspensions during decode, 35.7 s in
    all, the longest **18.4 s**; after the timeout KFD retried the restore every ~32 s and the process never recovered.
  - same, engine in a scope with `MemorySwapMax=0`: **0** suspensions during decode, 4,000 tokens at 84.06 tok/s
    (one run; the repeat was stopped when the hog drove the host out of memory).
  - without the hog: 22–53 short suspensions per run, nearly all during load and prefill (longest 0.45–1.9 s), no
    timeout. `HSA_USERPTR_FOR_PAGED_MEM=0` (Inkling's reclaim-safe pair) makes the Qwen load fail on 10.2
    (`cudaMemcpy failed for blk.0.ffn_gate_inp.weight`); `GPU_PINNED_MIN_XFER_SIZE=1048576` alone left 53.
- Fix in production: drop-in `~/.config/systemd/user/strata.service.d/noswap.conf` with `MemorySwapMax=0`;
  `memory.swap.max` of `strata.service` reads 0, live engine `VmSwap` 0 kB, 10.2 libraries in `/proc/<pid>/maps`,
  HTTP smoke correct. The engine now warns at start when registered arena pages can be swapped (Linux HIP; swap on,
  no cgroup up to the root with `memory.swap.max` 0), and the timeout message carries the handshake words and the
  stream that did not drain. Same 512 IDs as the base build (md5 `d6b82d31`, 8 runs); decode speed differences
  between builds stayed inside the same-binary spread on the busy host (87.02 vs 67.15 tok/s for one ELF).
- Second incident, 16:05 the same day, with `MemorySwapMax=0` in force: `verify: timed out at layer 17` after 14,448
  thinking tokens of an agent turn (~40K context). Without swap the arena still moves: with the production engine
  idle, 60 s of `/proc/vmstat` showed 204,594 pages migrated by compaction (99,685 failed), 153,654 reclaimed by
  kswapd, ~1 GiB free. Every migrated arena page invalidates the GPU registration, so KFD suspends the queues. In
  no-pressure 4,000-token runs under `MemorySwapMax=0` the decode saw 17–41 suspensions (1.3–4.3 s in all, longest
  0.45–0.85 s); a THP arena (`STRATA_ARENA_THP=1`) was worse (83, one of 14.8 s). Registering the arena per layer
  (prototype, not kept) gave 17 vs 39 and then 41 vs 21 suspensions during decode against whole-arena runs: no
  consistent gain. Replaying the timed-out stock trace through the new tracker: the queues were suspended without a
  break when the 20 s window limit fired.
- Fix in the engine: it listens to its own KFD SMI queue events (`strata/platform/kfd_events.hpp`); every verify wait
  that ended the engine after 20 s without progress (#267) now counts only the time outside driver suspensions, with
  a 300 s cap (the server's own silence limit), keeps the stall watchdog quiet meanwhile and says so in the log. A real
  hang with no suspension still ends at 20 s. Each serve request with suspensions logs one `strata serve: KFD:` line
  (count, SVM/USERPTR, total, longest, restore retries), so the next incident is visible in `engine.log`. Same 512 IDs
  as before (md5 `d6b82d31`); 512-token decode 88.22 vs 89.11 tok/s against the previous build in one session.
- Re-read after the thinking budget (same session, 16:01): the wrap-up pass read `prompt 25487 = 0 reused` (24.2 s)
  and the next agent turn read 25,602 tokens again. Cause 1: the service stopped the engine at the budget (STOP), the
  native-MTP serve path treats a stopped request as `cancel` and drops its live session (it keeps no checkpoints since
  `fab8ea0a`). Fix: for `StrataEngine` a pass inside the thinking gets `max_new` = what is left of the budget, so it
  ends as `length` and the session stays; the wrap-up pass then read `368 = 349 reused + 19` instead of `0 + 368` on
  the 300-token-budget probe; reasoning identical, the answer diverges at char 193 (decode-written instead of
  prefill-read K/V, as any warm vs cold continuation), the new path is deterministic run to run. Cause 2 (not fixed):
  the agent's 468-token side request (2 output tokens) replaced the only live session, and native MTP has no parking,
  so the next turn read from token 0.
- Harness: run dir `probes/kfdab.sh` (KFD listener `prefill-stuck.oqhuSJ/kfd-trace.so`, `/tmp/kfdmon/hog.py`).
  Keep the hog below free RAM plus what the other processes can swap: 14 GiB beside the engine ran the host out
  of memory once.
