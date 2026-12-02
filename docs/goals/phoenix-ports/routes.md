# Phoenix disk-43: selected expert backends in W1

**Result:** [guarded `capture-01` on Phoenix](routes-64k.json). Across 31 W1 decode positions, **9,081** expert picks used resident slots, **2,257** were GPU-mapped and **566** were CPU-only. All **31/31** positions needed the host. Of 1,488 visits, 93 used CPU, including 26 with all eight picks on CPU. Every one of the 29 positions refused for expert access really did select CPU-only experts. Merely admitting the routed set instead of the full table would not have unlocked those windows. No change to admission, production placement or the verifier.

The matched and all arms had equal per-position placement fingerprints and host counts, the same 32 IDs as archived W1 and byte-equal re-SAVEs. Guard and recovery passed. Mixed CPU/GPU verification would need a different operator, not a port of the RDNA2 W1 selector. Prioritize the measured service latency win over a new mixed-verifier project.

## What the old receipt establishes

[`disk-43.json`](../rdna3-loop-behind/disk-43.json) has 32 equal greedy IDs in bare, allocation-matched W1 and `all`. It restored 63,488 rows, read 2,048 new rows, and its re-SAVE was 1,198,335,496 bytes (`448db15abaad6f4133a6c9aca0423ab2d30f419b152ffcf5ad27357afd2d94ad`). The `all` arm offered zero guesses: 29 width checks gave `expert_access` and two gave `backing_or_context`. The [historical guard receipt](../rdna3-loop-behind/closure.json) shows no stops, successful recovery checks and service `active` for that run.

`Engine::verified_width()` scans **all** entries in all physical expert layers. One entry with neither a resident slot nor an existing UMA mapping returns W1, even if neither token would ever choose it. The qualifier's counter also includes a check before the decode loop. Compare refusals by position, not by dividing checks by emitted tokens. In W1, `Engine::moe()` tests the actual picks in order: resident first, existing UMA mapping next, and only the rest take the CPU branch. The native `DONE` difference between expert lookups and GPU hits also includes the fresh prompt and cannot directly supply the decode-only count.

## Guarded capture

Copy [`routes-probe.py`](routes-probe.py) to `$r/phoenix-ports/routes/` on Phoenix, where `$r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs`. Build against the original private qualifier's release objects rather than a different revision. The script reuses the qualifier build and adds stderr diagnostics only; each W1 visit records the chosen resident (`R`), GPU-mapped (`U`) and CPU-only (`C`) experts. It records the placement fingerprint after W1 placement and the first static blocker on each refused check. Follow the [original kit](../rdna3-loop-behind/profile-qual.md) for private argv, env and a fresh per-arm profile. Build commands do not execute GPU workloads.

```bash
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
work=$r/rdna3-loop-behind
routes=$r/phoenix-ports/routes
source "$r/rdna3-780m/paths.sh"
"$py" -B "$routes/routes-probe.py" build "$work/src/profile-qual-build.py" \
  "$r/rdna3-swa-hot/public-end-clean-01/build" "$routes/bin-01"
```

Use the archived `disk-43` driver with the same prompt, SAVE, argv and worker env. Replay `matched` and `all` using `"$routes/bin-01/routes-worker"` as the private qualifier. Keep the historical SAVE read-only and use fresh independent output paths for re-SAVE. Submit the replay through `bash "$work/src/run.sh" ../phoenix-ports/routes/capture-01 ...` so the common `gpu.lock`, guard, and service recovery cover it and output stays under `routes/`. Keep each arm's native stdout wire and stderr, then produce the receipt:

```bash
for arm in matched all; do
  d=$routes/capture-01/$arm
  "$py" -B "$routes/routes-probe.py" report "$d/stderr" "$d/wire" > "$d/routes.json"
done
```

The report rejects incomplete visits, non-W1 windows, a different restore/re-SAVE geometry or a different fresh-read count. A valid trace covers 31 evaluated decode inputs × 48 visits × 8 selected experts = 11,904 routes; the first of the 32 emitted IDs came from the prompt and the final emitted ID is not evaluated. Require empty guard and recovery stop lists, active service, identical IDs vs the archived native tape, the same re-SAVE SHA and matching placement fingerprints for the matched/all comparison. The script hashes the IDs as comma-separated decimal with one final newline; compare the native IDs directly if the archival receipt used a different encoding. Report selected CPU-only routes, visits and positions with such picks, the CPU routes-per-visit histogram, and expert-refused positions with and without W1 CPU picks. The trace is diagnostic, so its wire timings are not performance evidence.

## What would justify a mixed backend

- If W1 used no CPU experts, this tape demonstrates a static false refusal. The next candidate is an exact per-row backend contract; the next route still depends on an unverified token, so W1's observed map or tape cannot safely admit a speculative window by itself.
- If W1 used CPU experts, preserve the native host quantizer/dot and CPU sum, GPU resident/UMA classification, per-row GPU launch choice (particularly W1's single-GPU-expert reduction), routed order inside each backend, and the final per-row CPU join. `cpu_experts()` already computes ordered per-row sums; that alone does not establish exact Wn. `commit_routes()` currently encodes residency rather than the three actual backends, so a mixed candidate also needs audited route accounting. Keep mapped-backing, SWA horizon and placement-stability checks. W1 and the candidate must be compared at the same per-position placement.
- Before free decode, check W2 on identical forced rows, every FP32 logit and committed state, including accept-one/reject-tail, all-keep and a subsequent W1 continuation after rollback. Exercise rows with zero, one and several GPU picks when those occur. Only proceed to greedy and guarded timing when exercised mixed paths match; an arm that offers zero guesses gives no verifier performance result.

The HIP relink and both measured arms ran against the original qualifier objects. Full route records and independent SAVE outputs are private under `phoenix-ports/routes/capture-01/`.
