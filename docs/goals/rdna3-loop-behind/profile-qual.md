# Production-profile qualifier (private worker)

`profile-qual-build.py` reuses the paid P1, recycled verifier, and optional
weak-head overlays. The native process still owns startup, sampling, vision
(`GENI`), hot/parked conversations, VRAM controls, and opt-in `SAVE`/`RESTORE`.
Only eligible unpenalized greedy text receives a proposal. Function tools use
ordinary text GEN; the fixture dispatches only its own canned reads.

| `PROFILE_QUAL_MODE` | Behavior |
|---|---|
| `off` (default) | Native W1 allocation and policy for the Phoenix configuration. |
| `matched` | Candidate W4 allocation, native W1 decode. |
| `all` | Try paid P1 on eligible anchors. |
| `tool` | Try it only in generated tool-invocation spans. |

The engine keeps its original VMM `--max-context 200000` ceiling and placement
policy. W4 adds the existing bounded recurrent snapshots, attention and head
scratch, wider logits, and a four-row SWA append allowance. This does not turn
on `--lookup-epoch`. Width is checked before paying P1: required global rows
must already be mapped, the SWA ring must retain 1023 old rows after a W4
append, and every routed expert must be resident or have an existing GPU UMA
mapping. With zero expert swaps, no staged lease, and mapped backing, the
round cannot trigger a placement change. The native `keep()` settles the
window before publishing it. Sampled/penalized, vision, unsupported, or
CPU-fallback turns stay native; a low paid margin takes the exact W1 suffix.
A device fault in an unsettled paid round exits the worker.

The baseline keeps **startup-only UMA registration**. A later eviction may
make an expert CPU-only; the qualifier then declines. A successful task with
zero paid rounds is a result, not a candidate speedup. `PROFILE_QUAL_KV_FLOOR`
defaults to **0**. Set it to **8192** in both `matched` and candidate as a
separate arm: the normal startup cover maps at least 8192 rows before the
expert cache is sized; trim keeps the floor; larger requests can still grow
normally up to 200,000. It does not remap evicted experts or relax admission.
Check `PROFILE_QUAL kv_grow`, and `PROFILE_QUAL turn` decline counters for
geometry, backing/context, and expert access. The counters count width checks,
including the pre-turn compact-head check, rather than distinct tokens.

The proposal defaults to the full weak head. `WEAK_HEAD_MODE=packed` with
`WEAK_HEAD_VOCAB` and `WEAK_HEAD_ROWS` enables the existing compact proposal;
its compact allocation can decline to the full proposal. `SPEC_FAST_MARGIN`
defaults to 3. `PROFILE_QUAL_EXTEND=1` enables the existing free suffix matches
up to W4; the matched W1 and no-round controls remain available.

## Guarded comparison

Copy `profile-qual*`, `spec-fast*`, `weak-head*`, `warm-qual.py`,
`warm-scores.py`, and `run.sh` to the private Phoenix run's `src/`. Use
the deployed worker configuration JSON as `cfg` and the PID of the **native
worker** inside the active service as `pid`. The capture reads `/proc` argv,
executable and cwd only; it does not dump process environment. The replay uses
the deployment config's worker `env` map rather than the guard's research
`STRATA_*` overrides. If the service supplies extra worker tuning outside
its JSON, include it in a private copy of that env map before comparing.

```bash
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
work=$r/rdna3-loop-behind
release=$r/rdna3-swa-hot/public-end-clean-01
source "$r/rdna3-780m/paths.sh"
"$py" -B "$work/src/profile-qual-build.py" "$release/build" "$work/profile-qual-bin-01"
"$py" -B "$work/src/profile-qual-run.py" capture "$pid" "$work/profile-qual-native-01.json"
export PROFILE_QUAL_CFG="$cfg"
```

Leave native grow/placement alone for the first series. Run the same
installed-argv warm A/B/A fixture with one worker per arm:

```bash
bash "$work/src/run.sh" profile-qual-01 bash -ec '
  export PROFILE_QUAL_KV_FLOOR=0 WEAK_HEAD_MODE=full SPEC_FAST_MARGIN=3
  for arm in bare matched all; do
    "$py" -B src/profile-qual-run.py grade "$PROFILE_QUAL_CFG" profile-qual-native-01.json \
      ./profile-qual-bin-01/profile-qual-worker "$arm" "$out/$arm"
  done
  "$py" -B src/warm-scores.py "$out" bare matched all > "$out/comparison.json"
'
```

For the optional allocation experiment, repeat with a fresh run name and set
`PROFILE_QUAL_KV_FLOOR=8192`. The installed `bare` arm ignores the private
knob. Both private arms receive the same floor. The harness clones an
installed `--expert-profile` to a separate private writable file per arm.
It does not write a service config, execute model-supplied commands, or share
session files. Keep the candidate's actual accepted/rejected counts alongside
IDs, task correctness/time, warm reuse, first TTFT, and p90 gaps.

The same launcher has a `worker` subcommand in place of `grade`, without
the final output directory; it forwards ordinary native stdin/stdout. Use it
inside the guard for an existing sampled/vision/disk smoke transcript. If the
deployed launch does not enable disk sessions, add `--disk-sessions` only to a
private copy of the captured argv for that smoke. Pass only fresh private
paths to `SAVE` and `RESTORE`. If the installed argv uses an expert profile,
pass `--private-profile "$out/smoke.expert-profile"` to `worker`.

**Installed-argv control:** `profile-38` requested `matched`/`all` but got
`allocated=0 window=1 swa_rows=1024 context=200000`; neither floor setting
could activate an unallocated verifier. The service passes no explicit
`--no-draft --lookup 0`, and the CLI's request defaults are draft on and
lookup 3, even though stock Inkling ultimately resolves to W1. Set
`PROFILE_QUAL_EXPLICIT=1` in a *separate* run to append those two options to
the private copy of argv for all arms, leaving the deployed config intact.
Only count a result as speculative when the worker both allocated the window
and actually offered tokens. Earlier elapsed time differences with no rounds
are baseline variation.
