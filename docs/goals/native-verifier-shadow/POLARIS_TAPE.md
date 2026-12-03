# Capture actual Polaris verifier inputs

This diagnostic captures the complete target batch, including the anchor and every rejected draft ID. It reads the token IDs and positions from `server_batch.tokens` after successful target decode, rather than from drafter output or inferred corrections. It records the target's accepted prefix and the tokens processed for emission, including W1 tails. Instrumented timings are diagnostic; use a separate uninstrumented worker for throughput comparisons.

## Build receipt

The RX 6700 XT host overlay was built from the retained lab at `Lanilen/llama.cpp` `943f1de7d73fa5b165ed24d6e2c6f3d9591ea406` plus the [four retained lab patches](../polaris-draft-kit/README.md) and [`polaris-verify-tape.patch`](polaris-verify-tape.patch). [`build-polaris-tape.py`](build-polaris-tape.py) reflinks the lab ELFs and server-context source/archive, recompiles the one patched C++ unit, and relinks `llama-server` and `libllama-server-impl.so` in the overlay. It reads the existing Ninja command arguments and unchanged component objects. This uses the host's compiler and linker only; no model or GPU is involved. `build-receipt.json` records source, patch, retained and diagnostic SHA-256 hashes. `ldd -r` resolved the private overlay's copies of all Polaris libraries. Both retained ELF hashes matched their pre-build hashes.

From the PolyStrata root, the private overlay is already built at `$D` below. To reproduce it elsewhere on the same filesystem, use a fresh destination:

```sh
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs/polaris-20261203
D=$HOME/.cache/opencode-tmp/opencode/polystrata-runs/native-verifier-shadow-p3/diagnostic
Q=docs/goals/native-verifier-shadow
python3 -B "$Q/build-polaris-tape.py" "$R" "$D-repeat"
```

## Capture under the guard

With the GPU available for these runs, use the same GPU lock as the other lab jobs. The launcher is the existing Polaris `compare.py` runner, with the private overlay as its run root and `--verify-tape` to enable tracing. Each arm uses a new directory and launches a fresh worker on loopback. The mixed arm runs code, JSON, tool, reasoning and sampled stable sort in that order. The seeded records arm checks the exact 20-record conversion; it uses the configured native expert counts to seed fixed banks and saves its own ranked list. Model/template, target KV, seed, exits and request parameters are those of the corresponding lab runner profiles.

```sh
LOCK=$R/gpu.lock
flock -x "$LOCK" python3 rdna2-rnd/scripts/run_guarded.py --output "$D/guard-k4-mixed" -- \
  timeout --kill-after=12s 240s .venv/bin/python -B docs/goals/polaris-draft-kit/compare.py \
    "$D" kit k4-mixed --lab --cache-mib 6000 --draft-k 4 --verify-tape
```

```sh
flock -x "$LOCK" python3 rdna2-rnd/scripts/run_guarded.py --output "$D/guard-k6-records" -- \
  timeout --kill-after=12s 240s .venv/bin/python -B docs/goals/polaris-draft-kit/compare.py \
    "$D" kit k6-records --structured --seed-profile --cache-mib 5900 --draft-k 6 --verify-tape
```

Convert the completed guarded captures with the case names in request order. Raw engine logs and generated schedules belong in the private run directory.

```sh
python3 -B "$Q/polaris-tape-to-schedule.py" "$D/k4-mixed" code json tool logic sample \
  --output "$D/k4-mixed/schedule.json"
python3 -B "$Q/polaris-tape-to-schedule.py" "$D/k6-records" convert \
  --output "$D/k6-records/schedule.json"
```

The K4 cap permits W5 and the K6 cap permits W7; use `width_counts` to report what the runs actually exercised. The final IDs, counts and route costs require these guarded runs. CPU-only validation covered the build and converter, including W4 rejection IDs, a full W7, a W1 tail, UTF-8 SSE gaps, a terminal partial emission, and malformed captures.

## Schedule v2

Top level: `schema_version: 2`, `receipt_dir`, and `cases` keyed by runner case name. Each case contains the original `prompt_ids`, complete traced `output_ids`, `temperature`, `stop_type`, `width_counts`, and `windows`. `sse_hidden_output_rows` counts IDs suppressed by SSE, for example while incomplete UTF-8 was being assembled. The converter checks every available SSE ID at its server-reported output index and also checks terminal proposed, accepted and generated totals.

Each window has:

| Field | Meaning |
|---|---|
| `round_index`, `log_line` | Zero-based window index and one-based source log line. |
| `position`, `anchor_output_index` | Absolute zero-based verifier position and offset into `output_ids`. |
| `width`, `verifier_input_ids` | Count and exact IDs of all target rows, including rejected drafts; there are no `null` placeholders. |
| `kept`, `kept_input_ids` | Count and IDs of the target batch's retained prefix, including the anchor. |
| `anchor_id`, `accepted_draft_ids`, `speculative_suffix_ids` | Input batch split into anchor, accepted drafts, and actual unaccepted drafts. |
| `sampled_ids`, `emitted_ids` | Verifier result (accepted drafts then the extra target pick) and the prefix processed for emission. They only differ if a stop cuts off the terminal response mid-window. |
| `next_anchor_id`, `extra_kind` | Extra target pick if it was processed, plus `serial`, `correction` or `bonus`. The extra token is never substituted for a rejected input. |

The final prompt row is a separate raw `prompt` event that establishes the first output ID; it is not billed as a verifier window. In the normal case `native_commit_schedule` is true and the native runner can read `verifier_input_ids` and `kept` without `--prefix-only`. If a terminal stop leaves fewer output IDs than the keeps imply, the converter reports `native_commit_schedule: false` rather than rewriting the receipt to fit the native runner. If the donor takes a speculative checkpoint restore/replay path, the raw log records both attempts and the converter refuses to flatten them into one commit. The selected K4/K6 caps fit their corresponding donor snapshot limits. A T=1 tape can be teacher-forced through native greedy for cost attribution; it is not a greedy parity test or a sampling-equivalence test.
