# Rebuild the experimental Polaris server

This is an external Vulkan test target, not a new PolyStrata backend. The patches apply to `Lanilen/llama.cpp` at **`943f1de7d73fa5b165ed24d6e2c6f3d9591ea406`**. Keep the donor and build products outside the PolyStrata checkout. From this checkout on the RX 6700 XT host:

```sh
R="$HOME/.cache/opencode-tmp/opencode/polystrata-runs/polaris-20261203"
PATCHES="$PWD/docs/goals/polaris-draft-kit"
# Fresh reproduction directory (do not reapply to the already patched lab checkout).
git clone --branch polaris https://github.com/Lanilen/llama.cpp "$R/polaris-lab"
git -C "$R/polaris-lab" checkout --detach 943f1de7d73fa5b165ed24d6e2c6f3d9591ea406
git -C "$R/polaris-lab" apply --check "$PATCHES"/*.patch
git -C "$R/polaris-lab" apply "$PATCHES"/*.patch
cmake -S "$R/polaris-lab" -B "$R/lab-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF
cmake --build "$R/lab-build" --target llama-server -j6
```

The binary is `$R/lab-build/bin/llama-server`; the implementation is in the shared libraries next to it. Do not set `LD_LIBRARY_PATH` to an experimental overlay when using this build. The unmodified control lives separately in `$R/build/bin`.

| Switch (set to `1`; unset by default) | Changed path |
|---|---|
| `GGML_VK_JOIN_UPDATE` | Vulkan hot-spare CPU-result join. Snapshot the small result into the compute command buffer rather than waiting on the host for the destination range. |
| `POLARIS_DRAW_INDEPENDENT_EXIT` | Use the top-ranked candidate for the sampled exit's token-kind features, not the current random draw. Does not change the proposal passed to the verifier. |
| `POLARIS_SCALE_MIRROR` | Keep a device copy of each immutable per-expert scale vector used by the hot spare. The CPU branch retains the original. |
| `POLARIS_PHASE_ALIAS` | Optional for a resizing, mixed-context server with op offload: use distinct prefetch destinations for looped expert weights when the cache is released, and keep the original hot-spare bindings when it is held. The held `lab` and `structured` profiles leave it unset. |

## Inputs

`compare.py` and `launch.py` expect the following under `$R/kit`. The **target** comes from the installed production JSON, not from a download or a conversion. No root privileges required. Skip the final predictor download for the `structured` profile; it uses the draft model, dictionaries and both draft exits.

```sh
mkdir -p "$R/kit"
(
  set -e
  cd "$R/kit"
  kit=https://huggingface.co/Lanilen/Inkling-2-Mini-Draft-Kit/resolve/24624387fc5c8944dd6293d4cf929c390831efb7
  curl -fsSLO "$kit/SHA256SUMS"
  for f in inkling2-dict-24k.txt inkling2-families-1024.txt \
           inkling2-exit-v1.txt inkling2-exit-v1-check.txt \
           inkling2-exit-sampled-v1.txt inkling2-exit-sampled-v1-check.txt; do curl -fsSLO "$kit/$f"; done
  sha256sum -c SHA256SUMS
  curl -fsSL -o draft.gguf https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/dspark-Inkling-2-Mini-Q8_0.gguf
  echo '3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0  draft.gguf' | sha256sum -c -
  pred=https://huggingface.co/Lanilen/Inkling-2-Mini-Expert-Predictor/resolve/cc48c24abecd3eb6f361bc9c0361ea799fffc42c
  for f in inkling2-pred-v5.moepred inkling2-start-v5.moepred; do curl -fsSLO "$pred/$f"; done
)
```

## Measure

Release the GPU from the production server first. From PolyStrata, one run at a time; each run name must be new:

```sh
python rdna2-rnd/scripts/run_guarded.py --output "$R/g-lab-example" -- \
  timeout --kill-after=12s 200s .venv/bin/python -B docs/goals/polaris-draft-kit/compare.py \
  "$R" kit lab-example --lab --cache-mib 6000
```

The lab runner uses Q8 KV, `--no-op-offload`, one 4K slot and both exits; it writes the complete argument list and per-request IDs/timings alongside the engine log. This is a short decode profile, not a drop-in replacement for the production 200K server. See the [experiment and negative results](../2026-12-03-polaris-draft-kit.md).

## Structured screen

The structured candidate uses the lab build, **5900 MiB** of hot-spare cache, Q8 KV, `--no-op-offload`, one 4K slot and K6 by default. It does not load the trained expert predictor or its start model. `--cache-mib 6500` reproduces the overnight decode measurement **only if the desktop leaves enough VRAM**; the guard stopped that setting with the morning desktop active. Each command below starts a fresh worker and submits the same 20-record conversion using the installed chat template and a forced answer prefix. It measures the first request, not the warmed request in the report. GPU access must be exclusive; use the same lock for all local runs. Set `--draft-k` explicitly when measuring a width.

```sh
LOCK=${LOCK:-"$R/gpu.lock"}
flock -x "$LOCK" python3 rdna2-rnd/scripts/run_guarded.py --output "$R/g-recipe-prod" -- \
  timeout --kill-after=12s 200s .venv/bin/python -B docs/goals/polaris-draft-kit/compare.py \
  "$R" prod recipe-prod --structured
flock -x "$LOCK" python3 rdna2-rnd/scripts/run_guarded.py --output "$R/g-recipe-k4" -- \
  timeout --kill-after=12s 200s .venv/bin/python -B docs/goals/polaris-draft-kit/compare.py \
  "$R" kit recipe-k4 --structured --draft-k 4
flock -x "$LOCK" python3 rdna2-rnd/scripts/run_guarded.py --output "$R/g-recipe-k6" -- \
  timeout --kill-after=12s 200s .venv/bin/python -B docs/goals/polaris-draft-kit/compare.py \
  "$R" kit recipe-k6 --structured --draft-k 6
```

`convert.json` keeps the prompt and output IDs, decoded text and request timings. `time_to_correct_s` is the elapsed time from request submission through the terminal response, excluding server startup. It is `null` and the command exits nonzero if the decoded JSON fails validation. The check compares all 20 objects in order, ignoring JSON whitespace and the trailing Inkling end controls. The cap is 500 generated IDs at temperature 0 and seed 42.

For short structured inputs on the measured host, add **`--seed-profile`** to the structured kit screen or launcher. It reads the 24-layer Inkling native `--expert-profile` from the installed config, writes ranked `layer expert` pairs under the new result directory, and passes those to the donor at startup. Fixed banks with `-ub 32` keep the hot experts available during the first prompt. The source profile is never updated. Without a populated native profile use the unseeded variant; do not substitute a profile from another model. The two variants differ most on the first request.

## Run a local lab server

`launch.py` serves multiple requests on `127.0.0.1:17867` using `$R/lab-build/bin/llama-server`. Its named default, `--profile lab`, uses 6000 MiB, the trained expert predictor and K4. Choose `--profile structured` for the same no-predictor K6 settings as the structured screen. `--draft-k` and `--port` can be set explicitly. Release the production GPU allocation first, use a fresh name, and run from the PolyStrata root:

```sh
LOCK=${LOCK:-"$R/gpu.lock"}
flock -x "$LOCK" python3 rdna2-rnd/scripts/run_guarded.py --output "$R/g-serve-structured" -- \
  timeout --preserve-status --signal=TERM --kill-after=20s 15m \
  python3 -B docs/goals/polaris-draft-kit/launch.py "$R" serve-structured --profile structured --seed-profile
```

While it is running, check readiness and send several independent requests from another terminal:

```sh
URL=http://127.0.0.1:17867
curl --noproxy '*' -fsS "$URL/health"
for prompt in 'Return only a JSON object with ok=true and count=7.' \
              'Return only a JSON array with objects for 13 green; 27 blue; 19 red, in that order.'; do
  jq -nc --arg prompt "$prompt" \
    '{model:"polaris-lab",messages:[{role:"user",content:$prompt}],reasoning_effort:"none",temperature:0,seed:42,max_tokens:128}' |
    curl --noproxy '*' -fsS "$URL/v1/chat/completions" -H 'Content-Type: application/json' --data-binary @- |
    jq '.choices[0].message'
done
```

The chat API renders `messages` itself and is separate from the exact raw-token structured screen. The launcher writes `argv.json`, `engine-env.json` (only explicit lab settings), and `engine.log` under `$R/serve-structured`. It reads the target GGUF path and, only with `--seed-profile`, the expert-profile path from the installed config; it does not start or edit the production service. `flock` holds the lock for the server's lifetime and the timeout above stops it after 15 minutes.

## Grade the running chat API

Point the same client at either running text server by port. It only posts to `127.0.0.1` and leaves the server running. Use a listener that accepts unauthenticated requests; the client sends no credentials:

```sh
python3 docs/goals/polaris-draft-kit/grade-chat.py --port 17867 --output "$R/chat-lab.json"
python3 docs/goals/polaris-draft-kit/grade-chat.py --port 8080 --output "$R/chat-prod.json"
```

The client sends the 20-record conversion and a separate 16-record CSV conversion at temperature 0, reasoning effort `none`, and a 1024-token cap. Use `--reverse` to check order effects, or `--temperature 1` for the separate sampled check (top-p=1, top-k=0, seed 42). Both requests are user-only chats with no assistant prefix or grammar. A pass requires a complete stream, a `stop` finish, and a JSON array with the exact records in order. Extra or duplicate fields, non-integer IDs, surrounding prose, and truncation fail the grade.

The JSON receipt goes to stdout and, with `--output`, also to a new file. `ttft_s` is time to the first nonempty text or reasoning delta; `first_content_s` counts answer text only. `wall_s` covers the HTTP request through the end of the stream and excludes startup. The receipt includes finish reason, usage when returned by the API, raw answer content, and validation errors. The process exits nonzero if either case fails.
