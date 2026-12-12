# AGENTS.md

RedStrata targets **AMD RDNA2 and RDNA3**, using HIP and system RAM. Other GPU architectures and backends are out of
scope; inherited backends may remain but do not require builds or tests for them.

Active inference work covers both models:

- **Qwen4-35B-A3B**: optimize prefill, decode and native MTP in `strata` (`src/`, `include/strata/`). Build with
  `-DSTRATA_GEOMETRY=q4_lite`; use the [original split GGUF baseline](docs/goals/qwen4-gfx1031/intake.md).
- **[Inkling-2-Mini](docs/INKLING2.md)**: develop and optimize `strata-poly` (`src/poly/`).

## Installing for a user

Use the manual guides for [Qwen4](README.md#run-qwen4-35b-a3b) and [Inkling](README.md#run-inkling-2-mini).
For inherited installer models, follow [docs/AI_SETUP.md](docs/AI_SETUP.md) or use the
[MCP server](docs/MCP_SERVER.md). Never expose the server beyond `127.0.0.1` without `--api-key`.

## Working on the code

- During R&D, you may stop the production server at any time, even while people are using it.
- Run guarded RDNA2/RDNA3 benchmarks with `rdna2-rnd/scripts/run_guarded.py --output DIR -- COMMAND`.
  All harnesses use the same [recovery-aware GPU guard](rdna2-rnd/scripts/README.md). Historical memory faults and
  confirmed recoveries require a passing HIP health probe, not a reboot. Failed/unresolved recoveries, fresh
  timeout/reset/hang, OOM, failed command or free-VRAM limit stop the run; fresh user memory diagnostics warn.
- On the Btrfs profiling host, keep each A/B series in `~/.cache/opencode-tmp/opencode/polystrata-runs/<run>/`.
  Reuse read-only inputs or copy with `cp --reflink=always`. Keep SAVE outputs independent until validated;
  once writers and benchmarks stop, run `~/.local/bin/polystrata-dedupe <run>` without sudo.
- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- An RDNA2 optimization covers all of gfx1030–gfx1036, never one gfx name: gate it with `kernels::gfx_arch_is_rdna2()`
  on the host, ggml's `RDNA2` / `GGML_CUDA_CC_IS_RDNA2` in device code and `STRATA_HIP_HAS_RDNA2` in CMake.
  Gate on a single card only for a measured reason, and state it in a comment.
- Build the affected HIP target and run the closest relevant checks on the affected architecture; report the GPU tested. See
  [docs/AMD_HIP.md](docs/AMD_HIP.md) for build and validation.
- For each inference optimization, compare generated token IDs before and after on the same GPU and model,
  using the same prompts that exercise the optimized path and the same greedy decoding settings.
  Report whether the sequences match and where they first differ if they don't.
- Work on `main` and push task commits to `origin/main` unless the user directs otherwise.
- Give every commit a clear subject and a body separated by a blank line. In the body, explain what changed
  and why, naming the affected code paths or flags where relevant. Use bullets for distinct changes.
  Say what was checked and what stayed unchanged. For performance changes, give before/after numbers with
  the baseline, hardware, and test conditions; include any measured regressions.
- Text taken from the Strata project names that project. After merging from it,
  `python tools/polystrata_names.py` writes PolyStrata again; its first lines say what it leaves alone.
- Setup's own tests run without a GPU or downloads: `python tools/test_setup_<name>.py` (for example
  `tools/test_setup_amd.py`, `tools/test_setup_choices.py`).
- Keep the docs' style: plain words, measured numbers with what they were measured on, no claims without a
  measurement.

## Research findings

Before choosing an R&D hypothesis, read the [goal map](docs/goals/README.md) and search
`docs/goals/ledger/` for prior results and their conditions. The [Hypothesis Ledger](docs/goals/ledger.md)
is the topic index. Update the matching `H-` entry in its topic file, not the index, when a finding
changes future decisions. Keep detailed evidence in the goal reports.

Keep experimental paths in the goal worktree. Promote a measured winner to normal dispatch only for the
qualified hardware and geometry; check fallback users before deleting the replaced path. Remove losers from
main rather than keeping production A/B switches. Record the evidence and commit in the ledger.

## Research artifacts (`.artifacts/`)

`.artifacts/` is local and gitignored. Check `.artifacts/README.md` for donor revisions before citing code.
Keep research findings under `docs/goals/`, not in `.artifacts/`.

## Contributing a change or report

- Search the open issues and pull requests first, and add to a thread that already covers your point.
- Open an issue with the form that fits (bug report, feature request or question).
- One change per pull request. Say what it changes and what it leaves alone.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
