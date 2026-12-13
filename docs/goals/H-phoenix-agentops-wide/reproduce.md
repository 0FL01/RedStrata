# Reproducing the lab results

These are private, single-stream instruments, not supported server modes.
Use `phoenix-wide-1213` on `phoenix-nxm`. Never combine patches or point
the test worker at live slots. Do not copy prompts, checkpoint weights,
private session files or service configuration into git. The test binary
has no production admission or session compatibility guarantee.

- Use a fresh private directory in `~/.cache/opencode-tmp/opencode/polystrata-runs`.
  The adjacent `agentops-k123-qual-20261210` contains read-only corpus and
  profile files. Use `cp -a --reflink=always` for `c8/src` (dbca6062) and
  the immutable `prefix{0,1,5}.session` inputs, or re-create the latter
  with `runner.py` using `0:prep 1:prep 5:prep`. No writer may share an
  output path. `tapeB.json` is the input ID list for 197026. Use fresh
  result names. `env.sh` expects the lab's existing ROCm wheel.
- `bash build.sh baseline strata` builds the control. Check its SHA-256
  against the [receipt](README.md#controls-and-instrumentation). Apply a
  single patch with `git apply` in the private source tree, rebuild with
  `bash build.sh TAG strata`, copy `build/strata` to the arm name. No
  building, packing or offline replay concurrent with timing.
- Use `bash start LEASE bash SCRIPT` from the run directory. `lease.sh`
  verifies host, low-power, the previous ELF and model, takes both GPU locks,
  stops the service, runs `run_guarded.py` and checks the restored worker.
  Its deployment pin must match; don't bypass a failed check. Look at
  `LEASE.status`, `LEASE-guard`, and `LEASE-post.json`. An empty guard
  stop list is necessary but not sufficient: inspect IDs, KFD and temperatures.
  All scripts below which use HIP, even standalone, run **inside that lease**.
- Control: `bash bench B baseline`, `python3 stats.py B`. `runner.py` stores
  emitted IDs and delivery times. For oracle pricing use the `A/run.jsonl`
  control IDs (all 992 measured IDs equal to B). `oprobe` takes
  `result:control_index:width:count`; use index 4 for short sampling and 9
  for long. Its printed summaries include warmup: use `rounds.py` on each
  result directory for last-request means. With `TRACE=1`, use `trace.py`
  for per-graph kernel sums from rocprofv3 SQLite, not wall time.
- `width.patch` is the second width build, including split QSA and compact HC.
  Use `wide2bin` and `oprobe2`. Disable those two via `NO_SPLIT=1 NO_HC=1`
  for the earlier path; `WIDE_OFF=1` also disables the Q5 and GU leaves.
  The oracle is **only** for cost and ID checks on known tapes. Never
  enable `LAB_TAPS` outside the ≤4-row single-stream replay and one-token
  prompt append. Capture with `LAB_TAPS=$D/tag.tap` and `oracle.py tag`
  **without** oracle guesses for natural W2. `extract.py tag` checks absolute
  positions, committed IDs, route uniqueness, fixed mask and finiteness.
- DFlash2: see [checkpoint and layout](README.md#paid-prefix-study). Use
  `head.py` for the FP16 head. `vocab.i32` is sorted unique little-endian
  int32 from the deployed draft list union IDs 248044..248319. Use NumPy in
  `dfenv`, `bash predict tapg/0 tapg/1 tapsm/0 tapsm/1`, then `score.py`
  on those directories. Each contains one tape. `bash dfbuild` builds the
  HIP program and packs both modes; `dfbench` runs the sweep and paid passes.
  `dfstats.py LEASE` averages three pass summaries. `dfcheck` checks the
  short greedy tape against NumPy with exactly the same static shortlist.
- `live.patch` replaces the oracle hook entirely. Build `livebin` on the same
  control sources plus **only** that patch. Build `live.hip` as `live.so`
  with `hipcc -std=c++17 -O3 --offload-arch=gfx1103 -fPIC -shared`. The
  adapter uses `DFPACK`, `DFSO` (absolute lab paths), `DFSTART=32`. These
  instruments assume trusted local files and single-threaded decode, not
  untrusted requests or user-selectable plugins. `twolive` runs both arms;
  use `live_stats.py flive` for prefix acceptance. `httpbench` uses fresh
  private loopback workers and reflinked snapshots. `httpstats.py wa wf`
  sums physical IDs over every observed engine call; counter-based TG from
  the API is different. `grade2.py` checks actual engine inputs and grades
  file, symbol, value and evidence. No prompt text is needed in the report.
- `bash fastbuild` and `bash benchfast` (the latter inside the guard) build
  and test `compact.so` + `compact.bin` and `seen.so` + `q8.bin` against
  `livebin`. `python3 compare.py b256 small seen` and `python3 live_stats.py
  small seen` for per-request results. `bash http3` inside the guard runs
  the compact HTTP arm and control in reverse request order. Use the
  [offline comparator](compare_http.py) with `wa wf wc wd` in the run
  directory. It joins requests by key, checks each call in sequence and
  reports the first different output ID by zero-based segment and offset.
- `bash policyjob` collects both NextN proposals per W2 window (`blend` is
  the instrumented width build with `LAB_RECORD=1`) and creates the CPU slot
  caches. Then `dfenv/bin/python policy2.py tapg/0 tapg/1 tapsm/0 tapsm/1`.
  `bash graphjob` builds `graph.so` and runs both arms. With that library,
  `DFAGREE=1` checks a **D2 margin**, not agreement with a second D1 predictor.
- `cert4.patch` alone implements the Q4 chunk experiment on the same
  sources. Replace only `src/kernels/cuda/lm_head_screen.cu` with
  `spread.cu` for dispersed witnesses. `bash probe` builds this research
  binary and runs the shadow, sampled A/B, trace and `http4` under guard.
  `STRATA_LAB_TOP20` and `STRATA_LAB_SHADOW20` belong to this isolated
  binary only. Neither arm is safe for production dispatch.
- `gatejob` measures `http5` and runs the protocol tests and compact trace
  in `proto1`. `sufstats.py wg5 wc` splits SPEC records by actual width,
  omitting the first untraced round per GEN. `mixjob` builds the separate
  rank-2 + Q4 lab arm. Neither changes the control worker.
- CPU only: from this goal directory, `OPENBLAS_NUM_THREADS=3 python
  q5_rank.py /path/to/first-shard.gguf` with NumPy reproduces the Q5
  entropy and rank screen (`entropy.py` in the lab). Do not run during
  profiling. It requires the original UD-IQ3_S, not Swift.

## Offline checks

For the width cost calculation alone, no GPU or weights are necessary.
`depth.json` records consecutive hit counts only, one digit for each
possible anchor in the four suffixes, without tokens or text. These are
**not** independent probabilities. Re-run in this directory:

```bash
for mode in greedy sample; do
  python3 price_depth.py depth.json "${mode}34" --ms 45 56 63 --extra 5.7
  python3 price_depth.py depth.json "${mode}197" --ms 47 59 66 --extra 5.7
done
```

`compare_decode.py --warmup 2 DIR [DIR ...]` (run with Python) compares
all native GEN ID streams, including both warmups, and reports performance
only on the remaining calls. Input: `run.jsonl` and the matching worker's
`engine.log` with `STRATA_DECODE_TIMING=1`. Keep one launch per directory.
It checks the input ID digest, mode, seed, cache frontier, output IDs and
finish reason per call. Check the exact worker settings separately. The
p90 pools only inter-ID gaps inside each call; a second ID delivered with
the first can have a near-zero gap. Use `--warmup 1` for the live draft
experiments that started with a single 48-ID request. HTTP traces have
different accounting; use `compare_http.py`, not this script.

## Qualifying the sampled head

Enable `-DSTRATA_BUILD_TESTS=ON`. Rebuild `strata`, `lm_head_screen_top20_parity`, `sampler_parity` and
`spec_verify_parity` from the release sources, **not** from `cert4.patch`.
Use the [Phoenix build and runtime switches](../../AMD_HIP.md#qwen4-sampled-w2-on-phoenix-opt-in).
The new test needs no model files. On gfx1103 a skip does not qualify as a pass.
Inside the GPU guard run:

```bash
ctest --test-dir build --output-on-failure \
  -R '^(sampler_parity(_one_block)?|lm_head_screen_top20_parity|spec_verify_parity)$'
```

Control `baseline` is a copy of the clean Q engine. Candidate `qprodA` is
one ELF, used with the flag both set and unset. The lab scripts below use
fixed names; only run in a fresh directory, with independent snapshots.
The lease pins the **previous** deployment. After a rollout, re-establish
the identity and restore checks against the new live receipt before any
new experiment. Never run the scripts over old evidence.

|inside a separate lease|purpose|
|---|---|
|`bash qabasic`|CTest, native control then candidate|
|`bash qahttp`|loopback high-effort replay, ABBA, reversed request order on second pair|
|`bash qchecks`|protocol, digests, alternate prefixes, bias, top-k boundaries and 64K|
|`bash qperf`|native candidate then control, same candidate unset, long rocprofv3 trace|
|`bash qhold`|fresh 35,036-ID holdout then greedy and sampled reuse|

CPU-only checks on completed receipts (use the versions of `compare_*` in this directory):

```bash
python3 compare_http.py pwa1 pwb1 pwb2 pwa2
python3 compare_decode.py --warmup 2 pa1 pb1 pb2 pa2 pdefault
python3 compare_decode.py --warmup 0 ca1 cb1
```

For state use `qprotocol.json` from `qcompare.py`. Compare live-cell
digests, not slack in unused SAVE slots. Asynchronous STOP can race an
in-flight window: compare the common delivered prefix and require the
retry and subsequent continuation to match completely. `receipt.py`
counts driver suspensions over whole worker lifetimes. `guards.py` checks
stop reasons, kernel record counts and minimum reported free VRAM per lease;
check restored worker receipts as well. A clean GPU guard alone is not
evidence that the request or the performance gate passed.

`bash toolqual` in a separate lease adds the two greedy and two sampled
holdouts, then two sampled tool exchanges per arm. `compare_http.py pwa3
pwb3` covers the graded requests only. Compare `tools.jsonl` separately:
`cmp pwa3/tools.jsonl pwb3/tools.jsonl`. Use the recorded `sampling` object,
not the seed in the case label, to distinguish greedy from sampling.

## After the Q4 rollout

The new lab lease is `bash startplus LEASE bash SCRIPT`. `leaseplus` checks
the promotion receipt and actual `27011d0e` worker before stopping it and
again after starting it. `bash verifynew` on the **running** service takes
both locks, checks the old and new release hashes, and runs guarded RESTORE,
text, image, tool and high-effort probes. Inspect the new `recheck.*/` in
`roll-27011d0e-a`. Do not reuse the previous worker PID after a restart.

`votes780.py` replays committed IDs and NextN proposals saved from `capture2`.
The width model in `price_depth.py` needs only the public `depth.json`. The
last two lines assume a suffix following a warm prefix, one delivery batch
per round and a free choice **before** proposing. One gap per W3 or W4 is
slower than the W2 price. For the gap budget allow at most floor(n/10) such
rounds. For each remaining budget, compute the best cost from the tail,
spending one unit on each wide choice, even on rejection. For sensitivity
also grant D2 and D3 whenever D1 was right, up to the end of the tape.

```bash
for mode in greedy sample; do
  python3 price_depth.py depth.json "${mode}34" --ms 44 53 59 --extra 4
  python3 price_depth.py depth.json "${mode}197" --ms 46 56 63 --extra 4
done
```

This never uses the measured gap distribution as a price. The `--extra`
charge applies only to the separate post-proposal oracle. For the actual
p90 of native GEN, use `compare_decode.py` on observed delivery times.

The `sfx2` overlay is separate from the `dbca6062` patches. In a private
copy of `27011d0e`, `mixplus` saves the originals, copies `plus/{include,src}`
over them, builds `sfxbin`, restores the sources and verifies their manifest.
Do not use the stale `build/strata` as a release. In `sfxpair` the two
binary names select `--spec 2` vs `--spec 4 --suffix-draft 4`; both use
`--mtp-max-t 2` and `STRATA_PHOENIX_LM_TOP20=1`. Keep `DFPACK`, `DFSO` and
oracle variables **unset**. The private overlay is not a production patch.
Afterward `bash measureplus`, `python3 gaps.py sax sbx` and `python3
extprice.py sbx wbx` split the receipts by mode, gap and actual width.
`extprice.py` expects SPEC logs, not the uninstrumented `qprodA` control.

For **observed** conditional acceptance on the instrumented HTTP arms, run
[window_depth.py](window_depth.py) alongside `compare_http.py` in the lab:

```bash
python3 -B window_depth.py --split 256 wc wf
python3 -B window_depth.py wsf wbx wg5
```

Each `reached_then_accepted` sequence starts at visits of that width;
divide adjacent counts for conditional acceptance. Validate each absolute
anchor, the one-ID untraced primer and total delivered length against the
physical calls. Columns labeled `subset_tg_s` are not end-to-end speeds.
The split is by number already delivered before the window, not absolute
position in the full prompt. Pass only workers that logged SPEC.

## Saved evidence

In `phoenix-wide-1213` after the final lease, `sfxstate` compared the
candidate to `sb1`; `sfxgrade2` added the reversed order and holdouts.
The following checks read the retained data only:

```bash
sha256sum --status -c study.sha256
sha256sum --status -c QCOMPLETE
sha256sum --status -c SFXCOMPLETE
python3 -B compare_http.py way wby
python3 -B groups.py wax wbx way wby pwb3
python3 -B window_depth.py wby
python3 -B gaps.py sax sbx
```

`study.sha256` SHA-256 `575d26cfc19de85bfd714ca3975e92144f6fa938da361b82fb10a58fe50ed321`
pins the overlays, key scripts and two result manifests. `cleaned.list`
records the 49 regenerated or disposable paths removed after checking
live state, output IDs, release hashes and rollback. `retired.sha256`
records hashes of selected removed inputs and binaries, **not** an active
manifest. Recreate SAVE inputs and the draft environment for a fresh run;
use `qprotocol.json` and `sprotocol.json` for the recorded digest tests.
Kept both qualification binaries, source patches, raw traces, grades,
ID streams and sensors. The private directory went from 12G to 249M
(`du -sh`, not a physical space claim on Btrfs). No `polystrata-dedupe`
installed on this host. No private SAVE output left to deduplicate.
