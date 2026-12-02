# Compact paid Q5_K head in spec-fast

The private build keeps the stock spec-fast `Proposal` / W1 resume / W2
verification state machine. Only `Proposal` can take the compact projection.
The worker packs raw 1,584-byte Q5_K rows from the loaded head, sorted by
global token ID, once on the first eligible proposal of each cold `GEN`.
It uses the same W1 quantization, projection and model softcap as the full
weak head, and reads only compact logits to the host. A device allocation
has one GEN lifetime and is freed before `DONE`. No production cache or
state is persisted. Without a paid proposal there is no device pack.

The set reserves all 60 Inkling control IDs, takes up to half the cap from
unique recent prompt IDs, then fills from the frequency ranking of a
separate historical 65,536-ID tape. Defaults to 4,096 rows (about 6.22 MiB
per active packed turn), configurable from 256 to 8,192. No evaluated answers
or expected labels are used. The base ranking is fixed across all cases;
prompt IDs are just the actual inputs for that GEN, including tool-return
inputs. Compact top two use the same threshold and lowest-global-ID ties.
Omitting the full runner-up can inflate the compact margin; omitting the
winner can change the guess. Neither can authorize emitting a token that
the unchanged canonical verifier did not pick.

## Build and guarded comparison

Copy `weak-head*` alongside `spec-fast*` in the private work directory.
`weak-head-build.py` calls the existing spec-fast relinker and attaches the
three additional overlays after its transforms. No edit to the source build,
`spec-fast-build.py` or `build.py` is needed. From the private run directory:

```bash
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
release=$r/rdna3-swa-hot/public-end-clean-01
"$py" -B src/weak-head-build.py "$release/build" weak-head-bin-01
"$py" -B src/weak-head-vocab.py "$r/rdna3-780m/prompt-65536.ids" weak-head-vocab-01
```

First close token parity, same-row score audit, and placement under one guard:

```bash
bash src/run.sh weak-head-01 bash -ec '
  export WEAK_HEAD_VOCAB="$PWD/weak-head-vocab-01/ranked.ids" WEAK_HEAD_ROWS=4096
  sha256sum "$WEAK_HEAD_VOCAB" ./weak-head-bin-01/spec-fast-worker inputs/{0,1,2}.ids > "$out/input.sha256"
  for arm in full audit packed; do
    WEAK_HEAD_MODE=$arm "$py" -B src/spec-fast-suite.py ./weak-head-bin-01/spec-fast-worker \
      "$model" "$out/$arm" inputs/{0,1,2}.ids --max-new 64 --arms stock all
  done
  "$py" -B src/weak-head-check.py "$out/full" "$out/packed" "$out/audit" > "$out/weak-head.json"
'
```

`audit` scores the **same weak hidden row** with both the real full head and
the compact head. It hard-fails on any unequal included post-softcap bit, or
on a winner/margin disagreement when the relevant full IDs are present. It
reports full winner coverage, top-two coverage, margin-admission changes,
and checks canonical greedy IDs/finish against the same-placement W1 on all
arms. Do not time audit as a candidate. If the stock spec-fast W2 encounters
a long-context mismatch or admission limit, keep that evidence; the head
change neither extends its SWA gate nor repairs its verifier.

After parity, compare actual `tasks.py grade` full vs packed at the **same**
`SPEC_FAST_MODE=all` (and separately `tool`), margin, stop/caps, and task
suite using new guard names and mirrored order `full, packed, packed, full`.
Keep `WEAK_HEAD_VOCAB` and `WEAK_HEAD_ROWS` pinned, never tune them on the
graded outputs. The existing grade runner uses executable
`./weak-head-bin-01/spec-fast-worker`. Compare task wall, all paid proposals,
W2 attempts/accepts, resumes, grades, actual tool actions and first differing
ID, if any. Timing includes cold `GEN` setup and every tool return.

`WEAK_HEAD` receipts report actual compact rows, allocated bytes, selection,
pack, score-wall and free time, plus canonical target-ID coverage across
paid anchors and rejected offers. Score-wall is from output norm to the
proposal completion fence and can include queued Coda work; it is not pure
GPU head time. Selection, packing, freeing and scoring are all charged in
native decode time; use paired `DONE` and task wall for the decision.
