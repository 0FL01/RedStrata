# Goal: remove legacy inference paths from strata

Status: complete. Deployed on `phoenix-nxm` and rechecked on 2026-12-13. Source: operator request after the 2026-12-12 cleanup RECON on `2f4ab8f5`.

## Contract

Remove dead code, retire unused experiments and separate fault injection from serving.
Keep the deployed Qwen4 Q arithmetic, normal defaults, RDNA2 fallbacks, native W2,
vision, tools and session isolation. No model switch. The operator subsequently requested deployment of the cleaned
worker and frontend after qualification: trial first, then persist and recheck health.
Q `b7c76aa2` and rollback C7 keep independent executables, configs and roots.
See the [cutover and short check](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#repeat-the-check-without-rebuilding-the-prefix).

## Plan copied from RECON

1. C1: Delete TOP2, dead device helpers, unused fields and MMVQ/MoE entry points.
2. C2: Retire missing CMake targets; isolate the standalone QSA parity scorer.
3. C3: Remove unreachable compact HC BF16 carry and D4/K1 consumers, retaining
   startup admission, eager MMQ allocation and the ordered SAVE compatibility key.
4. C4: Remove research probes, move deliberate faults out of normal builds; preserve
   real guards and replay tools (state/cache/logits, QSA/MoE, speculative rollback).
5. C5: Simplify QSA/GDN dispatch and NextN vocabulary and head preparation.
6. C6: Review reachable losers separately: fused conv+AB, device plan, GDN NOY.
   Do not infer dead code from a single profile. Preserve all-resident planning,
   mixed CPU misses and proven architecture-specific choices.
7. C7: Fix Settings and launch argument precedence, aliases and scope; test them.
8. C8: Consolidate policy resolution, not kernel math. Keep request-specific and
   short/partial fallbacks, threshold and snapshot semantics.

## Acceptance

Build affected targets and test the changed contracts. Compare same-policy greedy
IDs, finish, W2 and SAVE/RESTORE on guarded gfx1103 65,536 + 4,096 at physical
200K, not Q versus C7. Check vision, tool follow-up and service restoration.
Prefer short checks over rebuilding long prefixes. Record hardware coverage,
limitations and any remaining compatibility decisions here.

## Implementation

- C1 `a3d23d65`, `871476ad`: removed TOP2 (no writer call), unused fields, kernels and
  uncalled F32 exports, not the quant formats or the Q5_K head and Q2_0 parity paths.
- C2 `3a76e52c`: removed targets with missing sources. The HIP test now exercises the
  live QSA index step against the host oracle instead of shipping a second scorer.
- C3–C4 `b91e8f64`, `33f6ba37`, `871476ad`: q4_lite requires `gr_unfused()`; the
  compact carry required its negation. Removed its kernels, lease and consumers. Kept
  the effective FP32 carry, FP16 HC, ordinary D4, BF16 Dm, eager admission and ordered
  V2 fingerprint. Removed route replacement, feature dumps and inline comparison probes.
  Real nonfinite handling, replay dumps and state hashes remain.
- C5 `35d1839f`: shared draft-head conversion without changing dense versus indexed
  row selection, removed unused bitmap storage, narrowed QSA/GDN dispatch.
- C6 `871476ad`, `3fe814a6`: retired `STRATA_FUSE_CONVAB` and mixed
  `STRATA_VERIFY_DEVICE_PLAN`, not the all-resident plan. Fixed helper reductions to use
  the compiled expert count (8, not 10) and never consume a stale remote sum on an
  all-resident stage. Kept `STRATA_GDN_NOY`: setup still sets it on Strix Halo; on
  qualified mixed Phoenix even an explicit zero remains an override and is rejected.
- C8 `8ef1e1ab`: resolve GDN/Phoenix process options once for admission, kernels and
  SAVE. Retain independent HC write/SiLU choices, explicit-zero and literal-one rules,
  and per-request shape/placement tests. `c792c802` corrected the GDN HIP test's
  fixed 48 heads to the compiled count (32 here).

## Qualification

Private receipts on `phoenix-nxm` under `agentops-k123-qual-20261210/c8/` in the
lab run directory. Radeon 780M (`gfx1103`), low-power, `q4_lite`, original split
UD-IQ3_S, external Q8 Engram, mapped roles, chunk 4096, Q4_0, physical context
200,000, W2. The reference tape and compatible 65,536-token SAVE are from the
[Q cutover](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#qwen4-lab-cutover-on-phoenix-nxm-2026-12-12).

The `2f4ab8f5` rebuild (`dfb02ded…`, `before`) ran at 706.79 / 767.99 PP. The final
worker (`a2202778`, `ae552df4…`, `final`) passed 26 host and 9 guarded HIP tests
plus grouped W2 roles. Both builds matched the pinned Q 16/16 greedy IDs, finish,
reuse and W2 7/7 twice. `lifecycle` exercised rewind at 2,051, STOP/retry with
8,192 reused tokens and SAVE state parity. Guard stop lists empty.

**Cold outlier:** the first `final` append measured 493.80 PP (RESTORE 1,984 ms),
then 785.19 (904 ms). The log reports 4,082.9 MB read from storage, 2,238 major
faults and 33 KFD suspensions (6.23 s aggregate); that does not attribute the full
slowdown. Keep this observation separate from the paired comparison. No cold-start
floor, new 196K measurement, quality comparison or speedup claim.

C7 `dbca6062`, `a2202778`: last-value semantics across scalar aliases, including
`--batch-groups auto` followed by a number, active config identity for browser edits,
per-replica argv, startup scope and native parking reporting. `serve` plus
`tools/test_effort_end_args.py`: 1,018 passed, 8 skipped; `tools/test_chat.py`: six
passed. `node --check serve/web/app.js` and `python serve/server.py --help` passed.

The `gfx1031` q4_lite worker cross-built on Phoenix with Frontier off. The first
staging manifest missed the tracked `rdna2-rnd/mixed-w1/replay.hip`; including it
fixed CMake generation. `alt.sha256`: both release workers omit the six fault
controls (PLE delay, pipeline miss/switch, NaN, adaptive overlap delay and slow
layer), all present in `gfx1103` `strata-fault-test`. No RDNA2 hardware run,
legacy sidecar, multi-GPU or physical mixed-residency test in this qualification.

### Paired replay (December 13)

A successful service start command after the lifecycle run hid a restart loop in
**the previous Q**, not the cleanup candidate. A concurrent build used host RAM;
registration sampled 13,896,495,104 bytes available vs 15,518,928,896 required
plus 3 GiB. The mixed worker refused fallback. Stopped the loop. Did not lower
the reserve, change placement, stop the unrelated job or change system swap policy.
The initial ABBA service check failed before a benchmark started. A read-only
prefault of the external Q8 and first GGUF plus the SAVE and a decline in host
memory use preceded the new run (25,158 MiB available). Not a controlled test
of prefaulting; page faults were still observed.

`qualified/{a1,b1,b2,a2}` in one GPU lease, same tape, one fresh process per
row, two 4,096-token appends from the same 65,536-token SAVE per process:

| Worker | PP first | PP repeat | RESTORE ms first / repeat |
| --- | ---: | ---: | ---: |
| A1 before | 742.59 | 427.60 | 4261 / 2953 |
| B1 cleaned | 739.80 | 783.56 | 881 / 903 |
| B2 cleaned | 738.42 | 781.71 | 848 / 914 |
| A2 before | 736.07 | 780.07 | 2469 / 925 |

All eight visits matched the pinned 16 IDs, finish, prefix reuse, new count
and W2 7/7. No text fallback. `qualified-guard/stop-reasons.json` was `[]`.
Medians 739.33 vs 760.76 PP. B passed the four-visit 700 PP check and the
96% of baseline median check. A1 had large queue suspensions; this is a
regression check, not evidence that deleting dead paths accelerates inference.

`qualified` had 40 mapped layers / 10,240 role triples in each of the four
processes, reserve 3 GiB. Each visit reused 65,536 tokens, read 4,096 and
finished at the 16-token limit. The lifecycle digest covers committed cells,
not uncommitted padding in the last KV page. The rewind branch agreed with a
direct RESTORE at the same frontier. Changing an earlier token reused zero.

### Cutover conditions

`roll-dbca6062-a`: the temporary service restored 65,536 tokens, passed text →
vision → text, tool call → follow-up and Settings identity. Its guard was clean.
The persistent service also admitted all 40 layers and restored the old Q SAVE.
It did **not** finish the smoke sequence during renewed concurrent host activity.
The worker reported an open KFD suspension of 91.694 s, 321 restore retries,
323 MiB in swap, 1,769 major faults and about 13 GiB reported available. The
watchdog stopped it. The live guard recorded command exit 124, no new kernel
records. The script removed the new override; the old Q failed its loaded-health
check under pressure. No promotion receipt for A. The launcher PID or HTTP
metadata alone cannot certify inference.

Fresh guarded HIP probe `probe.Nctec4` verified 65,536 uint32 results, no stops.
For a retry, wait outside the GPU lease for the competing high-RSS build to
exit. Reacquire the lease, check memory, restore loaded Q and mapped admission,
then repeat **both** service checks without extending timeouts. Avoid starting
other large builds during this check. There is no claim of co-tenancy under
memory pressure. No other user's process, workload or swap setting was changed.

Additional CPU checks: GGUF registration planning and failure unwinding (HIP
stub), memory guard, KFD event tracking, session reclaim, conversation memory,
cache and split-allocation failures, prefill share rules, plus 20 offline GPU
guard tests. These fixtures do not establish hardware health.

Standalone `q4_lite` host build (HIP/CUDA and native experts off, tests and
conversation tests on): 54/54 selected CTests passed. Includes GDN/Phoenix
override tests with Frontier compiled out, registration fixtures, batch groups,
cache, speculative decode rules and split planning. Not a second GPU run.

### Production receipt

**Deployed 2026-12-13**: `qwen4-780m-clean-dbca6062-b`, frontend and release
manifest `dbca6062`, worker sources `a2202778`, ELF SHA-256
`ae552df422fadeafaced6f60613cbe3da4596a5d74a224597ee9eccb0fd6dd48`.
Core, headers and CMake vs `2f4ab8f5`: 1,973 lines removed and 459 added.
The original Q configuration changed only in executable, log and slot paths.
No model, sampling, global default, arithmetic policy or physical capacity change.

Waiting for one build to finish was insufficient: another had already started.
After both exited, 24,903 MiB were available. Restored Q and confirmed all 40
layers first (`old.qaL7vO`), then installed the candidate under a temporary and
finally a persistent systemd override. `roll-dbca6062-b/{promotion.sha256,COMPLETE}`
and `receipt.ml6Hpj` verify the frontend, loopback-only listener, actual worker,
Settings identity, admission (40 mapped layers, 10,240 triples, 3 GiB reserve),
W2, Frontier, QK2 and physical 200K. Each service restored the compatible 65,536
cells / 573,993,884 bytes and passed text → vision → text and tool call → follow-up.
One image-only fallback per sequence; no text fallback. Both guards `[]`, no new
kernel records. Original Q and C7 hashes verified, three distinct slot roots.

**Final installed-ELF check without competing builds** (`installed-b`,
`installed-b-live`, 26,125 MiB available before the check): 65,536 + 4,096,
**749.28 / 798.35 PP**, RESTORE separately 1,048.85 / 909.97 ms. Both visits
matched pinned 16/16 greedy IDs, finish, prefix accounting and W2 7/7. Restarted
from persistent config at 00:45:33 UTC+3. Live RESTORE and Settings passed;
text / image / text / tool / follow-up wall seconds **0.67 / 6.70 / 0.32 / 0.60 /
0.45**. Same worker throughout the live checks, `active/running`, zero automatic
restarts, `/health` loaded `qwen4-35b-a3b`, images true. Both guard lists empty,
zero fresh kernel records and minimum sampled free VRAM 2,428.59 MiB. No OOM.
The extra offline setup, config, cache-parity and research-run suites passed
164 tests. No 196K or task-quality rerun; these are same-policy regression checks.

**Rollback:** under the same exclusive lease stop `strata.service`. Move only
`~/.config/systemd/user/strata.service.d/zzzzzz-qwen4-clean-dbca6062.conf`
outside the drop-in directory. Keep `zzzzz-qwen4-frontier-b7c76aa2.conf` in place.
Run `systemctl --user daemon-reload`, then start the service when safe. Verify
loaded loopback health, `a95c59de…` and all 40 mapped layers. The [older C7
rollback](H-qwen4-uma-agentops-gfx1103/strategic-reset.md#qwen4-lab-cutover-on-phoenix-nxm-2026-12-12)
is a separate step. Never merge slot directories.
