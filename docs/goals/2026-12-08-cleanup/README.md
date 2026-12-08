# RedStrata cleanup — execution and qualification, 2026-12-08

The mandatory **17 source units and 3 supporting units** are implemented.
The campaign started at actual upstream
`10d568558489135280f29a2080cc7e0382c5249b`, after audit cutoff
`58fc653f59809e87292741b59e1a230e5f5234f3`. The seven intervening upstream
commits, including GSQ W2 and memory-profile work, are retained.

Input: `RedStrata_Cleanup_2026-12-08_58fc653f.zip`,
SHA256 `357e20046ffdf93ff311dd953b634947e6cc6b6c0a704efc252354145e3c835b`.
This receipt records the implementation and new evidence; the input audit is not repeated.

## Implemented scope

- **A01–A04:** standalone Metal/SYCL backends and their integration retired;
  gfx906/wave64 and active RDNA1/RDNA3.5/RDNA4 policy removed. Supported HIP
  admission is gfx1030–gfx1036 and gfx1100–gfx1103. Unsupported devices get a
  direct rejection, not an instruction to rebuild for a forbidden target.
- **A05–A08, A15:** CUDA FATTN/FDEC, GDN MMA, pointer-table MMQ, Blackwell
  NVFP4 W4A4, and legacy CUDA GEMM conversions/selectors removed through
  their API/callers/dispatch/scratch/build/setup ownership.
- **A09, A11, A12:** rejected packed Q6 head, table-specific HCD exact route,
  and cold-skip renormalization retired. Q8 packed, ordinary Q6/BF16 HC down,
  RDNA2 SGEMM scratch, other cold policies and DSpark remain.
- **A10:** two-group verification removed; one full window and one plan/staging
  path remain. Both old split CLI flags now fail. Whole-row DMA, layer splits,
  batching, ordinary/native W2, commit frontiers and per-slot snapshots remain.
- **A13:** tests default OFF; parity targets are gated and lab utilities are
  explicit targets. Fault workers remain separate. IQ1_M production generation
  remains outside the test gate. Tests requiring a real expert pack are only
  registered when that fixture exists; their executable targets remain available.
- **A14a/b/c:** enabled approximate UMA, Q4 WMMA and nonzero chunked-WY overrides
  are rejected only by the qualified exact-Phoenix profile. Generic retained
  gfx11 consumers remain. Ordered zero SAVE identity entries are preserved;
  IQ1_M identity remains conditional.
- **B01:** one numeric JSON admission receipt from the actual merged page plan,
  including requested/effective/required bytes, available memory or null, the
  unchanged 3 GiB reserve, outcome/reason and admitted role counts.
- **B02:** frozen comparison contract and resolved-profile gate in the existing
  benchmark tool. Missing/incomplete facts fail closed; registration alone does
  not prove final dispatch, and residency transitions invalidate a matched run.
  Fixed replay and autonomous task designs have separate evidence requirements.
- **B03:** [observed profiles](../../CURRENT_PROFILES.md) distinguish source, ELF,
  effective settings, admission and rollback. Stale W4/graft, DFlash reader and
  GDN variant descriptions are corrected. Earlier AMD/Phoenix measurements,
  eight tuning tables and the dedicated SYCL expert profile remain archived.

Conditional LoopCD, DFlash2, K256/V4 and wider CUDA retirement were not added to
the deletion scope. Donor certificates for exact Phoenix, RDNA2 permutation and
private IQ1_M remain byte-identical to the execution base, as does conversation
file serialization. The inherited ordinary attention, W4A8/MXFP4, BF16 KV,
role-aware MMQ and post-audit native W2 improvements remain.

## Measured simplification

Relative to execution base `10d56855`, source/build/setup text has **181,456 lines
removed and 2,274 added: net −179,182 lines**. Tests and fixtures shrink by a
further **7,513 lines net**. These counts exclude binary files and classify
Markdown, archived measurements and the new qualification evidence separately.
Git rename detection reports **414 deleted files**, **27 added files** and
**nine preserved moves to archives**; the tracked tree shrinks from **4,867 to
4,480 files**, net **−387**. The baseline and classification are recorded in
[verification.json](verification.json).

## Build and host evidence

Runtime source compiled on both AMD hosts:
`1948fd77c366b147d5ac1ab459c0f9965844769c`. Subsequent comparison-tool and
documentation changes do not change that runtime source/build tree.

- nc-lab Release host build: **44/44 CTest passed**.
- Integrated setup suite: **679 tests, one existing skip, no failures**.
- Benchmark comparison suite: **33 tests passed**.
- Source-derived old-default verifier comparison: **8,256 schedules**,
  **8,192 mapped-admission cases**, **512 plan layouts** and **522 capture-call
  entries**. Independent review found no remaining G=1 callback, index,
  allocation, DMA completion or commit-frontier regression.
- Actual cold-skip parser body: retained tier/heavy/shadow/off grammar passed;
  both `renorm=0` and `renorm=1` reject. Unknown historical renorm sessions need
  external provenance or a fresh prefill; user SAVE files are not deleted.
- Architecture gates accept all eleven retained targets plus suffix/list forms,
  and reject twelve retired/unknown cases before HIP compiler discovery.
- Normalized native-ON CPU CMake graph: default targets **14 → 8**, direct ALL
  dependencies **11 → 5**; tests-ON **53 targets** retain identical source,
  compile, include, dependency and link metadata.
- Actual gfx1031 graph: **29 targets** with tests OFF versus **176** ON.
  On qualified gfx1103, direct ALL dependencies are **17** OFF versus **175** ON;
  tests OFF registers no CTest but still generates and compiles private IQ1_M
  into the production archive and sets its production consumer definitions.
- Archived ABBA reproduces mapped A1/B1 with **206 raw IDs** and fallback
  A2/B2 with **169**. Pooled comparison is rejected. Complete synthetic matched
  profiles, including a matching fallback, are admitted. Equal IDs alone are
  explicitly not presented as numerical parity.

[verification.json](verification.json) records commands/settings and archive hashes.
[host-evidence.tar.gz](host-evidence.tar.gz) contains 56 manifested logs, source
harnesses, normalized graphs and independent-review receipts; no executable binaries.

## Actual AMD qualification

Both baseline and cleanup built and linked `strata` and `strata-poly` on
ROCm 10.2 / LLVM 24 for gfx1031 and gfx1103. The final gfx1031 default ALL also
built `strata-q36` and production utilities.
See [desktop-qualification.json](desktop-qualification.json) and
[phoenix-qualification.json](phoenix-qualification.json) for source and ELF hashes.
The [desktop evidence archive](desktop-1031-evidence.tar.gz) preserves 429 manifested
build, CMake graph, guard and baseline SAVE-refusal records plus the test harness.
Home prefixes are normalized to `$HOME`; private configs and user journals are omitted.

Radeon 780M: **14 baseline / 15 candidate guarded checks passed**, with no new
kernel journal events and the original service unchanged. These include device
selftest, mapped aliases/handoff, FP16/BF16 GEMM, native QSA score, GDN,
role-aware W2/grouped products, resident plans, KV steps, grouped rows, Q4 blocks
and verifier HC/PLE snapshots. The candidate additionally passed private IQ1_M/
IQ2_S MMQ: joined/split IQ1_M results match bitwise; the FP64 oracle reports
relative L2 about `2.06e-7`, maximum absolute error about `3.68e-6`.

The first twelve candidate tests ran at `5f1dc2a3`; all fourteen relevant rebuilt
ELFs at `1948fd77` have identical measured SHA256 hashes. Later IQ1_M and state
checks ran directly at `1948fd77`.

Test interpretation is deliberately narrower than some legacy log labels:
`hip_mapped_alias` is a diagnostic; Q4 gather reconstruction error is printed,
not asserted; HC/PLE snapshots use per-element float equality. These are
synthetic kernel checks, not a full-model SAVE/RESTORE claim.

[phoenix-780m-evidence.tar.gz](phoenix-780m-evidence.tar.gz) preserves 230 manifested
files containing raw test output, guards, build/graph evidence and reproduction
harnesses. It contains no model files or executable binaries.

## Model lifecycle scope and resource limits

The configured RX 6700 XT 350K/c2560 baseline reached exact prefill but SAVE
refused its normal RAM floor: 80 MiB plus 2,560 MiB reserve were required,
with 2,455 MiB available. The subsequent active user game prevented candidate
GPU execution on that device. Its service was inactive at intake and remained so.

On 780M, a second production-placement worker could not coexist with the
original live service. The baseline 200K profile failed head upload before
READY; reduced context with the original 287-slot cache still failed fixed
GEMM scratch. No service stop, profile change, guard weakening or model
substitution was used to force those attempts through.

A paired full-model run passed on an explicitly matched low-memory fallback:
original UD-IQ3_S model and embedded native NextN, W2, Q4_0 KV, context 4,096,
prefill 128, one expert-cache slot, 1 MiB mapped budget and CPU prefill share OFF.
Both arms used the same controls and CPU/VRAM route; the candidate only omitted
the retired negative split flag. All **89 raw output IDs across eight scenarios**,
**six STATE_HASH lines**, **six STATE_HASH_NEXTN lines**, and SHA256 hashes of
**three serialized SAVE files** matched. Those snapshots are 66,773,176,
66,468,892 and 97,765,172 bytes. SAVE/RESTORE, STOP and subsequent requests passed.
The candidate also restored a baseline SAVE, reused its 71 tokens and reproduced
the six-token continuation.

The near-capacity SAVE/RESTORE frontier was 4,070 tokens. Its next request
submitted the original prompt again and reported zero reused tokens, so that
part includes a fresh prefill; it does not prove an in-place continuation from
the 4,070-token cache. The first harness attempt exceeded the context limit by
omitting the eight reserved tokens; the engine correctly refused it. The fixed
harness passed both arms, and the original failure is preserved.

The B01 runtime receipt reported requested/effective 1,048,576 bytes against
15,518,928,896 required page bytes, with `budget_refused` / `page_budget` and
`cpu_vram`. No layers or role triples were registered. All guarded runs completed
without new kernel journal events, and the live service ELF, config and PIDs
remained unchanged. See [the full-model receipt](phoenix-fallback-qualification.json)
and [44 manifested evidence files](phoenix-fallback-evidence.tar.gz).

This qualification covers the declared fallback profile. It does not qualify
production mapped placement or the 200K/350K long-context profiles.
No cleanup throughput improvement is claimed.

## Corrections and compatibility

Implementation followed current owners rather than applying stale deletions:
a gfx906-named reduction helper with a live CUDA Q8 consumer was retained under
a neutral name; protected external donor source names were kept. The standalone
SYCL routing profile moved out of active data with a SHA256 provenance record.

Validation exposed and fixed the existing native-experts-OFF AVX1 link
dependency, a stale model-family test expectation and a golden fixture that
used equal filesystem mtimes to choose the wrong config. Real HIP compilation
also caught two remaining group arguments in head stamps and a policy
declaration hidden behind an exact-build guard; both are fixed in the compiled
runtime source.

When deploying a new executable, remove `--spec-split`/`--no-spec-split` from
the same launch configuration. Remove any cold-skip renorm key. Approximate
exact-Phoenix overrides fail explicitly. The current service configurations
remain paired with their older executables during this source cleanup.
