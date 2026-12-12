# AMD Radeon: RDNA2 and RDNA3 HIP backend

RedStrata's HIP build accepts **gfx1030–gfx1036** (RDNA2) and **gfx1100–gfx1103** (RDNA3,
including Phoenix/Hawk Point). Architecture admission describes the supported source paths;
it does not certify every device, model, compiler or operating system combination.
The measured Phoenix profiles are documented in [RADEON_780M.md](RADEON_780M.md), with
receipts under [goals](goals/README.md). The [dated current profiles](CURRENT_PROFILES.md)
separate installed source/ELF identities from new cleanup qualification builds.

The 2026-12-08 cleanup retires gfx906/wave64, gfx101x, gfx115x and gfx120x execution policy.
CMake rejects those targets and unknown architecture names before enabling HIP. The engine
also checks the selected device against its compiled architecture list and requires wave32.
The earlier measurements and recipes remain in [AMD_HIP_HISTORY.md](AMD_HIP_HISTORY.md);
[STRIX_HALO.md](STRIX_HALO.md) is archival.

## Build

Use a working ROCm driver/runtime, HIP development headers and compiler, hipBLAS, a C++20
host compiler, CMake and Git. hipBLASLt enables calibrated dense-prefill tables; rocBLAS
provides the retained RDNA2 solution-table path. The compiler and libraries must come from
the same ROCm installation.

```sh
cmake -S . -B build-hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1103
cmake --build build-hip --target strata strata-device -j2
```

For Qwen4 Lite, also set `-DSTRATA_GEOMETRY=q4_lite`. Build `strata-poly` for Inkling.
Select the actual card architecture, for example `gfx1031` for RX 6700 XT or `gfx1103`
for Radeon 780M. A semicolon list such as `"gfx1031;gfx1103"` creates a multi-target binary.
HIP feature suffixes are accepted and the runtime matches the base architecture.
If discovery fails, set `CMAKE_HIP_COMPILER` to that ROCm installation's `clang++`.

Native IQ experts are enabled by default. CMake uses the repository's pinned llama.cpp
revision; `STRATA_GGML_DIR` can name a local checkout of that exact revision. Qualified
optimizations additionally check donor fingerprints. Do not remove apparently unrelated
NVIDIA, CDNA or RDNA4 donor header names from those fingerprint lists: they are part of
the certificate for retained AMD paths.

The exact Phoenix paths have narrower admission than the generic RDNA3 kernels: Linux,
single `gfx1103` target, the qualified geometry, compiler fingerprint and Release math flags.
A multi-target or unqualified compiler build keeps the generic paths. Private IQ1_M source
generation and its donor checks remain part of that qualification. The controlling code is
[hip_backend.cmake](../cmake/hip_backend.cmake),
[phoenix_role_mmq.cmake](../cmake/phoenix_role_mmq.cmake) and
[prefill_iq1m_mmq.cmake](../cmake/prefill_iq1m_mmq.cmake).

### Qwen4 mixed prefill on Phoenix (opt-in)

For the 780M experiment, use the qualified Release build above with `-DSTRATA_GEOMETRY=q4_lite`,
`-DSTRATA_PREFILL_MMQ=ON`, `-DSTRATA_MMQ_KQUANTS=ON` and `-DSTRATA_PHOENIX_FRONTIER=ON`.
Use the pinned HIP compiler directly, without a launcher. This build switch is off by default.
It does not select mixed arithmetic at runtime. Use the [tested worker settings](goals/H-qwen4-uma-agentops-gfx1103/strategic-reset.md#reproducing-the-opt-in-worker)
together, including the `STRATA_PHOENIX_FRONTIER=1` environment variable. Startup checks for native
W2, mapped text roles and a full prompt workspace before accepting requests.

This policy changes arithmetic and can change generated tokens. It uses split integer digits for
QSA candidate selection, not the experimental FP16 H13 scan. Keep a separate slot directory for
each policy. Rebuild the prompt cache from the original inputs; do not rename a C7 session or
edit its fingerprint. To roll back, restore the previous worker, settings and slot directory together.

### Qwen4 sampled W2 on Phoenix (opt-in)

On the qualified `STRATA_PHOENIX_FRONTIER` build above, set
`STRATA_PHOENIX_LM_TOP20=1` in the worker environment and restart. This
adds a 261.45 MiB Q4 screening table for the 248320 × 2048 Q6_K output
head. It does **not** replace the Q6_K weights or the greedy Q3 table.
Look for `certified Q4_LM64 top-20 W2 screen enabled` at load and
`[screened Q4_LM64 top-20 head]` when the sampled graph is captured.

The filter keeps every possible top-20 row, including ties, and computes
the surviving logits with the original Q6_K arithmetic. It only serves
sampled W2 with raw top-k 1–20 and no bias, history adjustments or need
for full logits. W1, larger k (including `0`, which means 64) and other
ineligible calls keep the dense path. Unset the variable and restart to
remove the table. `STRATA_LM_HEAD_SCREEN=0` or `STRATA_RDNA3_MMVQ=0`
disables both screens. Neither the prefill policy nor the SAVE format
changes. See [bounds and measurements](goals/H-phoenix-agentops-wide/README.md#certified-sampled-w2-why-filtering-is-safe).

## Setup

On Linux, `./setup.sh --backend hip` selects AMD explicitly. It uses a suitable system ROCm
or family-specific TheRock wheels, then builds for the selected cards. RDNA2 uses
`gfx103X-all`, RDNA3 discrete cards use `gfx110X-dgpu`, and Phoenix uses `gfx110X-all`.
The pinned versions and fallback policy live in `setup.py`; a wheel being installable is
not a claim of runtime qualification.

The inherited Phoenix installer profile still requires `STRATA_EXPERIMENTAL_GFX1103=1`.
This is independent of manual builds and the Inkling path. Its unified-memory accounting
separates the BIOS carve-out from the shared RAM and does not count the shared pool twice.
Setup detects retired cards for a clear rejection message, without installing them as
supported targets.

On Windows, `START-HERE.bat --backend hip --build` builds locally with the Visual Studio
C++ tools and AMD's TheRock development packages. `tools\hip\build_windows.bat` builds
and packages the HIP engine; `STRATA_HIP_ARCHS` selects retained targets. A published binary
must contain the selected card's architecture. Linux exact-Phoenix qualification does not
transfer to a Windows build.

Several supported cards can share a model with `--gpus`. Keep model, expert placement,
cache residency and resolved profile equal when comparing throughput. Pipeline windows
and moving the MTP drafter to the first card remain explicit opt-ins. The retired RDNA4
automatic pipeline and 16K-prefill policies are removed.

## Memory and serving

Point the server JSON at the matching engine, model pack and tokenizer. Context
capacity, physical KV residency, expert-cache budget and prefill chunk size are
separate facts; record the resolved values before comparing throughput.
`--mmap-experts` avoids the full pinned host expert arena, but still depends on
file-cache residency and storage reads. Shared UMA capacity must not be counted
twice as separate CPU RAM and GPU memory.

Keep headroom for the operating system and other workloads, and honor the host
RAM and GPU admission guards. Linux reclaim of GPU-registered pages can suspend
compute queues; earlier [reclaim investigations](AMD_HIP_HISTORY.md#linux-verify-timeouts-while-the-kernel-reclaims-host-memory-experimental-workarounds)
retain their exact conditions. The [observed profiles](CURRENT_PROFILES.md)
record current exact dense-MMQ/prefill settings and their distinct rollback
profiles; historical bit-changing tuning sets are not an exact-Phoenix preset.

## Tuning table

Active tables are in [tools/hip](../tools/hip): gfx1100 hipBLASLt calibrations, the gfx1103
hipBLASLt calibration, and the gfx1030 rocBLAS calibration. Setup selects an architecture
and library-version match. The runtime validates solution IDs for each launch and falls
back to the ordinary BLAS path if a solution does not apply.

hipBLASLt table headers permit the retained RDNA3 discrete siblings (`gfx1100`, `gfx1101`,
`gfx1102`) to share a calibration. Phoenix and RDNA2 require an exact architecture match.
Version mismatches and retired architectures are rejected, including a retired file whose
header exactly matches the requested architecture.

Build `tune_hipblaslt` explicitly to calibrate a retained card/library pair. Store a new
calibration as `tools/hip/<arch>-hipblaslt-<version>.txt` or select it with
`STRATA_HIPBLASLT_TUNING`. Record the hardware, library build, geometries and comparison
before treating a calibration as a qualified optimization. Retired-family tables remain
byte-for-byte in [archive/hip-tuning](archive/hip-tuning/README.md), outside setup discovery.

## GGUF role admission

On the qualified Phoenix mapped-role path, startup emits one JSON record prefixed with
`strata: gguf_gpu_admission `. It replaces the former registered-MiB message. The record's
`scope` is `registration`: subsequent verifier selection and prompt-MMQ eligibility logs
still determine which execution paths actually use those roles. `STRATA_MMQ_DIRECT_LOG`
continues to explain prompt-MMQ eligibility declines.

The record includes `requested_bytes`, `available_bytes`, the fixed 3 GiB `reserve_bytes`,
`effective_bytes`, and `required_page_bytes`. Available memory is sampled at registration
admission using the existing host and cgroup-ancestor limit calculation; an unreadable
sample is JSON `null`. The effective budget remains `min(requested, available - reserve)`,
or zero when the reserve cannot be kept. Required bytes come from the same merged,
page-rounded registration plan used by HIP, including on a budget refusal.

`limiting_reason` names `requested`, `host_available`, `host_headroom` or `available_unknown`.
`outcome` distinguishes `admitted`, `budget_refused` and `registration_failed`; `reason`
adds the failing stage. `route` is `mapped` for a successful registration or `cpu_vram`
for normal fallback. `admitted_layers`, `admitted_role_triples` and `admitted_rows` count
registered model roles, with zero counts on refusal. Rows include all gate, up and down
rows across the admitted experts. `registration_us` measures the successful HIP registration,
alias resolution and role-table upload; it is not request latency or kernel performance.
This diagnostic adds no runtime switch, changes no budget and prints no model contents.

## Verification

Configure `STRATA_BUILD_TESTS=ON` to build and register the test suite. Standalone lab
utilities excluded from the default build can be built with their explicit `--target`.
With tests off, do not assume every parity executable exists. Fault-injection integration
hooks use the separate `STRATA_BUILD_FAULT_TESTS=ON` build and `strata-fault-test` executable.

Host tests cover architecture admission/defaults, table-header compatibility, setup logic
and memory accounting. HIP compile/link, parity, raw token IDs, session restore and hardware
profiling require the matching AMD device and model profile. Host success alone does not
establish GPU parity or HIP performance. Exact claims apply only to the configurations and
inputs covered by their receipts.
