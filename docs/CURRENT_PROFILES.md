# Observed RedStrata profiles — 2026-12-08

This is a dated deployment receipt, not a claim that the latest source was installed.
Source commits, executable hashes and resolved configuration are separate identities.
The [machine-readable snapshot](goals/2026-12-08-cleanup/profiles.json) records the observed
argv/env and model identities. It omits credentials and local connection settings.
A GGUF first-64-KiB hash identifies the captured header prefix, not every model byte.

The cleanup is delivered through `main`. These observed running/configured
deployments keep their existing executables. Its build and validation evidence is recorded in the
[cleanup qualification](goals/2026-12-08-cleanup/README.md).
Use [AMD_HIP.md](AMD_HIP.md) for current build instructions.

## RX 6700 XT — configured 350K profile

Observed on 2026-12-08: the user service was **inactive**, with no production worker.
The following is its effective configured profile, independently checked against the
same ELF/config hashes recorded by the earlier 350K rollout.

- GPU: RX 6700 XT, `gfx1031`; Fedora 45.
- Build receipt source: `2585e5ad375ade9caca953570369eb5cdda704bf`.
  ELF SHA256: `f3c6ad269bc7990665189725adb97a2175d4922c3d75f4eec6c804a57689e14c`.
- ROCm 10.2, LLVM 24 revision `bdc35841c97ff51400273b91d7bc05c96e19c2d9`;
  Release HIP, single gfx1031 target, `q4_lite`, native experts and GGML MMQ.
- Model: original Abliterated Multilingual v2 trunk with the retained
  `MTP-20261207` split and embedded NextN; IQ4_NL Engram read directly from SSD.
  This is distinct from the original laptop UD-IQ3_S and the GSQ experimental split.
- Physical capacity **350,000**, trunk/draft **Q4_0**, requested expert-cache
  **c2560**, prefill chunk **T4096**. The earlier admitted rollout resolved 2,881
  expert slots with all-DEVICE KV. c2560 is the expert-cache budget; it is not T.
- Native W2, native turn reuse, adaptation every token with up to 32 swaps,
  PCIe fraction zero, direct PLE with 32,768 cached rows. The exact RDNA2 bundle,
  direct-FP16 dense MMQ operands and dense arena remain configured.
- Effective last profile selector: `99-z-context-350k.conf`, after
  `99-w2-mapped-combine.conf`. It selects the c2560/350K server JSON even though
  the ELF remains under the older c3200 deployment directory.
  Config SHA256: `afa8234b163cdec15ad016ec5e049f54a8b9032e9d604b0538fcddeeb7df4f40`.
- Rollback/throughput reference: **200K Q4_0 / c3200**, 3,606 admitted expert slots,
  the same mapped-combine ELF. Earlier Q8_0 and HC profiles are historical rollbacks.

The [350K receipt](goals/H-qwen4-decode-roofline/context-350k.md) retains the matching
**200K/c2560** control: 372 identical raw IDs, reuse and W2 counters. The c3200 arm has
different expert residency and a different trajectory. The same receipt documents
the 348,000-ID cold read and STOP/SAVE/RESTORE at frontier 348,019, beyond 262,144.
Those are earlier qualification results; cleanup compile success does not rerun them.
The configured 64K output ceiling is not evidence that a 64K answer was generated.

## Radeon 780M — live exact mapped profile

Observed on 2026-12-08: the original service remained **active and idle** during capture.
Its actual process argv/env matched the effective server JSON.

- GPU: Radeon 780M, `gfx1103`; Fedora 45, kernel `7.3.6-300.fc45.x86_64`.
- Source attested by `BUILD_RECEIPT.txt`:
  `82c46a2542fc59645e53a6bcacf89fbec625ff90`.
  Independently hashed running ELF:
  `ced92be79e4ea68a5a9e2f286dd6ad4977ef142e51807a29d406504a15b38d4c`.
- ROCm 10.2 / LLVM 24, the same LLVM revision above; Release, single gfx1103,
  `q4_lite`, MMQ and the qualified exact-Phoenix predicates.
- Original Unsloth **Qwen4-35B-A3B UD-IQ3_S** two-shard model, embedded
  `blk.40` NextN and its ranked English draft vocabulary. This is not the GSQ
  experiment described in [the later qualification](goals/2026-12-08-qwen4-gsq-rco-780m.md).
- Physical capacity **200,000**, **Q4_0**, expert-cache **c256** resolving to **287
  slots**, **T4096**, native W2 and native turn reuse. Adaptation is disabled.
- Mapped GGUF request **14,900 MiB**. The live startup log records **14,800 MiB**
  registered, all **40 layers / 10,240 role triples** admitted to direct GGUF W2,
  with owner8 gate/up. Explicit UMA/Q4 WMMA overrides are zero; GDN uses the
  qualified exact path, with `STRATA_GDN_SAVE_DELTA=1`.
- Effective drop-ins: `80-exact-profile.conf`, then `90-native-turn-cache.conf`
  (plus the system timeout drop-in). Effective JSON:
  `qwen4-780m-native-turn-cache/server.json`.
  SHA256: `204f407c8546ce74f4c34dfdc8fb0c661e5161628e8ffabd76b7c8eb3cdf5eef`.
- Preserved exact-mapped rollback: deployment `b0f0895d`,
  ELF SHA256 `222a7906d22f6468b0f7b631c36b5dccf2f2cf66a0a739945dba0a8f76c38c5b`.
  That older source label comes from its deployment directory; no separate build
  receipt was found, so it has weaker source attestation than the running ELF.

The running older ELF still accepts `--no-spec-split`. Remove that flag from
the JSON `args` and wrappers **together with** a cleanup executable update.
The live service was not edited during this campaign. The previous approximate
Phoenix preset and the inherited [community port notes](RADEON_780M_HISTORY.md)
do not describe this deployment.

## Compatibility and interpretation

The exact Phoenix build rejects enabled `STRATA_UMA_MOE_WMMA`,
`STRATA_ATTN_Q4_WMMA` and nonzero `STRATA_GDN_CHUNKED`. Ordered zero session
identity entries remain in place; the conditional native IQ1_M identity stays
conditional. Mapped expert registration and CPU/VRAM fallback have different
arithmetic and must not be pooled as a code-change performance comparison.

The later audit profiling windows are separate observations, not silent changes
to a permanent profile. This receipt supersedes earlier “current” labels while
preserving their dated measurements and provenance. W3/W4 optimization is closed;
native Qwen W2, Inkling, DSpark, LoopCD, DFlash2 and K256/V4 remain within their
existing scopes. No throughput gain is required or claimed merely for deleting
retired functionality.
