# Goal: RDNA3 Native Prefill Acceleration

- Status: active
- Source: [user request](rdna3-native-prefill/request.md), Phoenix `rdna3-prefill-next/REPORT.md`
- Last updated: 2026-12-02

## Frozen contract

| Outcome | Acceptance and primary evidence | Status |
|---|---|---|
| R1 — Accelerate Inkling prefill on Phoenix | Guarded same-model gfx1103 A/B versus the original production ELF at fresh 4K, 8K and long context, including a real append after restore. Record prefill, TTFT, decode and memory; 400+ tok/s is an exploration target, not a pass threshold. | In progress |
| R2 — Qualify each win before shipping | Compare greedy output IDs at the same settings; investigate the first difference if any. Preserve the production arithmetic and W1 policy unless separately qualified. Reprofile the new baseline after substantive changes. | Pending |
| R3 — Deliver a verified rollout | Review with `general`, commit and push qualified changes incrementally to `origin/main`, build the final gfx1103 release, deploy the winning config, confirm the running `/proc/$pid/exe` SHA and run HTTP inference. Preserve rollback. | Pending |
| R4 — Keep reproducible research | Record decisions and unsuccessful controls here, update the Hypothesis Ledger, retain commands, prompts, source, model identity, traces and raw checks on the host. Report cumulative gain versus the original baseline and the resulting bottleneck. | In progress |

## Boundaries

Inkling target prefill (`src/poly/`), its HIP/Phoenix kernels, scheduling and storage; not Qwen, model replacement or a new drafting policy. Keep default behavior for unqualified paths. Use the existing recovery-aware guard, unique Btrfs artifact dirs and reflinks for independent SAVE inputs. Production may be temporarily stopped for experiments. At most two `general` agents at once; focus each on the current bottleneck. No need to pursue all five starting hypotheses.

## Current checkpoint

Original binary: release `4bdda283484c`, SHA256 `8752a2cd808e3a9243faa6bb561cf9bf79da49a584762d632033d3746e58e25a`. Fresh controls and IQ4_NL ABBA are complete. Do not integrate the IQ4_NL pilot: it reduced summed leaf time without a repeatable prompt win. The separate restored-prefix profile exposed a larger lever. Test exact chunk-major H2 scheduling; if it does not pay, measure WMMA on bias-free global key tiles with the existing H2 relative/causal tail. Qualify attention and model IDs separately.

## Checkpoint history

- `baseline-02/`, installed ELF, Ryzen 7 7840HS/Radeon 780M, TheRock 7.13, production GSQ-RCO-IQ3_S, Q8_0 KV, reserve 3072 MiB, batch 2048, W1, 2670 resident + 402 UMA experts: 4K **272.4 prefill / 17.09 decode tok/s / 15.038 s first token**; 8K **259.8 / 17.95 / 31.532 s**. Traced 4K 263.2 tok/s, 8.422 s summed MMQ (IQ4_NL 1.834 s), flash 1.506 s, SGEMM 0.989 s, quantizer 0.566 s. `baseline-01` yielded a valid 4K control but the driver stopped at the old guard log filename; fixed for `baseline-02`.
- `restore-baseline-01/`: reflink of previously validated `rdna3-exact-engine/whole2/long/prefix.sve`, same 63,488-token prefix, 2,048 actually read, fixed 67,584 context capacity with `--kv-whole`. Control **147.75 prefill / 14.91 decode tok/s / 13.887 s TTFT** (11,890,148 KiB peak RSS; 2311 resident + 761 UMA). Traced span 14.674 s: eight full-context H2 visits 6.908 s, 40 SWA H2 visits 0.613 s, MMQ 4.197 s. Long-context priority is different from fresh 4K.
- `iq4-leaf-01/`, `iq4-leaf-02/`: stock already uses two signed i8 WMMA K16 calls per K32. Keep weight-scale multiply followed by activation-scale FMA in increasing K, and feed the same D4 bytes. CPU-seeded activations, actual `blk.2.ffn_down_exps.weight` bytes, eight captured routing distributions, nonidentity scatter. All tested outputs bitwise equal. K64 shared `I64×J64` staged captures 39/65: **4.090→1.556 / 4.831→2.126 ms**. `J32` halves the tiny cached launches; the dominant mid-size cached groups are flat, and K128 LDS and 48-byte extra weight copies do not pay. This is not yet a production gain or a mapped-UMA leaf benchmark.
- `iq4-engine-01/`, `iq4-ab-01/`: isolated relink, not a clean release build. `PILOT_IQ4=1` kept the weight bytes and quantizer, compacted the routed tiles for small-cached and staged down calls. ABBA 4K **273.3 / 271.8 / 271.2 / 268.7** (means 271.0 → 271.5); 8K **257.9 / 257.9 / 258.2 / 257.0** (257.45 → 258.05). 32 greedy IDs matched at both lengths, decode and peak RSS were within spread, and all legs had equal placement. Do not count as a production gain. Compared to `baseline-02`, traced IQ4_NL was **1.834 → 1.742 s** including 180 replacement kernels and their maps: the narrow calls saved ~85 ms, staged only ~17 ms, the larger untouched cached products still took ~1.42 s. Map construction was 1.4 ms total. `general` confirmed the cached absolute/staged-relative coordinate mapping and identified a restore-driver flag issue; use separate variables for live and candidate settings and require a trace witness. Neither pilot nor build is shipped.

## R&D handoff

- Phoenix artifact root: `~/.cache/opencode-tmp/opencode/polystrata-runs/`; read `rdna3-prefill-next/REPORT.md`, `profile-summary.txt`, `final-results.txt`, `hist4.guard/stderr`, `dense/` and `patches/` before repeating work. Implementation experiments go in `rdna3-native-prefill/`.
- Original trace: 8.354 s summed MMQ GPU time, H2 1.494 s, Q8 activation quantization ~0.569 s, SGEMM 0.979 s on a 4K prompt. These are not disjoint wall times. Installed 8K controls: 260.1 and 256.9 tok/s. Largest remaining MMQ type in the dense candidate was IQ4_NL (1.772 s at 4K), then IQ3_XXS (1.169 s).
- Compaction removed >80% of MMQ workgroups but saved only 0.135 s of summed MMQ at 4K; scatter cut about 0.146 s of quantization. Treat as infrastructure, not a major E2E win. Native FP16 dense plus compact/scatter was +3.26% at 8K but first differed at greedy token 5. Per-expert FP16 launches and the first target WMMA flash design lost E2E. Scratch alias saved 397 MiB and added 135 resident experts, with no established speed gain.
- Plan after the current checkpoint: if useful matrix compute improves, test the full target, holding placement fixed for arithmetic checks and measuring live placement separately. If not, measure the limiting feed/scale work before switching to exact activation reuse, dense arithmetic, restored global attention, or a new hypothesis. Run the final cumulative screen, review, build and deployment only from qualified settings.
