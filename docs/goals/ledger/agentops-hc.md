# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger) · [Qwen4 AgentOps baseline](agentops-prefill.md)

## Qwen4 AgentOps · HC residuals

### H-phoenix-hc-wave-owned-upmix — resident Q6 planes lose at compact HC rank

- **Verdict:** reject the tested 64×32 wave-owned mix tile on gfx1103.
- **Result:** true original attention/FFN Q6_K weights and norms, seeded
  activations, all four packed images and guards exact. FFN T2047/T4095
  **2.386→3.095 / 4.626→5.784 ms**; same sign without the FP32 store.
  Shared gate exchange and operand ownership replace part of the old cost.
- **Revisit:** keep worker residency and avoid both extra gate exchange and
  repeated A access, or show materially more exposed HC write/read traffic
  before changing residual precision. Static byte counts alone didn't win.
- **Evidence:** [HC leaf](../H-qwen4-uma-agentops-gfx1103/README.md#hc-upmix-wave-local-weights-did-not-repay-the-gate-exchange).

### H-phoenix-hc-upmix-two-cohorts — sharing weight fragments loses occupancy

- **Verdict:** reject this 256-token CTA. Not the earlier wave-owned kernel.
- **Conditions:** original L0 Q6_K attention/FFN HC weights and norm,
  seeded activations, same gfx1103 ELF, six alternating ABBA/BAAB quartets, all four
  output images or the three half-format images. Stock 128-token CTA.
- **Result:** all FP32/BF16/FP16/low-BF16 bits, tail/null output cases and
  signed zeros match. At T4095 without FP32 output, attention/FFN
  **4.252 → 4.544 / 4.340 → 4.608 ms**; with FP32 **4.639 → 5.211 /
  4.653 → 5.251 ms**. All T2047 medians also regress. LDS unchanged
  **17,408 B**, no spills; **72 → 106 VGPRs**, reported occupancy **12 → 9**.
- **Revisit:** demonstrate shared fragments without doubling live output
  accumulators, not a second run with the same storage. Production unchanged.
- **Evidence:** `agentops-k123-qual-20261210/hc-wave-cohorts-v2-result-guard/command.log`
  (`e81fe20e…`); matching `COMPLETE` and build ISA in `hc-wave-cohorts-v1-result`.

### H-phoenix-native-hc-bridge — selective BF16 moves enough bytes at T4095

- **Verdict:** positive 32K integrated screen, mixed attributed phase gain;
  hold private. No 196K screen or cutover yet.
- **Result:** **MICRO** D4 write, original Q6_K upmix, D4 write with seeded
  finite inputs, **13.250→11.822 ms** at T4095 (paired 1.422 ms),
  **6.695→5.912 ms** at T2047. Original FP32 final residual preserved as a
  format; relative L2 change 0.1523% for the short fixture. CPU RNE shadow,
  FP64 samples and both D4 canaries passed.
- **E2E:** same-ELF 32,976/+4096 gfx1103 ABBA with 38 admitted pairs and
  actual native Q8 consumers: **665.1→675.5 PP**; PP wall saved **142/47 ms**,
  TTFT **168/266 ms**, HC read+combine **−6/+59 ms**. Other phases also moved.
  +8 declined, same-policy IDs and W2 repeated, cross-policy first ID differs,
  guard `[]`. No standalone gain booked at 196K.
- **Revisit:** combine with a materially faster native package before paying
  a deep ladder solely for this bridge. Use its own numerical key and root;
  check cuts, short tools, vision and real task quality before release.
- **Evidence:** [leaf](../H-qwen4-uma-agentops-gfx1103/README.md#compact-hc-bridge-clears-the-long-panel-leaf-gate),
  [32K integrated result](../H-qwen4-uma-agentops-gfx1103/README.md#native-hc-bridge-priced-at-32k-phase-gain-not-isolated).

### H-phoenix-hc-compact-carry-recompute — compact carry pays in leaf; recompute does not

- **Verdict:** do not port the bridge deletion. Test compact carry with
  materialization separately; it changes arithmetic vs the frontier.
- **Conditions:** two HC→FFN→HC transitions, both D4+K1 consumers and
  ordered BF16 Dm combination; original Q6_K/norm weights, L16 route
  order and seeded activations, not a whole-model timing.
- **Result:** current / compact with bridge / compact recomputing bridge
  **37.288 / 34.702 / 34.842 ms** at T4095. Recompute loses every settled
  pair vs the same precision materialized arm; C bridge poison intact,
  both carries and all four D4/K1 products bitwise equal B/C.
- **Evidence:** `k3-hc-carry-recompute-v1-result{,-guard}/COMPLETE`, `104af07b…`.

### H-phoenix-native-hc-materialized-carry — closer to 700 PP, repeat still below

- **Verdict:** experimental frontier only; both deep ABBA means stay
  below 700. New arithmetic requires its own compatible snapshot policy.
- **Conditions:** gfx1103 original split GGUF, 32K primer and matched
  195880/+4096 first and repeat, same ELF and old root. H13 and GDN Z
  retirement in both arms. B keeps the bridge and compacts just 37
  inter-layer transitions, not the PLE/final boundary.
- **Result:** 692.4→696.8 PP first, 689.1→693.7 repeat. 74 writes and 37
  attention K1 reads, all 16 greedy IDs and W2 7/7 identical; mixed paired
  wall response. Mean distance to 700: 27/53 ms. Guard clean and service restored.
- **Evidence:** `k3-hc-bf16-carry-paid-v1-result{,-guard}/COMPLETE`,
  report `d0ed258c…`. Not a credit for bridge recompute.

### H-phoenix-native-hc-carry-own-root — independent arithmetic prefixes repeat below 700

- **Verdict:** same-policy fixed-tape determinism passed; full speed and
  release qualification remain open. No serving changes.
- **Result:** own H13 + BF16-carry policy keys differ from the legacy root.
  Four fresh workers, each 32K primer, 195,880/+4096 then repeat:
  **698.38 / 685.33 / 681.25 PP** by mean wall, ROCm 10.2 low-power gfx1103.
  All eight deep ID lists and W2 7/7 match. First output ID differs from
  prior fixed-root screen, not proof of quality gain or loss. The wall
  comparison to that screen is unmatched; 126/161 ms remain to 700 here.
- **Evidence:** `k3-carry-key-prime-v1-result{,-guard}/COMPLETE`,
  report `aae691f9…`; [bounds and timings](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#independent-roots-confirm-determinism-not-700-pp).

### H-phoenix-hc-channel-stripes — no deep gain from compact 32-wide stripes

- **Verdict:** reject `[c,d/32,t,32]` vs C token-major BF16 carry. Same
  D4 and K1 arithmetic, all greedy IDs and W2 match on both primers.
  `rc1-d-result/COMPLETE`, gfx1103 195880/+4096 first/repeat **689.55/688.52**
  vs **689.44/688.70**. 32K recovered to 722.19/710.20; no attribution.

### H-phoenix-hc-fragment-packing — direct FP16 fragment loads lose

- **Verdict:** reject. Materialized BF16 control vs transient 4 MiB per
  Q6_K upmix packed in WMMA fragment order and traversed token-first,
  without LDS staging. Two HC cycles on gfx1103, including pack, D4,
  K1 and ordered combine: T4095 34.65–34.74→160.65–161.08 ms, T2047
  17.19–17.30→72.44–72.90 ms. All edge checks pass. `rc1-hpack-result`.

### H-phoenix-compact-retire — ordered Dm directly into BF16 carry
- **Verdict:** positive leaf. Four parallel rows, two features per lane,
  no global `bo`, BF16 carry unlike prior FP32 G4, ordered eight-slot FMAs.
  Two cycles with both K1 consumers on gfx1103 34.61–34.66→32.95–33.05 ms
  at T4095; saves 0.73–0.81 ms at T2047. Four D4/K1 outputs and both
  carries bitwise equal at T33/2047/4095 (`rc1-hret-result/COMPLETE`).
- **Rejected alternative:** shrinking K1 LDS 17→16 KiB by XOR of 16-byte
  banks with same gates hurt every round: +0.49–0.56 ms T4095 and
  +0.21–0.26 ms T2047 (`rc1-hxor-result/COMPLETE`), same parity.
- **Worker K:** `rc1-k-result/COMPLETE`, same A3 IDs and W2 on all tapes.
  702.52/706.98 PP first/repeat, but the two shifted first visits took
  5871.7/5890.2 ms. Same-primer combine 278/277 ms vs 277/276 in J;
  the PLE join changes too. Do not attribute this to the retire kernel or
  keep it on leaf evidence alone. Original 32K primer outlier 7922.5 ms.

### H-phoenix-hc-k1-16waves — more waves per decoded panel do not pay
- **Verdict:** reject. Unlike two cohorts, 512 threads keep one set of
  accumulators each and share one LDS weight panel. Bitwise, but two
  complete compact HC cycles cost 34.65–34.83→38.82–39.14 ms at T4095
  and 17.20–17.25→19.26–19.36 at T2047. `rc1-h512-result/COMPLETE`.

### H-phoenix-hc-direct-d4 — four adjacent RMS stripes per lane
- **Verdict:** small win. Four HC rows/CTA, same reduction tree, direct
  D4 instead of LDS FP16 exchange, both consumers and ordered combine
  charged. Bitwise T33/2047/4095. T4095 two complete pairs save 0.48–0.61
  ms vs compact control; T2047 0.20–0.28. `rc1-hc4-result/COMPLETE`.

### H-phoenix-hc-upmix-k64 — smaller LDS slices cost more barriers
- **Verdict:** rejected. `rc1-h64-result/COMPLETE`, same parity and paid
  path as the four-row HC replay. One K16 per lane and four 64-wide slices
  instead of two 128-wide slices. Both cycles slower in every pair:
  +0.29–0.44 ms T4095, +0.15–0.22 ms T2047 on gfx1103.
