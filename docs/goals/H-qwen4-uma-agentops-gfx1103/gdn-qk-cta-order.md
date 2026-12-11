# GDN Q/K CTA order on Phoenix

Test: can changing only the order of the recurrence's independent CTAs lower paid append time on the Radeon
780M? The control is the H13 + fused Z retirement carrier `875782698a98…` (fixed-root receipt `5c168af3…`), not
the deployed policy. At depth 195,880 the control's 4,096-token fresh append runs a 4,095-token prefill panel.
Its measured frontier is 692.3 PP first / 690.1 PP repeat.

## What the mapping can change

The carrier calls `launch_gdn_quad2c_vopd` directly on the Z-retirement branch. The recurrence archive member
`gdn_quad2c_vopd.cu.o` is `23463f8f610a…`. Its `q4_lite` geometry has 32 value heads, **16** Q/K heads and 128
columns: there are two related value heads (`q`, `q+16`), not three. Two 64-column tiles per value head give a
64-CTA grid. Originally the four CTAs for Q/K head `q` are `2q, 2q+1, 2q+32, 2q+33`. The experiment gives each
Q/K head four consecutive CTA IDs, changing neither the state columns each logical tile owns nor the per-column
arithmetic. Consecutive IDs need not run together.

For this geometry `b = blockIdx.x` gives these exact permutations; `cb` still selects a 64-column slice. All
launch `64 × 128` threads.

| Order | `head` | `cb` |
|---|---|---|
| Control | `b / 2` | `b % 2` |
| Head-grouped | `b / 4 + 16 * ((b / 2) % 2)` | `b % 2` |
| Slice-interleaved | `b / 4 + 16 * (b % 2)` | `(b / 2) % 2` |

For T4095, the four consumers request 255.94 MiB of Q/K for 63.98 MiB of distinct values. These are counts from
the loads, **not** DDR5 counters or predicted savings. V, gates, output stores and the FP32 state are separate.
The [pinned AaronWangTT/llama.cpp
donor](https://github.com/AaronWangTT/llama.cpp/blob/7d6a820e571dd1e8978d4f648b8d02f5f52560f9/ggml/src/ggml-cuda/q35moe-gdnpf.cuh)
stages work differently. Its sync experiment widened workgroups and bounded drift *inside* each workgroup. Our
four waves already rendezvous on each four-token LDS window; another barrier there would not synchronize
neighboring CTAs.

## Isolated layer 0: a read saving is not the same as a time saving

The saved Z-v2 replay uses original split-GGUF weights and seeded FP16 activations, gate logits, history and
nonzero FP32 state. It prices QKV/conv, gates and seam, recurrence, fused Z/B2, and `ssm_out`; it does not
price the upstream producer of the gate logits. The first mapping keeps each value head's two column tiles
consecutive. The alternative interleaves the two heads at the same column slice. Both match history (98,304 B),
recurrent state (2,097,152 B), H, gates, raw Y, FP16 B2, output, padding and canaries byte-for-byte; the
retired Z workspace remains unwritten. The checked legacy result also passed the replay's FP64 spot checks.

Five quartets per order and shape, GPU events without a profiler. Positive numbers are **A minus candidate** in
ms (median of paired differences), not differences of minima. Recurrence events were taken in a separate replay
pass from whole-chain events.

| T / output LD | Head-grouped recurrence ABBA / BAAB | Head-grouped chain | Slice-interleaved recurrence | Slice-interleaved chain |
|---|---:|---:|---:|---:|
| 4095 / 4160 | .039 / .027 | .021 / .023 | .026 / .041 | .024 / .057 |
| 4095 / 4096 | .046 / .037 | .061 / .018 | .024 / .026 | .018 / .012 |
| 2047 / 4160 | .015 / −.002 | −.013 / .072 | .018 / .013 | −.033 / .046 |

At T4095/LD4160 the head-grouped ABBA arm medians were **10.608 → 10.562 ms** recurrence and **44.772 → 44.752
ms** chain. Separate ROCprofiler passes, median of the last five of eight dispatches: at T4095 the head-grouped
FETCH_SIZE fell **213.22 → 164.24 MiB** and writes stayed **65.62 → 65.61 MiB**. At T2047: **104.63 → 78.87
MiB** reads, **33.66 → 33.54 MiB** writes, L2 hit ratio **36.28 → 43.91%**. Write bytes use 32 × (all write
requests + 64 B requests); this SDK does not expose a gfx11 WRITE_SIZE metric. Both mapping variants retain 204
VGPR, 46 SGPR, 11,328 B static LDS and zero scratch in the code object (208 VGPR and 11,776 B LDS allocated in
the dispatch). This is an unchanged resource limit, not a measurement of achieved occupancy. All-zero PMC
samples on cold attach are invalid, not zero traffic. No profiler duration is used as inference timing.

A second isolated T4095 pass reproduced the read reduction (**214.40 → 162.72 MiB**), but `WAVE_DEP_WAIT` was
**60.01 → 60.11%** and `WAVE_ISSUE_WAIT` **20.65 → 20.57%**. Each dispatch issued 256 waves. These counters do
not distinguish individual dependencies. Grouped B reported zero bank-conflict cycles with nonzero indexed-LDS
activity; A's all-zero LDS denominator and B's all-zero instruction counts are unusable. At T4095 the separate
slice-interleave pass had a valid L2 hit ratio (**35.66 → 42.94%**); grouped A's all-zero hit/miss sample is
not a cache-hit measurement.

**Did the scheduler actually overlap siblings?** In separate instrumented images, lane 0 of each wave sampled
entry, three token checkpoints and exit with `wall_clock64()`. Eight launches per arm and shape, LD4160.
At T4095, median four-sibling common time as a fraction of the shortest CTA envelope went **0 → 99.83%**
(T2047: also **0 → 99.83%**). For cross-value-head pairs, median absolute last-token skew dropped from
119.16% to 0.84% of mean pair duration at T4095; grouped p90 was still 15.59%. This is temporal overlap,
not a placement trace, a Q/K load timestamp or a guarantee of lockstep. These probes are not used to time
inference. Combined with the uninstrumented price and separate fetch counters, they explain the negative
result: the remap did bring the consumers together, but their saved reads barely moved the critical path.

**Eight-wave sharing test:** pair both related heads' 64-column slices in one CTA. This halves the grid to 32
CTAs and halves the number of Q/K vector loads, sharing one staged Q/K window and the existing four-token
barrier. Same parity tests passed. Static LDS rises to 13,440 B, VGPR to 210, no scratch. At T4095/LD4160 the
recurrence **loses 0.754 / 0.776 ms**, and the chain loses 0.662 / 0.577 ms. At T2047/LD4160 recurrence loses
0.418 / 0.422 ms. Do not retain the wider CTA or add a global barrier.

## Fixed-root inference, no profiler

A is the frozen `87578269…` control; grouped B is `6b7f9f00…`. Both enable H13 and all 30 Z retirements. A
relink replaced **only** the recurrence member in `libstrata_prefill.a`. For each arm, the recurrence `.text`
in the archive and replay images agrees (A `67927e18…`, B `06fc8472…`); generated instruction changes are
confined to CTA-dependent addressing and its scheduling. No new approximation is in play. Same restored roots,
append IDs, greedy settings and W2 on both arms. All 32 output IDs at the primer and 16 at depth match, with no
first difference, and the same W2 counts and finish. The 32K primer is not a stable throughput estimate.

Mean A → B per visit (two legs of each arm). PP is 4,096 divided by mean prefill wall in seconds. Full GDN sums
projection, conv/gates, recurrence (including retired Z), and out; stream-event intervals can include gaps, and
the recurrence bucket is not the isolated recurrence kernel.

| Mapping / order | Visit | Prefill wall (ms) | PP | TTFT (ms) | TG | Full GDN (ms) |
|---|---|---:|---:|---:|---:|---:|
| grouped/ABBA | 32K primer | 7134.8 → 7020.0 | 574.1 → 583.5 | 7280.9 → 7173.3 | 37.59 → 27.93 | 1558.5 → 1682.5 |
| grouped/ABBA | 196K first | 5954.6 → 5915.8 | 687.9 → 692.4 | 6025.7 → 5985.9 | 39.28 → 39.50 | 1553.0 → 1556.5 |
| grouped/ABBA | 196K repeat | 6195.6 → 6079.5 | 661.1 → 673.7 | 6263.4 → 6151.1 | 38.58 → 38.64 | 1613.5 → 1614.5 |
| grouped/BAAB | 32K primer | 5922.4 → 5766.9 | 691.6 → 710.3 | 6097.4 → 5912.5 | 29.84 → 37.62 | 1603.5 → 1553.5 |
| grouped/BAAB | 196K first | 5945.6 → 5946.6 | 688.9 → 688.8 | 6015.0 → 6014.3 | 39.32 → 38.95 | 1567.5 → 1555.0 |
| grouped/BAAB | 196K repeat | 5989.4 → 6000.1 | 683.9 → 682.7 | 6057.1 → 6066.5 | 38.77 → 38.75 | 1572.5 → 1569.0 |
| interleaved/ABBA | 32K primer | 5782.4 → 5748.1 | 708.4 → 712.6 | 6049.8 → 5932.7 | 30.09 → 25.03 | 1573.5 → 1561.0 |
| interleaved/ABBA | 196K first | 6007.6 → 5918.6 | 681.8 → 692.1 | 6074.6 → 5986.7 | 39.28 → 39.37 | 1560.0 → 1559.0 |
| interleaved/ABBA | 196K repeat | 5959.6 → 5980.0 | 687.3 → 684.9 | 6029.0 → 6046.5 | 38.83 → 38.79 | 1566.0 → 1595.5 |

At the first deep append in grouped ABBA, prefill wall differences in the two pairs were +86.6 and −9.0 ms
(A−B). Full GDN was **4 and 3 ms slower** in those same pairs; `combine` and `ple`, which the mapping did not
modify, accounted for 39 ms of the mean difference. With arm order reversed to BAAB on the same ELFs, grouped B was
**1.0 ms slower first, 10.7 ms slower repeat** on mean prefill wall. Slice-interleaving did not rescue the
result: both first-visit pairs had lower wall, but neither repeat pair did. Its +89 ms mean first-visit wall
saving coincided with only 1 ms less in full GDN. Do not select either mapping from a best request or from an
average dominated by timing differences in unchanged-code buckets.

**Decision:** cache reuse improved, but grouped scheduling has not delivered reproducible end-to-end savings on
this frontier. The unchanged arithmetic, staging and VOPD loop still take almost the same time with about 49
MiB less fetched per call. This excludes a simple “Q/K never hit cache” explanation; it does not identify a
single exclusive VALU or LDS stall. Keep `87578269…` as the experimental reference, with no production switch
or release qualification. Revisit if the recurrence body, parallelism or balance of memory traffic changes, not
for another permutation of the same four tiles.

## Receipts

On `phoenix-nxm`, under `~/.cache/opencode-tmp/opencode/polystrata-runs/agentops-k123-qual-20261210/`. The
private source generators, built images, timing logs and CSVs remain with the runs. All reported inference and
leaf series used the shared GPU locks and `run_guarded.py`; check `COMPLETE` and the sibling guard's
`stop-reasons.json` (`[]`).

| Receipt | Path / SHA-256 prefix |
|---|---|
| Grouped exact + price | `k3-gdn-qk-order-integrated-p0/leaf/timing-20261211T185054Z`, command `8d5d58de…` |
| Grouped counters | `k3-gdn-qk-order-integrated-p0/leaf/counters-20261211T185120Z` |
| Issue/wait diagnostic | `k3-gdn-qk-order-integrated-p0/issue/counters-20261211T190030Z` |
| Interleaved price / counters | `k3-gdn-qk-order-integrated-p0/interleave/{timing-20261211T185415Z,counters-20261211T185453Z}` |
| CTA drift diagnostic | `k3-gdn-qk-order-integrated-p0/drift/drift-20261211T190955Z.6bx2mKWa/summary.txt` |
| Eight-wave exact + price | `k3-gdn-qk-order-integrated-p0/paired8/timing-20261211T185434Z`, command `d38a756b…` |
| Grouped ABBA / BAAB | `k3-gdn-qk-order-integrated-p0{,-baab}-result/report.json`, `f2d1c9bb…` / `c4278b0b…` |
| Interleaved ABBA | `k3-gdn-qk-order-integrated-p0-slice-result/report.json`, `34670287…` |
