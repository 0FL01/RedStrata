# Hypothesis Ledger

[All topics](../ledger.md) · [Reading guide](../ledger.md#reading-the-ledger) · [Qwen4 AgentOps baseline](agentops-prefill.md)

## Qwen4 AgentOps · PLE and Engram

### H-phoenix-native-ple-first-join — the combine interval includes a host gather wait

- **Verdict:** native near-cap critical-path lead; more blocking threads
  improve both pairs but miss the frozen first-panel gate. No default change.
- **Trace:** same own-key restore and tape twice in fresh skew gfx1103 worker,
  195,880/+4096. L0 FFN-write to L1 PLE dispatch gap **409.543→78.908 ms**;
  combine interval **685→355 ms**, whole-GEN GPU interval union only
  **24.76 ms** apart. Source joins the PLE future at L1. The trace is not a
  PP price or attribution to disk service alone.
- **E2E:** untraced 16/32/32/16 `O_DIRECT` submitters, two requests per
  process. First prefill wall savings **122.5/155.7 ms**, repeat
  **58.9/41.4 ms**; 150 ms required in both first pairs. All IDs, W2,
  finish, admitted panel and original bounded Q8_0 representation match;
  guard `[]`, production active. Same-tape repeat is not a new tool result.
- **CPU screen:** bounded Linux AIO with 256 outstanding requests works
  on the original file but loses **238–277 ms first**, **78–81 ms repeat**
  to 16 blocking threads in the same actual 4,095-row gather; matched raw
  and decoded hashes and 45,380 reads in each first panel. Not GPU wall.
- **Revisit:** only with a dataflow that cuts genuinely required IO or
  overlaps the first gather; don't repeat queue-width sweeps or integrate
  this AIO schedule on facility support alone.
- **Evidence:** [dispatch gap and paired screening](../H-qwen4-uma-agentops-gfx1103/README.md#the-first-near-cap-append-waits-for-the-engram-gather).

### H-phoenix-ple-cache-working-set — same-tape deep visits benefit from retaining raw rows

- **Verdict:** conditional paid win. 32,768→262,144 Q8_0 raw rows, +37.2 MiB
  payload capacity plus metadata. Same ELF, own H13/carry roots, fresh
  workers, same 32K primer and shared append tape. Not cold holdout evidence.
- **Result:** **696.10→700.80 / 692.73→698.76 PP** at 195,880/+4096 first
  and repeat. Both deep pairs win, one 32K B primer combine outlier. Same
  IDs/W2/finish and clean guard. Repeat short by 10.4 ms; no cutover.
- **Evidence:** `k3-carry-key-cache-v1-result/COMPLETE`, report `dd17a7d2…`.

### H-phoenix-ple-unique-projection — reuse key/value rows, not query or history
- **Verdict:** accepted for the experimental same-tape frontier. Both
  counterbalanced deep quartets exceed 700 PP on each visit by mean wall;
  the tight repeat margin and one slow worker per visit remain visible.
- **Conditions:** native gfx1103 experimental header/H13/carry stack, own
  roots, 262,144 cached raw rows, shared-tape 32K primer. In each subbatch
  deduplicate exact trigram inputs to the PLE key/value GEMM; charge the map,
  compaction and indirect postops. Keep token-specific query, residual,
  gating and convolution.
- **Result:** 4,095 bulk rows → 3,288 unique at depth; full PLE R/history
  witness byte-identical. ABBA 695.56→700.40 PP first, 699.45→700.55 repeat;
  BAAB 698.97→707.23 first, 697.26→701.34 repeat. Pooled B **703.80 / 700.94**,
  primer **717.63→718.10**. All token IDs, W2 and guard checks pass. Same-tape
  results only; neither a cold-append result nor proof of H13's certificate.
- **Evidence:** `k3-ple-unique-v1{,-baab}-result{,-guard}/COMPLETE`, reports
  `c1f517cb…` and `d2ca3649…`; [frontier](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#deduplicate-engram-keyvalue-projection-work-not-the-residual).

### H-phoenix-ple-compact-postops — gated-image removal failed the exactness gate
- **Verdict:** no integration; no timing verdict. Both fused gated RMS and
  four-token dilated convolution retirement were enabled in the same arm.
- **Result:** large deep 4,095-row subbatch on own-policy roots uses 3,288
  representatives in both arms. Full PLE R/history digest `a384dafb…`
  differs from candidate `1299f921…`; driver stops before paired pricing.
- **Revisit:** isolate RMS and rolling convolution with independently checked
  output intermediates and the original contraction and reduction order.
  Do not lower exactness to keep this change in the same policy.
- **Evidence:** `k3-ple-compact-postops-v1-result/witness.json`.
- **Retry:** explicit loop-carried RMS FMA changes candidate digest to
  `695bb57e…`, still not reference. `k3-ple-compact-postops-v2-result/witness.json`.

### H-phoenix-ple-primer-overlap — warm PP depends on primer content
- **Verdict:** conditional. Shift just the primer by 4096 tokens; 999 shared
  trigrams. Same ELF, own roots and deep request, ABBA **704.92→684.86**
  first, **701.00→699.95** repeat. First combine including join +129–141 ms;
  routed matrix flat. Exact deep IDs/W2. Do not extrapolate same-tape 700.
- **Evidence:** `k3-ple-warmth-holdout-v1-result/COMPLETE`, `e394beda…`.

### H-phoenix-ple-bulk-direct — blocking sharded reads lose on misses
- **Verdict:** rejected. Shifted primer, 32 direct readers bypass job
  submission/collect and publish rows to the same cache. 29,152 read jobs,
  446–454 ms read. GU-only worker ABBA 679.92→650.13 first and
  703.27→701.49 repeat. Same IDs/W2. Do not retry merely changing queue
  management; test a change to the critical dependency or bytes instead.
- **Evidence:** `k3-ple-bulk-v1-result/COMPLETE`, `78b8f6e5…`.

### H-phoenix-ple-first-slice — partial overlap on shifted content
- **Verdict:** partial. Two-role worker, shifted primer ABBA. Gather tail
  while processing 2,304 tokens. 683.20→691.61 first, 699.19→699.93 repeat.
  First join bucket −137–145 ms, PLE +71–73 ms; both first walls improve,
  repeat mixed and primer regresses. Full residual/history SHA, IDs, W2
  match. Do not equate join savings with wall or claim 700 on new content.
- **Evidence:** `k3-ple-first-slice-v1-result/COMPLETE`, `fe60b56d…`;
  [two-role and holdout results](../H-qwen4-uma-agentops-gfx1103/strategic-reset.md#shifted-primer-check-of-the-two-role-stack).

### H-phoenix-ple-registered-rings — positive CPU screen, limited leverage
- **Verdict:** partial. Replay of 65,520 requests on the original Btrfs Q8
  file, 45,380 reads, 262144 cached rows, bracketed by 32 pread workers.
  Four independent io_uring rings, each 32 fixed-buffer reads deep, took
  366/349 ms vs 401/404 ms to decoded output. Eight: 361/364; sixteen:
  355/359 ms. Same raw and decoded hashes. `rc1-uring-result/COMPLETE`
  on phoenix-nxm. This does not price the shifted 29K misses in the worker.
- **Selector issue:** `rc1-u2-result/isa.json` unrolling two scale groups
  at once on four-wave LDS incurred 48 B scratch, 160 VGPR; no GPU timing.
- Keeping four K groups live and iterating by head instead also spilled
  (724 B, `rc1-head4-result/isa.json`). Retain the single-scale scan.

### H-phoenix-ple-striped-direct — interleave sorted SSD runs
- **Verdict:** positive CPU screen, not proof of wall. Phoenix NXM-1TB,
  Q8 Engram T4095 first gather, 45,380 reads, 32 threads, 262144 row cache.
  `rc1-stripe-result/COMPLETE` ordered 402.9/382.0 ms to decoded vs 32
  sorted bands interleaved 330.8/371.8; 4 bands 363.2/378.7; 256 bands
  338.9/443.2. Removing sort entirely costs 493.5/512.0 ms, even 2/4/8
  registered rings take 452.7–457.6 (`rc1-unsort-result/COMPLETE`). Same
  raw and decoded hashes, repeats and boundary checks.
- **Worker P** `rc1-p-result/COMPLETE`, ELF `a8c21ffe…`, O plus interleaving
  for batches above 4096 unique aligned offsets. A3 roots, phase timing on,
  identical IDs and W2. Deep 722.37/726.61 PP. Shifted first 5720.8/5749.1
  ms with 123.27/123.29 MB of reads and 148/148 ms PLE vs N's 188/189 ms.
  Different builds and time of run: not a paired attribution of wall speed.
