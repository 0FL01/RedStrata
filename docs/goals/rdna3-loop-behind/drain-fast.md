# Reuse fold-2 early visits during canonical drain

Private `replay-worker` experiment, `LB_FOLD=2 LB_DRAIN_FAST=1`. At the entry
to visit 18 of every folded W1 row, retain `r_`, `prelude_`, `depth_[0]` and
`depth_[2]` on the device. At the end of generation, save only the early
visits' convolution tail, restore the original full-depth prompt boundary,
and read the known suffix in the eager drain's ordinary batches, starting
each batch at visit 18. The native restart publishes the captured pass-1
banks; all of passes 2/3 and the coda run during this replay. After the last
chunk restore the early W1 convolution tail. `depth_[1]` is overwritten by
the first block of pass 2 before it becomes live again.

The fast leg requires single-sequence frozen dense Q8 W1, `--kv-whole`, no
draft/lookup/images, a bound of at most 512 fed suffix rows and an absolute
tip no greater than the SWA ring length. If the **requested** cap could exceed
either bound, keep the existing eager full replay and emit `DRAIN_FAST
fallback`. A request that ends on its first pick allocates nothing. There is
no asynchronous state across requests. A failed drain inherits `replay`'s
fatal worker exit and must not yield a successful cache receipt.

At these bounds, neither packed nor per-plane checkpoint restore can
overwrite the early SWA suffix: both copy only absolute positions before
the rewind boundary, and the two intervals occupy disjoint physical slots.
Dense global KV is not part of that rewind. The already-written W1 suffix
therefore retains **both early SWA and early global K/V** exactly. Late rows
are replaced, including visits 18–23 which folded generation never wrote.
No folded or partially replayed row is added to `Conversations`; only after
the last chunk and a stream fence is the complete suffix appended and an
optional hot delta captured. Suffix excludes the last shown ID (EOS, length
or STOP), as in the original eager drain.

This is a full-visits committed state with **W1-early / batched-late
arithmetic**. It is not expected to match eagerly replaying early layers in
batches if their kernels round differently. Do not mix session files between
arms or describe this experiment as stock byte parity. Each eligible turn
costs 36 KiB of D2D activation copies per fed row in each direction and a
1.37 MiB early conv copy in each direction per request. GPU storage peaks at ~19.37 MiB for a
512-row cap, beyond the existing prompt checkpoint. No host activation tape.

## Integration

Load the helpers via `runpy.run_path(str(here / 'drain-fast.py'))`. In the
private build driver's **replay mode only**, pass the generated Inkling
source through `inkling_overlay(text)` after the fold overlay, and the
generated eager replay `main.cpp` through `replay_overlay(text)` before
writing/compiling each TU. The helper also takes `INKLING_WITH_FOLD.cu
EAGER_MAIN.cpp NEW_DIR` as a standalone source transformer. It checks all
anchors and keeps original inputs unchanged. It relies on the eager replay
guards, withholding `kept.read` during folded generation, and fatal errors.

Run the optimized ELF with the same warm cache settings as the eager
control, with `LB_FOLD=2` and `LB_DRAIN_FAST=0` or `1`. Optionally add an
unmodified depth-3 W1 baseline as a third arm. Use the existing guarded
runner, retain the same full native prefill and startup placement, and use
private workers and artifacts only. `DRAIN_FAST` records buffer bytes and
rewind-through-fence time; `DRAIN` also includes publication. The per-row
capture work is charged to `DONE` decode time, not `DRAIN_FAST`.

## Hardware gate for interpreting a run

1. Compare two first-turn cold arms from fresh processes: same prompt IDs,
   placement, greedy output IDs, and terminal reason. Exercise empty suffix,
   a suffix split across batches, and an over-cap/wrap fallback. Compare hot
   snapshots only after the drain returns. Forced same-input W1 can witness
   visits 0–17's conv and chronological SWA/global KV bytes; compare only
   matching early-visit byte ranges. Inspection of pre-drain full state is
   invalid because the visits have different committed frontiers.
2. Warm: compare same-conversation continuation, a prompt edit before the
   old boundary, and an unrelated turn followed by parked return. Use
   `RESUME`/`DONE` to account for reuse and fresh reads. If testing opt-in
   private SAVE/RESTORE, compare the arm against its own uninterrupted
   continuation, with separate files. Compare next-token IDs and grades
   across policies explicitly instead of assuming parity from the save
   layout. The first quality split may appear only on a later warm turn.
3. Use the same seven graded fixtures and limits as the eager comparison.
   Include first-token time, `DONE` wall, complete multi-turn task time,
   ordered tool calls, grades and caps. Record which requests actually
   took the fast path. Faster drain alone is insufficient if W1 capture,
   warm latency, or later grades give back the gain.

Host check: compile and run `drain-fast-test.cpp` with `c++ -std=c++20`.
It models device copies and checks cap/wrap fallback, no-fed rows, split
replay, publication rejection before the common frontier, preservation of
late conv, and reset. It does not validate device-stream execution.
