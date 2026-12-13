# Phoenix AgentOps: single-stream 50–60 TG/s

**Sampled W2 deployed; 50–60 TG/s not reached**, 2026-12-13. [Operator request](request.md). Continue the
[W4 cost study](../H-qwen4-uma-decode-accel-gfx1103/README.md#w4-projection-and-gateup-replay-2026-12-12)
on the live **original** UD-IQ3_S, not Swift. Protect the [clean Q rollback](../2026-12-12-inference-cleanup.md#production-receipt).

[Qualification](#integrated-qualification-deployed-elf-vs-two-independent-tables):
38.980 → 40.034 physical TG/s at 197K, same 1639 IDs and grades.
[Final service check](#last-live-check) and [rollback](#production-receipt-27011d0e).
The [wider schedule](#reverse-order-and-holdout) saved time but raised
p90 delivery gaps. It is not in the service or the release binary.

## Initial plan

1. Verify worker ELF, service, flags and mapped roles. Recreate 34K/197K prefixes;
   measure IDs divided by decode wall, delivery gaps, acceptance, window costs and KFD.
   Re-profile long sampled W2. Keep trace, warm replay and HTTP wall separate.
2. Port the width-neutral lab harness and one-read Q5 and owner GU to current Q.
   Price W3 and W4 **including** reseal on real IDs. An oracle prices a verifier,
   never a production throughput result. Check per-layer owner counts and residual costs.
3. Test causal draft survival separately, including parallel masked proposals from
   intermediate states. Re-evaluate the earlier DFlash2 estimate if the verifier gets cheaper.
   Contrast bandwidth cuts for W2; don't repeat Q24, self-chain or Q3 top-20 as-is.
4. Re-profile and integrate only a paid winner. Require matched greedy and seeded runs,
   graded tasks, tools, isolation, retry, fallback, live state, prefill, memory and guards;
   verify the live worker and timed requests after any rollout. Keep losses out of dispatch.

## Receipts

[Private lab reproduction](reproduce.md).

On `phoenix-nxm` under `~/.cache/opencode-tmp/opencode/polystrata-runs/`:
`phoenix-agdecode-1213/handoff` (prior evidence), `phoenix-wide-1213` (this goal).
Use both GPU locks and `run_guarded.py`. `db6c79e0` and deployed `dbca6062`
have identical `src`, `include` and `CMakeLists.txt`. Release HIP `q4_lite`,
ROCm 10.2, Ryzen 7 7840HS, 780M gfx1103 low-power, Q8 Engram and physical 200K Q4_0.

### Controls and instrumentation

`first` confirmed loopback, config, model, 40 direct layers and executable SHA-256
`ae552df422fadeafaced6f60613cbe3da4596a5d74a224597ee9eccb0fd6dd48` before and
after. New SAVE frontiers at 34,199, 33,971 and 197,025. The first run (`A`)
overlapped a build. Don't use it as the isolated control: median graphics clock
1,968–1,994 MHz vs 2,433–2,447 in the prior `ctrl2`. 34K greedy/sample 41.49/37.91,
197K 38.74/35.07 TG/s. The trace's 16 sampled W2 windows at 197K include 9.41 ms
Q5, 5.07 ms head and 1.73 ms QSA scan/collect per window. Dispatch durations
can overlap. The original 34K trace was re-read from SQLite: 13 sampled W2,
8.82, 4.88 and 0.30 ms respectively. Don't attribute the difference solely to length.

Private port of `agentops-gfx1103/p2bc-simplified-trace-oracle.patch` to Q. The
first W4 trial (`curve`) exited before generation: newer mixed prefill admission
requires `--spec 2`. Guard stopped on the nonzero exit, health probe passed,
worker restored. The lab-only extension allows widths 2–4 without changing
prefill math, keeps `--mtp-max-t 2`, uses a four-row physical stride for the
fold ring, applies only the ordered kept rows and passes actual T to the GDN
recurrence. Production restrictions unchanged. The oracle replaces guesses,
not model evaluation: it still pays for native D1, target sampling and sequential
NextN append/seal of the kept rows. Do not count oracle output as real generation.

### Integrated width curve

`curve2`, no concurrent build, zero guard stops. Rebuilt baseline SHA-256
matches the deployed ELF. `B`: one fresh prompt token after RESTORE, then GEN,
16+16 ID warmup, untrimmed total generated IDs divided by summed decode time;
p90 is nearest rank over consecutive observed ID gaps, not TTFT. Two 34K
prompts, greedy seed 42, sampling T=.7/p=.95/k=20 seeds 42 and 1337. Long B
uses seed 1733771205 for sampling. All experts mapped on all 40 layers.

|prefix/mode|IDs|TG/s|accepted/offered|IDs/window|ms/window|p90 ms|median MHz/°C|
|---|---:|---:|---:|---:|---:|---:|---:|
|34K greedy|256|42.41|124/130|1.939|45.73|43.36|2488/51|
|34K sample|512|40.66|233/274|1.835|45.14|45.85|2469/53|
|197K greedy|96|41.90|45/49|1.882|44.93|45.35|2478/54|
|197K sample|128|38.06|56/70|1.778|46.72|47.09|2465/54|

Keep both KFD reports (1 + 7 suspensions, 0.32 s total) in the result. The traced W2 GU
sum of 12.39 ms/window includes a single 61.16 ms dispatch in 640, not a
stable increase to 12 ms. RSS medians 16185–16195 MiB from 250 ms samples.

`wide` (`bc549429…`) private HIP binary: 13 warm IDs then 128 sampled IDs
from each matched tape, pricing the verifier with perfect guesses. Table uses
mean SPEC wall milliseconds for T≥3 in the timed request (42 W3; 31 W4 plus
one W3 tail); excludes initial W1. Includes D1 and reseal. Same binary,
`WIDE_OFF=1` disables both one-read Q5 and 1–4-owner direct GU, not folding.

|prefix|width|fallback|one-read|D1 in one-read|p90 ID gap one-read|
|---|---|---:|---:|---:|---:|
|34K|3|59.76|53.13|2.02|53.80|
|34K|4|72.11|59.82|2.06|59.82|
|197K|3|—|59.58|2.17|60.23|
|197K|4|—|67.74|2.19|67.71|

All six runs matched all 128 target IDs; this checks the accepted path, not
rejections. `wt4` rocprofv3: 14 long W4 graph executions; GU 13.58, Q5 9.53,
QSA scores + selection 9.19 + 1.08, down 4.48 + 3.26, head 4.96, folded GDN
2.29 ms/graph. The W1/W2 exact Q8 QSA path declines >2 queries. Next: split
that work into ordered pairs and reuse the short-K HC projection across rows;
then price real proposals against the resulting verifier, not the old fallback.

`split3`: run Q8 selection for rows 0:2 then 2:T on the same stream,
reuse scratch, offset outputs and steps, and use compact K=256 Q6 up for
T=3/4. **197K W4 67.74 → 63.00 ms, W3 59.58 → 55.88 ms** (2378 and
2427 MHz); p90 62.92 and 56.61 ms. 34K W4 58.60 ms (p90 58.67); 24 KFD
suspensions reported and a 2313.6 ms 13-ID warmup. No mismatch in any of
the three 128-ID tapes. `spt` 14 graph calls now show two QSA passes per
layer (3.06 scan + 0.79 refine + 0.54 rescore + 0.29 sample prep ms).
Concurrent compilation during part of the trace; don't use trace duration
for the A/B. 50 TG/s at 63 ms needs 3.15 IDs per window **before** any
extra proposal cost. 60 needs 3.78.

### Paid-prefix study

The tap arm is for data, not timing. Copy actual route IDs **before** the
role plan, including rejected rows; only retain committed HC inputs for
prediction. `taps1` wrote the greedy tape then stopped on a result-directory
collision with a script. Worker restored. `taps2` used `tapsm` instead.
Greedy 236 actual W2 windows averaged 9.644 singleton + 3.178 shared experts
per layer, sampled 272 averaged 9.604 + 3.198. `tap4`: 34 long sampled W4
windows (including warmup), 13.452/4.678/1.679/1.039 experts with 1/2/3/4
owners, **20.848 distinct of 32 assignments**. Rebatching just committed
sampled IDs into W4 gives 20.18 and 21.53 at 34K and 197K. Not disjoint,
but two-thirds of W4 groups still serve one row only.

CPU replay on the same laptop: [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8),
BF16 file SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.
FP32 forward, Q6_K head expanded to FP16, 248320 rows, top-16 then learned
rank-256 predecessor selector. Use attention HC mixed reads entering layers
20/24/28/32/36, raw embeddings, mask 248077. At anchor i only rows [0,i)
(up to 256 committed rows), current embedding and generated guesses are
visible. First 32 positions for history, **no prompt KV**. Start each next
window at the first unconsumed row. Ratios are conditional on reaching that
depth with an observable next ID, not independent slot accuracy. Sampled
tapes measure match against seeded output, no distributional correction.

|tape|scored|D1|D2 given D1|D3 given D1+D2|W4 IDs/round|W8 IDs/round|
|---|---:|---:|---:|---:|---:|---:|
|34K greedy|224|68/90|41/68|25/40|2.489|2.800|
|197K greedy|162|41/70|28/40|23/28|2.314|2.746|
|34K sampled|224|63/95|41/63|25/41|2.358|2.575|
|197K sampled|209|56/77|41/55|35/41|2.714|3.483|

Weak D1 limits replacement; long sampled continuation has real depth.
Test conditioning the selector on the native D1, and charge all the work
including rejected proposals. These are replay ratios, **not** TG/s.

### Queue suspension during instrumentation

`rec1` **failed**, not a timing or quality result. In a separate D1 capture,
W2 position 197105 stopped making progress. Engine diagnostic: open KFD
suspension 126.579 s, 23 evictions (16 USERPTR), 178 restore retries,
227 MiB worker swap despite 17581 MiB available. The process watchdog fired;
GPU wait release did not finish in 5 s. Guard reported only command exit 1,
no kernel reset event. Process exited, previous server restored and identity
checked. This overlapped CPU draft packing (526891504 and 1573079921 byte
files) and later a build, so pressure is a confounder, not proven causation.
Serialize **all** heavy preparation outside the lease from now on; require
fresh HIP check. No change to release placement, timeout or guard.

### Weight traffic model

`payload.py` walks the original shard offsets (including alignment), counts
`blk.0..39` dense weights and sampled output once plus each selected expert
once per window. It does **not** count cache misses, PLE, activations, KV,
state, proposal weights or extra passes. The device may use other layouts.
On the 197K sampled committed tape this gives 2708 MB W2 vs 3219 MB W4;
34K 2688 vs 3134 MB. W4 at 197K includes 830 MB GU and 471 MB routed down.
Not a hardware speed limit: at a hypothetical 88 GB/s these bytes take
30.77/36.58 ms. For scale, Q5 GDN alone is 692 MB / 8.82 ms = 78.5 GB/s
and sampled head 417 MB / 4.88 ms = 85.5 GB/s in the earlier short trace.
Even raising those two to 92 GB/s would cut only about 1.64 ms if serialized.
This motivates changing bytes and model calls, not retuning the same dot.

### HIP proposal price

`df1` after the failed capture: guard passed the HIP probe (65536 results),
no stop. Single-stream HIP DP4A Q8 weight groups of 32 with FP16 scales,
A8/FP32 scales, FP32 reductions, compact static 40525-ID head (deployed
English list plus specials), dynamic convolutions, causal attention and
top-16 selector. Only committed taps pay for history projection. Synchronous
ID delivery, all-anchor sweep then one paid warmup and three paid repetitions;
all paid guesses identical to the sweep. The first 32 history rows, loading,
capturing target features and target execution aren't charged here.

|tape|width|IDs/round|draft ms|new KV ms|combined p90 ms|
|---|---:|---:|---:|---:|---:|
|34K greedy|4|2.462|5.090|0.354|5.539|
|197K greedy|4|2.189|5.032|0.350|5.443|
|34K sampled|4|2.309|5.085|0.352|5.546|
|197K sampled|4|2.679|5.068|0.356|5.535|
|197K sampled|6|3.167|7.207|0.414|7.895|
|197K sampled|8|3.371|8.172|0.414|8.898|

34K greedy W4, same shortlist: FP32 HIP matches all 672 NumPy proposals,
relative L2 1.15e-6. Q8 HIP matches 666/672 of the Q8 NumPy approximation,
first difference anchor 115, slot 2 (421 vs 46142); hidden relative L2 0.00881.
These are **draft** IDs, not generated IDs. The replay alone does not justify
any production change. At the long sampled yield of 3.371 even W8 needs
≤58.83 ms for everything besides draft and new KV to reach 50 TG/s.

### Integrated causal draft

`live1`, two isolated workers in order `b256` then `flive`, one 48-ID
sampled warmup each. `live.patch` and `live.so`: W2 until at least 32 generated
IDs, then the actual NextN D1 forces the selector predecessor for masked D2,
D2 conditions D3. Five HC features per **committed** row go to the draft KV,
including after rejection. A new GEN restarts the draft history; no prefill
features or precomputed guesses. The lab adapter only attempts this for
requests capped at 1024 generated IDs, with one active sequence. It is not a
persistent draft-state implementation.

|tape|generated|control → hybrid TG/s|p90 ms|D1,D2,D3 hits after warm prefix|IDs/round|round ms|
|---|---:|---|---|---|---:|---:|
|34K greedy|256|43.69 → 41.86|43.19 → 64.27|72/84, 44/72, 23/43|2.655|63.64|
|197K greedy|194|42.78 → 41.69|44.86 → 68.38|51/57, 30/51, 24/30|2.842|67.82|
|34K sampled|256|38.95 → 37.97|45.80 → 66.22|69/90, 40/69, 24/40|2.478|65.23|
|197K sampled|241|39.98 → 42.67|47.43 → 69.27|63/69, 42/63, 34/42|3.014|68.61|

TG and gaps include the W2 prefix. SPEC columns count only rounds at/after
32; the prefix sometimes ends at 33. At 197K sampled, proposal alone costs
7.44 ms, so even removing it entirely gives only 49.3 TG/s at fixed yield
and other costs. Same 947 generated IDs including EOS behavior. Don't hide
startup: 48-ID warmup 1338 → 12265 ms, 50 KFD suspensions reported (13.67 s
in all). `http1` aborted on a local script name shadowing Python's `http`
before starting either arm; renamed it. Test the actual HTTP wall next.

### Graded HTTP, 197K high effort

`http2`, control `wa` then live `wf`, private loopback workers, both verified
against their intended executable, all 40 layers. A-42, B-42, B-1337, A-1337;
RESTORE 193908 (A) or 193539 (B) then 3487 fresh prompt tokens per request.
**No HTTP win.** Total observed 1639 IDs vs 1675 reported by API (two
512+76 continuations). The six input and output ID sequences match across
arms. Grades identical, 3/4: B-1337 got symbol and evidence wrong. These are
archive tasks, not tool execution or an independent holdout.

|arm|physical TG/s|decode s|requests s|with RESTORE s|prefill s|windows|accepted/offered|
|---|---:|---:|---:|---:|---:|---:|---:|
|W2|38.75|42.297|64.451|73.607|20.992|881|758/870|
|native D1 + DFlash2 D2/D3|30.32|54.065|76.577|85.694|21.222|636|1003/1693|

First request 21.40 → 33.67 s. First KFD reports: 75 suspensions (11.50 s)
versus 17 (1.43 s); across all reports 83 (11.60 s) versus 22 (1.57 s). Don't subtract those times:
they aren't isolated decode intervals. Even the **531 actual T=4 rounds**
separately took 70.019 ms on average, 7.617 ms in proposal, yield 2.712,
38.73 TG/s. D1 450/531 → D2 279/450 → D3 180/279. At fixed yield the
50 TG/s budget is 54.24 ms, 8.16 ms below the non-proposal time. The 241-ID
B continuation overestimated the whole-task gain. Next isolate hidden-state
conditioning and reduce bytes specifically on the proposal path.

### Cheaper draft and D1 conditioning

`fast1`: same `livebin`, swap just the proposal library and packed file.
Skip D1 unary and selection work after the masked forward; the native ID
is already known. `small` fits signed Q4 on 32 values (four least-squares
updates, half scales) for the big draft matrices and short head. Keep Q8
history and dynamic branches; quantize the predecessor codebook per row.
The packed file is 304590335 vs 526891504 bytes. `seen` keeps the Q8 model
and replaces the first mask with the real native guess **before** the
forward. Both match all 947 target IDs. No target requantization.

|tape|small TG/s|p90 ms|D1,D2,D3 hits after warm prefix|IDs/round|round ms|seen TG/s|
|---|---:|---:|---|---:|---:|---:|
|34K greedy|42.82|62.60|70/84, 42/70, 27/41|2.655|62.05|42.56|
|197K greedy|42.66|66.46|51/57, 29/51, 25/29|2.842|65.96|41.80|
|34K sampled|38.32|64.17|69/92, 39/68, 23/39|2.424|63.14|37.05|
|197K sampled|45.43|66.97|62/66, 44/62, 36/44|3.152|66.51|42.50|

Long sampled W4 proposal 7.44 → 5.77 ms. D1 embedding injection didn't
reliably improve survival: on that tape D2 rose from 42/63 to 44/65 but D3
fell from 34/42 to 30/44. Short sampled got worse. 48-ID warmups 13.642 s
and 2.815 s; `small` reported 36 KFD suspensions (13.38 s). These are not
production times or evidence that Q4 always improves draft accuracy.

`http3`, compact then control, A-1337, B-1337, B-42, A-42. Again 1639
matched IDs and identical grades. Compact 38.78 TG/s vs 39.12 control;
42.264 vs 41.901 s decode, 21.021 vs 21.193 s prefill, 64.461 vs 64.265 s
requests, 77.009 vs 73.259 s with RESTORE. On 530 W4 windows: 448 → 276 →
183 hits, 2.711 IDs/68.069 ms, 5.884 ms proposal. That's 39.83 TG/s even
without first-W1, warm-prefix and boundary costs. A 3.40 yield at this
price would require ~95% at each subsequent depth if D1 stayed at 448/530.

How much can the selector do? `recall.py` uses Q8 hidden states from the
all-anchor pass and FP16 head rows on the static list. At long sampled D2,
198/207 true IDs are in the list, 178/207 in unary top-16; at D3 it's
197/206 and 166/206. Using the **true** predecessor as a diagnostic, nominal
selector weight hits 152 and 140, half weight 156 and 138. The list alone
is not the main loss. On short sampling, 179/222 and 154/221 survive the
unary cut, with 139 and 104 nominal hits. Neither figure is a paid yield.

### Sampled W2: tighten the upper bound, then raise its threshold

`qpilot`: Q3 failed even with a perfect threshold. Instead fit 16 odd levels
−15..15 over 64 weights (six iterations, half scale), calculate residuals
against the actual stored scales, retain the eight outward-rounded group
norms and rounding slack. 1104 bytes/row vs 848. Scan the nibbles by DP4A;
rescore one winner from each of 256 disjoint chunks per column by exact
Q6_K. Use the twentieth witness logit as a lower bound. Keep a row if
either upper bound can tie or beat that column's threshold. On overflow
evaluate all rows. Use original IDs and scores in the unchanged sampler.

`qshadow`, 96 sampled IDs each at 34K and 197K. In 107 W2 windows **zero**
missing top-20 or tied rows and zero differing surviving FP32 words vs a
full Q6_K shadow. Two overflows. Median candidates 31298 (mean counter
38624, includes overflows), versus 9759 (11979 mean) given the exact
post-hoc twentieth logits. Median threshold losses 1.53 and 1.73 logits.
The bottleneck has shifted: important IDs cluster within a chunk.

First unshadowed pilot 384 sampled IDs identical. 34K 38.52 → 40.03 TG/s,
197K 35.53 → 38.54. KFD in both arms, long control p90 52.35 ms vs 47.09
in B. Do not use this as a release delta. `qtrace`: 22 long W2 windows,
3.23 ms scan + 1.27 ms indexed rescore, excluding threshold, filtering,
clear and sampling. The lab replacement also displaces the faster greedy
Q3 table. Next use dispersed witnesses and check actual HTTP before
considering an independent sampled path.

### Choosing width after paying the draft

`capture2` ran without concurrent preparation. At each second row collect
what NextN would propose there too. No change in the control IDs. Use those
all-anchor D1 guesses and the existing Q8 offline hidden rows, short FP16
head and learned selector. Only score D2 with a true predecessor if D1 hit,
and D3 if both hit. `policy.py` also tried sharing a position draw at later
slots (top-16, 95% mass then temperature). From 0 to .7, three-hit anchors
fall from 71 to 62 out of 224 short sampled and 119 to 117 of 209 long.
These are overlapping anchors, not a serving schedule.

`policy2.py` does a backwards minimum-time recurrence on those suffixes.
For each width w in 2,3,4, charge the full window, advance by min(w,1+hits)
and use the best continuation. Charge the final partial window too. Assume
45/56/63 ms short and 47/59/66 long; add 5.7 ms on W2 if depth is chosen
**after** a full proposal. No launch, prefix or stop adjustment. These are
model prices, not lower bounds on hardware time. First two columns below
are **clairvoyant** and include selection of the next anchor. A causal
selector may not know correctness even if the draft has run.

|suffix|oracle, no draft on W2|oracle, paid on W2|fixed W4|D2 margin ≥1 or paid W2|
|---|---:|---:|---:|---:|
|34K greedy|51.58|49.02|42.33|42.75|
|197K greedy|51.84|49.71|43.06|44.98|
|34K sampled|48.74|45.75|39.51|39.70|
|197K sampled|52.74|50.63|45.89|47.15|

`graph1`, actual HIP graph over the compact Q4 draft in one device arena.
Same 947 IDs as control; using a graph alone left the long sampled proposal
at 5.72 ms vs 5.77 eager. `gate2` keeps D1, offers D2+D3 only when D2's
best corrected score beats the runner-up by at least 1. Both decisions pay
for proposal, even after a miss. Full GEN, including the first 32 rows:

|case|graph → gated TG/s|gated p90 ms|gated suffix IDs/round|round ms|D1, D2, D3 conditional hits|
|---|---:|---:|---:|---:|---|
|34K greedy|42.82 → 43.54|62.01|2.451|56.14|75/90, 34/51, 23/34|
|197K greedy|42.53 → 44.99|66.06|2.793|60.74|52/58, 27/38, 25/27|
|34K sampled|38.29 → 39.90|63.22|2.323|57.74|74/96, 34/49, 19/34|
|197K sampled|45.38 → 44.37|67.04|2.849|61.87|64/73, 38/47, 33/38|

The separate 48-ID warmup in `gate2` took 59.070 s. KFD reported 18
suspensions (57.36 s, longest 57.25) vs 21 (1.98 s) in `graph`. No kernel
records or guard stops, but this is another reason not to deploy the draft.
The graph and gate reused no future IDs. Unlike the estimate, the long
sampled tape slows down. Neither the draft weights nor the window times
are identical to the recurrence. Test the gate on complete requests.

### Disperse exact witnesses instead of scanning more weights

`spread1`: assign each wave r = 0..1023 the vocabulary IDs r + 1024i.
The 1024 proxy maxima per column are distinct by construction. Re-evaluate
in Q6_K, bitonic descending sort per column, take element 19. Hot IDs no
longer crowd out one another in contiguous chunks. No row score or ID from
the proxy enters the sampler. Discard only if **both** outward bounds are
strictly below their respective thresholds. On invalid input, overflow or
insufficient survivors, the release candidate computes all rows instead.

Same 107 shadow windows as `qpilot`: zero bad scores, lost cutoff ties or
overflows. Median candidates **31,298 → 9,839** (oracle 9,759), mean
38,624 → 12,105 (11,979). Mean threshold deficit 0.024 and 0.016 logits;
median zero at each length. `sptrace` includes 22 W2 graph executions
at 197K, 3.285 ms scan and 0.519 indexed rescore, 3.904 ms total screen
kernel time. Q5 8.95, GU 9.47, folded GDN 1.69. These are sums of device
durations, not a subtraction from CPU wall. Long matched sampled pilot
37.66 → 38.90 TG/s, p90 47.99 → 46.08 ms. Keep 32.97 → 40.10 short in
the record; the 29.00 TG/s first control is not representative.

`http4`: same four high-effort requests as `http2`, Q4 lab build first.
All 1639 IDs, 758/870 accepted drafts, 881 windows and 3/4 grades unchanged.
**39.014 → 40.204 TG/s**, decode 42.011 → 40.767 s; prefill 21.418 →
21.022 s; requests 64.606 → 62.956 s (54.636 → 53.125 on the three
correct); with RESTORE 73.743 → 72.084 s. All four decode times fell.
KFD 24 suspensions (1.61 s) → 18 (0.63 s); no stall report. This arm
still replaces greedy Q3. Build an independent
sampled graph, keep Q3 for greedy, then repeat against the deployed ELF.

### Paying for a decision, not just for an accepted draft

`http5`, same high-effort requests, A-1337 first. The D2 margin gate did
select better W4 windows: **319/356 → 241/319 → 166/241**, yield 3.039,
68.203 ms each, 5.943 in proposal. But the 301 W2 rounds (including warm
prefixes) also spent 4.732 ms in proposal, yield 1.811, 50.444 ms. Total
667 windows, **39.076 → 37.626** physical TG/s, 64.131 → 65.853 s requests,
73.209 → 74.986 including RESTORE. Same 1639 IDs and 3/4. KFD 0.42 → 6.27 s;
the last three requests got faster but the first took 12.72 → 15.37 s.
Even the selected W4 rounds alone would need ≤60.79 ms for 50 TG/s.

`proto1` isolated the wide path's state from its price. Same IDs on STOP,
retry, replay, continuation with and without RESTORE, penalty W1 (no offers)
and greedy. Same live-cell digests on sampled and greedy saves. `ctrace`
18 W4 executions on 197K: GU 13.96, Q5 9.54, down 4.53 + 3.39, LM 4.97,
folded GDN 2.37, QSA scan 3.14 ms. Replaying only committed updates would
not remove the work needed for the verified rows. Even assigning **zero**
cost to the folded update alone cannot bridge the selected W4 gap. This is
not a measurement of another engine's ReplaySSM.

`mix1`: combine the dispersed Q4 lab target with the prior approximate
NextN rank-2 and four exact Q6_K rescores per 128, **no** CDF change.
39.509 → 40.565 TG/s on 384 sampled IDs; HTTP 38.975 → 40.235 on 1639,
64.351 → 63.080 s, KFD 0.84 → 1.48 s, same IDs and grades. Compare Q4
alone's 40.204 and 62.956 s in another lease: no evidence for adding the
approximate draft. Do not mix the two speedups. `http5`, `proto1` and
`mix1` had no guard stops or kernel events, minimum reported free VRAM
2425 MiB. No operator-visible change.

### Can we read much less of Q5?

`entropy.log`, split UD-IQ3_S. Across all **60** GDN matrices the empirical
zero-order entropy is 4.8441 bits/code and 7.5858 bits/header byte. Ideal
separate code and header streams would occupy 669,185,645 vs 692,060,160
bytes (−3.31%), ignoring indices and unpack. Even proportional scaling of
8.82 ms saves only 0.29 ms. This rejects **that** code, not conditional
compression. The prefill-only T≥2047 panel experiment would not measure
this decode path; do not use its static address count as a W2 speedup.

For a linear rank-r factorization, use the smaller Gram matrix of each
FP32 dequantized weight matrix, FP64 eigensolver. At `r=floor(.75 NK/(N+K))`
the two factors have at most 75% of the original scalar count. Fraction of
squared Frobenius norm retained by the best rank-r approximation:

|layer|QKV+gate, r=1316|rank for 99%|out, r=1024|rank for 99%|
|---|---:|---:|---:|---:|
|0|90.55%|1921|82.29%|1851|
|16|88.75%|1941|87.44%|1785|
|36|84.85%|1976|71.22%|1919|

Even 99% costs more scalars than the unfactored weight for all six.
This says nothing about perplexity or activation-aware retraining. It
rules out a simple exact low-rank substitution at these sizes.

### Certified sampled W2: why filtering is safe

For each column and vocabulary row use the Q8_1 activation x that the dense
head actually consumes. Let w be the decoded Q6_K row and p the **stored**
Q4 proxy, not the fit before rounding. Split the dot into eight 256-element
groups. In exact arithmetic

```
w·x ≤ p·x + Σg ||wg − pg||₂ ||xg||₂ .
```

The proxy need not predict the correct ID. Its error affects work, not the
ranking. Each signed integer dot fits in 24 bits. With finite half scales,
`d * int8_scale * int6_code` is exact in FP32 (at most 11 + 7 + 5 bits).
For the native lane map the scale products, up to eight accumulations and
five Wave32 additions give a forward error bounded by `γ14 Σ |wi xi|`,
`γ14 = 14u/(1−14u)`, `u=2⁻²⁴`. The proxy has a shorter chain. Apply the same
group norm inequality to both arithmetic errors. The proxy builder adds
`1e-4 (||wg||₂ + ||pg||₂)` per group before rounding the FP64 norm upward
to half. This is over 100 times γ14. The activation norm and error sum
are separately inflated by 1.0002. Add `1e-5 (|proxy dot| + error) + 1e-30`
before rounding the bound upward to half. This covers the final FP32 adds
including cancellation; saturated or unordered upper bounds cannot remove
a candidate. This reasoning requires the qualified compiler and native dot
order. It is not a guarantee about a different reduction, fast math, or
unquantized logits.

Each wave sees a disjoint residue mod 1024, so the exact rank 20 of its
column's **set of winners** cannot exceed the full rank 20. A row is
removed only if both upper bounds are strictly smaller than their column's
witness threshold. Rescore the union with the native FMAs, scattering by
original vocabulary ID into two rows initialized to −∞. Thus all raw top-k
scores and ties are preserved for 1 ≤ k ≤ 20, independently of atomic
compaction order. The sampler uses the same top-k, probabilistic tail,
position draw and rejection code. Full logits, penalties, bias and larger
k cannot use masked rows. Greedy still has the Q3 table and its own graph.
Invalid weights disable the table; invalid activation scales, nonfinite
witnesses, too few survivors and overflow force all-row evaluation.

### Integrated qualification: deployed ELF vs two independent tables

Private `qprodA`, SHA-256 `214f4d1dce33f815057973e74376327c1d0319ad6af9d3e7e74812bbf68cd0ad`.
Same compiler, flags, 780M low-power and Q worker as control. No width,
DFlash2, draft quantization, oracle, coupling or shadow code in the binary.
The extra table takes 261.45 MiB. Keep `STRATA_PHOENIX_LM_TOP20` off by
default. The measured candidate opts in with `=1`.

`qa1`: 4/4 CTest passed, including both sampler variants and spec verify
parity. The new HIP parity test checks both columns against native MMVQ,
not the proxy logits. 120043/131076 retained on random data, all 131076
on overflow, 54 on two disjoint heads including 27 required in each (eight
tied at cutoff). Injecting a NaN scale forced dense evaluation; the next
call again kept 54. No retained word, nonfinite flag or greedy ID failure.

`qa2`: four separate loopback workers, A B B A. First pair starts with
A-1337, second with A-42, reversing request order. Same 197K high-effort
requests as `http2`. Each arm has 1639 physical IDs in six GEN calls and
881 windows, 758/870 accepted. All IDs, cache frontiers, grades, finish
reasons and sampler inputs match in both pairs, **no first difference**.
The model still misses B-1337, symbol and evidence. API accounting says
1675; don't divide that by the time.

|arm|physical TG/s|decode s|prefill s|requests s|with RESTORE s|KFD count / s|
|---|---:|---:|---:|---:|---:|---:|
|A1|39.071|41.949|21.132|64.241|73.361|26 / 4.65|
|B1|40.038|40.936|21.174|63.258|72.671|24 / 1.72|
|B2|40.029|40.945|21.184|63.283|72.392|7 / 0.07|
|A2|38.890|42.145|21.201|64.512|74.094|27 / 0.88|

Pooled **38.980 → 40.034 TG/s**, 47.726 → 46.470 ms/window at unchanged
1.860 IDs/window. Decode and request time fell on 8/8 pairs; including
RESTORE, 7/8. Paired TG/s rose 2.05–3.24%, requests were 73–478 ms
shorter (`abba.json`). Mean time for four requests 64.376 → 63.270 s; for the three
correct ones 54.400 → 53.397. Summed prefill 42.333 → 42.358 s (+0.058%),
TTFT 43.800 → 43.805 s, first visible 113.817 → 111.947 s. No prefill win
claimed. KFD reports cover whole worker lifetimes. Two orders are not eight
independent tasks, nor is this evidence for changing the global default.

`qa1` + `qa4`: native GEN in AB then BA order, same ten calls per arm as
`B`, two 16-ID warmups included only for parity. A separate fifth worker
uses the new ELF without the flag. All 1024 IDs per pass matched, including
warmups; same finish, input hash, frontier, rejection counts and offers.
Nearest-rank p90 inside requests. Pooled, **not** best of two:

|prefix/mode|IDs per arm|accepted/offered|IDs/window|TG/s A → B|ms/window|p90 ms|unset TG/s (one pass)|
|---|---:|---:|---:|---:|---:|---:|---:|
|34K greedy|512|248/260|1.939|45.260 → 45.228|42.850 → 42.881|43.214 → 43.213|45.307|
|34K sampled|1024|466/548|1.835|40.567 → 41.225|45.237 → 44.515|45.912 → 45.486|40.641|
|197K greedy|192|90/98|1.882|41.733 → 41.757|45.105 → 45.078|45.421 → 45.389|41.830|
|197K sampled|256|112/140|1.778|37.911 → 38.928|46.894 → 45.668|47.281 → 46.039|38.052|

Greedy −0.07%/+0.06%: don't claim improvement. Sampled verify accounted
for 42.78 → 42.06 and 44.29 → 43.09 ms; commit/emit 0.46 → 0.46 and
0.48 → 0.47. Per-group median clocks 2433–2464 MHz A, 2436–2454 B;
54.5–58 vs 57–59 °C. Median available host memory down ~260 MiB. Driver
suspensions 26/3.15 s, 17/1.29, 8/0.11, 16/1.47, 3/0.13 (unset). No
stall reports. No guard stops or kernel events in `qa1`–`qa5`; minimum
reported free VRAM 2425 MiB. All 40 text layers stayed mapped.

`qa3` protocol: 16/16 matched, including 13 IDs on STOP, 128 on retry
and replay, 32 on continuation with and without RESTORE, penalty W1 (24 IDs,
zero offers), greedy, k=1/19/21/0/20, bias forcing ID 510, B→A→B with
resumed A at 34327 and B at 33971. Sampled and greedy SAVE live digests
matched independently. Under the same 65536-cell restore, 4096 fresh
prefill 736.45 → 734.85, repeat 779.70 → 773.75 tokens/s (−0.22%, −0.76%).
Same 16 output IDs, 7/7 both times. These short probes are not estimates
of peak PP. Also 19 local mock/HTTP/UI tests passed (`serve.test_qwen4_tool_replay`,
`serve.test_model_card_sampling`, `serve.test_web_sampling`).

`qa5` held-out 35036-token edit, new then old, 256 IDs each, three calls.
Same 768 IDs. Seed 1337 cold: fresh PP 726.56 → 727.93, decode 36.147 →
37.553 TG/s, p90 46.25 → 45.10 ms, PP+decode 55.304 → 54.948 s. Reuse
35035: greedy 42.230 → 42.252, sampled repeat 37.528 → 38.544. First and
last sampled IDs identical (106/149 both runs), greedy 117/138. KFD
30/4.60 vs 10/0.31 s. No final edit grade inferred from a capped stream.

### Profile of the integrated binary

`ptrace`, 197026, 64 sampled IDs, 35 W2 graphs. Q5 GDN 8.95, GU 8.20,
down 3.00 + 1.91, other Q6_K 4.08, folded update 1.70, QSA scan 1.62
ms/graph. The Q4 scan mean was **6.83** ms including a 127.51 ms outlier;
median 3.281, p90 3.300, next largest 3.370. Indexed rescore mean 0.524,
median 0.453, p90 0.821. Prep, witnesses, rank, filter and clear together
0.101 ms/graph. 21 KFD suspensions (1.15 s total). The trace is diagnostic,
not the timed arm. See `scanstat.py ptrace` in the run directory.

On the high-effort ABBA results even **perfect W2 acceptance** at 46.470 ms
would give 43.04 TG/s. At the observed 1639/881, 50 and 60 require **37.21
and 31.01 ms**. Saving even the entire typical screened head would not
cover a 9.26 ms gap. At the 68.07 ms paid compact W4 price, 50 requires
3.40 IDs and 60 needs more than four. For sensitivity, repeat `price_depth.py`
with `--ms 44 53 59 --extra 4` short and `--ms 46 56 63 --extra 4` long:
even under these optimistic prices the short sampled Q8 tape's **oracle**
chooser after proposal gives 48.43. These are limits on specific schedules,
not hardware limits on a future model or verifier.

`qa6`: four extra high-effort requests. The two built from the seed-zero
fixture with an explicit 77 are **greedy** (temperature 0 on the wire),
not additional sampling. The other two use 2026 (effective 1075325845,
temperature 0.7). All 1060 IDs matched; 3/4 correct (both miss B-77's
evidence), 505/549, 1.910 IDs/window. Greedy decode +14/+35 ms; sampled
−126/−90 ms. Overall 41.188 → 41.456 TG/s, 47.441 → 47.355 s requests,
56.421 → 56.423 s with RESTORE. PP 20.719 → 20.803 s. KFD 1/0.01 vs
12/2.35 s. This mixed set is a wash including RESTORE, not another 2.7%.

Two further tool exchanges per worker (42 and 1337, T=.7/p=.95/k=20):
correct named call, empty arguments, tool-result label returned, identical
engine inputs and all 24 output IDs. Four requests together 2.415 → 3.218 s;
the two very short forced calls were slower (0.904/0.677 → 1.513/0.876 s),
follow-ups 0.416/0.418 → 0.419/0.410. Don't infer a throughput gain on
six-token replies. Guard clean, minimum reported free VRAM 2425 MiB.

### Production receipt: 27011d0e

2026-12-13, `phoenix-nxm`. `roll-27011d0e-a`. Matched the private release
sources to 918 tracked inputs, then checked `QCOMPLETE` (qualification
manifest SHA-256 `3f6af482fa900b629b762de877fd03ebd5cab9742e16f09e65d9613da3cfe37c`).
Installed the exact tested ELF `214f4d1dce33f815057973e74376327c1d0319ad6af9d3e7e74812bbf68cd0ad`
under `~/.local/share/strata-deployments/qwen4-780m-clean-27011d0e-a`.
Same launcher, settings and engine arguments, except for the opt-in flag and
independent executable, log and slot paths. The actual `/proc` child ELF,
frontend, loopback `127.0.0.1:8080`, config ID and flags matched. Text:
40 mapped layers, 10240 triples, expert cache 256, PLE 262144, W2 native
MTP, Q4_0 200000, chunk 4096, Q prefill v4 with QK2. Image-only fallback.

Runtime override trial, then stop and persistent systemd user service.
Both accepted the 65536-cell RESTORE (573993884 bytes), arithmetic, green
image, arithmetic after image, tool call and tool follow-up. Both guards
clean, free VRAM ≥2425 MiB. No automatic restarts. On the persistent
service, A-1337 high effort after RESTORE: 197395 prompt (193908 cached,
3487 fresh), 663.58 PP, 135/143, 280 IDs in 6.692 s, **41.84 TG/s**, TTFT
5.632 s, request 12.320 s. Correct file, symbol, value and evidence. This
is one of the faster turns, not a replacement for the four-turn ABBA mean.

Rollback: under both locks, stop `strata.service`, move only
`~/.config/systemd/user/strata.service.d/zzzzzzz-qwen4-lm-27011d0e.conf`
out of the override directory, reload the user manager and start the
previous `qwen4-780m-clean-dbca6062-b` with its own config and slots.
Check the `ae552df4…` process and run a guarded RESTORE and live turn.
Do not overwrite that deployment or reuse the new slot directory.

### Extending only when history agrees

`votes780.py`: replay all-anchor native guesses and committed history
(including the prompt) after 32 rows. Weighted vote over up to 128 recent
matches of the anchor, contiguous length ≤24, extra aligned matches beyond
a gap, recency. Guess D2 and D3 together. Require ≥80% weighted support
and either two occurrences or four matching tokens. `pre` is independent
of native D1, `agree` requires its D1 to equal native D1, `after` looks up
the native proposal instead. Count all triggered windows even when D1 misses.
With assumed W2/W4 44/59 ms short and 46/63 long, no lookup cost:

|tape|W2|pre|agree|after|agree W4 / all|agree D1 → D2 → D3 hits|
|---|---:|---:|---:|---:|---:|---:|
|34K greedy|42.07|45.13|45.68|45.13|16/106|16 → 15 → 15|
|197K greedy|41.43|44.07|44.27|45.63|15/74|14 → 12 → 9|
|34K sampled|40.09|41.02|41.82|41.25|8/119|8 → 8 → 6|
|197K sampled|41.30|43.79|43.94|46.13|20/96|20 → 16 → 13|

**Modeled** TG/s. The independent forecasts help, but on short sampling
there are only eight high-confidence agreements. Testing the simpler
contiguous lookup first: same wide verifier, `--suffix-draft 4`, native D1
agreement, existing `DraftPolicy`, no neural D2/D3. Charge actual proposal,
verification and reseal. Width can depend on measured timing in this policy;
check repeatability rather than assuming equivalent trajectories.

`sfx1`: old wide binary without the sampled screen versus `27011d0e`.
Same 947 IDs. 34K greedy 42.31 → 42.13, long 42.55 → 46.12, short sampled
39.69 → 39.69, long 40.77 → 42.38. **All four p90s worse**, 43.56 → 49.16,
44.96 → 47.07, 45.13 → 46.32, 46.65 → 50.18 ms. `wsf` on the full four
HTTP turns: 40.824 TG/s, 63.069 s requests, 72.167 s with RESTORE, same
1639 IDs and grades. Of 798 windows just 114 are W4 (110/114 → 89/110 →
68/89), 3.342 IDs/64.954 ms, **51.45 TG/s only on that subset**. The
674 traced W2 windows give 1.849/47.623 ms. Don't compare the subset to
all of production. Clean guard. Test adding back the qualified Q4 W2 path.

### Width vs delivery under optimistic prices

[Gap-budget replay](reproduce.md#after-the-q4-rollout) limits W3/W4 rounds
to 10% of delivered IDs. Assume every W2 meets the delivery target, one gap
per wider batch misses, and width choice and D2/D3 cost nothing. Allow an
oracle to pick **where** to widen before seeing a proposal. Cost W2/3/4
44/53/59 ms short and 46/56/63 long. Same native D1, no prompt or startup
cost. Model TG/s, not a measured p90 or a bound on a different architecture:

|tape|W2|best with recorded Q8 hits|best with perfect D2/D3 after D1|
|---|---:|---:|---:|
|34K greedy|42.07|48.55|51.83|
|197K greedy|41.43|47.94|49.18|
|34K sampled|40.09|47.08|51.00|
|197K sampled|41.30|47.86|49.26|

Even free perfect extensions after native D1 miss 50 on these long tapes
under this restriction. This does not account for W2 jitter, overlap or
partial delivery. Checked the recurrence against exhaustive enumeration on
270 small synthetic tapes (lengths 1–27).

### Combined Q4 W2 and lookup on the new baseline

`sfx2`, private `sfxbin` (`4a6b0e2e…`). `27011d0e` plus the isolated wide
verifier and suffix policy. No DFlash2 weights or taps active. Native GEN
candidate then control, 48 warmup IDs, same 947 scored IDs and finishes.
Control is **now the deployed Q4**, not `dbca6062`. Sensor medians in the
four measured calls were 2292–2465 MHz, 55–58 °C control and 2300–2470 MHz,
53–56 °C candidate. KFD reports 13/3.77 vs 9/1.16 s; warmup includes a
1063 ms candidate W2 round. No kernel event or guard stop.

|tape|TG/s control → lookup|p90 ms|W3+4 visits|gaps above control p90, control → lookup|gaps over 52 ms|
|---|---:|---:|---:|---:|---:|
|34K greedy|43.61 → 44.94|43.22 → 46.25|20|25 → 51|1 → 21|
|197K greedy|42.74 → 46.10|44.97 → 47.18|17|19 → 36|0 → 17|
|34K sampled|39.97 → 40.65|44.87 → 45.23|11|25 → 37|0 → 11|
|197K sampled|40.97 → 43.14|46.39 → 49.37|23|24 → 44|0 → 23|

The extra long gaps track the number of wide windows. W2 already has a
distribution, not the single fast price of the gap model. Even 11 wide
visits per 255 gaps pushed up the measured p90. A rate cap alone is not
a fix for unchanged W2 latency.

First 197K HTTP pair, `wax` then `wbx`, A-42 first: 1639 matched IDs,
3/4 both, 881 → 812 windows, 1.860 → 2.018 IDs/window, 46.442 → 48.804
ms/window. **40.058 → 41.358 TG/s**, decode 40.916 → 39.629 s, requests
64.398 → 61.975 s, with RESTORE 73.871 → 71.311 s. Do not assign the whole
request delta to decode: prefill 22.312 → 21.146 s, KFD 31/5.05 → 26/1.39 s.
W4 90/91 → 70/90 → 61/70, 3.429 IDs/65.135 ms including 2.193 ms proposal;
**52.64 TG/s on only 312 IDs out of 1639**. The other traced visits were
709 W2, one W3 and five W1. SPEC omits the first window in each of six calls.

### Does the draft just need a warm prompt?

[Gufo's model notes](https://github.com/gufo-org/gufo/blob/a454f989c676c684eafe9b1ed25be162af2fd9f1/docs/internal/models/qwen4-35b-a3b/README.md#dflash2)
identify the five HC taps and causal block attention. They also describe
long-run width selection and cache identity. We used those feature and
attention definitions, not Gufo's measured priors or target quantization.
[vLLM's DFlash2 candidate walk](https://github.com/vllm-project/vllm/blob/5d8fb5b037fee1be5cb579ce992bf22ca201882e/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py)
separates parallel candidates from sequential predecessor decisions. Its
[GDN ReplaySSM](https://github.com/vllm-project/vllm/blob/5d8fb5b037fee1be5cb579ce992bf22ca201882e/vllm/model_executor/layers/mamba/ops/gdn_replayssm.py)
reconstructs from a checkpoint and a ring of updates; it does not eliminate
the Q5 projections. Compare to the **already folded** baseline above, not
a full-state copy per speculative token. Neither external engine was timed.

Split actual W4 windows by the number of generated IDs **in that GEN**,
resetting on each HTTP continuation. With 256 rows of draft history the
late cohort is already full; adding prompt rows alone cannot extend this
attention span. `wc` before 256: 326 windows, 288 → 175 → 119 hits, 2.785
IDs/67.946 ms. At or after 256: 204 windows, 160 → 101 → 64, **2.593
IDs/68.264 ms**. `wf` also fell, 2.783 → 2.598. The cohorts contain
different text. This is not a causal penalty for longer history.

As a sensitivity check, keep the 529 late compact IDs at their actual
cost and give **all** other IDs perfect W4 at 68.069 ms, even the first
and tails, no prompt cost. `1639000 / (204 × 68.264 + 1110 × 68.069 / 4)`
gives **49.95 modeled TG/s**. Different schedules could move anchors;
this is not an upper bound on a longer-context or retrained draft.

### Reverse order and holdout

`sfx3` vs `qa3`: the suffix candidate matched Q4 on 16/16 protocol cases,
including 13 STOP IDs, 128 retry and replay IDs, W1, restored continuation,
interleaved sessions and both live SAVE digests. But with identical prompt
hash, seed, mode and reuse, retry and replay gave **58/76 and 58/81**
accepted/offered (Q4: 54/73 both times). This is a repeatability failure
for proposal counts, **not** a difference in the generated IDs.

`sfx4`: candidate `wby` then deployed control `way`, each serving eight
197K requests in a single process, first A-1337. Match by key, including
all engine calls, not order. Both got 6/8 right, missing B-1337 and B-77;
all 2699 physical IDs matched. Greedy and sampled holdouts also matched
`pwb3`. KFD: control 37/1.33 s, trial 46/3.55 s. No stall reports, kernel
events or guard stops; minimum reported free VRAM 2425 MiB. Control first
in each cell below.

|requests|IDs|windows|physical TG/s|request s|with RESTORE s|
|---|---:|---:|---:|---:|---:|
|42, 1337 sampled|1639|881 → 780|40.020 → 41.496|63.782 → 62.028|72.911 → 71.584|
|77 greedy|632|329 → 283|42.199 → 44.334|25.662 → 24.858|30.204 → 29.407|
|2026 sampled|428|226 → 199|40.662 → 42.936|21.210 → 20.600|25.683 → 25.096|
|all eight|2699|1436 → 1262|40.613 → 42.356|110.654 → 107.487|128.798 → 126.086|

Decode 66.457 → 63.722 s, prefill 42.224 → 41.692 s. Accepted/offered
1263/1419 → 1437/1731, yield 1.880 → 2.139, window 46.279 → 50.493 ms.
Of 242 W4 visits, 234 → 187 → 145 consecutive hits; 808 IDs, 3.339 per
64.693 ms including proposal 2.329, **51.61 TG/s on 30% of IDs**. The
1005 W2 visits delivered 1876 IDs at 39.838 TG/s. Five W1 and ten primers
complete the count. The throughput win survives reversal, but not the
[delivery gate](#combined-q4-w2-and-lookup-on-the-new-baseline). No promotion.

**What would move the result?** At this same mix, saving the 9.742 s
needed for 50 TG/s on W4 alone would require 24.44 ms per W4, below even
W2. Free W4 would still give only 56.15 TG/s. Holding W4 fixed instead,
W2 would need 37.16 ms for 50, 28.21 for 60. These are one-variable
sensitivities, not a limit on new architectures. Reopen for a cheaper
common target path, or a draft trained to extend native D1 on the many
non-copy spans, with deterministic width and earlier **verified** delivery.
Don't count a buffered delay of already verified tokens as an improvement.

### Last live check

After the final private lease, `roll-27011d0e-a/recheck.6TTbx6` on the
running service. Both deployment manifests and the persistent override
verified. Same actual worker PID 3643255 and `214f4d1d…` before and after,
40 mapped layers, native W2, 200000, QK2, low-power, Q4 sampled graph
confirmed since this launch. RESTORE 65536 cells, text, image, text after
image and tool exchange passed. A-1337 again correct on all four fields:
197395 prompt, 193908 reused, 3487 fresh at 662.15 PP, 135/143, 280 IDs
in 6.685 s (**41.88 TG/s**), TTFT 5.644 s, request 12.327 s. Clean guard,
minimum reported free VRAM 2426 MiB, `active/running`, zero restarts.
After [artifact cleanup](reproduce.md#saved-evidence) the process ELF
still matched. No change to the rollback or the working checkout on the lab host.
