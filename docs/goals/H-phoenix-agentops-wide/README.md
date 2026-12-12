# Phoenix AgentOps: single-stream 50–60 TG/s

**Active**, 2026-12-13. [Operator request](request.md). Continue the
[W4 cost study](../H-qwen4-uma-decode-accel-gfx1103/README.md#w4-projection-and-gateup-replay-2026-12-12)
on the live **original** UD-IQ3_S, not Swift. Protect the [clean Q rollback](../2026-12-12-inference-cleanup.md#production-receipt).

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

Keep the 7 KFD suspensions (0.31 s total) in the result. The traced W2 GU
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
