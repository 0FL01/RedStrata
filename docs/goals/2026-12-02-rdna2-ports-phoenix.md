# RDNA2 transfers to the Phoenix Inkling worker

Status: active. Start: `df5fb6db`, 2026-12-02. Source: “Приступай к итеративной реализации и в случае успеха интеграции и деплой и коммит пуш … в цель вноси, помни план это GPS, а не рельсы”.

## Contract

- R1 (in progress): implement and measure applicable RDNA2 mechanisms on the Radeon 780M, GSQ-RCO-IQ3_S. Use the actual path and same-day guarded controls; compare time and greedy IDs at the same placement. Keep negative results. Replan from measurements, not from the candidate order.
- R2 (pending, conditional): integrate and deploy a repeatable end-to-end win on `phoenix-nxm`, preserve rollback and existing defaults elsewhere; verify the installed executable, flags and a loopback request. Push task commits and record the disposition here. No deployment for an isolated kernel win, a changed trajectory or a zero-hit path.
- Envelope: Inkling HIP host dispatch and kernels, private run tooling, goal/ledger and qualified Phoenix release. No model changes, lifting verifier safety checks or unrelated service changes.

## Current checkpoint

Qualify the untraced KV port against the installed ELF in mirrored order; include adaptive placement and a 200K-configured fresh-request shrink before deployment. Small GEMM and actual routed expert availability are being checked independently. Previous evidence: [donor conditions](../AMD_HIP.md), [Phoenix prefill](2026-12-02-rdna3-native-prefill.md), [long verifier refusals](rdna3-loop-behind/disk-43.json).

## Evidence

- `ports-trim-02` under Phoenix `polystrata-runs/rdna3-loop-behind/`: same private traced ELF, restored 63,488 rows, generated on 63,489 → 512 → 768 prompt IDs. On the final turn **32** Q8 planes released **1,069,547,520 bytes**; each exhausted 100 sleeps in the legacy loop. With the opt-in port the trim itself fell **3474.84 → 32.02 ms**, final TTFT **7112.78 → 3779.17 ms**, cache refill **2355 → 2691** experts both ways. All 24 greedy IDs and resume lengths matched. This is a traced pair, not deployment qualification. `ports-trim-01` exposed a harness shutdown timeout (stdin must close after QUIT); service restored, timing excluded.
- [Untraced pilot](phoenix-ports/trim-native.json), `ports-trim-03`: final-turn TTFT ABBA **7014 / 3518 / 3531 / 7022 ms**, 24/24 IDs and refill count equal in all legs. **Not the release artifact**: the inherited private loop-behind build has an older `main.cpp`/`conversations.hpp` than the installed ELF. The final relink must start from `rdna3-swa-hot/final-build-48b48d298a16/build` after comparing its executable byte-for-byte to the service. In the first HTTP fixture the base worker exhausted a 32-token budget in reasoning, so no shrink comparison was made; use bounded reasoning and a larger output budget in both arms.
- [64K routed backend trace](phoenix-ports/routes.md): 566/11,904 picks were CPU-only, across all 31 evaluated decode positions. All 29 expert-access denials had actual CPU work on that position. The cheap “only inspect selected routes” premise fails; porting the RDNA2 GPU fast path alone cannot unlock an exact W2 on this tape. Leave long decode on W1.
- [Final release native A/B](phoenix-ports/trim-final.json): original `f8dcfebc…`; only `engine.cpp.o` replaced in its release link for `894e35a383c09bb94c515f4f0912900c39cded78e373e1a8556d6e6eac6c3289`. Final-turn TTFT ABBA **7.411 / 3.532 / 3.532 / 7.008 s** (mean **−51.0%**); rebuilt flag-off **7.334 s**. All 24 IDs and refill counts matched. Not a claim for requests without a trim. `ports-trim-return-07`: after both short turns, both arms reused 63,496 positions and emitted identical IDs. Compared both SAVE files with `cmp`: **1,198,474,792** bytes after the initial continuation and **1,198,892,680** after warm return, latter SHA256 `068dd726256dcee635fd620f205d812927ca209c9535e87bf940e4cdbc11275f`.
