# H-qwen4-uma-stabilization-cleanup-gfx1103

Status: active. [Operator request](request.md), 2026-12-06. Baseline: [prefill](../H-qwen4-uma-prefill-roofline-gfx1103/README.md), [verifier](../H-qwen4-uma-decode-roofline-gfx1103/README.md). Work in a separate checkout from the RX 6700 XT campaign.

## Finish line

- P1/P2: localize all three English/code disagreements on identical trajectories to operators and tensors; distinguish placement, rounding, state, nondeterminism and draft proposals. Qualify corrections with intermediate errors, target distributions, same-input IDs and same-day speed on Phoenix. Counting alone does not qualify a path.
- P3: exercise PP/TG, vision, failures, STOP, rollback, restore, slots and near-capacity state with the original GGUF. Preserve user sessions and rollback deployments; no production fault injection.
- P4/P5: after qualification replace proved losers, retaining necessary geometry/backend fallbacks. Count removed paths, switches and net lines. Record the R&D lifecycle in AGENTS.md. Verify the resulting production service. No W3 or 700 tok/s work.

## Current experiment

Use the previous campaign's `qual_ab.py`, `enmix-prefix.ids` and saved result JSONs on phoenix-nxm. Compare repeat runs of the deployed ELF before attributing ID differences to any kernel. Both prior arms registered 14,800 MiB and captured direct-role verifier windows on all 40 layers. The three short holdout suffixes ran with `chunk=0` after restore: their timing is not a measurement of WMMA prefill. The shared 32,680-token prefix did run batched; compare its residual before restoring or feeding any suffix.

## Matched 32K replay, 2026-12-06

Hardware and model as above; ROCm 10.2, 200K capacity, original UD-IQ3_S, direct SSD PLE, Q4_0 KV, native W2 greedy. Same deployed ELF (`6ea281e4…` SHA-256), deployment env from old/new `server.json`, otherwise the preceding goal's `qual_ab.py` arguments (including default short-read=64, **not** HTTP short-read=0). Independent processes and private snapshots. Evidence: `~/.cache/opencode-tmp/opencode/polystrata-runs/H-qwen4-uma-stabilization-cleanup-gfx1103/` on phoenix-nxm, `replay.py`, `guard-{fast1,fast2,base1}`, `qual-*/{result.json,prefix.r,engine.log}`. No user slots used.

| arm | 32,680-token PP ms | streamed experts | pooled 3 × 128 TG tok/s |
|---|---:|---:|---:|
| base1 | 113177.2 | 79624 | 34.82 |
| fast1 | 57467.6 | 0 | 35.33 |
| fast2 | 58577.3 | 0 | — |

- Fast A/A: identical 384 generated IDs and byte-identical sampled prefill residuals (511 positions × 8192 FP32 values; SHA-256 `45dc100b6057d7ce5f1126378d3f3922f62baa2a3ac6d7a05b14ead6a172f758`, including position tags). This bounds nondeterminism on the samples, not all tensors. Base vs fast: residual RMS difference 0.9970, max 37.8167, relative L2 0.4576, **before SAVE, proposals or generation**. Both logged `pinned_mib=14800 unregister_errors=0`.
- Fresh runs reproduced all three first different IDs, zero-based: DB 32 (`328` vs `2972`), Python 6 (`36760` vs `22306`), PR 53 (`7151` vs `5614`). Replaying with the shared reference trajectory and requesting just one output gave Python `36760/22306` with no proposals. For DB and PR, appending the shared trajectory to the request crossed the 64-token short-read threshold: the suffix ran as PP chunks of 72 and 95. Under that **different** schedule DB gave `2972/2972`, PR `7151/5614`. Do not count DB as fixed. For full-logit replay keep short suffixes on the verifier and check actual chunk sizes.

## MoE operand oracle

On the original first shard, first 256 contiguous blocks of the first gate/up/down tensor encountered for each format, CPU oracle using llama.cpp `19ff817fb` gguf-py, `role_rounding.py` in the run directory. Decode the FP32 reference, recover the integer codes and assert exact reconstruction in FP32. Holding those codes fixed, compare rounding the scale and affine term to FP16 before their application (as in `rm_decode32_to_f16`) vs rounding only the final weight. This does **not** test GPU byte permutes, routing or MMA layout.

| tensor | format | different / 65536 | max abs |
|---|---|---:|---:|
| blk.0 gate | IQ3_XXS | 12880 | 0.00024414 |
| blk.10 gate | IQ3_S | 13913 | 0.00012207 |
| blk.16 gate | IQ4_XS | 11417 | 0.00006104 |
| blk.16 down | Q4_K | 44428 | 0.00012207 |

An isolated single-rounding ELF is built; neither the weight count nor a token agreement can establish that this operator caused the first differing target logit. No inference path qualified for promotion yet.

### Single-rounding trial (not promoted)

`build_probe.py` rebuilt only `moe_fused_iq.cu` with the original HIP compile command, then linked a private ELF against a reflink of the prior archive and unchanged remaining objects. `guard-exact1`: 59,205.5 ms / **552.0 tok/s**, 0 streamed experts, vs 57,467.6 and 58,577.3 ms in the two earlier fast controls (diagnostic residual collection enabled). A single sample is not a precise speed delta. Relative residual L2 against base decreased from 0.4576 to 0.4314; free-running first mismatches moved **earlier**, to DB 18, Python 0 and PR 30. The forced Python decision moved back to 36760. This is a more faithful FP16 weight operand, not a reconstruction of the INT8-reference MoE product. Do not deploy it as a parity fix. Compare to the logging-matched fast control; instrument the beginning of layer 0 before assigning the remainder to MoE.

### Independent arithmetic review: witnesses to replay

- With two resident Q4 cells, scores 0.375 and 0, and both V coordinates 1, the FP32 weighted mean is 1. WMMA keeps FP32 exponentials in the denominator but rounds the smaller numerator weight from 0.687289… to 0.6875: result about 1.000125. The `-1032` nibble bias itself is correct. Compare `m.attn` before inverse FWHT on **identical** selected cells; checking only attention output after a different QSA selection does not isolate this term.
- QSA WMMA keeps six of nine BF16 split products. With one nonzero coordinate `x=1+2^-8+2^-16`, `x*x` differs from the six-term score by one FP32 ULP. At a weighted cutoff this can change the cell IDs. This is a constructed witness, not evidence that these English/code holds hit such a tie.
- Dense-MMQ allocation admission and nonfinite semantics are separate from finite quantization. The 4096-row direct scratch can fail where 1024 rows fit; no proof of such a failure in these runs. `STRATA_HIP_PROMPT_F16` combined with `STRATA_WMMA_GEMM` can feed half bits to a BF16 consumer; the measured deployments did **not** set the former. `STRATA_DENSE_WMMA` and `STRATA_DENSE_MMQ_NO_Q8` are already absent. No deletion credited here.

## First localized layer-0 discrepancy

`cap-{base,fast}-cap`, first chunk of the same 32,680-ID prompt, first 64 rows. A separate observer ELF copied the production outputs on their producing stream. No observer was added to the production source. At the attention half of layer 0, R (524,288 floats), normalized `xn16` (524,288 halves), down `lo` (16,384 floats) and inject (256 floats) matched bitwise. Both arms call the same `gr_silu_f16` on `lo`. The first measured different output was `m.gated`: **524,284 / 524,288** unequal floats, max absolute 0.6758285, relative L2 0.006009. The FP16 mix then differed at 96,341 / 131,072 entries (relative L2 0.01452). GDN and MoE have not yet executed at the `m.gated` boundary.

This projection is the original `blk.0.hc_attn_up.weight`, Q6_K, K=256, N=8192. Padded `Gemm::native` tries FP16 dequant + WMMA **before** `native_mmq`. Without that path the same projection is dense MMQ with Q8 activations. `hc_up_oracle.py` independently decodes the GGUF using gguf-py and reconstructs FP16 SiLU(`lo`/4) from the capture. Comparing relative L2 to each device output:

| CPU product | base GPU | fast GPU |
|---|---:|---:|
| FP16 activation × weight rounded to FP16 | 0.0060091 | 0.000000717 |
| group-of-32 Q8 activation × decoded Q6_K | 0.000000201 | 0.0060018 |

Thus the discrepancy at this boundary is primarily an **operand contract change**, not noise from FP32 addition, nor evidence of a wrong GGUF offset. This comparison is not bit-exact and does not by itself explain any particular late top-1 flip. The next controlled arm routes only this HC-up geometry to MMQ while leaving the other fast paths on.

With matched `STRATA_LOGPOS` instrumentation, `fast-log` reproduced every `fast1` holdout ID and sampled residual byte. Same reference token and position in all 160 scored suffix rows (includes repeated prompt text, **not** 160 independent holdouts): mean NLL base 4.92712, fast 4.92227, single-rounding MoE 4.91717 nats; observed target-ID hits 52, 53, 54. PP 283.82, 557.67, 551.98 tok/s respectively. These small NLL differences do not qualify a change.

## Teacher-forced target logits, not drafts

`replay-window.py`: restore the privately saved 32,680 cells, append the original suffix and the **base** tokens up to (not including) the first mismatch, then request one greedy token. Set `--short-read 256` for both arms. Every forced suffix now logged `chunk=0`, with 0 proposals. `STRATA_DUMP_FIRST_LOGITS` captured all 248,320 target logits per request, not the ranked draft vocabulary. Metrics below use FP64 log-softmax and KL(base‖fast); margin is the winning ID's logit minus the other arm's winning ID, not necessarily the runner-up.

| task, position | base/fast top ID | base/fast margin | KL (nats) | fast − base NLL of base ID |
|---|---|---|---:|---:|
| DB 32 | 328 / 2972 | 0.28786 / 0.00794 | 0.03662 | +0.09875 |
| Python 6 | 36760 / 22306 | 0.09215 / 0.25694 | 0.03895 | +0.13194 |
| PR 53 | 7151 / 5614 | 0.16555 / 0.02623 | 0.06635 | −0.10751 |

All three free-running first differences reproduce at the **target** decision on the same token history. Even before the suffix, the last prefix position has KL 0.14386 and different top IDs (198 / 471). This does not isolate a unique kernel for each flip. Evidence: `qual-{base,fast}-window/result.json`, `cap-{base,fast}-window/logits.{0,4,5,6}` and `tensor_compare.py` on Phoenix.

## SAVE identity and ownership

The two new private v2 SAVE headers have identical model and config fields (`config=0x999828cd1e8b943e`, little-endian at offset 24) despite the measured pre-SAVE arithmetic difference. `session_identity()` includes verifier role placement but not the new prefill contracts. A successful same-arm restore is not a cross-contract guard. Do not update the deployment or migrate user slots on this evidence.

A separate CPU-only fault harness (`reg-fault/check.cpp`, developer cache) compiled the actual `GgufGpuRegistration` header against a fake HIP registration API: register failure and alias-query failure at each of 61 successive ranges released every successfully acquired registration exactly once. Budget refusal made zero HIP registrations; a discontinuous GPU alias failed the cross-range extent check; injected unregister failure terminated the child before owner unmap. This tests RAII and range accounting, **not** driver reclaim, pending GPU readers or STOP. No fault injection in the ELF.

## QSA same-input shadow and host race fix

`fast-shadow`, first QSA layer, 32 queries at each chunk start from 4096 to 28672: the original WMMA and FP32 warp scorers received the same pooled/dead keys, queries and steps. Max absolute block-score error ≤5.35e−5; **0/224** selected cell sets changed. No exact-rescore branch warranted by this sample. On the first 16 queries of each of those chunks, replaying Q4_0 attention with identical Q, packed KV, pages and cell IDs gave relative L2 0.000137–0.000194 and max absolute 0.000835 before inverse FWHT. Restoring the original GPU outputs preserved the sampled prefix bytes and all 384 fast holdout IDs. These are local operator errors, not bounds on the full network.

The lazy device-property caches in the HIP WMMA and SIMT scorer had unsynchronized host writes. Make both per-thread and per-device; no numerical change intended. Independent review, isolated Phoenix build and `guard-race-{wmma,simt}`: on each dispatch two host threads released together on separate streams and a serial control all returned 514 exact scores and 2051 exact selected IDs. `fast-log` vs `fast-race`: identical prefix sample bytes, 384/384 holdout IDs and draft counts (57/70, 59/67, 55/71). Single instrumented PP 557.7 vs 548.6 tok/s; TG 33.96 vs 34.75 tok/s. Not a speed improvement claim and not the cause of the single-worker divergences.

## Correct an FP16 image read as BF16

Independent review found a separate reachable error, not the cause of the production holdout differences: `STRATA_HIP_PROMPT_F16=1` makes X an IEEE half image, but `STRATA_WMMA_GEMM=1` let the BF16 projection consume it as BF16. On Phoenix an identity product returned **0.0078125 instead of 1**. With WMMA ineligible due to row pitch, the fallback ignored the actual `ldx`: the second row returned **8 (padding) instead of 1.125**. Correct the dispatch, preserve the activation pitch in hipBLAS, and exclude other BF16-only HC shortcuts for FP16 images. Production had not requested FP16-image mode. No new runtime switch.

`guard-gemm-leaf-{old,fixed}`: the old packed and padded identity witnesses failed; the corrected packed/strided products, output padding and FP16 half-way rounding passed. `qual-{half-ref,half-fixed}`: fixed gfx1103 ELF, FP16-image mode on, BF16 WMMA disabled vs enabled; identical 511 sampled residual rows and all 384 free-running holdout IDs, no expert staging. 58,127.6 vs 59,794.4 ms instrumented PP, not a speed qualification. Neither arm represents the production arithmetic profile.

## HC-up-only intervention

`fast-hcmm`: prefer Q6_K MMQ for every matching 256→8192 up projection, other fast switches unchanged. Compared with `base-window` on the same trajectory, target KL at prefix / DB / Python / PR moved from **0.14386 / 0.03662 / 0.03895 / 0.06635** to **0.01986 / 0.01657 / 0.02831 / 0.05127**. Restored DB and PR decisions, not Python. Free-running first differences at 53 / 0 / 30; 60,744.2 ms PP (~538 tok/s). This is an intervention on the projection family, not a claim that one layer explains 3 decisions. Do not promote the hardcoded probe. Test whether reference arithmetic and direct UMA weight access can be retained together in the routed experts.

## Real MoE rows and isolated GDN recurrence

`fast-leaf`: keep the 32K English/code trajectory. Capture the original FP16 input, post-SiLU H and FP32 down output at first/last rows of the first/last routed tiles in layers 0, 16 and 39. The 12 rows cover all four original role encodings, experts 0/254/255, and ragged tiles. `moe_leaf_oracle.py` independently decodes the GGUF gate/up/down planes using gguf-py and the measured early-half operand rule, then computes CPU products. Holding H fixed for down separates its error from gate/up. For fused gate/up/SiLU, relL2 was 2.12e−5 to 1.58e−4 (max absolute 0.000977); for down, 1.43e−6 to 1.91e−6 (max absolute 2.98e−6). No evidence of a transposed WMMA fragment, wrong sign table or role-offset mix-up on those rows. This checks **fast arithmetic against its own decoded operands**, not against the quantized reference product.

Layer 0 also ran a second independent recurrent state across all eight prompt chunks: same `h`, `gate`, `beta`, `z` and gamma as the running fast path, unchunked FP32 quad recurrence with separate norm (variant 3). Compare against the live WMMA state after each chunk, including the 4007-token partial final chunk. Over 524,288 state floats at each boundary, relative L2 0.000244–0.000270, RMS 6.68e−6–7.54e−6; last boundary max absolute 0.000552. Last-token Y half bits differed at 1704–2057 of 4096 elements per boundary. No monotonically increasing relative state error in this layer at 32K; not evidence for every layer, 64K or near capacity. Neither MoE nor GDN can account for the already-present HC-up discrepancy.

## Independent deployment and exact-arithmetic UMA control

`base-old`: the actual prior production ELF (`9951cc64…`) with its own environment, original model, same placement, greedy policy and `--short-read 256` diagnostic schedule. Against the current ELF with old settings (`base-window`), all **seven complete FP32 target-logit rows** (prefix, three suffixes, three forced witnesses), sampled pre-SAVE residuals and 384 emitted IDs matched byte-for-byte. The profile and draft vocabulary files in the two deployments also have identical SHA-256 values. The observed holdout changes are **not** reproduced merely by swapping the ELF while keeping these settings.

`base-rolemm`: preserve the Q8_1 activation contract and original MMQ kernels while reading every gate/up/down role directly from the registered GGUF alias. Run split gate and up products into the ordinary GU layout, FP32 SwiGLU, quantize H for down; use only contiguous runs of verified expert strides. This private prototype transfers role metadata, **not expert weights**. On the old settings otherwise, 79,624 streamed experts → 0, yet all seven full target rows, the sampled prefix state and 384 IDs still matched the old production ELF. This separates zero-copy backing from arithmetic: restoring target parity does **not** require restoring the host stager. Cost was 115,777.6 ms / 282.3 tok/s vs 114,269.9 ms / 286.0 for `base-old`; not a release candidate. Keep the control for differential profiling, not as another production opt-in.

With all the fast **non-expert** switches on, direct-role MMQ (`fast-rolemm`) reaches 522.9 tok/s and makes the old target decision on all three original forced witnesses, but free-running IDs still diverge at 53 / 0 / 30. Prefix / DB / Python / PR KL remains 0.13576 / 0.07008 / 0.04195 / 0.05710. Three recovered decisions are not enough to replace the FP16 kernels on main. The control demonstrates independent effects of expert arithmetic and dense dispatch without attributing each final token to a unique operator.

## Live worker lifecycle, matching old-format policy

`guard-lifecycle`, current production ELF with native W2, `--vision --short-read 0`, two private slot files. Reused the original projected 320×192 green/red fixtures from `qwen4-gfx1031/run/native-nextn-serve/`. Text → green → red → text matched the original text IDs; the image requests identified the correct colors. Green accepted 16/21 drafts, red 15/23 with ordinary image expert placement (4,777 and 4,818 streamed). Green and text continuations each matched after restoring their own slot. Issued STOP on the first `PP 4096` message of the 32,680-ID request; worker returned `DONE ... cancel` at the 8192-cell boundary without emitting IDs. STOP on first decode ID cancelled after two IDs. After both interruptions the text restore reproduced the original continuation and 6/8 accepted/offered. Normal teardown unregistered all 14,800 MiB without error. This was the native worker protocol, not an HTTP cutover or a concurrency test of multiplexed batch slots.

## Independent 64K tape and dense-quantizer oracle

`code64.ids` is the prior gfx1031 65,536-ID code intake tape (`d86199990df43e3b4e920432097da73a1d0cc7d994b6048f6dde39d923351a74`), not the counting control or an extension of the 32K tape. Same original Phoenix ELF and geometry. `base64` / `fast64`: PP **266.91 / 541.41 tok/s**, pooled holdout TG **34.27 / 33.48 tok/s**. Baseline streamed 159,248 experts; fast streamed 0. Both restored 65,536 cells. The DB task matched all 48 IDs through EOS, Python diverged at 0, PR at 33 (128 outputs each). Relative L2 of the 1024 sampled prefix residual rows was 0.37638. Prefix next-token KL was just 1.29e−12 for a sharply peaked special token, while the initial Python target KL was 0.09006 and top ID flipped `332`→`760`. Neither a long matching output nor a low-KL special token qualifies downstream state.

`guard-direct-quant`: same LLVM 24 GPU objects as the deployment. Compare the entire MMQ Q8_1 backing against explicit FP16→FP32 followed by the pinned quantizer, with a sentinel tail. The layer-0 64×8192 normalized FP16 capture, a sweep of **all finite half bit patterns**, and separate signed-zero, subnormal and ±max-finite groups produced **zero** differing scale/sum/code bytes or guard writes for Q8_0, Q4_K, Q5_K and Q6_K. Nonfinite groups exposed a different header: 24,576 bytes differed for the D4 layout and 16,384 for DS4; code bytes matched on this compiler. These are byte counts, not counts of groups. A direct load does not justify silently replacing a NaN scale with zero.

## QSA cutoff: confirmed structural differences on real inputs

The earlier 224-row sample missed the rare case. `fast-fullsel` compares **every sparse selection at every QSA layer** on the 32,679 batched rows, with exactly the same pooled/dead keys, query, steps, width, and tie rule. The observer restores the fast selection before attention: the sampled residual file matches `fast-window` byte-for-byte. Of **306,280** sparse queries, **83** had a different selected set; **190** cells were displaced in total. Thus a score perturbation in the last FP32 digits can change the structure of the real computation. It is not necessarily the first layer-0 discrepancy or the sole cause of a particular greedy flip.

`cap-fast-fullsel/qsa-cut-*` contains both entire block-score vectors and both selected-ID vectors for the first six captured witnesses. `cut_oracle.py` independently reproduces both selections (descending score, lower cell ID on ties, partial tail). If `E` bounds every score error in a query, no block outside ±2E of the fast weighted cutoff can cross it; rescore the whole band, including ties. Using the **observed** per-query maximum error, each of these six needed exactly two of 725–1800 candidates rescored and recovered the reference cells. This retrospective bound needs full reference scores; it is **not** a production error estimator. A real fast rescore needs a defensible bound or a fallback and must be compared against full scoring again.

## Controlled additions on the exact direct-role baseline

Same 32,680-ID tape, placement, direct-role MMQ ELF, original GGUF, W2 and teacher-forced histories; no expert streaming in any arm. `base-q4` and `base-gdn` are **separate additions** to `base-densehc`, not a progression. Positions are zero-based, DB/Python/PR; dash means all 128 IDs match. KL is base-window versus the arm at the three original forced positions, not at each arm's first mismatch.

| Arm | PP tok/s | First free mismatch | Forced KL DB / Python / PR |
|---|---:|---|---|
| `base-rolemm` | 282.3 | – / – / – | 0 / 0 / 0 |
| + direct dense Q8 and fused HC (`base-densehc`) | 340.0 | 32 / 0 / 30 | .02487 / .01330 / .04861 |
| densehc + Q4 attention WMMA | 413.1 | 53 / 0 / 18 | .03126 / .00713 / .08234 |
| densehc + GDN chunk/head/PP/NOY/CONVL2 settings | 370.2 | – / 69 / 0 | .05119 / .01133 / .11538 |

The dense/HC pair alone reproduces the original DB decision (2972 rather than 328) without FP16 MoE, Q4 WMMA or chunked GDN. Either additional intervention restores all three original forced winners, yet neither restores all trajectories or distributions. The GDN arm changes multiple GDN settings and cannot isolate WY alone. Next split the dense/HC pair on identical layer inputs; do not infer a quantizer defect from changing the slice length or subsequent projections.

## Near-capacity restore and request rejection

`guard-near198k`: unchanged production ELF, original 198,000-ID fixture, 200,000 capacity, native W2, `--short-read 0`, chunk 4096. Prefill took 402.547 s (491.9 tok/s), zero streamed experts. Private SAVE/RESTORE agreed on 198,000 cells and 1,600,324,956 bytes (2.162 / 6.628 s). After RESTORE the worker rejected a 198,014-token prompt with `max_new=2000` as exceeding the context. The next valid request on that worker reused 198,000 cells and reproduced all 24 pre-restore greedy IDs and 11/11 accepted/offered drafts. Guard clean; all 14,800 MiB unregistered without error. This measures a same-worker, same-policy round trip and error recovery, not cross-policy compatibility or HTTP throughput.

Combining the direct-role expert MMQ with the HC-up MMQ intervention on the otherwise fast profile (`fast-mix`) delivered 529.0 tok/s, no expert copies; prefix/DB/Python/PR target KL was .05624/.03351/.00696/.04812. Free mismatches remained 53/0/30, with forced PR winner 4906 instead of 7151. Disabling PF_PAD on that same ELF (`fast-nopad`) reduced PP to 495.9 tok/s and increased KL to .41047/.03900/.03364/.22764, free mismatches 32/0/5. Blanket removal of padded dispatch is neither a numerical fix nor a throughput win here. These are single 32K runs, not a production HTTP qualification.

`fast-role256` moves the direct-role metadata read to once per chunk and allows up to 256 contiguous experts per MMQ group instead of 16. Against `fast-rolemm`, all seven complete target-logit rows matched byte-for-byte, all 384 continuation IDs matched, and the sampled prefix residual had zero difference. Times for the same 32,680 IDs were 62.057 vs 62.496 s (526.6 vs 522.9 tok/s); one run per arm does not establish a speed win. The reference here is the private role-MMQ path, not old production. No change promoted.

`fast-prob2`: split each FP32 softmax weight into `hi=half(p)` and `lo=half(256*(p-hi))` and accumulate a second WMMA V product divided by 256. Q/K and V dequantization are unchanged. Across seven 16-row samples the mean relative L2 against the same-input FP32 attention in each arm was 1.526e-4 (unsplit) vs 1.466e-4 (split); later layers/chunks need not have the same upstream state between arms. Both runs included shadow overhead (547.1 / 549.9 tok/s); not a speedup claim. DB and Python original forced winners recovered, PR still 5614 instead of 7151; free trajectories first differ at 53/0/32. Probability rounding alone does not explain the attention error or recover holdout parity. Not promoted.

Fixed the direct FP16 quantizer to special-case a zero maximum rather than a non-positive-or-unordered maximum. This preserves the defined zero group and propagates an all-NaN maximum into the scale as in the pinned FP32 path. `guard-quantfix` on gfx1103 with LLVM 24: all 16 case/format combinations (including exceptional values) now match every scale/sum/code byte with intact guards. Matching NaN-to-integer output on this compiler is not a portable language guarantee. `fast-quantfix` vs `fast-log`: identical sampled prefix bytes, all 384 greedy IDs, draft counts 57/70, 59/67 and 55/71. This corrects the exceptional-input contract, not the finite holdout divergence.

Phoenix native W2 now binds the measured startup prompt arithmetic and admission policy into the existing v2 configuration key. `guard-identity-final`: both legacy role-admitted profiles produced the same key; new base, fast and legacy keys are distinct. Eleven invalid cross-policy or legacy restores were refused before payload install, including admitted vs 1 MiB registration budget and routed MMQ on vs off under fallback. Every refusal preserved SHA-256 of the read-only source and the continuation of an already live unrelated prefix. Three same-policy fresh workers (base, fast, registration fallback) reproduced their 12-token continuations. No user slots migrated or deleted; the old deployment remains the reader for legacy files. This is a startup-profile guard, not yet certification of lazy dense-MMQ capacity or adaptive placement during a request.

Split the dense/HC pair on a 4,097-ID prefix (one full 4096-row PP chunk, exact direct-role expert MMQ). Across the 70 common files compared for the first four layers and first output, `base-tap-direct` was byte-identical to `base-tap`. `base-tap-hc` differed in 43. First sampled discrepancy was layer 1 attention-half input residual: 4,736 different values, max 5.96e-8, relative L2 1.06e-8; 11 subsequent normalized FP16 values changed. Layer 0 sampled outputs agreed, not proof that every row or intervening operator was identical. This isolates an independent fused-HC effect without the fast padded HC-up switch, not proof that it alone flips DB at 32K.

## Correcting sparse selection, intact fast prefill

`qsa-correct/result-shadow`: selective FP32 cutoff rescore matched full same-input warp+radix for **326,790/326,790** query selections, including all 306,280 sparse ones; no displaced cell. It rescored 1,317,445 block candidates, repeated selection on 278,060 queries, with no overflow or unsupported numeric range. Band comes from the actual query norm and max pooled key norm, not the measured error from reference. Its analytic coefficient assumes IEEE-like WMMA internal accumulation; this pass is empirical qualification on this tape, not a universal proof. Shadow disabled, same private ELF in off/on/on/off order, 32,680 IDs: **57.828 / 57.848 / 58.490 / 57.687 s**, about 0.7% added mean PP time. No production change yet. Compare the corrected worker against full warp on the same fast profile at 32K and independent 64K before promotion.

The separate four-query reduce-scatter FP32 scorer failed its first Phoenix leaf gate: only 237,247/253,952 live score words matched; query 1 block 3 differed by one ULP (`41fa5fd7` vs `41fa5fd8`). All 256 selected rows matched, inactive buffers untouched. Further timing of this build was stopped: CPU butterfly equivalence alone did not establish the device dot-product contract.

Dense MMQ scratch admission now retries a 37,783,808-byte (4096-row) allocation on OOM with 9,459,968 bytes (1024 rows) and uses the admitted capacity for all later offsets, slicing and reuse. Unaligned first input starts at 1024. `guard-mmq-admit`: test-only allocation interposer on Phoenix verified byte parity with ordinary 1024-row admission, normal 4096 admission, and fallback only after both OOMs. A separately built full ELF did *not* match the deployed residual or holdouts; this is not a controlled single-object comparison. `fast-admit-paired`, rebuilt from the prior Phoenix production inputs with only the admission hunk in gemm.cu: identical sampled prefix bytes, 384/384 IDs and all W2 acceptance counts against `fast-log`. No test hook in the engine.

`fast-corr32`/`fast-warp32` and `fast-corr64`/`fast-warp64`, matched private ELF and all non-scorer settings. Compared with full warp scoring, the selective repair reproduced every sampled prefix residual byte, **seven entire target logit rows per tape**, all 384 / 304 free continuation IDs and every W2 acceptance count after same-policy restore. PP times for corrected vs full warp: 59.260 vs 63.473 s at 32,680 IDs and 120.156 vs 146.028 s at 65,536 IDs. This certifies the measured scorer substitution on these trajectories, not the entire fast profile against old production.

Independent exact-order prototype: the observed 4K leaf discrepancy is reproducible before the butterfly. LLVM 24 rounded the first x product on heads 0/2 and the first y product on heads 1/3 in the reference; the grouped kernel rounded y first on all heads. The reconstructed host oracle reproduces both the exact mismatch count and first differing word. A compiler-matched prototype with explicit contractions needs a new device gate.

`hc-ops`, same exact-role control and 4096-row PP chunk: ref/ref2 match. On identical layer-0 attention-half write inputs the fused and separate kernels produced the same residual and FP16 norm image, but **one of 256 FP32 reciprocal RMS scales differed by one ULP** (index 167: fused `42193f8a`, separate `42193f8b`). The FFN-half FP32 mix then differed at 1446/131072 entries (max 2.38e-7), its output branch at 1823/131072, and the residual at 4137/524288 **before** PLE. PLE propagates a difference already present. The private split-write arm matched reference at all sampled boundaries and the 248320-word output logit row. This isolates an HC scale witness independent of the padded-GEMM operand change, but does not yet explain its exact compiler instruction or all long-context flips.

`qsa-simt-exact/leaf-v3`: explicitly matching the LLVM 24 per-head contractions restores bit equality on all five Phoenix leaf cases (4K, 32K, ragged 32K, 64K, 199997 cells), including tail words, selected IDs and no inactive writes. On steady 32K mean paired scorer time was 12.74 ms reference vs 3.75 ms v3; at 64K 24.09 vs 7.07 ms. These are isolated scorer timings, excluding top-k, not prefill rates.

`fast-v332`/`fast-v364` logged the exact scorer dispatch (`first-product-x heads=0x5`). Against the corresponding fast-profile warp runs, same sampled prefix bytes, seven full logits rows per tape, 384+304 free IDs and the same W2 counts. Single instrumented PP times were 61.271/125.849 s vs warp 63.473/146.028 s and selective repair 59.260/120.156 s. Thus exact-order FP32 trades some PP speed for direct score equivalence without a cutoff-error model; pairing policy is qualified for the measured Phoenix LLVM 24 build, not inferred for other compilers.

On captured row 167, LLVM 24's fused unrolled loop rounded the second square before adding the first by FMA, while the separate norm rounded the first square before adding the second. Replaying the same post-write residual reproduces both sum words (`3fb25531` vs `3fb25530`) and both scale words. Pinning `ss = __fmaf_rn(x,x,ss)` in the private fused kernel restores the separate dependency chain. `base-hc-rs-4k`: no sampled difference, including same-input shadow scales, norm images and 248320 output logits. On `base-hc-rs-32k`, corrected fusion vs reference matched all sampled prefix residuals, 384 free IDs and all seven full target rows. This paired test used the default short-read window: DB/PR forced tails included additional batched PP (72/95 rows), so it verifies matched-policy parity, not the earlier short-read-256 counterfactual. No whole-fast-profile claim. Independent 64K is a separate gate.

Independent 65,536-ID code tape (`base-hc-rs-64k-split/fused`): corrected fused HC vs separate write+norm matched all 1024 sampled prefix residual rows, seven whole target-logit rows, and every holdout ID. All three forced continuations used `chunk=0` with no proposals. The private observers gave PP times 231.399 / 232.175 s (split / fused); no timing win is claimed. This verifies the localized HC correction against its matching operator contract, not all fast-profile arithmetic. The corrected fused profile needs its own SAVE identity before deployment.

Cleanup: removed the STRATA_DUMMY_NODES graph-padding loop, its empty kernel, host entry, declaration and Metal stub (4 files, net −11 engine lines, −1 runtime name, −1 diagnostic path). No tracked consumer beyond historical records. Matched Phoenix ELF pair with graph logging and switch unset: verifier graph node counts 1919 (one token) and 1575 (two) unchanged, same sampled prefix residuals, all 384 holdout IDs and seven entire target rows. The removed kernel and flag are absent from the clean ELF; no latency win claimed.

On Phoenix the integrated exact QSA candidate (before the follow-up ordinary-worker identity fix) passed five leaf geometries with the old deployment WMMA flag deliberately set. All live score words, tails and selected IDs matched warp, no writes outside live extents. Same integrated ELF, normal dispatch vs forced reference: 32,680 IDs in 58.867 vs 64.530 s, 65,536 in 125.054 vs 146.982 s. All 688 free IDs and acceptance counts, 14 full target rows, and both pre-SAVE residual samples matched bitwise (`fast-prod{,warp}{32,64}`). Timings are one native-worker run per arm, not a production HTTP qualification. The reviewed SAVE scope and diagnostic thread threshold are checked separately.

Canonical dispatch is restricted to the qualified integrated gfx1103 q4_lite LLVM 24 Release build. Smaller batches use warp; other architectures/build policies retain their existing selection. `guard-ordinary-smoke`: 8193-cell ordinary-worker snapshots from the ambiguous prior WMMA and warp profiles both refused, source file digests and unrelated live continuation preserved; explicit SIMT refused the new file. At 32768 capacity the thread diagnostic cannot engage: the fresh worker restored the exact file and reproduced all 12 continuation IDs. No production config file or existing slot was rewritten.

Integrated ordered HC RMS, qualified Phoenix Release build only. Fast profile with canonical exact QSA, fused vs HC off in the same ELF: all 688 free IDs, draft counts, 14 full target rows and sampled prefix bytes agree (32K PP 61.718 vs 66.409 s; 64K 126.512 vs 136.356 s). Compared instead to old production, free mismatches remain 32/0/30 on 32K and –/0/17 on 64K: restoring HC parity did not restore full-profile parity. A new fused-HC state key distinguishes the corrected arithmetic; the unfused value stays unchanged. `fast-integrated{,-unfused}{32,64}` are worker measurements, not deployment numbers.

Removed only the manual STRATA_OLD_GROUPED override in the CUDA/HIP S2 selector and SYCL mirror: 3 files +12/−37 (net −25 lines), one runtime name gone; zero arithmetic kernels removed. Alignment and per-hit capacity fallback and the explicit test API remain. Guarded gfx1103 2560×640 S2 selftest: 0 failures, including 2-byte-aligned activation, BLOB+4 stride and arena at 4 mod 8. Separate original Qwen4 32K integration pair: all 384 holdout IDs, sampled prefix bytes and seven complete logits rows matched. That native-GGUF replay is not the S2 arithmetic test; no CUDA or SYCL GPU run.

`guard-hc-identity` (native W2, private 1025-cell snapshots, before = canonical QSA build without the HC fix): the corrected engine refused the old fused snapshot in both HC modes without changing its digest or the unrelated live continuation. With fusion off, it cold-restored the old unfused file; with fusion on, a fresh worker cold-restored the corrected fused file. Both reproduced the 12 following IDs and the same terminal state-hash record as the corresponding original worker. This tests the HC revision independently of the earlier QSA identity change.
