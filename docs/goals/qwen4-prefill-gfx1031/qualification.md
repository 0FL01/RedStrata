# Matched Qwen4 prefill qualification on Phoenix

RX 6700 XT (gfx1031) with the original split Qwen4-35B-A3B UD-IQ3_S and original `mmproj-F16`,
200,000 cells, Q8_0 K/V, direct SSD Engram with 32,768 cached rows, native W2, 512-row chunks, and
2,303 resident expert slots (261 lent during bulk prefill). Fixed profile, CPU misses, no placement
adaptation. Both arms use the same binary and greedy sampling. Candidate enables
`STRATA_NEXTN_PROMPT_CHUNK=1` and `STRATA_SCORES_THREAD=1`, independently of the unqualified
expert and dense experiments. The 64K pair ran control first; 128K ran candidate first.

The tape follows a cold code-reading/math request, a warm code append with a new question, and a
tool-result turn with an actual image encoded by the original projector. That tool call is supplied
by the harness; this is a native serving replay, not an OpenCode client benchmark. First ID excludes
engine startup and is not first visible HTTP/SSE text. Task wall for the vision row starts at the
engine submission, so separately account for image processing.

| Context / task | Fresh / reused IDs | PP tok/s, control → candidate | First ID s | Complete answer s |
|---|---:|---:|---:|---:|
| 64K cold | 65,536 / 0 | 265.49→268.64 | 246.903→244.032 | 247.699→244.964 |
| 64K warm | 491 / 65,571 | 249.62→245.07 | 1.999→2.043 | 2.367→2.462 |
| 64K vision tool | 121 / 66,079 | 126.85→121.73 | 0.987→1.034 | 1.034→1.086 |
| 128K cold | 131,072 / 0 | 256.67→268.15 | 510.727→488.860 | 512.159→490.349 |
| 128K warm | 492 / 131,135 | 238.99→245.63 | 2.097→2.041 | 2.515→2.471 |
| 128K vision tool | 121 / 131,644 | 125.28→124.38 | 1.002→1.012 | 1.047→1.059 |

All three answers are correct in both arms (`323`, `357`, and green). Exact ID counts are 36/18/2
at 64K and 64/18/2 at 128K. Cold 128K ends at the 64-ID cap; the two follow-ups reach EOS.
Acceptance at 128K is 30/33, 7/9, and 0/1 on both arms. Decode tok/s at 128K is 43.20→41.52 cold,
40.26→39.16 warm, 27.51→26.18 vision. Cold ID gap p50/p90 is 40.73/43.98→42.16/46.25 ms;
native W2 can deliver two IDs together, so ID gaps are not kernel-window timings. Do not claim a
decode or short tool-turn win.

At 128K the GPU selection phase falls **17.720→6.825 s**, and the host draft/progress callback
**27.695→19.693 s**. These overlap other timing buckets and must not be added to wall estimates.
Expert gate/up, down and dequant/gather still account for about **50.6%** of the candidate GPU
timeline. Guard sampled 2,109 MiB minimum free VRAM (2,008 MiB at 64K), and the paired 128K
workers report roughly 15.4 GiB peak RSS each with zero process swap. Host memory PSI full grew
2.25 s over the series. No runtime GPU stop.

Artifacts: `run/prefill-qualification/{bundle,guard-64k-bundle,guard-128k-bundle}`. For the
per-feature 4K/32K checks, replayed selected cells and exact saved state, see
[NextN](p4-nextn.md) and [QSA](p5-qsa.md).
