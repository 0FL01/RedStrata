# Loop-Behind and depth scheduling source notes

Source inspection only; no donor GPU runs. Local, gitignored checkouts and PDF
copies are in `.artifacts/`. These are three distinct execution contracts:
Loop-Behind changes decode readout and KV semantics; RLT WCPB schedules full-depth
prompt work across a diagonal; RLT's decode pipeline verifies shallow guesses.

## LoopBehind

[`XijieGo/LoopBehind` at `c38cc76afbadce062191906719930756905a5a5a`](https://github.com/XijieGo/LoopBehind/tree/c38cc76afbadce062191906719930756905a5a5a),
1 December 2026. Gong and Wang, [Loop Behind](https://xijiegong.com/loopbehind.pdf),
§4, Algorithm 1, Appendix F/G. Downloaded PDF SHA-256:
`cec27afc01c01046d8eddd0a8deae3517c41e1a74ed89b99042bbc03b8fe4ede`.

- At W3, chronological rows `(t−2, pass 3), (t−1, pass 2), (t, pass 1)`
  traverse the same physical Core. At each layer they overwrite one recurrent
  KV plane; newer queries see the newly written older rows. Prelude and Coda
  only run for `t`, which produces `t+1` after its first pass. Normal prompt
  prefill runs full native depth in `last_loop` mode; the decode queue fills
  from empty. Appendix F's mathematical equivalence is to serial **LB** under
  that same readout and cache rule. [Reference write/read](https://github.com/XijieGo/LoopBehind/blob/c38cc76afbadce062191906719930756905a5a5a/vllm-plugin/src/loop_behind/reference/loop_behind_ref.py#L54-L69),
  [normal prefill and decode transition](https://github.com/XijieGo/LoopBehind/blob/c38cc76afbadce062191906719930756905a5a5a/vllm-plugin/src/loop_behind/reference/loop_behind_ref.py#L162-L220),
  [sparse model forward](https://github.com/XijieGo/LoopBehind/blob/c38cc76afbadce062191906719930756905a5a5a/vllm-plugin/src/loop_behind/overlay/patches.py#L930-L951).
- The plugin overlays five vLLM V1 files. The pinned vLLM 0.26.0
  [`ffd46bfab2128bb84146050e98b51a617c6575ab`](https://github.com/vllm-project/vllm/commit/ffd46bfab2128bb84146050e98b51a617c6575ab)
  lacks `dory.py`; the published [Dory support patch](https://github.com/XijieGo/LoopBehind/blob/c38cc76afbadce062191906719930756905a5a5a/dory-interventions/dory-support.patch#L142)
  supplies it. The patch applied to that source with `--fuzz=0`; `doctor`
  passed 5 overlay syntax and 4 spec-self symbol checks. Eleven CPU tests passed,
  four Torch tests skipped. Measured execution uses PyTorch 2.11, CUDA 13,
  H100 FA3 Split-KV, `torch.compile` and full CUDA Graphs. LB explicitly rejects
  prefix caching, concurrent speculation, resumed/externally cached requests,
  and preemption. The published GPU correctness script also imports an external
  [`dory_cpu`](https://github.com/XijieGo/LoopBehind/blob/c38cc76afbadce062191906719930756905a5a5a/vllm-plugin/scripts/verify_gpu_correctness.py#L23-L49);
  it and the frozen timing `corpus.npy` are absent from the checkout.
- Dory 4B, 8K/B32 on H100: LB-3 scored 47.0% at 1.060× L1 decode time;
  native L3 `last_loop` scored 47.7% at 1.893×. The 2.50–2.56× result is
  LB-4 on H100 at 8K/B64, 16K/B32 and 32K/B16. FLOPs remain; savings come
  from shorter serial depth and sharing weight/KV reads. Huginn's 1.75×
  single-request result (readout 8 of 16) is in the paper, but its implementation
  was not found in the repository. Ouro did not show the same asymmetry.
  Neither paper nor checkout qualifies Inkling or HIP.

## vllm-rlt

[`InferMatrixLab/vllm-rlt` at `4821d47cec92aa1d7d2ec4be5f589d19b2794ae3`](https://github.com/InferMatrixLab/vllm-rlt/tree/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3),
[Inkling merge #214](https://github.com/InferMatrixLab/vllm-rlt/pull/214), 24 November.
The v0.2.0 tag (`c08b9d79834bb8b4ff283b15bae2c14c559f6b52`) predates this merge.
[CDB paper, arXiv:2608.09444v2](https://arxiv.org/abs/2608.09444v2) §§4–7
covers depth-aware batching, KV and exit lookahead. Its H100 Ouro/Huginn
results are separate from #214's RLT Inkling receipts.

- [WCPB worker contract](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/docs/split-prefill-wavefront.md#L61-L120):
  a ready `(chunk, depth)` depends on the preceding depth's hidden and its own
  depth's causal prefix. The scheduler calls Core once on mixed depths and
  owns per-depth frontiers; an independent `chunk_size × total_ut_steps`
  hidden ring retires full-depth chunks in order. KV stays depth-specific;
  `SHARED` is rejected. [Task selection](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/core/scheduler.py#L972-L1097),
  [metadata by `(request, depth)`](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/worker/metadata.py#L242-L314),
  [diagonal and ring reuse test](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/tests/test_split_prefill.py#L817-L864).
- [Inkling Core](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/models/inkling2mini.py#L442-L493)
  packs prelude, cross-pass message bank and first/later flag per row; the
  attention and short conv history are per pass. Interior prompt rows get
  [Coda history without LM-head readout](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/worker/model_runner.py#L680-L704).
  General RLT is standalone, but Inkling imports [vLLM NVIDIA Inkling ops](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/kernels/inkling2mini.py#L13-L49)
  tested at [`3146a9df41403b8fc30234259444d205974982dd`](https://github.com/vllm-project/vllm/commit/3146a9df41403b8fc30234259444d205974982dd),
  including FA4, FlashInfer TRT-LLM expert matmul and short conv. It requires
  SM10x, BF16 model path/KV and an NVFP4/MXFP8 safetensors checkpoint. Fixed
  uses three passes; VarLoop configures depth at startup. Native Inkling path
  is single stage, without prefix caching or preemption. Its
  [decode pipeline](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/docs/async-speculative.md#L971-L1009)
  uses greedy target verification, per-depth state, and rejection of dependent
  candidates. It leaves output parity across low-precision batch shapes open.
- #214 reports WCPB alone on B300 VarLoop T3: 621.2→781.6 output tok/s on
  W3 C16 (4096 inputs, chunk 256, row budget 1024) and 3142.0→3152.7 on W7 C32.
  These measure different workload shapes and do not establish HIP W1 gain.

## Implications for PolyStrata

- P1 should hold histories fixed when contrasting readout at passes 1/2/3,
  then test recurrent KV and convolution changes independently. Shared Core
  weights do not make histories interchangeable. PolyStrata's pass transition
  restarts the residual from prelude and snapshots two message-bank rows;
  [the dependency graph](../arch-decode-recon/loop/loop-dependency-graph.md)
  shows exactly when these rows can be published. The W1 Coda chosen at a given
  depth also determines its causal Coda history.
- P2 can share physical projection/weight loads while preserving per-row bank,
  visit, absolute position, KV and convolution data. RLT WCPB gives a known-input
  diagonal for doing this without changing the model. In single-sequence
  autoregressive W1, the newest token still depends on the prior readout; moving
  later passes behind it requires an altered readout/visibility policy or a
  verifier with transactional commit. Price weight reuse on actual cross-pass
  expert IDs before borrowing Dory's H100 throughput estimates.
- If jointly executing a reference Coda, RLT's [ordered Coda pair](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/models/inkling2mini.py#L525-L532)
  is evidence for batching projections/MoE with separate metadata. Its draft
  reads ordered target history; a native LoopCD reference Coda must retain its
  own causally populated KV and conv history.
