# 1.25-bit sign-and-scale shadow experts

**CPU verdict:** keep the implementation for the guarded leaf check, but do not assume broad binary substitution can preserve quality. With the same routed IDs on the two full layer-0 Ablit49 captures, replacing all eight experts changed the weighted MoE output by **79.7% / 79.2%** relative L2. Replacing just the weakest changed it by **13.7% / 6.9%**; dropping that expert changed it by **16.2% / 8.2%**. The target-derived Q3_K gate/up control was **2.2% / 1.6%** for the same weakest pair. These are expert-sum errors, not logit differences.

| Routed Ablit49 inputs | Gate p50 | Up p50 | SiTU p50 | Expert output p50 / p90 |
|---|---:|---:|---:|---:|
| 141 real prefill pairs at physical L0 | 53.9% | 56.5% | 70.3% | **81.7% / 85.0%** |
| 24 later-layer input-shape controls | 60.0% | 59.6% | 76.8% | **86.1% / 87.8%** |

On one pinned 5700X core, packing one whole expert took **14.8 ms median** (p10/p90 14.6/15.1 ms, 22 experts; includes dequantization and output allocation), about 45 seconds of single-core conversion for 3,072 experts if the sample scales. The independent scalar sign expert with warm weights took **1.48 / 1.81 ms** at L0 expert 5 and L11 expert 64. These are CPU oracle costs (including two input quantizations, SiTU, and both products), not GPU latency. The updated CPU run took 10.35 s wall and 59.2 MiB peak RSS. The commands in [the CPU report](shadow_probe.md#reproduce-cpu-only) now record `sign` rows, `sign_pack` (milliseconds) and `sign_cpu` (microseconds). Receipts: `~/.cache/opencode-tmp/opencode/polystrata-runs/shadow-dec03/sign/`.

## Scratch integration

Include [`sign-host.inc`](sign-host.inc) at global scope in the C++ engine file. It provides the packer, sizes and the declaration of the HIP launch. Include [`sign-device.inc`](sign-device.inc) at global scope in **one** HIP translation unit; both files use `strata::poly`.

```cpp
std::size_t lab_sign_bytes(int ni, int no);
void lab_sign_pack(const uint8_t* src, int ggml_type, int ni, int no, uint8_t* dst);
void lab_sign_slots(const kernels::MmvqSlots& s, int count, int ni, int no, void* stream);
```

- The format is little-endian. `G=(ni/64)*no`. First `8*G` bytes: consecutive `uint32_t` masks, one per 32 weights, low bit first within each 32. Next `2*G` bytes: one FP16 `mean(abs(raw_dequant_weight))` per 64 weights. Sign bit 1 is positive. One scale is shared by the two neighboring masks of a group. This is the least-squared-error scale for a fixed sign, before FP16 rounding. Negative values are reconstructed as `−scale`. Zero sign is immaterial for a zero-scale block.
- `lab_sign_pack` reads GGUF rows as stored; it does **not** absorb the NVFP4 per-expert multiplier. SiTU must keep multiplying gate and up outputs by their original scales before applying the nonlinearity. Keep route weighting and any separate down scale in the existing consumer. No GGUF modifications or imatrix dependency.
- `ni` in the HIP leaf is 2304 (gate/up) or 1152 (down); `no` may be 2304 for the joined matrix, or 1152 for a gate or up packed independently. A joined pack is a single matrix whose scale plane starts **after all joined sign words**; its up half is not a standalone pack. If dispatching gate and up separately, pack each separately and pass its own base. Every base in `s.w`, `s.x`, and `s.y` must be at least four-byte aligned. Inkling's packet sizes are multiples of four with no tail padding: joined gate/up **829,440 B**, down **414,720 B**, whole expert **1,244,160 B = 1.187 MiB**.
- `s.x` is a native contiguous Q8_1 row, 36 bytes/32 activations, no padding. Its second half is the FP16 sum of the **original** inputs, which this product ignores; each sign dot uses the signed quantized bytes and FP16 activation scale. Each `s.y[i]` receives `no` FP32 values. One launch covers 1–32 entries and enqueues on `stream`; pass the actual worker stream. Caller gates on `kernels::gfx_arch_is_rdna2()` / Wave32 once, rather than doing device queries on every launch.
- The full routed sign payload is **3,645 MiB**; a flat 768 MiB can hold **647** raw slots before arena/descriptor overhead. At 199K, 3,645 MiB plus dense weights and global Q8 is already **8,108 MiB**. An 8,470 MiB (8.27 GiB) worker envelope leaves only **362 MiB** for the old 85 MiB SWA, recurrent state, scratch, stage, allocator overhead and original hot experts. A bank sized to hold all cold candidates at short context still needs a real reclaim policy when KV grows.

## Guarded HIP leaf check

The standalone [`sign-check.hip`](sign-check.hip) links and builds for `gfx1031`. The emitted kernel uses signed `v_dot4c_i32_i8`, Wave32, 46 VGPR for GU / 28 for down, no LDS and no scratch. All 16 mask-nibble expansion values were checked against scalar ±1 bytes on CPU. There was **no GPU execution** in this check. The driver validates every output and inactive/guard word at every `count=1..32`, with 32 different Q8_1 inputs and eight repeated packed weight pointers per shape. It compares with an independent FP64 scalar sum of the packed model and activation codes, with a roundoff bound. The driver uses seeded Q4_0 and Q5_1 source bytes; model error above used actual Ablit49 bytes and activations. It reports warm HIP-event time at counts 1/2/4/8/16/32, with no transfer or SiTU in the time.

From the repo root, with the vendored ROCm environment and CPU archives:

```bash
H=docs/goals/native-verifier-shadow
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs/shadow-dec03/sign
SDK=$PWD/.venv/lib/python3.13/site-packages/_rocm_sdk_devel
CORE=$PWD/.venv/lib/python3.13/site-packages/_rocm_sdk_core
"$SDK/llvm/bin/clang++" --rocm-path="$SDK" \
  --rocm-device-lib-path="$SDK/lib/llvm/amdgcn/bitcode" \
  --offload-arch=gfx1031 -std=c++20 -O3 -Wall -Wextra \
  -Iinclude -Ithird_party/llama.cpp/ggml/include "$H/sign-check.hip" \
  build-poly-hip/ggml/src/libggml-cpu.a build-poly-hip/ggml/src/libggml-base.a \
  -L"$SDK/lib" -Wl,-rpath,"$SDK/lib" -Wl,-rpath,"$CORE/lib" \
  -lamdhip64 -lgomp -pthread -ldl -o "$R/sign-check"
python rdna2-rnd/scripts/run_guarded.py --output "$R/guard-leaf" -- "$R/sign-check"
```

The guarded RX 6700 XT replay passed all output and guard checks (maximum absolute error `7.73e-7` GU and `6.01e-7` down). Warm HIP-event µs, no transfer or SiTU:

| Slots | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Joined GU | 8.24 | 12.05 | 26.60 | 38.05 | 71.61 | 138.89 |
| Down | 7.91 | 10.35 | 15.58 | 29.94 | 55.59 | 107.11 |

The [engine trial](../2026-12-03-native-verifier-shadow.md#p2-gpu-shadows-displaced-useful-originals) exposed the cost of the new memory tier: replacing a large fraction of the working set saved host time but changed early argmaxes; buying a smaller GU-only tier with exact slots did not beat W1. Do not select either by the leaf timings alone.
