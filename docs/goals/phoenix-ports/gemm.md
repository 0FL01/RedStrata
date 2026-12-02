# Phoenix small FP32 GEMM port

**Private pilot measured on Phoenix.** In a real 4K read there were 320 eligible calls
and **31,973,760 bit-identical FP32 output words** when switching to the donor kernel.
Fresh 4K prompt throughput in ABBA order was **278.3 / 287.1 / 286.5 / 281.6 tok/s**.
Both comparisons preserved all 32 IDs, with 2670 resident + 402 UMA experts. These are
pilot numbers, not results from an installed service.

## Exposure and candidate

The RDNA2 gate is one group, at least 512 rows, and `2304→24/32/64` or `4608→64`.
`Inkling2::load_layer()` and `Engine::upload_as()` put these projections on the F32
path even when the GGUF's routed experts use mixed quantization. Source predicts, per
eligible prompt batch in the unchanged 48-visit path:

| Shape | Source call | Expected calls |
|---|---|---:|
| `2304→24` | `attn_sink_proj` in every visit | 48 |
| `2304→32` | dynamic K/V convolution projections in eight global visits | 16 |
| `4608→64` | three attention control streams and FFN control in 24 message visits | 96 |

The dispatch trace confirmed these counts at both 2048 and 2047 rows (320 total).
There was no `2304→64` hit. W1 and short verifier
windows do not reach the 512-row gate. The earlier Phoenix experiment on `2304→384`
[relative projection](../rdna3-native-prefill/experiments.md#ordered-fp32-relative-projection)
changed rocBLAS arithmetic and is outside this candidate.

The pilot reuses the donor K64-prefetch `gemm_small_2x2_kernel()` as-is. The tested
shapes' current target is `gemm_small_kernel()` (`n_out <= 64`); both accumulate each
output with an FP32 FMA in increasing K order.
In a local TheRock build including gfx1103, the stock and donor kernels declare,
respectively, **64 and 121 VGPRs**, **25 and 42 SGPRs**, **10,400 and 12,480 bytes LDS**,
and **256 and 128 threads** per workgroup. Both declare wave32, no scratch, no spills.
Those are ELF metadata; fewer waves and greater register use do not predict a speedup.

Local validation: the trace, verifier, and timing overlays all compiled and relinked
against the existing RDNA3 TheRock build (`gfx1100` through `gfx1103`). All overlay
markers also matched the current checkout. A CPU-only smoke test exercised the four
driver modes with fake engine/profiler receipts; it did not run inference.

## Guarded reproduction

Place [`gemm-build.py`](gemm-build.py) and [`gemm-run.py`](gemm-run.py) under the private
Phoenix root `~/.cache/opencode-tmp/opencode/polystrata-runs/phoenix-ports/gemm`.
Use the pristine gfx1103 build that matches the actual W1 worker. The last [receipt](../rdna3-loop-behind/closure.json)
records `48b48d298a16-gfx1103`, SHA256 `f8dcfebc36a0888375d76f40a00a35ab92b2c543fedf7db5f1911cc8eb013cbf`,
from `rdna3-swa-hot/final-build-48b48d298a16/build`. Verify the live ELF and model before
using that baseline. The relinker changes only `kernels.cu.o` and puts the source, object,
and worker in a new private subdirectory.

On Phoenix, run the dispatch trace first:

```bash
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
g=$r/phoenix-ports/gemm
build=$r/rdna3-swa-hot/final-build-48b48d298a16/build
stock=$HOME/.local/libexec/strata/48b48d298a16-gfx1103/strata-poly
guard=$r/rdna3-loop-behind/src/run.sh
p4=$r/redstrata-recon/prompt-4096.ids
p8=$r/rdna3-exact-engine/prompt-8192.ids

cmp "$stock" "$build/strata-poly"
python3 "$g/gemm-build.py" "$build" "$g/build-trace" trace
bash "$guard" ../phoenix-ports/gemm/trace-4k-01 python3 -B "$g/gemm-run.py" \
  trace "$g/build-trace/strata-poly" "$p4"
```

The `../phoenix-ports/gemm/…` argument is relative to the guard's `rdna3-loop-behind`
directory. It keeps logs, guards, and service-restoration receipts under the GEMM root
while using the same lock and the existing stop/recovery/start procedure. The guard
provides the actual GSQ-RCO-IQ3_S model and live kernel flags; the driver adds 200K
capacity, batch 2048, reserve 3072 MiB, frozen experts, Q8_0, eight threads, W1, no draft,
and greedy decoding.

If the trace has eligible calls, use the separate verifier before timing:

```bash
python3 "$g/gemm-build.py" "$build" "$g/build-verify" verify
bash "$guard" ../phoenix-ports/gemm/verify-4k-01 python3 -B "$g/gemm-run.py" \
  verify "$g/build-verify/strata-poly" "$p4"
cmp "$g/trace-4k-01/trace.ids" "$g/verify-4k-01/verify.ids"

python3 "$g/gemm-build.py" "$build" "$g/build-ab" ab
bash "$guard" ../phoenix-ports/gemm/profile-4k-01 python3 -B "$g/gemm-run.py" \
  profile "$g/build-ab/strata-poly" "$p4"
bash "$guard" ../phoenix-ports/gemm/ab-4k-01 python3 -B "$g/gemm-run.py" \
  ab "$g/build-ab/strata-poly" "$p4" --stock "$stock"
bash "$guard" ../phoenix-ports/gemm/ab-8k-01 python3 -B "$g/gemm-run.py" \
  ab "$g/build-ab/strata-poly" "$p8" --stock "$stock"
```

The verifier compares every output word using actual live weight and activation
pointers against the current kernel on the same stream. The timing build has no
output comparison, tracing or added buffers. `profile` checks that the donor kernel
replaces the corresponding stock launches one-for-one. `ab` records adjacent AB/BA
pairs, A/A drift, TTFT, decode and the first differing greedy ID if any. It requires
matching frozen resident/UMA counts; compare the trace and verifier residency lines
too. These checks do not fingerprint individual expert slots. Record the model hash
from the live model receipt (or compute it once outside timing), and check both guard
`stop-reasons.json` files and `service-restored` before interpreting a run.

## Integrating a winner

Stop if there are no eligible calls, if any FP32 word or greedy ID changes, or if
the untraced improvement does not clear both the adjacent-pair controls and A/A
drift. If aggregate performance is mixed, `--mode sink`, `--mode kv`, or
`--mode control` isolates a shape. Confirm a repeatable winner on representative
fresh and restored appends, including the 2047-row tail, and measure live HTTP TTFT
before rollout.

The release candidate uses the existing `STRATA_HIP_SMALL_GEMM_2X2=1`, restricted on gfx1103 to the three measured shapes in the table and exactly 2047 or 2048 rows; the RDNA2 rules are unchanged. Link against the production base objects including the deployed trim object, not the trace executable:

```bash
python3 "$g/gemm-build.py" "$build" "$g/release" integrated --source "$g/kernels.cu" \
  --trim-object "$r/phoenix-ports/trim/release-final/engine.o"
```

Use `--integrated` in the profile and untraced arms to toggle the actual release flag.
