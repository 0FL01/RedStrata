Изучи последние коммиты RedStrata, текущий production Qwen4-35B-A3B (`qwen4exp`) на RX 6700 XT (gfx1031), предыдущие RECON, ledger и результаты prefill R&D.

Текущие ~270 t/s prefill считаю симптомом фундаментально неэффективной реализации. Исследовательский ориентир — 1000 t/s. Не принимай текущую архитектуру prefill за данность.

**Задача — не оптимизировать legacy pipeline бесконечно, а найти архитектурные причины низкой производительности и заменить неэффективную реализацию.**

## Доноры

Изучи свежий код, историю коммитов, PR, benchmarks и negative results:

- https://github.com/simplexai-labs/PolyStrata
- https://github.com/Niko1221/Strata
- https://github.com/ggml-org/llama.cpp

Особенно:

- PolyStrata `Engine::read()`, `moe_rows()`, `shared_ahead_`, `stage_wide_`, layer-major execution.
- PolyStrata `i8_mma.cuh`, `i8_mma.cu`, `i8_expert.cuh`, `mmq_own.cu`, коммит `3c82e58d` (RDNA2 native INT8 DOT4).
- Strata `prefill.cpp`, `stream_floor_rule.hpp`, readiness-aware grouping, staged fused execution.
- Strata `43881f14` (dense MMQ), `8f949956` (RDNA2 SGEMM).
- llama.cpp Vulkan quantized MMQ kernels как донор tiling, scheduling, LDS и register allocation.

Код доноров — только треть дела. Не занимайся слепым портированием. Основной профит должен прийти от низкоуровневого исследования на нашем железе и реальных весах.

## P0 — RECON / Roofline

Начни с фундаментального вопроса: почему RX 6700 XT читает Qwen4 с 3B active parameters всего на ~270 t/s?

Проведи профилирование production binary, напиши временные probes и benchmarks.

Разложи prefill на:

- Реальные FLOPS, integer operations, достигнутый compute throughput.
- PCIe H2D/D2H bytes, DMA bandwidth, overlap и exposed stalls.
- Повторные загрузки expert weights.
- Реальные expert multiplicities, tile utilization, padding, occupancy, VGPR, LDS.
- Dequantization, activation quantization, GEMM, MMQ, routing, HC, GDN.
- Фактически реализованный dispatch каждой матрицы и причины fallback.
- Стоимость native NextN, QSA и PLE.

Построй измеренный roofline и critical path. Определи, сколько миллисекунд на токен необходимо убрать для достижения 500, 750 и 1000 t/s.

Не путай суммарное время kernels с critical path. Не путай GPU busy с эффективной загрузкой вычислительных блоков.

## P1 — Replace chunk-major scheduler

Приоритетная архитектурная гипотеза.

Сейчас каждый T512 chunk проходит все 40 слоёв. Следующий chunk повторно загружает значительную часть тех же expert weights.

На 32K наблюдалось 419721 DMA expert uploads. Это потенциально сотни гигабайт повторного PCIe-трафика.

Изучи PolyStrata layer-major execution.

Раздели:

- Compute microbatch.
- Weight reuse span.
- Staging capacity.
- Attention/state progression.

Не увеличивай весь GPU scratch только ради увеличения reuse весов.

Проверь layer-major scheduling при неизменном вычислительном T512 и reuse spans 1024/2048/4096, дальше по результатам.

Проверь bounded residual spill в host RAM, double buffering, удержание expert weights одного слоя между microbatches и overlap загрузки следующего слоя.

Отдельно измерь stream-all при фиксированном T512. Затем T1024/2048/4096.

Сначала изолируй scheduler от арифметики. Не смешивай изменения batching, rounding и placement в одном эксперименте без отдельных controls.

Учитывай GDN recurrent state, HC residual streams, QSA causal ordering, PLE, native MTP, checkpoints, SAVE/RESTORE и STOP.

Если layer-major подтверждает существенный E2E профит, **заменяй chunk-major bulk-prefill scheduler для qwen4exp**. Не сохраняй старый scheduler исключительно ради возможности переключаться между двумя реализациями.

## P2 — Replace expert compute backend

Изучи новый PolyStrata grouped INT8 DOT4 backend для RDNA2.

Особенно `I8M_DOT4` и generic `gemm_iq_i8_grouped`.

Не тащи WMMA/MFMA assumptions на gfx1031. Используй native signed dot4.

Проверь реальные форматы Qwen4:

- IQ3_XXS.
- IQ3_S.
- IQ4_XS.
- Q4_K.
- Q5_K.
- Q6_K.

Replay captured real activations, real expert groups и original weight bytes.

Сравни существующий MMQ, FP16 dequant + rocBLAS и донорский grouped DOT4.

Исследуй:

- Quantize-once activations с indexed expert access вместо повторного quantization на каждое назначение.
- Fused SwiGLU + down activation quantization.
- Resident-direct и staged-direct expert products.
- Ragged grouping по фактическому числу routed rows.
- Tile geometry для Wave32.
- Повторное использование decoded weight tiles в LDS/registers.
- Уменьшение register pressure и wasted tile work.

Не оставляй all-or-nothing admission для expert layer. Gate/up и down должны независимо выбирать эффективный поддерживаемый product.

Один неподдерживаемый quantization format не должен отправлять весь слой в медленный fallback.

Если новый backend выигрывает, интегрируй его как **замену** старого prefill compute path для qwen4exp, а не как очередной слой условных экспериментальных dispatch.

## P3 — Replace inefficient dense projections

Предыдущий Dense MMQ screen проводился с выключенным K-quant gate. Это потенциально неполноценный эксперимент.

Проверь совместно `STRATA_DENSE_MMQ=1` и `STRATA_MMQ_KQ=1` с фактическим dispatch trace.

Изучи Q5_K/Q6_K dense products, HC down/inject/up, GDN projections, QSA projections, shared experts.

Проверь rocBLAS HS/BS fallback на gfx1031. Используй реальные shapes и captured activations, а не только synthetic square GEMM.

Исследуй shape-local dispatch, FP32-out solution tuning, native DOT4 dense products, fused dequantization и устранение повторных materializations.

Не ограничивайся существующими env flags. Если их реализация архитектурно неудачна, переписывай.

После успешной замены удаляй ненужный старый путь из qwen4exp prefill.

## P4 — Интеграция и новый roofline

После существенных изменений заново профилируй бинарник.

Утечка может переместиться с PCIe на GEMM, с GEMM на dense projections, с dense на attention.

Не продолжай оптимизировать старый bottleneck по инерции.

Собирай подтверждённые механизмы в единый эффективный prefill pipeline. Измеряй комбинацию, не складывай теоретические gains.

## REPLACE, а не накопление legacy

Мы работаем над своим форком. Мёртвый код нахер не нужен.

Не превращай движок в кладбище старых kernels, экспериментальных flags, дублирующихся dispatchers и fallback branches.

Временные прототипы и A/B switches допустимы во время R&D.

После qualification успешной замены:

- Удаляй superseded implementation для qwen4exp.
- Удаляй ставшие ненужными flags, buffers, allocations и dispatch branches.
- Упрощай call graph и memory lifecycle.
- Не сохраняй две реализации только ради исторической совместимости.
- Rollback обеспечивается предыдущим production binary и git history, а не бесконечным сохранением legacy paths.

Не удаляй shared code, который реально используется decode или другими архитектурами. Не ломай Flash-Next и параллельную работу над Inkling на 780M.

## Численная семантика

Разделяй exact scheduler changes и изменения арифметического backend.

Для scheduler требуй сохранения вычислительной семантики, IDs и state integrity.

Для MMQ/DOT4 исследуй также отличия от FP16/FP32 fallback: layerwise error, routing divergence, logits, greedy IDs и реальные graded tasks.

Не убивай перспективную архитектуру только из-за первого различающегося greedy ID в диагностическом эксперименте. Выясняй причину, масштаб и последствия расхождения.

Но не выдавай approximate path за exact и не ослабляй production quality gate самовольно. Если кратный прирост требует изменения численной семантики, представь измеренный trade-off для отдельного решения.

## Execution

План — GPS навигатор, а не рельсы. План мнём как глину (глиномес).

P0–P4 — карта гипотез, а не обязательная последовательность работ. Свободно меняй приоритеты по результатам экспериментов.

Работай автономно длинными циклами:

профилирование → гипотеза → временный прототип → benchmark → измерение → анализ → реализация → E2E → commit + push → новый baseline → reprofile.

Если профит детерминированно получен и квалифицирован — интегрируй замену в main, собирай production binary, закрепляй результат и двигайся дальше.

При неудачах выясняй, почему ожидания не подтвердились. Не зацикливайся. Не воскрешай отвергнутые гипотезы без новой измеренной предпосылки.

Не трать время на бюрократию. Не останавливайся после написания плана. Переходи от RECON непосредственно к реализации.

Benchmark prompts до 64K. Для итераций используй преимущественно 4K/8K/32K, 64K для E2E qualification. Production capacity остаётся 200K.

Сохраняй original UD-IQ3_S, Q8_0 KV, direct SSD Engram, native MTP W2, vision и совместимость с существующими сессиями.

GPU experiments через существующий guard. Временные probes держи отдельно, после RECON делай cleanup.

Используй сабагента `general` для независимого ревью архитектурных решений, parity и достоверности измерений.

Сделай копию этого промпта и своего плана в новую цель `H-qwen4-prefill-roofline-1k`. Документ с целью — глина. В эту глину записывай удачи, неудачи, измеренные потолки и причины изменения маршрута. Существенные findings заноси в ledger.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы.

В финале покажи накопленный E2E прирост, новый roofline, достигнутый prefill throughput, удалённый legacy code, неудачные подходы, оставшиеся физические и архитектурные ограничения и собранный бинарник.

Цель — не очередные +3% поверх неправильной архитектуры. Цель — найти и устранить фундаментальные причины низкого prefill.

Приступай к RECON.

и в main ветку слить и коммит пуш делать

## Уточнение после старта RECON

замеры на 64к контекста гонять, что бы время на тестах сэкономить

продолжить

## Уточнение после SSH RECON

> P0 FIX: текущий p1-span-1024-64k НЕ активирует layer-major scheduler.

Admission requires `--prompt-cache-every 0`; fix it in the private A/B or correct admission.
Run a short engagement smoke first, and explicitly reject an ineligible requested path with the
reason before prefill. The old span-control was chunk-major, not a scheduler result.

1. Investigate DOT4 watchdog with KFD USERPTR/SVM eviction/restore evidence and the earlier
   `H-rdna2-expert-upload-stall` mitigation. Layer 31 did not use DOT4; ~7.3 GiB process swap and
   no kernel fault do not attribute cause. Do not increase the watchdog.
2. The repeated `run_impl()` slices are a correctness prototype. Do not close layer-major on
   a result confounded by their setup, stream fences and lost PLE lookahead.
3. First test GPU-resident spans 1024/2048/4096 at fixed placement. At 4096 the carry + bank is
   112 + 256 = 368 MiB. Host spill is secondary.
4. Investigate ragged worklists using Vulkan RowMap as a scheduling donor; keep per-product arithmetic order.
5. Match Q4_K/Q5_K affine correction to the pinned MMQ contract. Isolate activation sums, scale
   precision and scheduling rather than changing them in one arm.
6. Keep exact and performance lanes separate, including retained-weight scheduling on both production
   arithmetic and fast combined MMQ. Do not infer the fast lane from bandwidth hidden by the legacy fallback.

Continue RECON → implementation → E2E → commit/push → reprofile. Replace only after qualification;
do not accumulate legacy branches or change the production quality gate.

## Следующая гипотеза: expert-major aggregation

After fixed-T512 retention, try merged expert rows within a layer-major span. Use the
[Strata donor at `067c61cde`](https://github.com/Niko1221/Strata/blob/067c61cde981cb20703cad2961608107b644a8a5/engine/src/prefill/prefill.cpp#L8452)
for the causal attention/GDN/HC/router boundary, not its expert-group sum. Separate T512
attention microbatches, expert compute batches, and weight lifetime. Preserve original route
slots, router-K reduction order, activation quantization and combine arithmetic; test J/tile
changes independently. Use bounded per-group work buffers rather than full-span GU/H/Dm
when possible. Combine with the ragged worklist after independent microbenchmarks.

The operator's combined-route SIM shows tile32 valid share 47.81/79.33/88.80/94.17% for
T512/span2048/span4096/span8192, with union H2D 1,288.553/366.528/188.671/95.938 GB.
It is not a GPU throughput result. Qualify reclaim policy independently to stabilize the
baseline; do not assign driver stalls to kernel regressions. Independently investigate exact
multi-row NextN MMVQ first (`draft_input_q4`, `block_rows`, `draft_rows`), with chronological
index and KV commit, and fused FP16 tile decode with FP32-output DOT2 after inspecting real
rocBLAS ISA. DOT2 is not presumed exact. Keep original UD-IQ3_S; the donor's Compact/Balanced/Ultra
and standalone WMMA route are not hardware/model substitutions. Use `general`, qualify before
REPLACE, commit/push and reprofile; the production quality gate is unchanged.
