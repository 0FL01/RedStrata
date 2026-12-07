# GOAL: H-qwen4-prefill-strata-native-i8-gfx1031

Приступай к новой кампании R&D на RX 6700 XT.

Рабочий репозиторий:

/home/stfu/ai/agent-frameworks/PolyStrata

Хост phoenix, Radeon RX 6700 XT gfx1031, Ryzen 5700X, 32 GiB RAM, 12 GiB VRAM, ROCm 10.2 / LLVM 24.

Актуальная модель Qwen4-35B-A3B-UD-IQ3_S-Abliterated-Multilingual-v2, native MTP W2, Q8_0 KV, 200K capacity, direct SSD PLE.

Цель — перенести и адаптировать высокопроизводительные prefill implementations из актуальной Strata, специализированные под RDNA2.

Текущий prefill около 1000–1070 tok/s. Milestones 1200 → 1500 → 2000+ tok/s. Это исследовательские ориентиры, а не ограничения.

Действуй максимально агрессивно. Риски экспериментальных архитектурных подходов приняты. Не держись за generic MMQ, если можно построить более эффективный native backend.

При этом учитывай опыт numerical stabilization на Radeon 780M. Не повторяй ошибки с FP16/BF16 representation, operand rounding и молчаливой дивергенцией state.

## P0. Используй уже проведённый RECON

Я уже провёл RECON, GPU experiments и собрал работающий HIP prototype на твоём железе.

Артефакты:

~/.cache/opencode-tmp/opencode/polystrata-runs/recon-strata-rdna2.dK3VW0/

Изучи README.md, screen1792.py, screen8192.py, tile-probe/probe.cu, tile-probe/rebuild.sh и реальные guard receipts.

Прототип собран под gfx1031, ROCm 10.2 / LLVM 24.

Репозиторий и production deployment не изменялись. Сервис оставлен остановленным, как был.

Также изучи:

https://github.com/0FL01/RedStrata/blob/main/docs/goals/ledger.md

https://github.com/0FL01/RedStrata/blob/main/docs/goals/H-qwen4-prefill-roofline-1k/README.md

https://github.com/0FL01/RedStrata/blob/main/docs/goals/H-qwen4-prefill-roofline-1k/dot4-replay.md

https://github.com/0FL01/RedStrata/blob/main/docs/goals/H-qwen4-decode-roofline/README.md

https://github.com/0FL01/RedStrata/blob/main/docs/goals/H-qwen4-uma-stabilization-cleanup-gfx1103/README.md

Переиспользуй предыдущие real-weight captures, routed tapes, microbenchmarks и donor clones. Не начинай исследование с нуля.

Основной свежий upstream benchmark:

https://github.com/Niko1221/Strata/issues/8438

RX 6800 XT, тот же Ryzen 5700X, Strata 0.1.74.1:

- Qwen4 UD-Q4_K_XL: 1893 PP.
- UD-IQ3_XXS: 1386 PP.
- T1024 → T8192: 1320 → 1891 PP на K-quants.
- FP16 KV против int8: +10.4% PP на 18.3K.
- rocBLAS tuning не дал измеримого E2E выигрыша.

Не воспринимай эти цифры как прямое сравнение с нашим GGUF и hardware. Изучи причины.

## P1. OWN-I8 — основной архитектурный рывок

Донор:

https://github.com/Niko1221/Strata/tree/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800

Локальный clone уже есть:

~/.cache/opencode-tmp/opencode/polystrata-runs/H-qwen4-decode-roofline/donors/Strata

Особенно изучи:

https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/src/kernels/cuda/i8_expert.cuh

https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/include/strata/kernels/i8_expert_rule.hpp

https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/include/strata/prefill/i8_group.hpp

https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/src/prefill/prefill.cpp#L6632

https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/src/kernels/cuda/iq_kernels.cu

https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/src/kernels/native_i8_parity.cpp

Upstream OWN-I8 уже измерялся непосредственно на RX 6700 XT, показывая 1.10–1.35× относительно MMQ на отдельных Flash-Next MoE layers.

Это специализированный backend для архитектур без matrix cores.

Основная архитектура:

- Прямое чтение весов из existing expert cache/ring slots.
- Без промежуточного grouped weight gather.
- Activation quantization один раз на token, без размножения backing по routed entries.
- 64 weight rows × 32/48/64 token entries.
- Double-buffered LDS K panels.
- Decode-once weight unpacking.
- DOT4 с reuse между routed rows.
- Device-side compact tile list.
- Fused gate/up/SwiGLU/Q8 epilogue.
- Down projection непосредственно в original destination rows.
- Few-rows grouped fallback.

Нам нужно перенести сам механизм, а не просто добавить STRATA_EXPERT_I8.

### P1.1. Форматы нашей модели

Я прочитал реальные GGUF headers.

40 trunk layers:

- 8 слоёв: IQ3_XXS gate/up, IQ3_S down.
- 16 слоёв: IQ3_S gate/up, IQ4_XS down.
- 16 слоёв: IQ4_XS gate/up, Q4_K down.

Геометрия 2048 × 512.

В исследованном upstream i8_d_type не покрывает IQ3_S и IQ4_XS down. Q4_K down добавлен в:

https://github.com/Niko1221/Strata/commit/a389331b93b491944b18bc710022113bd6611e26

Следовательно, начать можно с IQ4_XS / Q4_K layers, но конечная цель — все 40 trunk layers.

Расширяй down implementations для IQ3_S/IQ4_XS, используя уже существующие декодеры weight blocks.

Не ограничивайся добавлением двух case в dispatch. Проверь scales, shape, LDS sizing, output layout, scatter, tails, partial tiles и все host admission predicates.

### P1.2. Арифметика

OWN-I8 использует собственный activation image: FP32 scale + 32 INT8 codes, 36 bytes.

Это не универсально тот же численный контракт, что pinned MMQ.

Особенно внимательно исследуй:

- D4 / DS4 activation layouts.
- FP32 и FP16 scale rounding.
- Q4_K affine minimum.
- Original activation sum vs quantized-code sum.
- Integer scale application.
- FMA contraction.
- Accumulation order.
- SwiGLU → activation quantization.
- Exceptional inputs, signed zero, subnormal, nonfinite.

Переиспользуй предыдущий exact affine replay из H-qwen4-prefill-roofline-1k.

Цель — построить максимально эффективный exact относительно текущего MMQ контракт. Если donor arithmetic отличается, сначала изолированно измерь и объясни это.

Не выдавай корректную реализацию другой арифметики за bit-exact.

Сделай real-weight leaf benchmarks на исходных GGUF и captured activations/routes. Затем полноценную integration qualification.

Используй @general для независимого arithmetic review.

## P2. Grouped DOT4 backend и LLVM 24 codegen

Дополнительные доноры:

https://github.com/simplexai-labs/PolyStrata

commit df2c3ff30, предыдущие DOT4 replays.

https://github.com/leapdragon/vllm-rdna2-qwen/tree/160184aa5cc12de3886e1e7e7ade34bf2df25c37

https://github.com/leapdragon/vllm-rdna2-qwen/blob/160184aa5cc12de3886e1e7e7ade34bf2df25c37/vllm/model_executor/layers/fused_moe/rdna_w4a8_moe.py

https://github.com/leapdragon/rdna2-v620-architecture-guide/blob/7298fb9ca46760a2ae4901b14d1f66d8122d4278/01-silicon.md

https://github.com/edwinbrowwn/llama.cpp-rdna2

Не переносить Triton backend целиком. Изучай ISA, tile geometry и scheduling.

В нашем ROCm 10.2 trace более 99% MMQ времени приходится на kernels с 224–256 VGPR.

Исследуй:

- Register pressure.
- Smaller K panels.
- LDS bank conflicts.
- Weight-stationary scheduling.
- v_perm_b32 и packed signs.
- v_dot4 вместо лишней последовательности v_mov + v_dot4c.
- Software pipelining.
- Global address-space loads, VMEM/LDS dependencies.
- Occupancy и число реально активных waves.
- Instruction issue throughput.

Измерь собственный sustained DOT4/DOT2 roofline на gfx1031, не ориентируйся только на theoretical peak.

Профилируй реальный Qwen4 dataflow.

### P2.1. Не зацикливайся на generic MMQ tile picker

Я уже собрал и запустил prototype выбора typical routed width и ragged tile list на LLVM 24.

На двух реальных слоях с объединёнными маршрутами span4096:

Layer 8: stock около 18.8 ms, typical+ragged 18.58 ms.

Layer 16: stock 18.99 ms, typical+ragged 18.61 ms.

Все FP32 outputs bit-exact.

J16/24/32 на этих больших groups проигрывают J64.

Следовательно, generic ncols_opt — небольшой дополнительный рычаг, не основная архитектурная оптимизация. Перепроверь его на реальных T4096 routes и коротких warm appends, но не трать на него всю кампанию.

## P3. Memory lifecycle — разблокировать T8192

Upstream Q4_K_XL на RX 6800 XT эффективно работает с prefill8192.

Наш актуальный T8192 не прошёл GPU guard даже при expert-cache1792:

prompt path allocates its own buffers (no cache slots to borrow)

free VRAM 826.89 MiB при guard floor 1536 MiB.

T4096 при тех же настройках оставлял порядка 2.6 GiB свободной VRAM.

ТЕБЕ нужно выяснить, почему large-chunk path не переиспользует expert-cache backing.

Исследуй:

- plan_lend.
- Scratch lifetime.
- Grouped GU/H/Dm buffers.
- Cache-slot lending.
- PP→TG phase ownership.
- Bounded expert contribution buffers.
- Release/recreate или aliasing disjoint scratch regions.
- Reuse of direct slot pointers through OWN-I8.
- Chunk geometry и внутренние microtiles.

Не обязательно хранить activation buffers всех 8192 tokens одновременно, если вычислительный schedule позволяет ограничить рабочий набор.

Не снижать GPU guard. Не уменьшать 200K capacity для демонстрации красивого prefill результата.

Сначала сохрани арифметику и state semantics, потом исследуй увеличение T4096 → 6144 → 8192.

У upstream иная KV residency policy: FP16 KV, только 32768 cells в VRAM, остальные в pinned RAM.

Изучи механизм и его цену. На нашей 32 GiB RAM, с известными KFD eviction incidents, слепо переносить host KV offload нельзя.

Основной baseline Q8_0 KV сохраняем.

## P4. Забрать exact implementations из Radeon 780M

У нас уже есть подходящие реализации после stabilization campaign.

https://github.com/0FL01/RedStrata/commit/eef6c8e0

Двухколоночный FP32 GDN recurrence.

https://github.com/0FL01/RedStrata/commit/516a70eb

Exact-order packed Q4 prefill attention.

https://github.com/0FL01/RedStrata/commit/b8ee8502

Direct FP16→Q8_1 activation quantization и shared xq.

Изучи, какие механизмы уже есть в main и какие ограничены gfx1103.

Я провёл предварительный GPU screen на одинаковых 8192 fresh tokens, T4096, expert-cache1792, capacity200K:

- Control: 1068.94 PP.
- GDN_HEAD=1, GDN_PP=2, GDN_CONVL2=1, GDN_NOY=0: 1110.72 PP.
- DENSE_MMQ_F16_DIRECT=1: 1087.81 PP.
- HIP_PROMPT_F16=1: 935.60 PP, output IDs изменились.
- GDN + direct quantization: 1016.11 PP.
- Повторный control: 715.23 PP.

Слишком большой A/A spread, поэтому ни один E2E выигрыш ещё не квалифицирован.

Но GDN и direct quantization сохранили все 32 IDs и acceptance в соответствующих arms.

Перепроверь GDN отдельно, исследуй numerical contract и фактическое engagement. Не включай глобальный HIP_PROMPT_F16 ради подражания upstream.

На gfx1031 оптимизируем FP32 SIMT, DOT2, DOT4, packed loads и reduction order. WMMA отсутствует.

## P5. QSA prefill и dense projections

Доноры:

https://github.com/leapdragon/vllm-rdna2-qwen/blob/160184aa5cc12de3886e1e7e7ade34bf2df25c37/vllm/models/qwen4_exp/amd/ops/qsa.py

https://github.com/leapdragon/vllm-rdna2-qwen/blob/160184aa5cc12de3886e1e7e7ade34bf2df25c37/vllm/model_executor/layers/rdna_w8a8_dense.py

https://github.com/ikawrakow/ik_llama.cpp/pull/2913

На ROCm 10.2 сохранённый 32K trace p20-102:

- Prefill 31.28 s.
- MMQ 15.63 s.
- QSA attention/scoring/selection/merge около 4.86 s.
- GDN recurrence и подготовка около 2.84 s.
- FP16→FP32 + quantization около 1.78 s.
- HC norm/mix/write около 1.89 s.
- Grouped copying около 0.50 s.

Нужен новый профиль после OWN-I8 integration.

Исследуй Q8_0 packed attention, register reductions, reuse selected KV cells, compact tile processing, exact QSA selection.

DOT4 QK scoring через INT8 query исследуй отдельно как другой arithmetic contract.

Не допускай изменения weighted cell budget, causal masking и tie semantics.

Для dense projections исследуй FP16→Q8 directly, shared activation backing, exact dense DOT4 tiles, HC-specific geometry и fused epilogues.

Сравни QSA/GDN/HC с актуальной Strata. Изучай фактически используемые kernels, а не просто наличие реализации в исходниках.

## Как работать

ТЫ исполнитель R&D, а не агент по составлению планов.

Максимум 2 @general одновременно.

Используй @general для глубокого параллельного RECON, независимого прототипирования и ревью арифметики/ISA/memory lifecycle.

Во время планирования ТЕБЕ нужно профилировать, писать временные microbenchmarks, прототипы и экспериментально проверять гипотезы.

Основной E2E контекст 32K, 64K независимый контроль. Capacity 200K сохраняем. Основная нагрузка English/code/AgentOps, русский примерно 1–2%.

Не мешай работе на 780M.

GPU experiments сериализуй через существующий lock и run_guarded.py. Сохраняй исходное состояние сервиса. Не ослабляй guard, не игнорируй KFD faults и memory pressure.

Работай на ROCm 10.2. ROCm 7.13 остаётся rollback, не трать время на совместимость каждой новой экспериментальной оптимизации с устаревшим SDK.

Работай автономно длинными циклами:

**RECON → profiling → математический анализ → hypothesis → prototype → measure → arithmetic review → рефлексия → углубление → integration → новый baseline.**

План это езда по GPS, а не по рельсам. План мнём как глину (глиномес).

Действуй агрессивно. Допускаются hard replacement generic kernels, изменение execution dataflow и крупные рефакторинги.

Если гипотеза не окупилась — выясни root cause, удали экспериментальную реализацию и переходи к следующей.

Не оставляй мусор в production под очередным opt-in.

Если профит детерминированно получен, проверен арифметически и подтверждён E2E — коммит и пуш в main.

После каждой крупной интеграции перепрофилируй текущий binary.

Проверяй не только greedy IDs, но и teacher-forced target logits, intermediate tensors, expert routes, recurrent state, KV, SAVE/RESTORE, STOP и native MTP acceptance.

Если возникает divergence, локализуй первый расходящийся operator и устраняй причину. Не повторяй историю 780M, где сначала получили 574 PP, а потом пришлось возвращаться к exact arithmetic.

Сохрани достигнутый decode throughput, native turn cache, vision и long-horizon serving.

DFlash2 вне scope.

---

Создай цель H-qwen4-prefill-strata-native-i8-gfx1031, сделай копию этой подсказки.

Фиксируй в документе цели и ledger реальные результаты, удачи, неудачи, donor SHA, математические расчёты и коммиты.

Документ цели это глина, которую можно мять по ходу исследования.

Не заканчивай после RECON. Не заканчивай после первого работающего kernel.

Нас интересует максимально возможный prefill на RDNA2 при сохранении production semantics.

Успешные оптимизации интегрируй в main, собери production binary на ROCm 10.2 и квалифицируй живой сервис. Предыдущий deployment сохранить для rollback.

Приступай. Действуй венчурно и агрессивно.

Важно что бы арифметика была корректной, и дивергенция в порядке

коммиты пуши и деплой в прод - делать и в main лить
