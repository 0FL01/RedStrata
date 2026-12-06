Target: phoenix-nxm, Radeon 780M (private SSH coordinates omitted).

# GOAL: H-qwen4-uma-stabilization-cleanup-gfx1103

Предыдущая кампания H-qwen4-uma-prefill-roofline-gfx1103 завершена.

На Radeon 780M получили 574.8 prefill / 38.2 decode tok/s через production HTTP. Prefill ускорен вдвое, полностью устранены логические expert weight copies и host staging, реализован UMA-native PP/TG lifecycle.

Теперь нужно стабилизировать эту архитектуру, устранить численные дивергенции, проверить арифметику и выкинуть накопившийся dead weight из кодовой базы.

Действуй максимально агрессивно. Риски экспериментальных рефакторингов приняты пользователем. Не держись за старые реализации ради их исторического существования.

## P0. RECON

Изучи:

https://github.com/0FL01/RedStrata/blob/main/docs/goals/ledger.md

https://github.com/0FL01/RedStrata/blob/main/docs/goals/H-qwen4-uma-prefill-roofline-gfx1103/README.md

https://github.com/0FL01/RedStrata/blob/main/docs/goals/H-qwen4-uma-decode-roofline-gfx1103/README.md

https://github.com/0FL01/RedStrata/commit/b8ee8502

https://github.com/0FL01/RedStrata/commit/faee6246

https://github.com/0FL01/RedStrata/commit/8fbaac69

Исходный production:

qwen4-780m-wave2-pair-lds-ac4541c3

Актуальный production:

qwen4-780m-uma-prefill-8fbaac69

Хост phoenix-nxm, Radeon 780M gfx1103, Ryzen 7840HS, ROCm 10.2 / LLVM 24, 32 GiB UMA, low-power.

Оригинальная Qwen4 UD-IQ3_S, Q4_0 KV, 200K capacity, direct SSD PLE, native MTP W2, prefill 4096.

Переиспользуй все имеющиеся traces, fixtures, benchmarks, donor clones и результаты предыдущих целей.

## P1. Numerical stabilization — основной приоритет

Текущий counting benchmark даёт 96/96 одинаковых IDs, однако на реальных English/code continuation tasks первая дивергенция возникает на позициях 6, 32 и 53.

Это значит, что совпадение counting benchmark не доказывает корректность нового prefill.

ТЕБЕ нужно локализовать источник каждой дивергенции, математически оценить её и устранить.

Не ограничивайся сравнением generated text.

Сделай differential replay старого и нового prefill на идентичных inputs, original GGUF, placement и sampling policy.

Раздели:

- Дивергенции между старым и новым вычислительным путём.
- Недетерминизм одного и того же бинарника.
- Различия из-за CPU/GPU placement.
- Различия из-за quantization и reduction order.
- Ошибки в recurrent/KV state.
- Различия draft proposals и действительные изменения target distribution.

Проводить teacher-forced replay, чтобы сравнивать одинаковые token trajectories и не терять источник ошибки после первого отличающегося ID.

Найди первый расходящийся tensor, layer и operator, а не только первый расходящийся output token.

Проверяй промежуточные outputs, абсолютную и относительную ошибку, ULP, logits, KL, NLL, top-1, router scores, expert IDs, QSA selected cells, GDN state.

Особенно внимательно исследуй:

### P1.1. UMA direct-role FP16 WMMA MoE

- IQ3_XXS, IQ3_S, IQ4_XS, Q4_K decoding.
- v_perm_b32, signs, codebooks, scales, affine corrections.
- WMMA fragment layout gfx1103.
- FP16 operand rounding и FP32 accumulation.
- Fused gate/up/SiLU.
- Down projection и combine order.
- Ragged expert groups, padding, partial tiles.
- Original GGUF role pointer boundaries и alignment.

Проверяй не только synthetic inputs, а оригинальные weights и captured activations/routes.

### P1.2. Q4_0 WMMA attention

- Корректность nibble unpacking, half magic и -1032 bias.
- K/V scales и WHT rotation.
- FP16 rounding, softmax, max/sum recurrence.
- Causal masking.
- Weighted QSA cell budget.
- Partial tiles и masked lanes.
- Long-context numerical stability.
- LDS aliasing, barriers, отсутствие races.

Отдельно проверь QSA scorer. Незначительная ошибка в scores может изменить selected cells, после чего дивергенция становится структурной, а не просто FP32 rounding noise.

Исследуй selective exact rescore пограничных candidates, если WMMA scoring меняет selection.

### P1.3. GDN chunked WMMA

Исследуй математическую эквивалентность WY recurrence относительно старого FP32 recurrence.

Проверяй накопление ошибки на длинной последовательности, state update, decay, gate, beta, chunk boundaries и recurrent state после SAVE/RESTORE.

Если ошибка накапливается, исследуй mixed precision, компенсационные механизмы, более точный state update и локальный FP32 fallback для численно чувствительных операций.

Не обязательно возвращать весь GDN на медленный FP32 path, если достаточно исправить конкретную стадию.

### P1.4. Dense MMQ и hyper-connections

Проверь direct FP16→Q8_1 quantization относительно старого FP16→FP32→Q8_1.

Особенно:

- Activation scale/sum.
- Half rounding.
- Signed zero, subnormal, overflow, NaN/Inf.
- Reuse xq между down/inject.
- f16img=2 и normed_f16.
- gr_write_norm_rs.
- Lifetime quantized activation backing.

Исследуй compiler contraction, unsafe math, OCML, LLVM 24 codegen.

Не допускай случайного изменения арифметического контракта при устранении промежуточного buffer.

## P2. Исправление дивергенций без уничтожения производительности

Цель — не просто доказать существование ошибки, а устранить её.

Приоритет bit-exact относительно соответствующего reference path там, где это достижимо.

Где новый FP16 WMMA алгоритм принципиально меняет порядок вычислений, исследуй более точные formulations, selective correction, mixed precision и numerically stable reductions.

Не маскируй проблему принудительной подстановкой reference tokens. Teacher forcing используется для диагностики, а не для имитации parity.

Не объявляй математическую эквивалентность на основании нескольких одинаковых greedy outputs.

Стремись восстановить совпадение target IDs на реальных holdouts, а не только на counting. Если конкретная approximate optimization не позволяет достичь приемлемой стабильности, заменяй её или отказывайся от неё.

При этом не откатывай весь архитектурный рывок из-за одного проблемного kernel. Локализуй проблемный operator и исправляй именно его.

Нам нужно сохранить максимально близкий к 570+ tok/s prefill и 35–38 tok/s decode результат.

Используй математически обоснованный подход, измеряй цену каждого исправления.

## P3. State, lifecycle и устойчивость

Проведи глубокое исследование нового UMA PP/TG lifecycle.

Теперь Prefill и Verifier используют общий GPU-visible backing оригинальных GGUF roles. Это принципиально новая архитектура, и необходимо проверить её не только на happy path.

Исследуй:

- Ownership и lifetime зарегистрированных GGUF страниц.
- PP→TG transition.
- Text→Vision→Text.
- Allocation failure и fallback.
- STOP во время prefill/decode.
- SAVE/RESTORE и повторное продолжение.
- Native MTP rejection/rollback.
- Context boundaries и chunk transitions.
- GPU graph capture/replay.
- Stream/event dependencies.
- Memory pressure, pin/unpin, leaks.
- Повторные запросы и смену conversation slots.

Проверь, что разные arithmetic contracts не приводят к молчаливому восстановлению несовместимого состояния.

Не ломай и не удаляй пользовательские saved sessions. Если форматы или численные контракты несовместимы, обеспечь корректное обнаружение несовместимости.

Fault injection держи в test-only builds, не тащи его в production ELF.

## P4. Агрессивный cleanup dead weight

После стабилизации начинай выкидывать мусор.

В предварительном RECON репозитория обнаружено:

- 739 runtime STRATA_* names в основных backend и сервере.
- 1286 мест их чтения.
- 619 runtime names в src/include/serve.
- 104 очевидных default-off кандидата для аудита.
- Около 145 кандидатов при расширенном поиске.

Это не означает, что все они мёртвые. Но кодовая база давно превратилась в склад исторических A/B реализаций.

Нас интересует реальное сокращение LoC, dispatch complexity, runtime branches и числа поддерживаемых execution paths.

Не занимайся косметическим переименованием флагов.

Git — архив. Main — рабочий движок.

### P4.1. Очисти результаты собственных предыдущих кампаний

Изучи оставшиеся реализации и связанные с ними opt-in switches.

Особенно:

- STRATA_DENSE_WMMA.
- STRATA_DENSE_MMQ_NO_Q8.
- Проигравшие single-buffered raw_lds MoE variants.
- Промежуточные WMMA attention layouts.
- Проигравшие grouped expert layouts.
- Старые activation conversion paths.
- Неудачные scheduling variants.
- Исторические A/B implementations.

Часть уже была удалена предыдущим агентом. Проверь фактическое состояние main, не делай работу дважды.

Если эксперимент проиграл и больше не нужен ни одной квалифицированной архитектуре — hard delete.

Удаляй всё семейство: getter, dispatch, kernel, declarations, scratch allocations, вспомогательные функции, устаревшие CMake targets и документацию использования.

Не оставляй unreachable remnants.

### P4.2. Canonicalization успешных оптимизаций

После numerical qualification доказанные оптимизации для gfx1103 должны становиться частью нормального architecture-aware dispatch, а не требовать магического набора переменных окружения.

Исследуй:

- STRATA_UMA_MOE_WMMA.
- STRATA_ATTN_Q4_WMMA.
- STRATA_DENSE_MMQ_F16_DIRECT.
- STRATA_HC_FUSE_F16.
- STRATA_GDN_CHUNKED.
- STRATA_SELECT_WMMA.
- STRATA_PHOENIX_ROLE_LDS_Q8.
- STRATA_PHOENIX_Q5_GDN_PAIR.
- STRATA_RDNA3_IQ_W2_OWNER8.

Убирай экспериментальные switches там, где они больше не нужны.

Оставляй fallback только по объективной причине: architecture, tensor geometry, quant format, alignment, memory admission, vision или numerical correctness.

Не сохраняй альтернативный kernel только ради возможности повторить старый A/B. Для этого есть Git и сохранённые binaries.

### P4.3. Общий deadweight RECON

Дополнительно исследуй исторические реализации:

- STRATA_OLD_SAMPLER.
- STRATA_OLD_IQ_MMVQ.
- STRATA_GROUPED_V1.
- STRATA_OLD_GROUPED.
- STRATA_HC_PERSIST.
- STRATA_ROUTE_PRIOR.
- STRATA_ROUTE_RESIDENT.
- STRATA_ROUTE_RESIDENT_MTP.
- STRATA_DUMMY_NODES.
- Production STRATA_TEST_* hooks.

Это кандидаты на исследование, а не список для слепого удаления.

Например, OLD_GROUPED может содержать необходимый alignment fallback, а отдельные проигравшие на gfx1103 kernels могут быть основными на gfx1031, gfx1151 или CUDA.

Используй @general для поиска скрытых consumers, template instantiations и architecture-specific dispatch.

Если реализация действительно superseded или rejected и не имеет поддерживаемого consumer — удаляй.

Если fallback объективно необходим — сохраняй fallback, но убирай исторический ручной A/B переключатель, когда он не нужен.

Не сноси другие backend и модели только потому, что они не используются на 780M.

Не мешай параллельному R&D на RX 6700 XT. Синхронизируй изменения общего кода через отдельное рабочее дерево и актуальный main.

## P5. Прекратить накопление мусора в будущем

Добавь в AGENTS.md короткий принцип R&D lifecycle.

Экспериментальный код живёт в worktree текущей цели, пока не доказал пользу.

Если оптимизация выигрывает, интегрируй её как canonical implementation для квалифицированной геометрии, удаляй заменённый A/B path после проверки fallback.

Если проигрывает — удаляй из main. Evidence, commit SHA и отрицательный результат остаются в ledger.

Не создавать бесконечные production opt-in graveyards.

Не строить отдельный feature flag management framework. Мы удаляем сложность, а не создаём новый слой для управления сложностью.

---

## Как работать

ТЫ исполнитель R&D, а не агент по составлению планов.

Максимум 2 @general одновременно.

Используй @general для глубокого RECON, независимого арифметического ревью, поиска races, hidden consumers и проверки математической эквивалентности.

Пусть @general пытается опровергнуть твои выводы, а не подтвердить их.

Во время планирования ТЕБЕ нужно проводить профилирование, differential replay, писать временные microbenchmarks, численные oracles, скрипты и прототипы.

Основной контекст 32K для быстрых итераций. 64K для независимой проверки. Capacity 200K сохраняем, отдельно проверяем near-capacity state semantics.

Основная нагрузка English/code/AgentOps. Не оптимизируй и не квалифицируй только counting prompts.

Работай автономно длинными циклами:

**Локализация → математический анализ → гипотеза → прототип → проверка арифметики → benchmark → рефлексия → реализация → cleanup → новый baseline.**

План это езда по GPS, а не по рельсам. План мнём как глину (глиномес).

Действуй венчурно. Допускаются крупные рефакторинги, hard replace kernels, изменение dataflow и удаление целых устаревших подсистем, если их ненужность доказана.

Но риск экспериментального подхода не означает разрешение на скрытую порчу арифметики или state.

После каждого существенного исправления или удаления проводи независимое ревью через @general, проверяй E2E, коммить и пушь в main.

Не накапливай успешные изменения в приватных патчах.

Сохрани предыдущие квалифицированные deployments для rollback. После стабилизации собери новый production binary и перепроверь живой сервис.

---

Создай цель H-qwen4-uma-stabilization-cleanup-gfx1103 и сделай копию этой подсказки.

В документ цели записывай источники дивергенций, математические причины, исправления, неудачные подходы, реальные измерения, удалённые реализации и коммиты.

Документ цели это глина, её можно мять как угодно по ходу работ.

Не превращай cleanup в бюрократический аудит ради отчёта. Если доказал, что код не нужен — удаляй.

Не гонись за искусственным количеством удалённых строк. Но измеряй фактический net LoC, число runtime switches и execution paths до/после.

В финале нужен стабильный, более простой движок, максимально сохраняющий достигнутую производительность.

700+ prefill и W3 оставляем на следующую волну после стабилизации.

Приступай к differential profiling, математическому RECON и cleanup. Действуй агрессивно.
