# GOAL: Native Agent Continuation & Decode Acceleration on RDNA3

Изучи последние коммиты, предыдущие GOAL, Hypothesis Ledger и результаты Native Phoenix UMA Execution.

Цель — ускорить решение задач агентом через оптимизацию самого inference engine. Интересуют TTFT, prefill, decode, warm continuations и накопительный time-to-correct без деградации качества модели.

Рабочий хост: phoenix-nxm (SSH endpoint and identity supplied privately).

AMD Phoenix, Ryzen 7840HS, Radeon 780M / gfx1103, 12 CU, Wave32, UMA DDR5, ROCm 7.13.

Production можно останавливать для аппаратных экспериментов.

Текущий baseline — установленный adaptive D2 с Dynamic UMA Lifecycle, dense Q8 KV и контекстом 200K.

Используй исследовательские артефакты:

```text
~/.cache/opencode-tmp/opencode/polystrata-runs/
```

Особенно:

- `phoenix-uma-native`
- `rdna3-uma-recon`
- `rdna3-exact-engine`
- `rdna3-native-prefill`
- `rdna3-swa-hot`
- `rdna3-loop-behind`
- `zen4-cooperative`

Native Multi-Session Inkling вне scope. Оптимизация OpenCode, изменение его prompts, tool definitions, title requests и клиентские плагины тоже вне scope. OpenCode используем как реальный потребитель движка для E2E измерений.

## P1. Native Micro-Prefill

Основная гипотеза: текущий движок хорошо оптимизирован для W1 decode и широкого prefill, но недостаточно использует возможности железа при обработке коротких добавлений к длинному контексту.

В реальных агентских задачах постоянно возникают append размером в несколько десятков токенов после tool calls.

Мой RECON по последнему production D2:

- 64K, 24–50 новых токенов: средний TTFT 1.49 с.
- 128K: 1.79 с.
- 198K: 2.35 с.

В `src/poly/runtime.hpp` используется фиксированная граница `kStageRows = 32`.

Изучи все execution paths вокруг этой границы: MMVQ, MMQ, controllers, quantization, attention, routed experts, scratch и dispatch.

Исследуй реальные append на 8, 16, 17, 24, 26, 29, 31, 32, 33, 37, 42, 50, 64, 128 и 256 строках при разных размерах historical context.

Не ограничивайся перебором batch size. Исследуй стоимость каждого logical visit, найди оптимальную организацию вычислений для small-M и разработай специализированные execution paths там, где это оправдано измерениями.

### P1.1. Shared Global Q8 Attention

Начни с `Inkling2::attention()`, `attend_decode()`, `attend_verifier()` и `inkling_attend_shared.cuh`.

В предыдущем Exact Multi-Token Engine уже реализовано совместное чтение global Q8 KV для нескольких query. Сейчас этот механизм преимущественно привязан к exact verifier и практически не используется обычными короткими append.

Предыдущие измерения attention leaf:

- 64K W4: 9.308 → 6.235 мс.
- 199K W4: 27.528 → 19.847 мс.

В сохранённом trace обычного append 17 токенов к 63 488 historical rows первые 16 строк тратят 246.3 мс только на восемь global attention visits. Полный prefill занимает 930.8 мс.

Исследуй перенос shared multi-query execution на обычный micro-prefill.

Прощупай W2/W3/W4/W8/W16 и другие перспективные геометрии, совместное чтение K/V, query tiling, LDS/register reuse, causal tails, chunk geometry и возможность уменьшения повторных чтений DDR5.

Сохраняй арифметический контракт соответствующего исходного prefill path. Не подменяй его механически арифметикой verifier.

Донор:

https://github.com/flashinfer-ai/flashinfer

Изучи BatchAttention, scheduling коротких query batches, split-KV и организацию совместного чтения historical KV.

Адаптируй идеи под RDNA3, а не портируй CUDA-код буквально.

### P1.2. Small-M MoE Execution

После attention перепрофилируй micro-prefill.

Исследуй фактическое пересечение expert IDs между последовательными входными токенами.

Используй уже реализованные weight-stationary grouped kernels, packed IQ formats, W2–W8 projections, RDNA3 dot4 и WMMA.

Прощупай отдельные стратегии для:

- Малого количества строк на expert.
- Повторяющихся expert IDs.
- Неравномерного routing distribution.
- Смешанных размеров expert groups.
- GU и down projections с разной оптимальной геометрией.

Исследуй возможность гибридного исполнения MMVQ/MMQ внутри одного logical visit, исходя из реального количества routed rows конкретного expert, а не только общего размера prompt batch.

Учитывай новый UMA lifecycle, фактическое размещение весов и стоимость CPU/GPU arithmetic transitions.

### P1.3. Micro-Prefill Dispatch

Исследуй мелкие projection/controller kernels, activation packing, промежуточные copies, host synchronization и переходы между вычислительными фазами.

Ищи возможности переиспользовать уже вычисленные activation fragments, уменьшать промежуточные buffers, совмещать независимые операции.

Не повторяй прежние неудачные broad fusion и HIP Graph эксперименты без изменения предпосылок.

## P2. Exact Cross-Request Suffix Decoding

Исследуй возможность ускорить autoregressive decode без дополнительной draft model и платного proposal pass.

Изучи существующий `SuffixDrafter`, `--lookup`, `--lookup-epoch`, exact verifier и результаты прошлых GOAL.

Доноры:

https://github.com/snowflakedb/ArcticInference

https://arcticinference.readthedocs.io/en/latest/suffix-decoding.html

https://github.com/vllm-project/vllm

Мой offline RECON на сохранённых OpenCode token tapes показал, что простое увеличение количества хранимых suffix matches с 4 до 64 практически не помогает.

Использование ранее завершённых ответов между запросами и consensus matching показало более интересную картину.

При условной стоимости W4 verification = 2.2× W1:

- Обычный lookup: расчётная экономия около 5–6% decode time.
- Cross-request suffix: около 9–10% на повторяющихся OpenCode workloads.
- На более разнообразном HTTP workload: около 4–6%.

Это симуляция, а не аппаратный результат.

ТЕБЕ нужно проверить жизнеспособность концепции непосредственно на 780M.

Исследуй:

- Реальную стоимость W2/W3/W4 verification без drafter.
- Cross-request suffix index и bounded lifetime.
- Контекстную релевантность ранее встречавшихся продолжений.
- Consensus matching и адаптивную ширину.
- Дешёвый admission до запуска verifier.
- Reuse ранее оплаченных вычислений.
- Стоимость commit, rollback и cache publication.
- Совместимость с Dynamic UMA Lifecycle и growing KV.

Проверяй greedy и sampled execution отдельно. Целевая модель должна оставаться источником истины, speculation не должна менять её вычислительную политику. Не путай сохранение sampling distribution с воспроизводимостью RNG.

Исследуй другие model-free proposal mechanisms, если найдёшь более перспективные доноры или собственные гипотезы.

Если стоимость verifier не позволяет получить полезный E2E профит, меняй архитектуру исполнения или переходи к следующему вектору, а не перебирай бесконечно K.

## P3. Exact Continuation Cache Lifecycle

Продолжи исследование Hot Session Cache, SWA Replay, public prompt-end retention и exact prefix reuse внутри inference engine.

В последнем реальном OpenCode workload обнаружен интересный miss:

- Короткий разговор достиг 982 committed tokens.
- После переключения активного контекста следующий запрос из 1012 токенов был прочитан полностью.
- Фактически доступный общий prefix составлял 982 токена.
- Prefill продолжения занял 6.02 с вместо примерно 1.29 с в другой серии с сохранённым контекстом.

В `src/poly/conversations.hpp` существует `park_min = 1024`.

Проверь причинную связь аппаратными экспериментами, начни с существующего `--conversation-cache-min-tokens`.

Исследуй более полезную политику cache admission, учитывающую фактическую стоимость повторного вычисления, размер состояния, недавность использования и вероятное продолжение запроса.

Исследуй оставшиеся случаи, когда exact LCP существует, но движок восстанавливает более ранний checkpoint либо полностью теряет доступное состояние.

Вернись к `keep_public_prompt_end`, pinned prefix marks, SWA deltas и предыдущим результатам 64K rollback. Там уже есть аппаратное подтверждение большого потенциального профита, но не все механизмы доведены до production.

Цель — уменьшить реально выполняемые вычисления и TTFT, не сокращая содержимое контекста и не меняя prompts.

Используй одинаковые native token tapes для сравнения cache policies.

## P4. Remaining Native Decode Bottlenecks

После каждой существенной итерации перепрофилируй W1.

На длинном контексте значительную часть времени по-прежнему занимают восемь global Q8 attention visits. На коротком — routed expert matvecs, dense projections и vocabulary head.

Исследуй новые архитектурные механизмы для уменьшения этих расходов, используя возможности gfx1103 и Zen4.

Особенно интересны:

- Более эффективное чтение существующего Q8 backing без уменьшения точности KV.
- Улучшение register pressure и occupancy.
- Exact IQ4_NL down и IQ2/IQ3 gate/up execution.
- Оптимизация общей DDR5 memory locality.
- Vocabulary head и sampling critical path.
- Устранение реально наблюдаемых host/device gaps.

Изучи свежих доноров, включая Strata, PolyStrata, ik_llama.cpp, upstream llama.cpp и llama-cpp-rdna-boosts.

Сопоставь новые реализации с уже проведёнными исследованиями. Не считай новую реализацию перспективной только потому, что она новая.

Не повторяй fixed sparse attention, KV quantization ниже Q8, approximate recurrent depth, cross-pass KV substitution и полный CPU drafter. Предыдущие GOAL уже дают достаточно информации об ограничениях этих подходов.

---

## Рабочий процесс

Во время планирования ТЕБЕ нужно проводить профилирование непосредственно на phoenix-nxm, писать временные прототипы, HIP/C++ бенчмарки и диагностические инструменты.

Донорский код это только треть дела. Основной профит будет от аппаратных экспериментов, углубления и рефлексирования.

Используй @general для независимого исследования текущего вектора, поиска доноров, альтернативных гипотез и ревью. Максимум 2 саб агента одновременно.

Начни с P1.1 и дешёвого исследования cache misses. Дальнейший маршрут выбирай самостоятельно на основании измерений.

План работ это GPS навигатор, а не ёбаные рельсы.

Работай автономно длинными итеративными циклами:

Профилирование -> гипотеза -> временный прототип/бенчмарк -> измерение -> анализ -> реализация -> E2E -> коммит и пуш в main -> новый baseline -> перепрофилирование -> следующий эксперимент.

Если детерминированный профит получен, закрепляй результат и двигайся дальше.

Если гипотеза не подтвердилась, выясняй причину, меняй подход, пересматривай план. Не трать время на спасение концепции только потому, что она записана в GOAL.

Предпочитай агрессивные архитектурные решения с большим потенциальным профитом. Риски экспериментальных реализаций приняты. При этом цель состоит в ускорении текущей модели, а не в превращении её в более быструю, но менее способную модель.

Исследуй качество на реальных reasoning, coding, debugging, tool-use и patch/test/repair задачах. Учитывай результаты B4: изменение CPU/GPU placement способно изменить reasoning trajectory даже при неизменных весах и KV.

Измеряй TTFT, decode, p50/p90, время решения задач, количество reasoning tokens, cache reuse и фактическую стоимость всех промежуточных операций.

Не закрывай цель после первой успешной оптимизации. После существенных изменений bottleneck переместится, и могут открыться новые возможности, которые сейчас не видны.

Успешные реализации интегрируй в main, проверяй end to end прирост, коммит и пуш. Собирай production-бинарник под gfx1103 и выкатывай выигравшую конфигурацию на phoenix-nxm.

В финале покажи накопительный измеренный прирост относительно исходного D2, успешные и неудачные гипотезы, оставшиеся bottlenecks и финальную сборку бинарника.

---

Делай копию плана и моей подсказки в цель, помни что документ с целью это глина, её можно мять как угодно по ходу работ, в эту глину пиши удачи/неудачи, новые гипотезы и результаты каждой итерации.

Обновляй Hypothesis Ledger, сохраняй воспроизводимые артефакты.

Используй саб агента general для ревью.

Приступай к профилированию.
