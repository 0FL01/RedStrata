# GOAL: RDNA3 Exact Multi-Token Execution Engine

Изучи последние коммиты, результаты исследований DFlash2 и текущий production baseline на gfx1103. Нужен дальнейший существенный прирост decode через оптимизацию многотокенного исполнения Inkling.

Основной вектор — сделать W2–W8 execution архитектурно эффективнее, чтобы повторно использовать веса, KV и декодированные quant fragments между токенами, а не просто выполнять несколько W1 за один вызов.

DFlash2 рассматривай как потребителя этого execution engine, а не как единственную цель оптимизации.

## P1. Weight-stationary MoE

- Расширь grouped execution на IQ4_NL, IQ1_S и Q2_0.
- Объедини grouped IQ2/IQ3 с packed-sign оптимизациями из `04bd7658`. Текущий grouped prototype использует старый `Split<TY>::load/apply`.
- Исследуй специализацию C1/C2/C3/C4/C8 по фактической кратности использования expert weights.
- Исследуй register-level weight reuse, vectorized loads, DPP reductions, native dot4, instruction count и VGPR pressure.
- Исследуй объединение gate/up, SiTU, activation quantization и down execution.

По свежему trace IQ4_NL down занимает 30.15 ms/round, grouped IQ2/IQ3 — около 38 ms/round. Здесь находится основная область оптимизации.

Предварительный grouped IQ4_NL prototype уже показал bitwise parity и 1.08–1.40× leaf speedup на реальных весах. Исследуй более эффективные варианты, используя реальные routing distributions.

## P2. Multi-query attention

- Изучи `rdna2-rnd/dflash2/multiq/`.
- Перенеси и адаптируй Group4 execution под gfx1103.
- Исследуй совместное чтение Q8 K/V между verifier query positions.
- Исследуй Wave32 geometry, LDS/register reuse, packed dot2/dot4, occupancy и разделение SWA/global attention.
- Исследуй scaling на длинном контексте и переиспользование KV между W2–W8.

Сначала прощупай существующие реализации, затем разрабатывай более эффективные под особенности Phoenix.

## P3. Small-M native projections

- Исследуй Q6_K/Q5_K/Q8_0 multi-column kernels.
- Специализируй execution под W2/W3/W4/W8 и 12 CU.
- Исследуй переиспользование weight fragments, rows-per-wave, register pressure, vectorized loads и paired projections.
- Отдельно исследуй vocabulary head, fused top-k/argmax и matrix cores RDNA3.
- Используй исправленный Q8_0 batched verifier как основу для дальнейшего развития.

Исследуй возможность единого arithmetic contract между W1 и многотокенным исполнением.

## P4. Compact DFlash2 proposer

- Исследуй vocabulary shortlist и отдельную компактную draft head.
- Исследуй уменьшение memory footprint drafter и возврат вытесненных resident experts.
- Оптимизируй `dflash2::attend_exact_values`, attention scores и projections.
- Исследуй сокращение proposal cost без потери полезной acceptance.

Арифметику proposer можно менять, интересует итоговая эффективность всего speculative execution.

## P5. Acceptance-aware execution

- Изучи AngelSpec D-cut из PolyStrata.
- Исследуй распределение accepted rows, confidence по позициям и фактическую стоимость verification.
- Исследуй expected expert union cost как дополнительный параметр принятия решения.
- Исследуй адаптивную глубину verification, lookup и гибридное исполнение.
- Исследуй single-sync verify/draft pipeline и overlap вычислений.

Не зацикливайся на очередном подборе K. Ищи архитектурные способы уменьшить количество бесполезно оплаченных вычислений.

## Рабочий цикл

Во время планирования ТЕБЕ нужно проводить профилирование, писать временные HIP-прототипы и бенчмарки на реальных весах и routing distributions, исследовать GPU ISA, memory traffic, occupancy, VGPR, LDS и execution timeline.

Донорский код это только треть дела, основной профит будет от аппаратных экспериментов, углубления и рефлексирования. Не корми меня теорией вместо измерений.

Приступай к профилированию.

Переходи от RECON к реализации цели, план работ это GPS навигатор, а не рельсы. Начинай с P1.

Работай автономно длинными циклами:

Профилирование -> гипотеза -> временный прототип/бенчмарк -> измерение -> анализ -> реализация -> E2E -> коммит и пуш в main -> новый baseline -> следующий эксперимент.

При детерминированном профите закрепляй результат и двигайся дальше.

При неудачах выясняй почему ожидания не подтвердились, пересматривай гипотезы, свободно меняй приоритеты и комбинируй подходы.

После существенных изменений перепрофилируй бинарник, bottleneck может переместиться.

Текущий ориентир по 8K: target verifier ~150 ms, для окупаемости DFlash2 нужно приблизиться к 125 ms, для 20 tok/s — к 107 ms при текущих proposal cost и acceptance. Исследуй все компоненты этой зависимости, а не только verifier latency.

Действуй агрессивно, риски экспериментов приняты. Не ограничивайся косметическими оптимизациями.

Успешные оптимизации интегрируй в main, проверяй end to end прирост относительно bare W1 и drafter-loaded W1, включая реальные accepted output tokens/s, паузы между токенами, prefill и длинный контекст.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы.

Собери финальный production-бинарник под gfx1103, сделай коммит и пуш в origin/main, задеплой выигравшую конфигурацию на phoenix-nxm в текущий production service. Если speculative execution не окупается, деплой полученные независимые оптимизации движка.

Проверь фактически запущенный бинарник и inference после деплоя. В финале покажи измеренные результаты, неудачные подходы, оставшиеся bottlenecks, SHA коммитов и состояние production.

---

Делай копию плана и моей подсказки в цель, помни что документ с целью это глина, её можно мять как угодно по ходу работ, в эту глину пиши удачи/неудачи.

Обновляй Hypothesis Ledger.

Используй саб агента general для ревью.

Приступай.

Тут прод стоит, деплои и тесты там `➜  ~ ssh stfu@192.168.76.144 -i ~/.ssh/laptop `

Жду результат
