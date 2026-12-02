# GOAL: RDNA3 Native SWA Compaction & Hot Session Replay

Изучи последние коммиты, нужен перенос, квалификация и активация уже реализованных оптимизаций KV cache и conversation memory из RDNA2 на RDNA3 gfx1103 / Phoenix UMA.

Текущий production baseline — `cf7071304157`, все выигравшие оптимизации предыдущих GOAL должны сохраняться.

Изучи предыдущие исследования:

- `docs/goals/2026-11-25-exact-swa-memory-compaction.md`
- `docs/goals/2026-11-27-hot-session-cache-swa-replay.md`
- `docs/goals/2026-11-28-unified-vram-arena.md`
- `docs/goals/ledger.md`

Код уже присутствует в движке, но на phoenix-nxm соответствующие возможности не активированы. Не переписывай существующие реализации без измеренной причины, используй их как основу для дальнейшего R&D под особенности APU.

## P1. Exact SWA Memory Compaction

Исследуй и активируй `STRATA_INKLING_COMPACT_SWA=1` на gfx1103.

При текущем Q8_0 KV и batch 2048 расчётная экономия постоянных SWA rings составляет около 170 MiB: 254.9 → 85 MiB в W1.

Проверь непосредственно на железе:

- Физический memory footprint, VRAM/GTT residency.
- Borrowed scratch, lifetime `input_[0]`, shared contiguous stage.
- Ring wrap, append, SAVE/RESTORE, rollback, speculative keep.
- Влияние на prefill/decode и длинный контекст.

Исследуй совместимость с последними оптимизациями global H2 и их временным GPU scratch.

## P2. Packed State Transfer

Исследуй `STRATA_INKLING_STATE_PACK=1`, packed checkpoints, stage borrowing, асинхронные transfers и возможность убрать лишние копирования на UMA.

RDNA2 оптимизации создавались преимущественно с учётом дискретной видеокарты и PCIe. На Phoenix CPU и GPU используют одну физическую память, поэтому исследуй возможность более эффективной реализации через mapped memory, pointer ownership, zero-copy и переиспользование существующих allocations.

Измеряй полный SAVE/RESTORE lifecycle, а не только скорость отдельного memcpy.

## P3. Exact SWA Replay & Hot Session Cache

Активируй и исследуй:

- `--hot-cache`
- `--conversation-cache-mib`
- `--conversation-cache-slots`
- `--conversation-cache-l2-mib`
- `--conversation-cache-min-free-mib`
- `--swa-delta-every`
- `--prompt-cache`

Исследуй автоматическое управление бюджетом conversation cache с учётом UMA и доступной физической RAM.

Начни с `swa-delta-every=256`, прощупай 128/512 и adaptive checkpoint intervals на реальных агентских workloads.

Исследуй Full-Tip Parking, SWA Delta Checkpoints, shared global KV prefixes, semantic prefix anchors, in-VRAM rollback, L2 RAM / L3 Spill.

Основная цель — минимизировать повторный prefill при переключении OpenCode sessions, title requests, tool calls, canonicalization, rollback, branching и возврате к ранее припаркованному контексту.

Измеряй количество реально переиспользованных токенов, wasted prefill, TTFT, время до решения агентской задачи, RAM/GTT, restore latency и disk I/O.

## P4. Unified Memory Reinvestment

Исследуй совместную работу:

- SWA Compaction.
- `STRATA_INKLING_SCRATCH_ALIAS=1`.
- `STRATA_INKLING_FUND_EXPERTS`.
- Hot Session Cache.
- Expert residency и временные allocations global H2.

Предварительно SWA Compaction + Scratch Alias могут освободить около 567 MiB GPU allocations.

Исследуй куда выгоднее реинвестировать освобождённую память: resident experts, увеличенный prompt batch, длинный global KV, временные matrix-core buffers или дополнительные parked sessions.

Не ограничивайся механическим увеличением expert budget. Исследуй динамическое перераспределение памяти между prefill, decode и parked sessions.

Особенно интересна возможность единой memory admission policy для Phoenix, где VRAM, GTT, CPU allocations и файловый cache конкурируют за одну DDR5.

## Рабочий цикл

Во время планирования ТЕБЕ нужно проводить профилирование непосредственно на phoenix-nxm, писать временные прототипы и бенчмарки, на низком уровне исследовать allocations, memory residency, page faults, transfers, allocator lifetimes и реальные расходы SAVE/RESTORE.

Донорский код это только треть дела, основной профит будет от аппаратных экспериментов, углубления и рефлексирования.

Используй @general для исследования текущего bottleneck, поиска дополнительных гипотез и ревью. Максимум 2 саб агента одновременно.

Не вали все фичи сразу в одну сборку, исследуй и интегрируй итеративно, чтобы понимать какой именно механизм дал профит и куда сместился bottleneck.

Приступай к профилированию.

Переходи от RECON к реализации цели, план работ это GPS навигатор, а не рельсы. Начинай с P1.

Работай автономно длинными итеративными циклами:

Профилирование -> гипотеза -> временный прототип/бенчмарк -> измерение -> анализ -> реализация -> E2E -> коммит и пуш в main -> новый baseline -> перепрофилирование -> следующий эксперимент.

При детерминированном профите закрепляй результат и двигайся дальше.

При неудачах выясняй почему ожидания не подтвердились, пересматривай гипотезы, свободно меняй приоритеты и пробуй другие подходы.

Предпочитай агрессивные и рискованные архитектурные решения с большим потенциальным профитом. Риски экспериментальных изменений приняты. Исследуй изменение memory ownership, allocation strategy, KV lifecycle и scheduling, если существующий RDNA2 дизайн неоптимален для UMA.

Production можно временно остановить для аппаратных экспериментов.

После существенных изменений перепрофилируй бинарник, bottleneck может переместиться.

Проверяй не только cold prefill/decode, но и реальные OpenCode multi-session workloads на 4K, 8K, 32K, 64K, 128K и около 200K контекста.

Интересует не только tokens/s, но и количество вычислений, которые движок вообще перестал выполнять.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы.

Успешные оптимизации интегрируй в main, сделай коммит и пуш в origin/main, собери финальный production-бинарник под gfx1103.

Активируй выигравшие возможности в постоянной production-конфигурации phoenix-nxm, включая SWA Compaction, SWA Replay и Hot Session Cache. Проверь фактически запущенный ELF, HTTP inference, переключение сессий, rollback и повторное использование KV после деплоя.

В финале покажи измеренную экономию памяти, prefill/decode, cold/hot TTFT, количество устранённых повторных вычислений, expert residency, неудачные подходы, оставшиеся bottlenecks и состояние production.

---

Делай копию плана и моей подсказки в цель, помни что документ с целью это глина, её можно мять как угодно по ходу работ, в эту глину пиши удачи/неудачи и новые гипотезы.

Обновляй Hypothesis Ledger, сохраняй воспроизводимые артефакты.

Используй саб агента general для ревью.

Приступай.

Hardware host: `phoenix-nxm` (`gfx1103`).

## Follow-up: browser RAM headroom

> учти что там RAM особо много нет и по мимо инференса, будет ещё браузер с фоном работать

The follow-up cited the 8K result where 4352 MiB auto parking did not improve on the fixed 4096 MiB budget, because the B miss was at four slots, and concluded: «так что надо паррето объём».

## Final instruction

> стабилизируй текущее решение, деплой в прод и коммит пуш и заканчиваем это
