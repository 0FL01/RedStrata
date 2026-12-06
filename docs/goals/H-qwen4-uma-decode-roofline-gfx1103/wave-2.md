target server (RX 780M here): `ssh stfu@192.168.76.144 -i ~/.ssh/laptop`

# GOAL: Qwen4 UMA Decode Roofline — Wave 2, gfx1103

Продолжай текущую цель H-qwen4-uma-decode-roofline-gfx1103.

Изучи последние коммиты, собственные результаты предыдущей волны R&D, актуальный production binary и накопленный ledger.

Ты уже достиг 33.6 tok/s decode и 291.1 tok/s prefill через HTTP на Radeon 780M. Архитектурный переход на UMA-native execution состоялся. Теперь нужен следующий рывок.

Ориентир 40+ tok/s decode, но не воспринимай это как потолок или условие завершения работы.

Действуй максимально агрессивно и венчурно, большими архитектурными шагами. Риски экспериментальных подходов приняты пользователем. Не держись за старый код, если его можно заменить принципиально более эффективной реализацией.

## P0. Перепрофилирование актуального baseline

Изучи:

- https://github.com/0FL01/RedStrata/blob/main/docs/goals/H-qwen4-uma-decode-roofline-gfx1103/README.md
- https://github.com/0FL01/RedStrata/commit/d8bfd3af
- https://github.com/0FL01/RedStrata/commit/ac4541c3
- https://github.com/0FL01/RedStrata/commit/b41921e0
- https://github.com/0FL01/RedStrata/commit/1b30d2a9

Текущий production работает на ROCm 10.2 / LLVM 24, direct GGUF experts, owner8, saved GDN delta, English draft vocabulary, native W2.

Последний traced round ~58.24 ms:

- Routed experts: 15.836 ms.
- Q5_K GDN projections: 10.271 ms.
- Full Q6_K target head: 4.868 ms.
- GDN recurrence + commit: 2.990 ms.
- Intervals outside GPU dispatch: 5.474 ms.
- CPU waits: 0.055 ms.

Перепрофилируй актуальный main и production, оцени critical path.

Не складывай пересекающиеся интервалы как независимые затраты. Выясняй, что конкретно ограничивает wall-clock.

## P1. IQ expert memory roofline — основная гипотеза

Я дополнительно разобрал сохранённую routing tape uma-route-w2.bin и заголовки оригинального GGUF.

144 W2 rounds, 40 trunk layers:

- В среднем 3.153 из 8 экспертов совпадают между verification rows.
- W1 активные routed weights: 484.97 MB.
- W2 без deduplication: 969.93 MB.
- W2 unique routed payload: 777.13 MB.
- Deduplication уже экономит около 192.8 MB/round.

При измеренном GPU streaming bandwidth 86.3 GB/s идеализированное чтение unique routed weights занимает около 9.0 ms.

Текущие routed kernels занимают 15.84 ms.

Разница ~6.8 ms — исследовательский резерв, а не доказанный устранимый stall. Routing tape и последний profile относятся к разным прогонам. Сначала воспроизведи расчёт на актуальной production trajectory.

ТЕБЕ нужно выяснить, почему мы не приближаемся к этому roofline.

Измеряй реальный traffic, effective bandwidth, memory dependency waits, VGPR, LDS, VALU, SALU, occupancy, instruction scheduling.

Проводи leaf benchmarks на оригинальных весах и captured expert routes. Сравни kernels с shape-matched load-only oracle.

Исследуй:

- IQ3 packed-sign decoding.
- Аппаратный IQ4 table lookup через v_perm_b32.
- Coalesced quant-block loads.
- Vectorized loads и software pipelining.
- Decode-once unpacking.
- Singleton и multi-row specialization.
- Weight-stationary execution.
- Register reuse.
- Более крупные fused expert kernels.
- WMMA и DOT4, где это выгодно.

В свежем коде packed signs по умолчанию включены на RDNA2, но не глобально на RDNA3. Новый IQ4 v_perm lookup также ограничен RDNA2/gfx906.

Исследуй перенос на direct-GGUF owner8 path gfx1103. Смотри фактическую ISA LLVM 24, не предполагай, что исходный код соответствует машинным инструкциям.

Доноры:

https://github.com/0FL01/RedStrata/commit/1b30d2a9

https://github.com/0FL01/RedStrata/blob/main/src/kernels/cuda/iq_kernels.cu

https://github.com/AaronWangTT/llama.cpp/blob/QWen3.6-35B-A3B-Fast/ggml/src/ggml-cuda/q35moe-ffnm.cuh

https://github.com/bpx03/QEngine/blob/main/src/flash/flash_kernels.cuh

https://github.com/0FL01/GCNStrata

https://github.com/ikawrakow/ik_llama.cpp

Если текущая декомпозиция expert execution препятствует приближению к memory roofline, перестраивай её.

## P2. Объединение Q5_K pair и LDS fusion

У нас уже есть два перспективных механизма:

https://github.com/0FL01/RedStrata/commit/b41921e0

STRATA_PHOENIX_Q5_GDN_PAIR=1

90 реальных GDN projections, 692 MB весов: 10.611 → 8.628 ms, bit-exact.

https://github.com/0FL01/RedStrata/commit/ac4541c3

STRATA_PHOENIX_ROLE_LDS_Q8=1

Warm English continuation: 32.83 → 34.08 tok/s, все IDs совпадают.

Обе оптимизации пока выключены в production.

Не закрывай гипотезу из-за noisy cold HTTP benchmark на 96 generated tokens.

При 112 секундах prefill экономия 4% от трёх секунд decode почти незаметна в общем wall time.

Проведи экспериментальное исследование совместной работы Q5 pair и LDS fusion.

Основной контекст 32K, generated tokens 512–1024. Раздельно cold и RESTORE/warm.

Выясни причину расхождения cold/warm, измерь steady-state round, startup stalls, proposal cost, memory pressure.

После этого углубляй kernels, если увидишь оставшиеся утечки.

Не просто включай оба флага. Исследуй возможность укрупнения и объединения самих execution stages.

## P3. Deferred GDN commit — устранение полного прохода по recurrent state

Сейчас 30 GDN layers, 32 value heads, state 128×128 FP32.

Общий state ~62.91 MB.

Отдельный commit читает и записывает около 125.83 MB, стоимость ~1.70 ms.

Это уже близко к memory roofline. Полировка существующего commit kernel вряд ли даст крупный профит.

Исследуй принципиально другой механизм: commit-on-read.

Вместо отдельного прохода по state после verification сохрани accepted rounded delta/decay, а применение сделай внутри следующего recurrent kernel при загрузке state.

Цель устранить дополнительный полный read/write state pass.

Донор:

https://github.com/AaronWangTT/llama.cpp/blob/7d6a820e571dd1e8978d4f648b8d02f5f52560f9/ggml/src/ggml-cuda/qwen35-decode.cuh#L870

Изучи q35moe_gdnr, q35moe_gdn_replay, replay inside next recurrence.

Адаптируй под уже существующие rounded GDN deltas RedStrata.

https://github.com/0FL01/RedStrata/commit/ef3f6e55

Исследуй register pressure, lifetime pending deltas, accepted prefix, W1/W2 transitions, rollback и материализацию состояния при SAVE/RESTORE/STOP.

Не копируй чужой state machine целиком. Используй его как донор dataflow.

Сначала математически оцени доступную экономию, затем временный прототип и реальные measurements.

## P4. Native MTP — predictive wider windows

W3 уже показал 37.43 tok/s на counting workload, но не окупился стабильно на English prose/review.

Предыдущий online controller W2/W3 тоже проиграл из-за стоимости платных probes.

Не повторяй тот же эксперимент под другим названием.

Нужен механизм прогнозирования окупаемости второго draft ДО выполнения дорогого дополнительного verifier round.

Исследуй:

- Draft confidence, margin и entropy.
- Conditional acceptance второго и третьего draft.
- Историю accepted/rejected windows.
- Повторяемость code patterns и локальную предсказуемость.
- Target-anchored MTP chain.
- Variable-width execution с дешёвым выбором W1/W2/W3/W4.
- Offline replay и оценку oracle ceiling.

Доноры:

https://github.com/bpx03/QEngine/blob/main/src/flash/flash.cu

https://github.com/AaronWangTT/llama.cpp/blob/QWen3.6-35B-A3B-Fast/QWEN36-FAST.md

https://github.com/0FL01/RedStrata/commit/b8eec0c4

Для W2:

yield = 1 + p1

Для W3:

yield = 1 + p1 + p1*p2

p2 — conditional acceptance второго draft.

Основная метрика — полная стоимость emitted token, включая proposals, verification, rollback, commit.

Не оптимизируй acceptance отдельно от стоимости round.

После удешевления IQ experts и GDN снова измерь wider windows. Их экономика изменится.

DFlash2 не используем. Только native MTP.

## P5. Остаточные утечки и собственные гипотезы

Full Q6_K target head уже читает 417.18 MB примерно за 4.868 ms, практически на измеренном streaming roofline.

Не трать большое количество итераций на очередной Q6_K GEMV без математического обоснования доступного профита.

Исследуй оставшиеся 5.474 ms вне dispatch: какие из них действительно устранимы, какие относятся к необходимому host work, PLE, submission и dependencies.

Изучи GPU-native NextN expert plan, сокращение промежуточных fences, fused sampling, proposal lifecycle, QSA и sparse KV reuse.

Переиспользуй результаты текущего параллельного RDNA2 R&D, если они применимы на gfx1103.

Свободно добавляй собственные гипотезы, если профилирование показывает более перспективное направление.

---

## Как работать

Ты исполнитель R&D, а не агент по составлению планов.

Во время планирования ТЕБЕ нужно проводить профилирование, писать временные benchmarks, скрипты и прототипы, на уровне kernel и ISA оценивать утечки текущей реализации.

Изучение кода доноров это только треть дела. Основной профит будет от экспериментального прощупывания, нескольких углубляющихся итераций и рефлексии.

Доноров клонируй в кеш-папку текущей цели, переиспользуй существующие clones. Изучай конкретные механизмы реализации.

Максимум 2 general-purpose сабагента одновременно.

Используй их для параллельного RECON, независимого прототипирования и ревью. Делегируй конкретные измеримые гипотезы, а сам продолжай исследовать другую часть critical path.

После существенных оптимизаций используй general для независимого ревью математики, арифметики kernels, ISA, memory layout, reduction order и speculative state. Пусть сабагент пытается опровергнуть результат своими проверками.

Основные E2E тесты на 32K контексте для быстроты разработки. Оригинальные UD-IQ3_S, Q4_0 KV, capacity 200K, ROCm 10.2 и native MTP являются исходным baseline.

Работай автономно длинными циклами:

**Профилирование → математическая оценка → гипотеза → временный прототип → benchmark → измерение → анализ → рефлексия → углубление → реализация → следующий эксперимент.**

Не заканчивай после RECON. Не заканчивай после первого прироста.

План это езда по GPS, а не по рельсам. План мнём как глину (глиномес).

P0–P5 это карта гипотез, а не бюрократический чек-лист. Свободно меняй порядок, объединяй направления, отбрасывай неэффективные подходы.

Действуй венчурно. Не бойся крупных рефакторингов, hard replace старых kernels, изменения dataflow и execution graph.

Если эксперимент провалился, выясняй root cause. Не ограничивайся констатацией отсутствия прироста. Пересмотри математическую модель и проведи следующий эксперимент.

Если профит детерминированно получен, арифметика проверена и E2E измерения подтверждают выигрыш — коммит и пуш в main. Не накапливай успешные оптимизации в бесконечных приватных патчах.

Фиксируй каждый доказанный выигрыш отдельным осмысленным коммитом. Результат становится новым baseline для дальнейшей работы.

После существенного изменения перепрофилируй бинарник: bottleneck может переместиться.

Не мешай параллельному агенту RX 6700 XT, используй отдельное рабочее дерево и интегрируй свои изменения в актуальный main, сохраняя его работу.

---

Сделай копию этой подсказки в текущую цель как Wave 2.

Документ цели это глина, её можно мять как угодно по ходу работ. В эту глину записывай гипотезы, удачи, неудачи, измерения, расчёты, результаты ревью и коммиты.

Не превращай документацию в самостоятельный проект. Сначала эксперимент и результат, потом короткая фиксация evidence.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы.

Успешные оптимизации интегрируй в main, коммить, пушь, собирай production binary и проверяй end-to-end прирост.

В финале покажи достигнутый decode/prefill, фактическое приближение к memory roofline, оставшиеся утечки, неудачные подходы и итоговый production binary.

Приступай к профилированию. Действуй агрессивно.
