# Operator request (verbatim, 2026-12-05)

# GOAL: Qwen4-35B-A3B Decode Roofline на gfx1031

Изучи последние коммиты RedStrata, текущий production binary, архитектуру Qwen4 и накопленный ledger гипотез.

Цель: максимально ускорить single-stream decode Qwen4-35B-A3B на RX 6700 XT + Ryzen 5700X.

Текущий ориентир 39–45 tok/s. Первый рубеж 50 tok/s, следующий 60 tok/s, далее исследуй достижимый потолок железа. Не воспринимай эти цифры как потолок цели.

Действуй агрессивно, рискованно, экспериментируй с архитектурой исполнения, размещением весов, scheduling, fusion, memory layout и kernels. Не ограничивайся инкрементальными улучшениями. Рискованные гипотезы допустимы и приветствуются, если их можно экспериментально проверить.

## P0. RECON и доноры

Изучи:

- https://github.com/0FL01/RedStrata/blob/main/docs/goals/ledger.md
- https://github.com/Niko1221/Strata
- https://github.com/simplexai-labs/PolyStrata
- https://github.com/ggml-org/llama.cpp
- https://github.com/ikawrakow/ik_llama.cpp

Склонируй актуальные репозитории доноров во временную директорию R&D. Изучай непосредственно исходники, историю коммитов, dispatch paths, kernels и их бенчмарки, а не только README.

Особое внимание:

- https://github.com/Niko1221/Strata/blob/main/docs/MMVQ_IL_TABLE.md
- https://github.com/Niko1221/Strata/blob/main/docs/QSAROWS.md
- https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md
- https://github.com/simplexai-labs/PolyStrata/blob/main/docs/AMD_HIP.md
- https://github.com/0FL01/RedStrata/blob/main/docs/goals/qwen4-gfx1031/decode-width.md

Доноры являются источником гипотез и реализаций, а не эталоном архитектуры. Свободно комбинируй их подходы, адаптируй под RDNA2, создавай собственные реализации.

## P1. Профилирование и математический roofline

Приступай к профилированию текущего бинарника.

Во время RECON тебе нужно писать временные бенчмарки, скрипты, instrumentation и microbenchmarks. Само чтение исходников составляет только треть исследования. Основная задача RECON заключается в экспериментальном обнаружении утечек производительности.

Разложи decode на составляющие:

- Native MTP proposal, verification, append/seal, commit.
- CPU cold experts, GPU resident experts, PCIe transfers.
- Expert routing, host/device synchronization, exposed waits.
- IQ3_S, IQ4_XS, Q4_K, Q6_K kernels.
- HC, GDN, QSA scoring, top-k, sparse attention.
- LM head, sampling, SSD PLE.
- Memory bandwidth, occupancy, VGPR, LDS, Wave32, DOT4.

Построй математическую модель стоимости токена и speculative round, откалибруй её по реальным измерениям. Определи, сколько миллисекунд можно устранить и где именно они находятся.

Не принимай GPU utilization за доказательство эффективного использования GPU.

## P2. Expert residency и cold expert critical path

Приоритетная гипотеза: текущий production expert profile является равномерным, adaptive swaps отключены, наблюдаемый cache hit около 22%.

Проверь актуальность этих данных.

Исследуй распределение маршрутизации Qwen4 на реальных agentic workloads. Используй имеющиеся routing traces, при необходимости собирай новые.

Экспериментируй:

- Frequency-ranked expert profile.
- Co-miss-aware placement.
- Динамическая адаптация residency.
- Decode-only expert cache.
- Переиспользование prefill workspace после завершения PP.
- Динамическое перераспределение VRAM.
- CPU/GPU miss balancing.
- Weight-stationary execution.

Оптимизируй не абстрактный cache hit rate, а exposed critical path. Исследуй возможность размещения экспертов с учётом одновременных misses, стоимости форматов весов и повторного использования экспертов внутри MTP window.

Если обнаружишь более перспективную архитектуру кеширования, реализуй её временным прототипом, даже если она существенно отличается от текущей.

## P3. Ускорение target verifier

Исследуй W1/W2 execution на уровне kernels.

Приоритетные гипотезы:

- Переиспользование чтения и декодирования quant blocks между verification rows.
- Специализированные Wave32 W2 kernels для IQ3_S/IQ4_XS/Q4_K.
- Портирование принципов interleaved MMVQ на gfx1031.
- Qwen4-specific batched F32 router: 256 experts, top-8.
- Устранение лишних CPU/GPU handshakes.
- Q6_K multi-row LM head.
- Fusion зависимых и независимых операций там, где это даёт измеримый профит.
- Оптимизация QSA_ROWS, score/top-k и sparse attention для decode.
- Сокращение повторного чтения весов и промежуточных данных.

Проверяй реальные shapes, реальные веса и captured activations. Синтетические microbenchmarks используй для декомпозиции проблемы, а не как конечное доказательство ускорения.

Изучай сгенерированный ISA, memory transactions, occupancy, register pressure и причины низкой эффективности конкретных kernels.

## P4. Native MTP

DFlash2 полностью вне scope.

Если исследуешь speculative decode, полагайся только на native MTP Qwen4.

Исследуй:

- GPU-native expert plan для NextN.
- Устранение промежуточного D2H → CPU → H2D round-trip.
- Оптимизацию append/seal lifecycle.
- Удешевление proposal head.
- Совместное использование вычислений и данных между draft и target там, где позволяют зависимости.
- Coupled sampling.
- Adaptive W1/W2 admission.
- Более широкие MTP windows, только если новые экспериментальные данные изменят их экономику.

Оптимизируй стоимость принятого токена, а не количество предложенных токенов или acceptance rate сами по себе.

## P5. Экспериментальный цикл

Основной размер тестового prompt — 32K токенов.

64K используй как контрольный блок для подтверждения результатов и обнаружения деградации при увеличении контекста.

Не расходуй R&D время на постоянное повторение длинных тестов. Быстрые итерации проводи на 32K, перспективные результаты подтверждай на 64K. Production capacity оставляй 200K.

Работай автономно длинными циклами:

**Профилирование → гипотеза → временный прототип → microbenchmark → E2E benchmark → анализ → рефлексия → следующая гипотеза.**

Проводишь несколько углубляющихся итераций, а не один поверхностный benchmark на каждую идею.

При неудачах выясняй механизм, из-за которого ожидания не подтвердились. Пересматривай математическую модель, меняй приоритеты, комбинируй гипотезы.

План работ — GPS навигатор, а не рельсы. План мнём как глину.

Если во время исследования обнаруживается более крупная утечка, свободно меняй направление R&D.

## P6. Независимое ревью арифметики

После получения перспективного измеримого прироста используй сабагента `general` для независимого ревью арифметики.

Сабагент должен самостоятельно изучить baseline, diff, kernels, порядок операций, quantization, accumulation, reduction, routing weights, sampling и состояние target/draft.

Пусть пишет собственные проверочные microbenchmarks и differential tests, пытается опровергнуть корректность твоей реализации и найти скрытые расхождения.

Особенно тщательно проверяй изменения CPU/GPU placement, W1/W2 equivalence и MTP rollback.

Не поручай сабагенту просто подтвердить твою гипотезу. Его задача — найти, где ты ошибся.

Если обнаружены расхождения, выясняй их механизм, исправляй реализацию или явно отделяй изменение арифметики от exact optimization.

## P7. Интеграция и новый baseline

При детерминированно подтверждённом E2E профите и завершённом ревью интегрируй успешную оптимизацию в main, коммит и пуш, собирай production binary.

Каждый закреплённый результат становится новым baseline для последующих итераций.

После существенного изменения перепрофилируй бинарник. Bottleneck может переместиться в совершенно другую часть архитектуры.

Не складывай механически проценты ускорения из разных экспериментов. Измеряй совместный эффект интегрированных оптимизаций.

## P8. Живая цель

Создай документ цели `H-qwen4-decode-roofline`, сделай в нём копию этого промпта и первоначального плана.

Помни: документ цели — глина. Её можно мять как угодно по ходу работ.

Записывай туда:

- Гипотезы и их математическое обоснование.
- Удачные и неудачные эксперименты.
- Измерения и профили.
- Причины расхождения ожиданий с реальностью.
- Результаты независимого ревью.
- Коммиты и новые baseline.
- Перспективные направления дальнейшего исследования.

Обновляй hypothesis ledger по мере получения доказательств.

Не останавливайся после первой успешной оптимизации или достижения 50 tok/s. Продолжай исследование, пока остаются перспективные проверяемые гипотезы.

В финале покажи достигнутую скорость decode на 32K и контрольном 64K, математический roofline, оставшиеся bottlenecks, неудачные подходы, результаты arithmetic review и собранный бинарник. Удали временный R&D мусор, сохранив воспроизводимые бенчмарки и доказательства.

---

Переходи от RECON к реализации цели.

Действуй агрессивно. Экспериментируй. Проверяй математикой. Опровергай собственные гипотезы. Закрепляй измеримый результат и двигайся дальше.

Приступай к профилированию.

## Follow-up

- 2026-12-05: use `general-purpose` subagents for reconnaissance.

## Wave 2 (verbatim, 2026-12-05 evening)

Закончи текущую оптимизацию, закрепи измеримый результат и переходи к следующей волне R&D в рамках текущей цели H-qwen4-decode-roofline.

Продолжаем выжимать максимальный decode из RX 6700 XT. 80 tok/s уже достигнуты, теперь ориентир 90–100+, но не воспринимай это как потолок.

Действуй агрессивно и рискованно в выборе архитектурных и низкоуровневых гипотез. Не ограничивайся настройкой существующих флагов.

Изучи последние коммиты и актуальный профиль бинарника, не повторяй уже сделанную работу.

### Доноры

Склонируй во временную кеш-папку текущего R&D:

- https://github.com/bpx03/QEngine
- https://github.com/0FL01/GCNStrata

Используй существующую директорию donors текущей цели. Для углублённого параллельного RECON используй general-purpose сабагентов, пусть исследуют непосредственно исходники, коммиты, dispatch paths, kernels и сравнивают с нашим текущим кодом. Нужны конкретные механизмы портирования, а не пересказ документации.

### P1. Target-anchored native MTP

Изучи QEngine FLASH_MTP_CHAIN=main: https://github.com/bpx03/QEngine/blob/main/src/flash/flash.cu — Worker::mtp_core, Worker::spec_body, mtp_chain_main_. QEngine для последовательных MTP drafts повторно использует hidden state target trunk вместо hidden state предыдущего draft. В доноре conditional agreement для drafts 2/3/4 изменился с 0.47/0.18/0.17 до 0.56/0.41/0.30. Это новая предпосылка для пересмотра ранее отвергнутых W3/W4. Сначала экспериментально оцени acceptance на наших весах, затем стоимость дополнительного draft и verification row. Математически оцени break-even для W3/W4, исследуй, как удешевить всю цепочку. Не предполагай, что цифры QEngine автоматически воспроизводятся на наших весах. DFlash2 вне scope. Только native MTP.

### P2. GPU-native NextN lifecycle

Донор: QEngine src/flash/flash.cu — Worker::spec_body, mtp_core, spec_launch, spec_finish, k_accept, k_next. Исследуй возможность переноса native MTP lifecycle на GPU, убрать D2H expert IDs → CPU ExpertPlan → H2D, промежуточные synchronization, отдельные append/seal fences. Все NextN experts уже resident. Пощупай GPU-native expert plan, graph-native proposal, batched append и подготовку следующего speculative window. Не ограничивайся микрооптимизацией существующих вызовов, исследуй изменение самого dataflow.

### P3. Frequency-ranked draft vocabulary

Донор: QEngine tools/draft_vocab.py. Сейчас у нас STRATA_NEXTN_HEAD_ROWS=65536 использует начало vocabulary. Исследуй FR-Spec-style ranking по реальным generated tokens агентных workloads: code, reasoning, tool calls, JSON, русский язык. Попробуй 16K/32K/65K rows, перестановку оригинального Q6_K head и обратный token mapping. Найди оптимум между стоимостью proposal и acceptance. Target verifier сохраняет полный vocabulary.

### P4. Fused router chain

Донор: GCNStrata commit afbf25ef, docs/goals/2026-11-19-layer-chain-gfx906.md — router_chain_fused: GEMV → top-k → doorbell в одном kernel через last-CTA completion. Адаптируй под gfx1031 Wave32, Qwen4 2048 × 256, top-8 и существующую арифметику. Исследуй не только сокращение graph nodes, но и более ранний запуск CPU expert pool.

### P5. Q6_K и LM head

Доноры: GCNStrata a603c96b, 795e0488, f3a569ca. Исследуй Q6KTraitsX, signed unpack once для W2, integer dot correction, weight reuse, fused argmax + nonfinite scan. Профилируй реальные Qwen4 shapes, изучай ISA, DOT4, VGPR, LDS, memory transactions. Сравнивай с текущими RDNA2 kernels, не с устаревшим baseline. Отдельная агрессивная гипотеза: QEngine src/kernels/head4r.cu — INT4 screening полного vocabulary с rescore оригинальными Q6_K rows. Исследуй математически и экспериментально возможность дешёвого target head. Учитывай, что shortlist rescore сам по себе не доказывает эквивалентность полного target distribution.

### P6. QSA и GDN

Доноры: GCNStrata 1812c74d; QEngine src/flash/flash_kernels.cuh, src/flash/flash.cu. Исследуй cooperative radix top-k, k_idx_sel1, QSA merge/combine fusion, совместное чтение K/V для verification rows. Для GDN изучи FLASH_DNCONVF, quantized projection + causal convolution, объединение независимых projections и устранение global-memory intermediates. Учитывай существующие gdn_step_norm_multi, STRATA_QFUSE, STRATA_FUSE_CONVAB, QSAROWS. Не переизобретай уже реализованное.

### P7. Phase-adaptive VRAM

Доноры: QEngine src/flash/flash.cu; GCNStrata docs/goals/2026-12-03-loop-phase-arena.md. Изучи lend_use, ec_tick, lifetime batch buffers. Исследуй максимальное переиспользование prefill workspace для decode residency, стабильные allocations с изменяемым ownership. Q4_0 KV уже поддерживается в main, отдельно оцени перераспределение высвобождаемого ~1 GiB VRAM под experts, стоимость rotation/codec и качество относительно текущего Q8_0. Оптимизируй exposed critical path, а не cache hit rate ради cache hit rate.

---

Во время планирования ТЕБЕ нужно проводить профилирование, писать временные бенчмарки и прототипы, на уровне ядра оценивать утечки. Изучение кода доноров это только треть дела, основной профит будет от экспериментального прощупывания текущей реализации.

Основные E2E итерации гоняй на 32K prompt для быстроты R&D, 64K используй как контроль накопленных успешных оптимизаций. Capacity 200K.

Работай автономно длинными циклами: Профилирование → гипотеза → математическая оценка → временный прототип/бенчмарк → измерение → анализ → углубление и рефлексия → следующий эксперимент.

План это езда по GPS, а не по рельсам. План мнём как глину (глиномес).

Используй general-purpose сабагента для независимого ревью расчётов, арифметики kernels, ISA и корректности реализации. Пусть пытается опровергнуть полученный результат, а не просто подтвердить его.

Если профит детерминированно получен и проверен, коммит и пуш в main, закрепляем новый baseline и идём дальше.

После существенных изменений перепрофилируй бинарник, bottleneck может переместиться. При неудачах выясняй почему ожидания не подтвердились, пересматривай гипотезы, не зацикливайся на одном направлении.

Свободно меняй порядок P1–P7, объединяй гипотезы, добавляй собственные. Не трать время на бюрократию и формальное прохождение пунктов плана.

Сделай копию этой подсказки в текущую цель, дополни живой план. В эту глину записывай удачи, неудачи, измерения и новые гипотезы.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы. Успешные оптимизации интегрируй в main и production binary, проверяй end-to-end прирост.

Закончи текущую оптимизацию и приступай к следующей волне RECON → реализации.

## Wave 3 (verbatim, 2026-12-06): ROCm 10.2 / LLVM 24

Закончи текущую оптимизацию и квалификацию бинарника, после чего переходи на ROCm 10.2 / LLVM 24 в рамках текущей цели H-qwen4-decode-roofline.

ROCm 7.13 откладываем, оставляем только как контрольный baseline и для rollback. Дальнейший R&D и низкоуровневые оптимизации точим под ROCm 10.2.

Изучи наш предыдущий опыт миграции:

https://github.com/0FL01/RedStrata/blob/main/docs/goals/2026-12-04-rocm102-migration.md

https://github.com/0FL01/RedStrata/tree/main/docs/goals/rocm102-migration/tools

На Radeon 780M переход на LLVM 24 уже давал измеримый прирост decode за счёт codegen, а новый ROCr снизил overhead фонового CPU thread.

### P1. Миграция

Проведи RECON доступности ROCm 10.2 для gfx1031. Используй отдельный SDK venv, не смешивай библиотеки разных версий.

Если встретишь проблемы совместимости, исследуй и устраняй их, а не откатывайся сразу на 7.13.

Собери один и тот же актуальный commit на обоих SDK, проведи ABBA на 32K контексте с текущим оптимизированным профилем. Сравни decode, prefill, acceptance, window latency, CPU pool, GPU execution и runtime overhead.

После подтверждения работоспособности и отсутствия существенных регрессий переходи на ROCm 10.2 как новый основной baseline.

### P2. Перепрофилирование и LLVM 24 R&D

Не ограничивайся сменой SDK. Нас интересуют новые возможности оптимизации, которые открывает LLVM 24.

Перепрофилируй весь актуальный decode path. Сравни linked ISA LLVM 23/24, VGPR, spills, SALU, VALU, DOT4, v_perm, memory dependency waits и instruction scheduling.

Особенно исследуй:

- IQ3/IQ4 expert kernels.
- Owner8 и half-wave down.
- Q5_K/Q6_K multi-row GEMV.
- HC fused projections.
- Native NextN proposal и draft head.
- HIP Graph scheduling, ROCr и CPU-row tail.

Перепроверь старые оптимизационные гипотезы, которые упирались в compiler codegen или runtime 7.13. Их экономика могла измениться.

Если ручная оптимизация теперь мешает LLVM 24 генерировать более эффективную ISA, безжалостно переписывай её.

Используй @general для параллельного RECON компилятора, ISA и независимого арифметического ревью. Максимум 2 @general одновременно.

### P3. Продолжение текущего decode R&D

Не воспринимай миграцию как отдельную бюрократическую цель. Это продолжение текущей кампании.

После перехода продолжай агрессивно прощупывать оставшиеся утечки. Исследуй request-aware draft vocabulary, fused head/argmax, CPU expert tail и удешевление wider native MTP verifier.

До 100 tok/s на 32K осталось устранить примерно 1.65 ms/round при текущем speculative yield. После достижения 100 продолжай копать дальше, если остаются перспективные гипотезы.

Во время планирования ТЕБЕ нужно профилировать, писать временные microbenchmarks, прототипы и экспериментально проверять гипотезы.

План это езда по GPS, а не по рельсам. План мнём как глину.

Действуй венчурно, риски экспериментальных подходов приняты. Не зацикливайся на сохранении совместимости новых оптимизаций с ROCm 7.13 ценой производительности на 10.2.

Если профит детерминированно получен, проверен арифметически через @general и подтверждён E2E — коммит и пуш в main. Далее перепрофилирование и следующая итерация.

Докинь копию этой подсказки в текущую цель, фиксируй удачи, неудачи, реальные измерения и новые гипотезы.

В финале production binary должен использовать согласованный ROCm 10.2 compiler/runtime stack. Проверь фактически загруженные библиотеки через /proc, а не только CMakeCache.

Приступай. Действуй агрессивно.


### Последующие уточнения оператора

> фокус тогда на оптимизации W2, W3/W4 убрать из scope и прекратить оптимизации для них
>
> никаких закреплений, добивайся корректной работы либо выпиливай из код базы этот мусор
>
> я сделал переименование и cleanup от старых весов
>
> теперь это используем /home/stfu/.lmstudio/models/unsloth/Qwen4-35B-A3B-UD-IQ3_S-Abliterated-Multilingual-v2/ и engram q8_0 пробуем /home/stfu/.lmstudio/models/unsloth/Qwen4-35B-A3B-UD-IQ3_S-Abliterated-Multilingual-v2/Qwen4-35B-A3B-ngram-Q8_0.gguf
>
> и далее продолжить
>
> сравнивай engram текущий с q8_0, интересует `time-to-correct-solution на Q8_0`
