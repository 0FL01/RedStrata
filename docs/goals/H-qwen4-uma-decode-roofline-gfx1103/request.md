Target work server (RX 780M): ssh stfu@192.168.76.144 -i ~/.ssh/laptop

```
# GOAL: Qwen4 UMA-native Decode Roofline — Radeon 780M

Приступай к новой волне R&D по ускорению Qwen4-35B-A3B на phoenix-nxm (Ryzen 7840HS, Radeon 780M, gfx1103, 32 GiB RAM).

Изучи последние коммиты RedStrata, текущий production binary, предыдущую цель 780m-qwen4-decode и накопленный ledger.

Текущий decode ~21–22 tok/s. Цель выйти на 30, затем 35–40+ tok/s. Это промежуточные ориентиры, а не потолок.

Действуй максимально агрессивно и венчурно, большими архитектурными шагами. Риски экспериментальных подходов приняты пользователем. Старый неэффективный код можно безжалостно hard replace, если новая архитектура экспериментально показывает себя лучше.

Не ограничивайся настройкой флагов, существующей архитектурой и локальными оптимизациями. Исследуй фундаментальное изменение dataflow.

## P0. RECON и доноры

Склонируй во временную кеш-папку текущего R&D актуальные репозитории:

- https://github.com/AaronWangTT/llama.cpp — ветка QWen3.6-35B-A3B-Fast
- https://github.com/bpx03/QEngine
- https://github.com/0FL01/GCNStrata
- https://github.com/Niko1221/Strata
- https://github.com/simplexai-labs/PolyStrata
- https://github.com/ikawrakow/ik_llama.cpp

Используй general-purpose сабагентов для параллельного глубокого RECON доноров. Пусть изучают исходники, kernels, dispatch, коммиты и механизмы ускорения, сравнивают непосредственно с нашей реализацией.

Особенно внимательно изучи нового донора, специализированного под gfx1103:

https://github.com/AaronWangTT/llama.cpp/blob/QWen3.6-35B-A3B-Fast/QWEN36-FAST.md

На Radeon 780M этот движок достигает 43.72 tok/s decode при 32K на Qwen3.6-35B-A3B. Геометрия MoE и GDN близка к Qwen4.

Нужно понять, за счёт каких архитектурных и низкоуровневых механизмов получена такая эффективность и как адаптировать их под наши оригинальные UD-IQ3_S веса.

## P1. Актуальный baseline и математический roofline

Собери актуальный main под gfx1103, оцени уже интегрированные оптимизации RDNA2:

- https://github.com/0FL01/RedStrata/commit/698b2832
- https://github.com/0FL01/RedStrata/commit/a8fcea67
- https://github.com/0FL01/RedStrata/commit/41854924
- https://github.com/0FL01/RedStrata/commit/64d8d769
- https://github.com/0FL01/RedStrata/commit/59d8a119
- https://github.com/0FL01/RedStrata/commit/195fffcd

Не реализуй заново то, что уже есть.

Приступай к профилированию на 32K prompt.

Разложи speculative round на CPU expert execution, GPU execution, exposed waits, DDR5 traffic, HC, GDN, QSA, head, MTP и synchronization.

Построй математический roofline непосредственно для нашего 7840HS. Измерь реальную эффективную bandwidth CPU, GPU и их совместной работы.

Исследуй не только длительность kernels, но и фактическую загрузку исполнительных блоков, VGPR, LDS, WMMA, DOT4, memory transactions, idle intervals.

Нужна математическая оценка того, какие миллисекунды реально можно устранить.

## P2. UMA-native execution — основной архитектурный рывок

Перестань воспринимать Radeon 780M как дискретную видеокарту, у которой закончилась VRAM.

Сейчас production использует около 256 expert-cache slots, cache hit порядка 2.5%, практически все routed experts выполняются CPU.

При этом CPU и GPU используют одну физическую DDR5.

Изучи:

https://github.com/0FL01/RedStrata/blob/main/docs/goals/2026-12-02-phoenix-native-uma.md

https://github.com/0FL01/RedStrata/blob/main/docs/goals/phoenix-uma/direct-mmq/README.md

https://github.com/0FL01/RedStrata/blob/main/src/poly/engine.cpp

https://github.com/0FL01/RedStrata/blob/main/src/core/expert_source.cpp

На нашем 780M уже измерено около 75 GB/s при GPU-чтении зарегистрированных оригинальных GGUF pages.

Переноси механизм file-owned GPU-visible backing из strata-poly в native Qwen4 backend.

Исследуй агрессивно:

- Single backing оригинальных expert tensors, доступный CPU и GPU.
- Прямые GPU aliases исходных GGUF tensors через mapped memory.
- Отказ от промежуточного expert blob assembly и лишних физических копий.
- GPU-native expert dispatch.
- Полностью GPU-driven MoE execution.
- Гибридное исполнение с динамическим разделением CPU/GPU.
- Переиспользование prefill workspace и изменение memory ownership между PP и TG.

Не привязывайся к текущему cache allocator. Если архитектура с GPU-visible оригинальными весами лучше, перестраивай execution path под неё.

Учитывай, что gate/up/down могут находиться в отдельных GGUF tensors. Исследуй прямую передачу отдельных role pointers в kernels.

Экспериментально найди оптимальное распределение работы между CPU и GPU. Оптимизируй общий critical path и потребление DDR5 bandwidth, а не максимальный GPU share сам по себе.

## P3. Fused MoE verifier специально для gfx1103

Основной донор:

https://github.com/AaronWangTT/llama.cpp/blob/QWen3.6-35B-A3B-Fast/ggml/src/ggml-cuda/q35moe-ffnm.cuh

У донора MoE сокращён с 15 до 5 launches на слой. Expert products достигают 79.5 GB/s.

Изучи owner map, multiplicity-aware execution, shared weight reads между verification rows, объединение routed/shared expert down.

Адаптируй под наши IQ3_S, IQ4_XS, Q4_K и остальные реальные форматы Qwen4.

Исследуй weight-stationary execution, decode-once unpacking, register reuse, software pipelining, fused gate/up/SiLU/quantization/down.

Используй аппаратные WMMA RDNA3 там, где они математически и экспериментально выгодны. Не ограничивайся SIMT kernels из RDNA2.

Исследуй архитектуру компактного MoE execution graph, где GPU самостоятельно формирует работу по expert IDs, а CPU не обслуживает каждую мелкую стадию.

Дополнительные доноры:

https://github.com/bpx03/QEngine/blob/main/src/flash/flash_kernels.cuh

https://github.com/0FL01/GCNStrata/commit/afbf25ef

## P4. Native MTP — удешевление proposal и verification

DFlash2 вне scope. Если речь идёт о speculative decode, используем только native MTP Qwen4.

На UMA полный Q6_K draft head требует чтения около 417 MB весов на каждый proposal. Это дорого.

Изучи:

https://github.com/bpx03/QEngine/blob/main/tools/draft_vocab.py

https://github.com/AaronWangTT/llama.cpp/blob/QWen3.6-35B-A3B-Fast/QWEN36-FAST.md

Реализуй и исследуй frequency-ranked draft vocabulary, включая токены текущего контекста и специальные токены.

Экспериментируй с 16K/32K/65K shortlist, GPU-friendly layout, mapping оригинальных token IDs и сохранением acceptance.

Изучи GPU-native MTP lifecycle:

https://github.com/bpx03/QEngine/blob/main/src/flash/flash.cu

Worker::spec_body, Worker::mtp_core, spec_launch, spec_finish, k_accept, k_next.

Устраняй D2H → CPU ExpertPlan → H2D, промежуточные fences и повторные проходы.

Изучи возможность завершать draft catch-up сразу после обновления необходимого KV/index state, не вычисляя результаты, которые никем не потребляются.

После удешевления verifier вернись к W3/W4, включая target-anchored MTP chain из QEngine. Математически оцени break-even, затем экспериментально проверь.

Основная метрика — стоимость emitted token, а не acceptance rate отдельно от стоимости round.

## P5. HC, GDN и dense kernels

Доноры:

https://github.com/AaronWangTT/llama.cpp/blob/QWen3.6-35B-A3B-Fast/ggml/src/ggml-cuda/qwen35-decode.cuh

https://github.com/AaronWangTT/llama.cpp/blob/QWen3.6-35B-A3B-Fast/ggml/src/ggml-cuda/q35moe-lfuse.cuh

https://github.com/bpx03/QEngine/blob/main/src/flash/flash.cu

https://github.com/0FL01/GCNStrata/commit/795e0488

https://github.com/0FL01/GCNStrata/commit/a603c96b

Изучи GDN replay, fused recurrent preparation, projection + causal convolution, multi-row HC, shared activation quantization, signed Q6_K unpacking, объединение независимых projections.

У донора recurrent block сокращён с 27 до 13 launches, а GDN replay kernel с 148 до 81 µs.

Исследуй возможность держать промежуточные данные в registers/LDS, не записывать и не перечитывать их из DDR5 без необходимости.

Пощупай persistent kernels и укрупнение execution graph. Если текущая декомпозиция слоя неэффективна, меняй её.

## P6. QSA и few-token WMMA attention

Доноры:

https://github.com/AaronWangTT/llama.cpp/blob/QWen3.6-35B-A3B-Fast/ggml/src/ggml-cuda/q35moe-fagqa4.cuh

https://github.com/bpx03/QEngine/blob/main/src/flash/flash_kernels.cuh

https://github.com/0FL01/GCNStrata/commit/1812c74d

Исследуй совместное чтение K/V для verification rows, объединение пересекающихся selected blocks, cooperative radix top-k, fused score/selection/merge.

Адаптируй few-token WMMA attention под sparse QSA Qwen4 и текущий Q4_0 KV.

Проверь, где мы повторно читаем одни и те же pooled index keys, K/V rows и промежуточные данные.

Исследуй software pipelining загрузок, register pressure, LDS layout и устранение последовательных memory stalls.

## P7. Prefill как дополнительное направление

Если во время RECON обнаружишь крупные утечки prefill, исследуй их, особенно если оптимизация переиспользуется в decode.

Свежие доноры непосредственно для 780M:

- https://github.com/Niko1221/Strata/pull/8022 — LDS-tiled WMMA GEMM.
- https://github.com/Niko1221/Strata/pull/8023 — small-row GEMV и shared expert.
- https://github.com/Niko1221/Strata/pull/8024 — phased GDN chunk scan.
- https://github.com/Niko1221/Strata/issues/8019 — общий RECON gfx1103.

Не ограничивайся переносом готовых kernels. Используй идеи доноров как строительный материал для собственных реализаций.

---

## Как работать

Во время планирования ТЕБЕ нужно проводить профилирование, писать временные скрипты, microbenchmarks и прототипы, на уровне ядра оценивать утечки текущей реализации.

Изучение кода доноров это только треть дела. Основной профит будет от экспериментального прощупывания, нескольких углубляющихся итераций и рефлексии.

E2E тесты гоняй на 32K prompt для максимальной скорости R&D. Используй текущую конфигурацию оригинальной Qwen4 UD-IQ3_S, Q4_0 KV, 200K capacity и native MTP как исходную точку.

Работай автономно длинными циклами:

**Профилирование → математическая гипотеза → временный прототип → benchmark → измерение → анализ → углубление и рефлексия → реализация → следующий эксперимент.**

Не заканчивай работу составлением плана. После RECON сразу переходи к реализации.

План это езда по GPS, а не по рельсам. План мнём как глину (глиномес).

P0–P7 это карта гипотез, а не чек-лист. Начинай с актуального baseline, после двигайся по наиболее перспективной измеряемой утечке.

Действуй агрессивно. Если видишь возможность архитектурного рывка, прототипируй его, а не откладывай в backlog.

Используй general-purpose сабагентов для независимого RECON и ревью полученных результатов. Пусть самостоятельно перепроверяют математику, арифметику kernels, ISA, порядок вычислений и корректность speculative state. Пусть пытаются опровергнуть твою реализацию собственными экспериментами.

Если профит детерминированно получен, проверен арифметически и подтверждён E2E, коммит и пуш в main. Далее результат становится новым baseline.

При неудачах выясняй почему ожидания не подтвердились, пересматривай математическую модель и пробуй принципиально другие подходы.

После существенных изменений перепрофилируй бинарник, утечка может переместиться.

Не зацикливайся на одной гипотезе. Не занимайся бюрократией, формальными планами и бесконечным составлением документов вместо экспериментов.

Параллельному агенту, который оптимизирует RX 6700 XT, не мешай. Используй отдельную R&D директорию.

---

Создай цель H-qwen4-uma-decode-roofline-gfx1103, сделай копию моей подсказки и первоначального плана.

Документ цели это глина, её можно мять как угодно по ходу работ. В эту глину записывай удачи, неудачи, реальные измерения, расчёты и новые гипотезы.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы. Не останавливайся на первом приросте или достижении 30 tok/s.

Успешные оптимизации интегрируй в main, собирай production binary и проверяй end-to-end прирост.

В финале покажи измеренный decode/prefill, достигнутый memory roofline, результаты арифметического ревью, неудачные подходы и оставшиеся bottlenecks.

Приступай к профилированию и экспериментам. Действуй венчурно.
```

Так же уточняю, в этом репо работает другой агент с RX 6700 XT - ему не мешать

правки в main ветку заливать и двигать baseline

Жду результат
