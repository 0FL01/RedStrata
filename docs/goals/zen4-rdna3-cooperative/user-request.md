# GOAL: Zen4 + RDNA3 Cooperative Draft Execution

Изучи последние коммиты и результаты предыдущих GOAL. Нужно задействовать CPU Ryzen 7 7840HS для дальнейшего ускорения DFlash2 и многотокенного исполнения Inkling, используя AVX-512 VNNI, BF16, VBMI/VBMI2 совместно с RDNA3 gfx1103.

CPU и GPU рассматривай как единый heterogeneous execution engine, исследуй распределение вычислений, overlap, memory placement, cache locality и общий энергетический бюджет APU.

Не ограничивайся переносом всего drafter на CPU.

## P1. Cooperative BF16 draft attention

Гипотеза уже подтверждена аппаратным прототипом и E2E на phoenix-nxm.

Геометрия DFlash2: 5 layers, 8 query positions, 32 Q heads, 8 KV heads, head dimension 128, SWA 2048.

Предварительные leaf benchmarks всех пяти attention layers:

- GPU FP32: 10.377 ms.
- CPU BF16, 4 cores: 5.875 ms.
- CPU BF16, 8 cores: 3.660 ms.
- Hybrid 6 CPU / 2 GPU KV groups, 8 CPU cores: 2.745 ms.
- Relative L2 error: 0.0025974.

Реализованный временный E2E prototype:

- Host-mapped coherent BF16 shadow KV.
- K layout: group-major, physical ring positions.
- V layout: transposed pairs of BF16 values по соседним key positions для VDPBF16PS.
- GPU обновляет CPU shadow cache при append, без полного копирования KV на каждом proposal.
- Q и ephemeral K/V передаются через persistent pinned buffers.
- HIP event после readback, далее GPU запускает свою часть attention, CPU параллельно выполняет остальные GQA groups.
- CPU использует VDPBF16PS для QK и PV с FP32 accumulators.
- Результаты объединяются перед output projection.
- OpenMP passive workers, affinity на физических ядрах.

E2E, 8K, 128 output IDs, один и тот же target verifier и placement:

- GPU control A: 17.87 tok/s, p90 148.27 ms.
- CPU6/GPU2: 18.33 tok/s, p90 144.37 ms.
- CPU8/GPU0: 18.13 tok/s, p90 146.48 ms.
- GPU control B: 18.03 tok/s, p90 147.30 ms.

Все 128 greedy IDs совпали, acceptance во всех вариантах 78/144, resident experts 2468.

Медиана proposal latency уменьшилась с 22.69–23.03 до 20.53 ms. Append остался около 0.75 ms.

Развивай этот механизм, исследуй BF16 tiling, GQA reuse, YMM/ZMM, vectorized softmax, CPU threadpool, affinity, разделение KV groups, устранение промежуточных buffers и стоимость синхронизаций.

Сравни с GPU BF16/WMMA attention. Ищи наиболее производительное совместное исполнение, а не обязательный перенос на CPU.

Донор BF16 Flash Attention:
<https://github.com/ikawrakow/ik_llama.cpp/tree/02bc41b191f2dddbfa8697b507304408956fb6c5/ggml/src/iqk>

Особенно `fa/iqk_fa_128_128.cpp`, `fa/iqk_fa_templates.h`, `FlashQKbf16`, `FlashAttnBF16`.

## P2. Full vocabulary head acceleration

В текущем release `native_rdna3_q5_head()` используется target engine, но не DFlash2 runtime.

Исследуй подключение этого kernel в `src/poly/dflash2/runtime.hip` с соответствующим packed activation scratch.

Аппаратный leaf benchmark на реальном Q5_K output.weight, M=3, 200058 vocabulary rows:

- GPU native MMVQ: 10.425 ms.
- GPU specialized Q5 head: 6.244 ms.
- Побитовое совпадение всех 600174 FP32 outputs.
- CPU 12% / GPU 88%, 4 CPU cores: 5.387 ms, 47/48 top-16 candidates совпали.

Сначала прощупай специализированный GPU path, затем CPU/GPU split head с небольшими CPU partitions и локальным top-k merge.

Исследуй weight-stationary AVX-512 VNNI, CPU Q8_K и GPU Q8_1 arithmetic, dynamic scheduling и влияние CPU-доли на доступный GPU bandwidth.

Большие CPU partitions в предварительных экспериментах проигрывали.

## P3. CPU VNNI small-M projections

Доноры PolyStrata:

<https://github.com/simplexai-labs/PolyStrata/tree/6864a41cbb95146577f2d53c49c2542239256c46/engine/src/quant/x86>

- dot_avx512.cpp
- dot_avx512vbmi.cpp
- act_avx512.cpp
- tmac_avx512.cpp

<https://github.com/simplexai-labs/PolyStrata/blob/6864a41cbb95146577f2d53c49c2542239256c46/engine/src/kernels/cpu/kq_avx512.cpp>

Доноры ik_llama.cpp:

- iqk_gemm_kquants.cpp
- iqk_gemm_floats.cpp
- iqk_mul_mat.cpp

На хосте GGML_NATIVE=ON, в существующем ggml-cpu уже присутствуют VPDPBUSD, VDPBF16PS и VPERMB.

Предварительное измерение всех 45 backbone projections drafter на реальных весах, M=8:

- 1 core: 88.32 ms.
- 2 cores: 45.62 ms.
- 4 cores: 26.34 ms.
- 8 cores: 12.87 ms.

Отдельные projections, M=8, 8 cores:

- Q4_K FFN gate: 0.455 ms.
- Q6_K FFN down: 0.418 ms.
- BF16 selector hidden: 0.047 ms.

Исследуй weight-stationary GEMM, декодирование quant blocks один раз на несколько activation rows, fused gate/up, VNNI accumulation, packed layouts и совместное выполнение независимых projections на CPU/GPU.

Особенно исследуй Q/K/V и gate/up, где можно распределить независимые операции между устройствами.

Полный CPU backbone пока не выглядит очевидным победителем, но специализированные small-M kernels могут изменить результат.

Используй AVX512VBMI codebook kernels для IQ-family, если исследуешь более компактные drafter formats.

## P4. Cache-resident CPU vocabulary shortlist

Исследуй динамический shortlist вместо прежнего статического, который проиграл из-за снижения acceptance.

Временный Q5_K weight-stationary VNNI prototype на 1316 реальных vocabulary rows, M=3:

- Native ggml CPU dot: 120 us.
- YMM VNNI: 70 us.
- ZMM VNNI: 44 us.
- Relative L2 difference: 9.49e-7.

Декодирование каждого Q5_K superblock один раз для нескольких activation rows.

Размеры предыдущих shortlist:

- 938 rows: 1.49 MB.
- 1316 rows: 2.08 MB.
- 4932 rows: 7.81 MB.

Исследуй L2/L3 locality, dynamic candidate admission, пополнение vocabulary через context tokens и target top-k, CPU top-k и selector correction.

Интересует сохранение полезной acceptance, а не просто ускорение отдельного матвека.

## P5. CPU-native drafter и asynchronous execution

Изучи существующий CPU reference в `rdna2-rnd/dflash2/reference/` и upstream DFlash2 implementations:

<https://github.com/ikawrakow/ik_llama.cpp/pull/2994>

<https://github.com/ggml-org/llama.cpp/pull/33073>

Исследуй CPU-only drafter как отдельный performance control и возможность освобождения GPU allocation budget для resident target experts.

Исследуй CPU fusion/append, asynchronous KV preparation, mapped buffers, device-side publication и overlap с независимыми этапами target.

Измеренный CPU fc.weight M4: 0.493 ms на 8 cores. Текущий append около 0.75 ms, поэтому не зацикливайся на его ускорении без новой архитектурной гипотезы.

Исследуй также CPU/GPU concurrent bandwidth, энергопотребление, частоты, physical cores vs SMT, passive workers и cost-aware распределение вычислений.

---

Во время планирования ТЕБЕ нужно проводить профилирование прямо на хосте, писать временные C++/HIP-прототипы, использовать реальные GGUF weights, draft activations и реальные inference workloads. Изучай ISA, L2/L3, memory bandwidth, CPU/GPU execution timeline, стоимость readback и синхронизаций.

Донорский код это только треть дела, основной профит будет от аппаратных экспериментов, углубления и рефлексирования.

Подсказка, изучи всё с помощью массового вызова @general на каждый вектор, найди дополнительные гипотезы, итеративно прощупай их и сложи в цель.

Приступай к профилированию.

Переходи от RECON к реализации цели, план работ это GPS навигатор, а не рельсы. Начинай с P1 и P2.

Работай автономно длинными циклами:

Профилирование -> гипотеза -> временный прототип/бенчмарк -> измерение -> анализ -> реализация -> E2E -> коммит и пуш в main -> новый baseline -> следующий эксперимент.

При детерминированном профите закрепляй результат и двигайся дальше.

При неудачах выясняй почему ожидания не подтвердились, пересматривай гипотезы, свободно меняй приоритеты и комбинируй подходы.

Действуй агрессивно, риски экспериментов приняты. Не ограничивайся косметическими оптимизациями.

После существенных изменений перепрофилируй бинарник, bottleneck может переместиться.

Успешные оптимизации интегрируй в main. Интересует итоговый decode throughput, acceptance, proposal/verification latency, prefill, длинный контекст и memory footprint.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы.

Собери финальный production-бинарник, сделай коммит и пуш в origin/main, задеплой выигравшие оптимизации на phoenix-nxm. Проверь фактически запущенный бинарник и HTTP inference после деплоя.

В финале покажи измеренные результаты, неудачные подходы, оставшиеся bottlenecks и состояние production.

---

Делай копию плана и моей подсказки в цель, помни что документ с целью это глина, её можно мять как угодно по ходу работ, в эту глину пиши удачи/неудачи.

Обновляй Hypothesis Ledger.

Используй саб агента general для ревью.

Приступай.

*SSH connection details omitted. Follow-up instruction:* «снизить саб агентов до трёх».
