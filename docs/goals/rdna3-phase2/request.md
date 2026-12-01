# GOAL: RDNA3 Native Prefill & Decode Acceleration — Phase 2

Изучи последние коммиты RedStrata, результаты предыдущего GOAL по RDNA3 и текущую реализацию Inkling inference. Продолжаем выжимать максимум перфоманса из Radeon 780M (gfx1103), используя архитектурные особенности RDNA3, Wave32, WMMA, native dot4, UMA и доноров Strata/PolyStrata.

Текущий baseline после предыдущего цикла оптимизаций:

- Prefill 4K: 188.5 tok/s.
- Decode 4K: 17.37 tok/s.
- CPU experts: 0 ms/token.
- Production: phoenix-nxm, HIP/TheRock 7.13, Inkling-2-Mini-GSQ-RCO-IQ3_S, Q8_0 KV.

Основной фокус текущего GOAL — prefill, но параллельно исследуй возможности дальнейшего ускорения decode.

## P0. Q2_0 MMQ — устранение prefill fallback

Начинай с этого направления, здесь уже есть аппаратное подтверждение гипотезы.

В `src/poly/mmq.cu` (`STRATA_POLY_MMQ_TYPES`) и `CMakeLists.txt` (`_strata_poly_mmq_instances`) отсутствует Q2_0 (GGML type 42), хотя закреплённый ggml уже содержит `mmq-instance-q2_0.cu`, tile loader и RDNA3 WMMA configuration.

Из-за этого физические слои 0, 1 и 3 целиком обходят batched MoE MMQ, включая их IQ1_S / IQ2_XXS gate/up projections.

Свежий rocprof trace показывает около 5.85 секунды matvec fallback на 4K prefill, это примерно 26.5% общего времени.

Временный HIP-прототип на реальных Q2_0 down weights (`1152×2304`, 8 экспертов) показал:

- 16 tokens/expert: 9.704 → 0.411 ms.
- 32 tokens/expert: 13.534 → 0.545 ms.
- 64 tokens/expert: 16.941 → 0.417 ms.
- 128 tokens/expert: 27.199 → 0.738 ms.

Relative L2 difference ~0.025%.

Это результаты leaf benchmark, не E2E. Внедряй существующий Q2_0 MMQ, исследуй реальные расходы всего MoE execution path, включая routing, quantization, staging и SiTU.

## P1. RDNA3-aware adaptive MMQ tile selection

Изучи `Mmq::mul()`, `mul_mat_q_switch_J()`, `mmq-config-rdna3.cuh`, `Engine::moe_rows()` и `STRATA_POLY_STAGED_TILES`.

Сейчас tile selector ориентируется преимущественно на максимальное количество строк эксперта, что при неравномерной маршрутизации приводит к неоптимальным tiles и occupancy.

В профиле встречается J=128 с 192–256 VGPR.

Предварительный эксперимент на 16 реальных IQ4_NL down matrices:

- Неравномерный routing, 2454 routed rows: Auto 3.523 ms → J64 2.683 ms.
- Равномерный routing, 128 rows/expert: Auto 2.037 ms, J64 2.671 ms.
- Max absolute difference: 0.

Исследуй adaptive tile selection на основе histogram expert loads, количества заполненных tiles, VGPR pressure, CU count, memory layout и реальной стоимости dispatch.

Не ограничивайся настройкой J. Исследуй размер workgroup, K tiling, occupancy, expert grouping и scheduling.

## P2. RCO WMMA MoE transplant

Главный донор:

https://github.com/Niko1221/Strata/commit/93e5e3932a15fe0de1a4d8f8c4d83772e251965d

`engine/src/inkling2/cuda/ink_moe_cuda.cuh`

Изучи:

- `k_ink_moe_iq_tc<GU, WT, TG>`
- `launch_iq_tc`
- `STRATA_INK_IQ_TG`
- `STRATA_INK_GGUF_MT`

Донор декодирует weight fragments один раз для нескольких token groups. Исследуй адаптацию этого механизма к gfx11 WMMA 16×16×16.

В RedStrata уже присутствуют gfx11 implementations в `src/prefill/moe_fused_iq.cu`, включая `nw_wmma`, а также WMMA kernels в `src/prefill/wmma_gemm.cu`.

Используй их как основу, объединяй наиболее производительные решения.

Исследуй IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL и Q2_0.

Основная идея — уменьшить повторное чтение и декодирование квантованных весов, максимально загрузить matrix cores, переиспользовать activation/weight fragments и минимизировать промежуточный memory traffic.

## P3. RDNA3 WMMA Flash Attention

Донор:

https://github.com/simplexai-labs/PolyStrata/blob/6864a41cbb95146577f2d53c49c2542239256c46/engine/src/poly/inkling2.cu

Изучи `ink_wmma_kernel`, `ink_attend_batch`, `ink_wmma16`.

Адаптируй gfx12 WMMA algorithm под gfx11 fragment layout и текущий Q8_0 KV cache.

Исследуй существующие пути RedStrata:

- `STRATA_INKLING_LANE_PROB`
- `STRATA_INKLING_FLASH_LEAN`
- `STRATA_INKLING_FLASH_H2`

Проверь возможности их переноса с RDNA2 на RDNA3, после этого исследуй полноценный WMMA attention, packed FP16 dot2, Q8 dot4, online softmax, register-level reductions и оптимизацию relative-position term.

Исследуй SWA и global attention отдельно, с углублением в длинный контекст.

## P4. Ragged multi-token MoE и speculative decode

Исследуй текущий `kStageRows = 32` в `src/poly/runtime.hpp`.

При небольших verification windows значительная часть expert execution продолжает использовать slot matvecs вместо grouped matrix multiplication.

Исследуй группировку expert IDs между W2–W16 verification rows, повторное использование весов, multi-column MMVQ и INT8 WMMA.

Вернись к DFlash2 после оптимизации verifier. Предыдущий эксперимент проигрывал именно из-за высокой стоимости target verification, несмотря на высокую draft acceptance.

Изучи также последние изменения DFlash2 в PolyStrata.

## P5. Оставшиеся decode bottlenecks

По свежему Iter 7 trace:

- Expert slots: 24.01 ms/token.
- Projections/controllers: 19.94 ms/token.
- Q5_K head: 4.49 ms/token.
- Attention: 3.95 ms/token.
- Uncovered time: 12.85 ms/token.

IQ2/IQ3 gate/up kernels остаются одним из главных bottlenecks.

Исследуй сокращение ISA instruction count, packed codebook lookup, `v_perm_b32`, SWAR, native dot4, register-level reductions и переиспользование activation fragments.

Исследуй WMMA для BF16/F32 dense projections, controllers и rank-64 operations.

Для prefill отдельно исследуй UMA pointer-based grouped MMQ, возможность устранения expert staging и crossover между direct mapped execution и GTT-backed execution.

Учитывай результаты предыдущих неудачных экспериментов с planar packing, LDS-staged IQ3 lookup и full HIP Graph. Возвращайся к ним только при появлении принципиально новой гипотезы.

## Рабочий цикл

Изучи последние коммиты, текущие изменения в рабочем дереве, Hypothesis Ledger и артефакты предыдущих исследований:

`~/.cache/opencode-tmp/opencode/polystrata-runs/redstrata-recon/`

`docs/goals/2026-12-01-rdna3-native-decode-recon.md`

Во время планирования ТЕБЕ нужно проводить профилирование, писать временные HIP-прототипы и бенчмарки на реальных весах, изучать GPU ISA, VGPR, LDS, occupancy, memory bandwidth и execution timeline.

Донорский код это только треть дела. Основной профит будет от аппаратных экспериментов, углубления и рефлексии над результатами, а не от механического переноса upstream.

Приступай к профилированию.

Переходи от RECON к реализации цели. План работ это GPS навигатор, а не рельсы. Начинай с P0.

Работай автономно длинными циклами:

Профилирование → гипотеза → временный прототип/бенчмарк → измерение → анализ → реализация → E2E → коммит → пуш в main → новый baseline → следующий эксперимент.

Если детерминированный профит получен, закрепляй результат, не откладывай все изменения до финального коммита.

При неудачах выясняй почему ожидания не подтвердились, пересматривай гипотезы, свободно меняй приоритеты, комбинируй подходы и не зацикливайся на одном направлении.

После существенных изменений перепрофилируй бинарник, bottleneck будет перемещаться.

Действуй агрессивно, риски экспериментальных изменений приняты. Не ограничивайся косметическими оптимизациями, исследуй архитектурные изменения execution graph и GPU kernels.

Ориентиры для исследования: prefill 250–350+ tok/s, serial decode 20–23+ tok/s. Это не потолок и не условие завершения GOAL.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы.

## Production rollout

Успешные оптимизации интегрируй в main, делай атомарные коммиты и пушь в origin/main.

Собери финальный production-бинарник под gfx1103, задеплой его на phoenix-nxm в текущий `strata` systemd user service, обнови production launch configuration для использования выигравших оптимизаций.

Проверь фактически запущенный бинарник, HTTP inference, prefill/decode throughput и работу с длинным контекстом уже после деплоя.

Покажи финальные измеренные результаты относительно исходного baseline, удачные и неудачные эксперименты, оставшиеся bottlenecks, SHA финального коммита и состояние production.

Убери временные артефакты экспериментов, сохрани полезные воспроизводимые бенчмарки и результаты исследований.

Делай копию плана и моей подсказки в цель, помни что документ с целью это глина, её можно мять как угодно по ходу работ, в эту глину пиши удачи/неудачи.

Обновляй Hypothesis Ledger, чтобы следующие агенты наследовали результаты исследований, а не повторяли их.

Используй саб агента general для ревью.

Приступай.

в цель пиши прогресс, жду результат

работаем тут `➜  ~ ssh stfu@192.168.76.144 -i ~/.ssh/laptop ` - это железо RX 780M
