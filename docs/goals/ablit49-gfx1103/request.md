# Operator request and starting route

The requested target from the preceding deployment is `Tideglass-OrcaRouter-Inkling-2-Mini-UD-IQ4_XS-Ablit49.gguf` on `stfu@192.168.76.144`. The operator authorized downtime, then asked to investigate the slow prefill before installing the model. The latest instructions are preserved below.

## Source prompt

> Изучи последние коммиты, нужен план по ускорению decode prefill
> Во время планирования ТЕБЕ нужно проводить профилирование, писать бенчмарки, что бы на уровне ядра, оценить утечки, именно на низком уровне, всё проверить, код как пример используется это только треть дела, основной профит будет что ты во время планирование пишешь временные скрипты для оценки утечек текущей реализации, и так несколько бенчмарков делаешь, с углублением и рефлексирование, а после уже пишешь план действий где можно выжать ещё больше перфоманса
>
> Приступай к профилированию
>
> итеративно прощупать и после предложить план, уточняю, план это езда по GPS, а не по рельсам, план мнём как глину (глиномес)
>
> Переходи от RECON к реализации цели, план работ это GPS навигатор, а не рельсы
>
> Используй текущий план как карту гипотез, а не жёсткий маршрут, начинай с P1
>
> Работай автономно длинными циклами: профилирование -> гипотеза -> временный прототип/бенчмарк -> измерение -> анализ -> следующий эксперимент (если профит детерминирование получен - коммит и пуш в main, далее это будет как baseline для последующих правок (т.е закрепляем результат и идём дальше)
>
> При неудачах выясняй почему ожидания не подтвердились, пересматривай гипотезы и пробуй другие подходы, не Зацикливайся на одном направлении и свободно меняй приоритеты по результатам экспериментов
>
> Успешные оптимизации интегрируй в main (прод бинарник), проверяй end to end прирост
>
> После существенных изменений, перепрофилируй бинарник, утечка может переместиться
>
> Продолжай исследование и реализацию, пока останется перспективное проверяемые гипотезы, в финале покажи измеренные результаты, неудачные подходы и оставшиеся ограничения, и сборка бинарника
>
> ---
>
> Делай копию плана и моей подсказки в цель, помни что документ с целью это глина, её можно мять как угодно по ходу работ, в эту глину пиши удачи/неудачи
>
> Используй саб агента general для ревью
>
> на RX 780M

## Initial route

1. **P1 — Prefill dispatch.** Reproduce the fallback loss at fixed prompt and settings, trace the real gate/up and down path, and test the pinned gfx11 NVFP4 batched tile in isolation. Keep actual physical placement, IDs and guard results with the timings. Profile again before choosing any new optimization.
2. **P2 — Prefill after P1.** Measure GPU products, LDS/VGPR/tile occupancy, staging bytes, CPU routing/synchronization and attention at short and long prefixes. Select the next lever from the timed hot interval: tile utilization/reuse if the products dominate, map/staging if waits dominate, or global attention if the bottleneck only appears with deep context. Use captured real shape/route controls and compare each proposed fix against untraced end-to-end runs.
3. **P3 — W1 decode.** Capture intervals between full output-head dispatches on the same Ablit49 release, with short and deep prefixes. Break down NVFP4 slots, IQ4_NL/Q5_1 down, placement/CPU waits, head and KV. Test only a bounded lever with measured exposed wall cost; include real-weight leaf checks, route and residency witnesses rather than infer an end-to-end win from a synthetic kernel.
4. **P4 — Release and reprofile.** Qualify a clean, opt-in gfx1103 build with real text, vision, a continuation and actual near-limit inference. Review with `general`; integrate/push verified steps and use the accepted ELF/config as the next baseline. Record failed branches and stop when no remaining hypothesis has a credible falsifiable gain under the same model and production constraints.

This is the starting map. The [live goal](../2026-12-04-ablit49-gfx1103.md) records evidence and can reorder, revise or retire these hypotheses.
