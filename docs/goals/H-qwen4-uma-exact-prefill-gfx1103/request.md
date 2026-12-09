# Operator request, 2026-12-09 (verbatim)

# Goal: Qwen4 Exact Prefill Acceleration · RDNA3 gfx1103

Изучи актуальный main RedStrata, последние коммиты и результаты предыдущих кампаний. Цель — ускорить exact prefill Qwen4-35B-A3B на Radeon 780M. Ближайший milestone — 450 PP, исследовательский ориентир — 500+ PP, не потолок.

## Контекст

Работай на ноутбуке:

`ssh stfu@192.168.76.144 -i ~/.ssh/laptop`

Development checkout: `~/ai/agent-frameworks/PolyStrata` на Fedora. На ноутбуке используй изолированное окружение от актуального main, сохраняя пользовательские изменения в старом checkout.

Production: `qwen4-780m-decode-accel-e73cf99a`, original UD-IQ3_S, native W2, physical 200K Q4_0, T4096, ROCm 10.2, low-power.

Текущий exact baseline: ~399 PP на 32K, 37–38 TG на контрольных задачах, до 42,2 TG на counting workload.

Исторические 570+ PP получены на approximate profile, который не прошёл последующую квалификацию target arithmetic. Не возвращай его механически.

## Evidence и стартовые гипотезы

На ноутбуке в `~/.cache/opencode-tmp/opencode/polystrata-runs/gufo-prefill-recon-CDppb3AS/` лежат свежий production trace, рабочие HIP-прототипы, benchmark receipts и `REVIEW.md`.

Изучи их перед началом работы.

**P0 — Exact MMQ tile policy**

`tiles.hip`, `tiles-summary.json`, `tiles.manifest`.

На реальных mapped GGUF weights адаптация J64 показала сокращение времени routed MMQ на 4,76% при T4096 и 20,85% при T1024. Все 2,52 млрд FP32 сравнений bit-exact. Маршруты масштабированы из реальных captures, activations синтетические. Требуется квалификация на полноразмерных реальных trajectories.

Доноры:
- https://github.com/AMD-Ecosystem/llama.cpp/pull/39
- https://github.com/AMD-Ecosystem/llama.cpp/pull/63

**P1 — QSA prefill specialization**

`qsa-recon.cu`, `qsa-leaf.cpp`, `qsa-leaf-guard/`.

Merge-v2 экономит около 25% времени merge на long-ragged fixture. Прежний exact prefill chunk выигрывает на коротких widths, но проигрывает текущему lane-cell на насыщенных. Исследуй независимый prefill dispatch, locality selected KV cells и совместное использование K/V между queries с сохранением arithmetic order.

Донор: https://github.com/WojciechLyskawa/gufo-qwen4-35B

**P2 — Dense K-quant MMQ**

Свежий trace: `trace32/pp-summary.json`. MMQ занимает 37,03 s из 81,94 s полного prefill, включая около 18,7 s Q5_K/Q6_K products. QSA attention занимает ещё 20,81 s.

Исследуй tile geometry, occupancy, register pressure, scale hoisting, instruction scheduling и полезную загрузку WMMA.

Донор: https://github.com/AMD-Ecosystem/llama.cpp/pull/32

Дополнительные источники и отрицательные результаты:
- `docs/goals/H-qwen4-uma-prefill-roofline-gfx1103/README.md`
- `docs/goals/H-qwen4-uma-stabilization-cleanup-gfx1103/README.md`
- `docs/goals/H-qwen4-uma-decode-accel-gfx1103/README.md`
- `docs/goals/ledger.md`

## Execution

Начинай с P0. Используй P0/P1/P2 как карту гипотез, а не исчерпывающий список направлений.

Планирование должно включать самостоятельное практическое исследование. Профилируй актуальный ELF, пиши временные low-level benchmarks, используй реальные веса, activations и route captures. Выясняй причины потерь производительности на уровне ISA, memory hierarchy, scheduling и useful compute.

Донорский код — источник гипотез, не готовый рецепт. Основная ценность R&D — собственные эксперименты и понимание текущего hardware roofline.

Работай автономно длинными циклами:

**Профилирование → гипотеза → прототип → измерение → анализ → интеграция или пересмотр гипотезы.**

Не зацикливайся на одном направлении. При неудачах выясняй механизм регрессии и меняй подход. После существенных изменений перепрофилируй бинарник: bottleneck может переместиться.

План — GPS, а не рельсы. Мни его как глину по мере получения evidence.

Детерминированно воспроизводимые выигрыши квалифицируй E2E, интегрируй в main, коммить и пушь в origin/main. Собирай и деплой квалифицированный production ELF на ноутбуке, сохраняя rollback. Каждый production cutover становится baseline следующей итерации.

Используй сабагента `general` для независимого review гипотез, арифметики, methodology и интеграции.

## Acceptance

- Реальный прирост PP на fresh 4K/32K/64K и long-context appends, включая небольшие fresh batches поверх восстановленных префиксов.
- Exact target arithmetic, matched logits, raw IDs и canonical state согласно существующему qualification contract.
- Сохранение физического 200K context, native W2, достигнутого TG, качества и memory footprint.
- Корректность STOP/retry, prefix reuse, SAVE/RESTORE, vision и tool calling.
- Соблюдение AGENTS.md, recovery-aware GPU guard и shared GPU lock `rdna3-prefill-next/gpu.lock`.

Leaf gains не объявляй E2E gains. Не допускай регрессий decode ради красивых PP numbers.

## Research continuity

Создай отдельную UMA exact-prefill goal. Сохрани в ней исходный operator request, этот контракт и живой план исследований.

Goal document — глина. Фиксируй успехи, неудачи, причины, receipts, commit hashes, production cutovers и оставшиеся гипотезы.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы. Не завершай кампанию после первого небольшого ускорения.

В финале покажи достигнутый PP/TG, измеренные E2E gains, отвергнутые направления, актуальный roofline, оставшиеся ограничения и receipt развёрнутого production binary.

Приступай к профилированию.
