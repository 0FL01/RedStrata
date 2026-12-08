Operator request, 2026-12-08 (verbatim).

```
# Goal: Qwen4 UMA Decode Acceleration · RDNA3 gfx1103

Изучи актуальный `main` RedStrata, последние коммиты, goal reports и hypothesis ledger. Цель — максимально ускорить single-stream decode Qwen4-35B-A3B на Radeon 780M. Ближайший milestone — устойчивые 40+ TG на реальных workloads, не воспринимай его как потолок.

## Environment

Работай на ноутбуке:

`ssh stfu@192.168.76.144 -i ~/.ssh/laptop`

Ryzen 7 7840HS, Radeon 780M / gfx1103, UMA, ROCm 10.2.

Актуальный development checkout на Fedora: `~/ai/agent-frameworks/PolyStrata` (RedStrata, origin `0FL01/RedStrata`).

Локальный checkout `~/ai/agent-frameworks/RedStrata` на ноутбуке ранее отставал от main и содержал пользовательские изменения. Не используй его как актуальный reference и не уничтожай изменения. Подготовь изолированное окружение от текущего main.

Сохрани original UD-IQ3_S, native W2, physical 200K Q4_0, IQ4_NL Engram, mapped GGUF roles, exact target execution и достигнутый PP. DFlash2, MTP3, DMTP, Engram R&D и смена модели вне scope.

## Evidence и источники

Основные локальные отчёты:

- `docs/goals/H-qwen4-uma-decode-roofline-gfx1103/README.md`
- `docs/goals/H-qwen4-uma-stabilization-cleanup-gfx1103/README.md`
- `docs/goals/2026-12-08-qwen4-gsq-rco-780m.md`
- `docs/goals/ledger.md`

Донор: https://github.com/WojciechLyskawa/gufo-qwen4-35B

Изучи прежде всего commits `e47abd98` (fused mixer/router, native routed weights), `bf50f73e` (decode-once fragments, WMMA head), `b6999586` (chained GDN state). Benchmark methodology зафиксирована в `d33a7e9d`. Не экстраполируй результаты Strix Halo на 780M.

На ноутбуке в `~/.cache/opencode-tmp/opencode/polystrata-runs/` уже лежат результаты независимого RECON и два рабочих HIP-прототипа:

- **P1:** `gufo-q6hc-review-3srGT3LW/` — `REVIEW.md`, `probe.hip`, `stock.inc`, `extract_weights.py`, guard receipts. Compact Q6_K HC-up, 80 реальных матриц K256×8192. Двухстрочные Wave32 варианты: **2,197 → 1,915 ms**, все FP32 outputs bit-exact. Начинай отсюда.
- **P0:** `gufo-gdn-chain-review-yKWZU88z/` — `REVIEW.md`, `chain.hip`, `fixture.hpp`, guard receipts. Многокруговой chained GDN state. Horizon 4: **3,009 → 1,876 ms** при keep=2, включая materialization. Exact synthetic-state parity; полноценный transactional integration ещё не квалифицирован.
- **P2:** UMA-native weight streaming. Исследуй физический traffic, locality зарегистрированных GGUF pages, TLB pressure, GU/down dataflow и реальный bandwidth ceiling. Не дублируй модель в RAM и не переноси механически RDNA2 CPU/GPU scheduling на UMA.

Актуальный исторический trace:

`gsq-rco-qwen4-780m-20261208/decode-attrib-01-A/trace-summary.json`

Рядом лежат исходные ROCprof CSV. Основные затраты: dense projections 19,74 ms, routed GU/down 12,94 ms, target head 4,87 ms, GDN recurrence/commit 3,29 ms. Это dispatch intervals, а не аддитивные составляющие wall time.

Последний original baseline — около 33 TG на 4K/32K. Перепроверь его на актуальном ELF.

## Execution

Начинай с P1, но рассматривай P0/P1/P2 как карту гипотез, а не фиксированный порядок реализации.

Планирование должно включать практическое исследование: самостоятельно профилируй текущий бинарник, пиши временные low-level benchmarks, воспроизводи реальные operands и исследуй причины потерь производительности на уровне kernels, ISA, memory traffic, register pressure, occupancy, scheduling и exposed critical path.

Донорский код — источник гипотез, а не готовый рецепт. Основная ценность RECON заключается в собственных экспериментах, объясняющих, почему текущая реализация не достигает доступного hardware roofline.

Работай автономно длинными итерациями:

**Профилирование → гипотеза → прототип → измерение → анализ → уточнение гипотезы или интеграция.**

При неудачах выясняй механизм регрессии, фиксируй отрицательное evidence и свободно меняй направление. Не зацикливайся на исчерпанной гипотезе.

План — GPS, а не рельсы. Мни его как глину по мере получения новых доказательств. Переходи от RECON к реализации без дополнительных согласований.

Детерминированно воспроизводимые выигрыши квалифицируй E2E, интегрируй в `main`, коммить и пушь в `origin/main`. Каждый подтверждённый результат становится baseline следующей итерации. Собирай production ELF и продвигай квалифицированные оптимизации в deployment с сохранением rollback.

После существенных изменений перепрофилируй бинарник: bottleneck может переместиться.

Используй сабагента `general` для независимого review гипотез, арифметики, benchmark methodology, state lifecycle и интеграции.

## Acceptance

- Реальный sustained TG и сокращение полного W2 round, а не только isolated kernel time.
- Matched A/B, контроль acceptance/yield, raw target IDs, placement, clocks, power profile и memory footprint.
- Exact arithmetic и корректность W1 fallback, rejection, STOP/retry, prefix reuse, SAVE/RESTORE.
- Без существенных регрессий PP, long-context execution и AgentOps.
- Соблюдай AGENTS.md, существующий recovery-aware GPU guard и shared GPU lock `rdna3-prefill-next/gpu.lock`.

Leaf wins не объявляй E2E wins. Не суммируй перекрывающиеся интервалы и независимые проценты ускорения.

## Research continuity

Создай актуальную цель или расширь существующую UMA decode goal. Сохрани в ней исходный operator request, этот execution contract и живой план исследований.

Goal document — глина: обновляй его по ходу работы, записывай успехи, неудачи, причины, receipts, commit hashes и оставшиеся гипотезы. Временные эксперименты держи изолированно, сохраняй воспроизводимое evidence.

Продолжай исследование и реализацию, пока существуют перспективные проверяемые гипотезы. Не завершай кампанию после первого небольшого ускорения.

В финале представь исходный и достигнутый baseline, измеренные E2E gains, отвергнутые подходы, текущий roofline, оставшиеся ограничения и receipt итогового production binary.

Приступай к профилированию.
```
