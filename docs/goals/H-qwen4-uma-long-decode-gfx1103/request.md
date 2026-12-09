# Operator request, 2026-12-09 (verbatim)

# Goal: Qwen4 Long-Context Exact Decode · RDNA3 gfx1103

Цель — поднять decode Qwen4-35B-A3B на Radeon 780M, прежде всего устранить деградацию TG при росте контекста. Ближайший milestone — 40+ TG на 196K при неизменном MTP yield контрольной траектории. Исследовательский ориентир — приблизить long-context TG к 32K baseline, затем двигаться дальше.

## Контекст и источники

Работай на ноутбуке:

`ssh stfu@192.168.76.144 -i ~/.ssh/laptop`

Development checkout: `~/ai/agent-frameworks/PolyStrata` на Fedora. На ноутбуке используй изолированное окружение от актуального main.

Последний production: `qwen4-780m-prefill-exact-50566505`. Original UD-IQ3_S, native W2, physical 200K Q4_0, mapped GGUF roles, direct SSD PLE, ROCm 10.2, low-power.

Сохрани достигнутые 500+ PP на 32K и текущий exact arithmetic contract.

Основной RECON находится на ноутбуке:

`~/.cache/opencode-tmp/opencode/polystrata-runs/long-decode-recon-9vagU8Ob/`

Изучи `REVIEW.md`, исходники прототипов, реальные pooled-key fixtures, profiler traces и guard receipts. Временный source archive удалён, при необходимости восстанови его из `source.rev`.

Дополнительные источники:
- `docs/goals/H-qwen4-uma-decode-accel-gfx1103/README.md`
- `docs/goals/H-qwen4-uma-exact-prefill-gfx1103/README.md`
- `docs/goals/H-qwen4-uma-decode-roofline-gfx1103/`
- `docs/goals/ledger.md`

## Evidence и стартовые гипотезы

Свежий production sweep: 32K/64K/128K/196K — 41,66/40,50/38,67/36,97 TG. Все 128 generated IDs и acceptance 63/63 совпадают. W2 window растёт с 47,27 до 53,26 ms.

ROCprof показывает основной источник деградации: QSA scoring 103 → 543 µs, top-k 39 → 105 µs, собственно sparse attention практически константен.

**P0 — Exact register-resident scorer**

`selector.cu`, `leaf-extra.inc`, `leaf.cpp`.

На реальных FP32 pooled keys: W2 scoring 32K 92,85 → 51,37 µs; 196K 510,44 → 303,57 µs. W1 также ускорен. 9,6 млн проверенных слов без расхождений.

Интегрируй зрелый прототип с explicit FP32 contractions и точным reduce-scatter. Не используй существующие halve/rows kernels без исправления арифметики: на gfx1103 они не bit-exact.

**P1 — Bound-certified compressed indexer**

`selector-bound.cu`, `bound-extra.inc`, `bound.cpp`.

FP16 proxy scan → verified threshold → conservative candidate screening → exact FP32 rescore → exact weighted top-k.

На 196K полный selector ускорен примерно с 629 до 268 µs. Подтверждено на ключах трёх QSA-слоёв, 40 проверок, все selected IDs идентичны. Queries синтетические: необходима проверка на реальных model captures.

Это основной структурный вектор. Исследуй строгую границу ошибки с учётом rounding, FTZ, диапазонов и ties. Сохраняй canonical FP32 keys. Derived cache должен корректно переживать append, rejection, rewind, STOP/retry и RESTORE. При недостаточном сертификате — exact fallback.

Не ограничивай исследование FP16, если evidence указывает на более эффективное представление с доказуемо точным selection.

**P2 — Parallel verified top-k**

В том же `selector.cu`. На 196K 86,68 → 51,54 µs, 180 exact comparisons. На коротких контекстах и плотных ties проигрывает stock. Исследуй context-sensitive dispatch и более дешёвый fallback.

P0/P1/P2 перекрываются по эффекту; не складывай их leaf gains.

**P3 — Постоянная стоимость decode**

После устранения основного context-dependent bottleneck перепрофилируй W2 round. Исследуй NextN graph capture, X2/X4 attention scheduling, routed weight traffic и новые гипотезы по фактическому critical path.

Доноры:
- https://arxiv.org/abs/2604.22312
- https://github.com/Tencent-Hunyuan/FlashTopK
- https://github.com/WojciechLyskawa/gufo-qwen4-35B

Изучи также актуальные ревизии доноров и смежные реализации. Используй их как источник гипотез, а не механического портирования.

## Execution

Переходи к реализации с P0. Восстанови same-day baseline и развивай исследование по мере получения evidence.

Работай автономно длинными циклами:

**Профилирование → гипотеза → прототип → измерение → анализ → интеграция либо пересмотр гипотезы.**

Используй реальные model captures, low-level benchmarks, ISA и hardware counters там, где они помогают понять механизм выигрыша или регрессии.

План — GPS, а не рельсы. Мни его как глину. После существенных изменений перепрофилируй актуальный ELF и переоцени bottlenecks.

Детерминированно воспроизводимые выигрыши квалифицируй E2E, интегрируй в main, коммить и пушь в origin/main. Собирай и деплой квалифицированный production ELF на ноутбуке с сохранением rollback. Каждый production cutover становится baseline следующей итерации.

Используй сабагента `general` для независимого review, особенно численного сертификата compressed indexer и lifecycle derived state.

## Acceptance

- Matched E2E на 4K/32K/64K/128K/196K, включая независимые coding/AgentOps holdouts. Сравни TG, MTP yield, ms/window и context-dependent phases.
- Exact scores там, где изменяется только scheduling; exact selected IDs для certified selector. Не подменяй математическую гарантию отсутствием расхождений на нескольких fixtures.
- Сохранение target arithmetic, raw generated IDs, canonical SAVE state и W1 fallback.
- Сохранение 200K physical context, native W2, prefill throughput, memory headroom и short-context latency.
- Корректность STOP/retry, prefix reuse, rewind, SAVE/RESTORE, vision и tool calling.
- Соблюдение AGENTS.md, recovery-aware GPU guard и shared GPU lock. Глубокие контексты проверяй с контролем host/GPU memory headroom.

Leaf gains не объявляй E2E gains. Counting throughput не выдавай за универсальный AgentOps baseline.

## Research continuity

Создай отдельную long-context decode goal. Сохрани в ней исходный operator request, этот контракт, RECON sources и живой план исследований.

Фиксируй успехи, неудачи, механизмы регрессий, измерительные receipts, commits, cutovers и оставшиеся гипотезы. Сохраняй существенные воспроизводимые evidence при cleanup.

Продолжай исследование, пока остаются перспективные проверяемые гипотезы. Не завершай кампанию после достижения первого milestone.

В финале покажи PP/TG по глубинам контекста, насколько устранён рост стоимости W2 window, результаты квалификации, отвергнутые направления, оставшийся roofline и receipt фактически запущенного production ELF.

Приступай к реализации.

---

## Operator addendum (2026-12-09)

- использовать также сабагента `@general` для независимого ревью (арифметика, формулы, lifecycle и прочее).
- production на ноутбуке переключён на внешний Q8_0 Engram (`qwen4-780m-prefill-exact-50566505-q8-engram`, `--ple-gguf .../Qwen4-35B-A3B-ngram-Q8_0.gguf`); так и задумано, сохранять в baseline и cutovers.
