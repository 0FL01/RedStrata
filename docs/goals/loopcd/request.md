# User request, 2026-11-29 (verbatim)

Изучи последние коммиты RedStrata, актуальную архитектуру Inkling-2-Mini, предыдущие цели и результаты исследований.

**Цель: Inkling-2-Mini — Native Adaptive LoopCD Architecture on RDNA2**

Теперь особенно интересно фундаментально поднять качество reasoning и эффективность решения реальных AgentOps задач нашей Ablit49 посредством Loop Contrastive Decoding.

Основной вектор исследования — полноценный Native Adaptive LoopCD-Logits с использованием внутренней архитектуры Inkling, независимой reference coda и максимально эффективным совместным исполнением основной и вспомогательной вычислительных веток на нашей связке RX 6700 XT + Ryzen 7 5700X.

Особенно интересно не просто получить более высокое качество ответов, но и уменьшить overthinking, количество reasoning tokens, повторных попыток, ошибочных tool calls и полное время до правильного решения.

Объём работы не препятствие.

## Артефакты уже собраны

В репозитории есть папка `.artifacts/` — она локальная, в git не входит (gitignored). Перед началом изучи `.artifacts/README.md`: там полная карта содержимого, pinned-коммиты доноров и команды перескачки. Внутри уже скачано:

- `papers/` — оригинальное исследование Apple "Decoding Looped Transformers Better for (Almost) Free" (arXiv 2610.02185v1, HTML + PDF);
- `donors/capy-flash/` — полная реализация Inkling LoopCD, тег v0.16.5 (коммит 0bbd5ae), включая `docs/maintainer/inkling2-model.md`;
- `donors/llama-modchip/` (synchopate, main, v3.2.2 с opt-in Apple LoopCD), `donors/omlx/` (jundot, main, `omlx/patches/inkling2/loopcd.py`), `donors/inference.rs/` (christopherthompson81, master), `donors/strata/` (upstream Niko1221/Strata, main);
- `donors/transformers/` — актуальные `modeling_inkling2.py` / `modeling_inkling2_loop.py` (и configuration/modular) из huggingface/transformers main;
- `model/Inkling-2-Mini/` — официальный `thinkingmachines/Inkling-2-Mini` с HuggingFace без весов: `config.json`, `chat_template.jinja`, tokenizer/generation/quant конфиги, model card, eval yaml.

Заново ничего скачивать не нужно, только перечитать `.artifacts/README.md` перед тем, как ссылаться на код доноров. Если нужно что-то из доноров в другой версии — докачивай в `.artifacts/` и фиксируй это в её `README.md`.

## Доноры и предыдущие исследования

Изучи оригинальное исследование Apple Decoding Looped Transformers Better for (Almost) Free — локально в `.artifacts/papers/2610.02185v1-loopcd-apple.html` (источник: https://arxiv.org/html/2610.02185v1).

Изучи полноценную реализацию Inkling LoopCD в capy-flash — локально в `.artifacts/donors/capy-flash/` (v0.16.5):
https://github.com/ValerioDolci/capy-flash/tree/v0.16.5
https://github.com/ValerioDolci/capy-flash/blob/v0.16.5/docs/maintainer/inkling2-model.md

Изучи архитектуру reference coda, capture pass state, independent KV and convolution histories, stacked head projections, adaptive probability margin, prefix reuse и speculative verification.

Также изучи реализации в других движках, особенно llama-modchip, oMLX, inference.rs, upstream Strata и актуальную реализацию Inkling2 Loop в Transformers — все они в `.artifacts/donors/`.

Особенно интересно понять различия между каноническим LoopCD-Logits, Adaptive, Hidden, Skip-Coda Logits и другими вариантами contrastive decoding, не смешивая разные алгоритмы в одну реализацию.

В самом RedStrata обязательно изучи предыдущий RECON:

`docs/goals/native-donor-recon/contrast.md`

Там уже есть интересные GPU-прототипы, результаты Hidden, Skip-Coda, paired Q6_K head и реальные tool-based tasks.

В двух коротких связанных tool-сценариях Hidden сокращал количество финальных токенов 382→354 и 378→309 при сохранении 118/118 проверок результата.

Однако предыдущий Logits-пилот не строил полноценную независимую reference coda. Особенно интересно теперь реализовать канонический LoopCD и исследовать его реальный потенциал на текущей Ablit49.

## Native LoopCD Architecture

Изучи `Inkling2::run_visits()`, `depth_mix()`, `layer_head()`, `layer_tail()`, `output_rows()`, `finish_logits()`, `alloc_caches()`, `Engine::eval_rows()` и связанные state/cache/verification paths.

Основная гипотеза — Adaptive LoopCD-Logits с первым core pass в качестве reference и omega_max=0.5.

Особенно интересно исследовать корректный capture первого core pass перед переходом к visit 18, сохранение residual и всех необходимых depth blocks, независимое исполнение reference coda поверх тех же физических весов слоёв 18–23.

Подумай над наиболее эффективным способом организации двух веток без дублирования весов и лишнего копирования больших промежуточных буферов.

В текущей архитектуре 48 логических посещений. Reference coda добавляет ещё шесть cache/state slots, но не новых физических слоёв.

Особенно интересно переосмыслить разделение logical visits, physical weights, cache slots и branch-local state.

Reference coda должна иметь собственную causal history и корректно работать с prefill chunks, SWA wrap, prefix reuse, SAVE/RESTORE и tool-return continuations.

Prefill acceleration как самостоятельную цель пока отложили, но корректная подготовка reference history во время prefill является частью LoopCD.

## Оптимизация вычислительного пути

Особенно интересно минимизировать стоимость LoopCD непосредственно на RDNA2.

В RedStrata уже есть `native_q6_k_mmvq_warps_cols()` и предыдущий GPU RECON paired dense head.

Исследуй возможность вычисления strong и reference logits через совместное чтение Q6_K LM head вместо двух отдельных GEMV.

Предыдущий leaf prototype после cache eviction показал 2.557→1.692 мс при переходе от двух независимых проекций к paired dense head. Это ещё не измерение полноценного LoopCD на текущей модели.

Особенно интересно исследовать GPU-resident adaptive top2/LSE reduction, efficient full-vocabulary FP32 contrast, переиспользование весов и scratch buffers, устранение дополнительных synchronization points.

Подумай, можно ли организовать дальнейшее совместное исполнение двух coda-веток с переиспользованием dense и MoE weights, grouped projections и общих экспертных вычислений там, где это реально окупается.

Проведён предварительный CPU RECON adaptive formula: 19 205 568 проверенных logits, совпадение argmax 96/96 относительно FP64 oracle, максимальная ошибка adaptive coefficient около 1.43e-8. Проверены ties, sharp distributions, padding и zero-strength bypass.

Также проверена синтетическая модель независимых reference cache slots на 1100 позициях с SWA wrap и SAVE/RESTORE.

Это предварительная проверка вычислительной формулы и архитектурной концепции, а не полноценный forward Ablit49.

Особенно интересно построить независимый one-pass semantic oracle и сравнить с ним reference logits полноценного LoopCD.

## Качество reasoning и AgentOps

Особенно интересно исследовать совместное влияние LoopCD и reasoning effort.

Стартовая гипотеза — adaptive omega_max=0.5, reference pass 1, reasoning_effort medium.

Сравнивай с обычным medium, high и xhigh, далее исследуй другие значения omega, reference pass и альтернативные формы guidance по результатам измерений.

Изучи фактическое прохождение reasoning_effort через OpenAI Chat Completions, Responses API и официальный Inkling chat template (`.artifacts/model/Inkling-2-Mini/chat_template.jinja`). Особенно интересно проверить, не преобразуется ли high в xhigh на общих путях сервера.

Не смешивай влияние effort и LoopCD в измерениях, чтобы понимать источник полученного профита.

Отдельно исследуй взаимодействие LoopCD с уже выкатанной Cold Expert Skip, expert residency, Mixed W1 kernels и архитектурой сохранения сессий.

Особенно интересно получить улучшение качества поверх текущего быстрого production decode, а не возвращаться к более медленную конфигурацию.

Основной интерес представляют реальные coding/reasoning/AgentOps workloads, исполнение сгенерированного кода, tool calls, длинные многоходовые сессии, prefix reuse, overthinking, количество токенов до правильного решения и полное wall time.

Исследуй также Hidden mode, если результаты покажут, что он даёт более выгодный компромисс между качеством и вычислительной стоимостью. Не воспринимай первоначальную форму LoopCD как окончательное решение, если данные показывают более перспективную архитектуру.

## RECON и адаптивное планирование

Во время планирования ТЕБЕ нужно проводить профилирование, писать временные CPU/HIP прототипы, бенчмарки, numerical oracles, снимать настоящие hidden states и logits, практически прощупывать качество и вычислительную экономику разных гипотез.

Изучение кода это только треть дела, основной профит будет в том, что ты во время RECON проводишь несколько итераций экспериментов с углублением, рефлексированием и переосмыслением каждого результата.

Особенно интересно понять не только насколько LoopCD меняет logits, но и как это отражается на реальных траекториях reasoning и правильности решений.

План работ это GPS навигатор, а не рельсы. План мнём как глину (глиномес).

Работай автономно длинными циклами:

Профилирование → гипотеза → временный прототип/бенчмарк → измерение → анализ → рефлексия → следующий эксперимент.

Если детерминированно получен профит по качеству и эффективности решения реальных задач, интегрируй успешную архитектуру, делай коммит и пуш в main, собирай production бинарник, далее это будет новый baseline.

Создай отдельный документ с целью в `docs/goals/`, сделай копию моей подсказки и первоначального плана.

Помни что документ с целью это глина. В эту глину записывай RECON, гипотезы, удачи/неудачи, измерения, архитектурные находки, рефлексию и дальнейшие направления исследования.

В финале покажи измеренное влияние LoopCD на качество задач, reasoning tokens, time to correct answer, decode throughput, TTFT, VRAM, устойчивость работы с инструментами, длинный контекст, отрицательные результаты и потенциал дальнейшего развития.

Приступай к RECON, профилированию, прототипированию, адаптивному планированию и итеративной реализации.

прогресс в цель веди

после окончания работ актуализировать docs/ledger.md
