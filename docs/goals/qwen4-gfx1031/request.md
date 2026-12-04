# Operator request: Qwen4-35B-A3B on Phoenix

> Новая цель — завести Qwen4-35B-A3B в RedStrata и максимально ускорить его prefill/decode на RX 6700 XT, сразу работая с native MTP.
>
> Веса уже лежат здесь:
> `/home/stfu/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/`
>
> UD-IQ3_S, оба GGUF shard, встроенный MTP blk.40 и mmproj-F16.gguf. Используем именно эти веса, включая vision. Ничего не реквантизуем и не подменяем.
>
> Работаем на десктопе phoenix: RX 6700 XT gfx1031, Ryzen 5700X, 32 GB RAM, PCIe 4.0 x16, Fedora 45.
>
> ВАЖНО: параллельно другой агент работает с ROCm на RX 780M. Его ноутбук, процессы, окружение и файлы не трогаем. RedStrata на десктопе находится в `~/ai/agent-frameworks/PolyStrata`, origin=0FL01/RedStrata. Текущий checkout занят агентом ROCm и dirty. Создай свой worktree/ветку и отдельный build/run dir. При интеграции в main учитывай параллельные коммиты, ничего чужого не затирай.
>
> **Сначала глубокий RECON доноров:**
>
> https://github.com/Niko1221/Strata
>
> https://github.com/0FL01/GCNStrata
>
> https://github.com/0FL01/strata-mi50-lain/blob/master/docs/goals/ledger.md
>
> Изучи ledger MI50 целиком и связанные goals. Там уже проведён огромный объём R&D по qwen4exp. Не повторяй отвергнутые гипотезы без изменившейся предпосылки.
>
> В upstream Strata найден готовый механизм выбора compile-time geometry:
>
> - `engine/include/strata/core/geometries/q4_lite.hpp`
> - `engine/cmake/strata_geometry.cmake`
> - `geometry_checks.hpp`
> - `terminal/tools/qwen4_intake.py`
>
> q4_lite совпадает с Qwen4-35B-A3B по trunk geometry. N2048, 40 layers, 256 experts/top8, FFN512, GDN30/QSA10, V32/K16, QSA Q16/KV2/D256, HC4/rank256.
>
> Забери полезные изменения geometry из upstream, не переписывай engine с нуля. Используй существующий `strata` qwen4exp backend, сохрани совместимость Flash-Next. Синтетическая geometry ещё не означает поддержку настоящего GGUF.
>
> Адаптируй loader, 40 trunk + 1 MTP, merged tensors hc_*_down_inject / attn_qkv_gate / ssm_beta_alpha, quant layouts, expert BLOB, PLE layer mapping, tokenizer, chat template, vision.
>
> MTP используй встроенный из blk.40. Разберись с семантикой нового MTP через свежий llama.cpp как reference. Старый MTP runtime pack Flash-Next не подставляй вслепую.
>
> **Сразу стартуем с MTP W2.** W1 нужен как oracle корректности и контроль стоимости, а не как отдельная большая R&D кампания. После первого рабочего MTP baseline исследуй W2/W3/W4/W6, adaptive width и acceptance.
>
> Приоритетные донорские правки:
>
> - 8357c8b8 — HC one-kernel, norm/down/up fusion. Учитывай occupancy и resident grid; на RDNA2 уже существует STRATA_HC_PERSIST, сравни механизмы и не дублируй.
> - aa866a8b — Q6_K head, signed unpack, argmax/nonfinite guard. У нас head N2048 x 248320, около 417 MB. Исследуй weight-stationary multi-row head и MTP head borrowing.
> - 795e0488 — Q6 dense W2, decode-once weight unpack.
> - 3305e9e1 — BF16 router/indexer W2. Адаптируй реальные типы и формы, у нас router 2048x256, index query 2048x512.
> - 1812c74d — router chain, GDN a/b fixed shapes, QSA cooperative TopK. В RedStrata уже есть native top256/8 kernel, проверь dispatch и используй его вместо повторной реализации.
> - 1114d87b — mixed-quant CPU expert role views, zero-copy gate/up/down.
> - e822ab5a — direct resident MMQ, pointer-table вместо gather.
> - GCNStrata QSA long scorer, 29 ноября — длинный prefill, exact scores, selection.
> - Inkling V4–V8 — row-shared verifier, multiplicity-aware experts, exact sampler, transactional state и suffix restore. Переноси общие механизмы, не Inkling-specific архитектуру.
>
> Не тащи Wave64, LOOP T2, B3 weight transformations, fixed owner itineraries и multi-GPU scheduling в single-GPU RDNA2. Портируй идею под Wave32, фактическую geometry, ISA и workload. Где механизм уже есть в RedStrata, используй существующий код.
>
> **Главные направления RECON:**
>
> 1. MTP verifier: переиспользование dense weights между rows, GDN/HC/QSA, Q6 head, expert multiplicity. Сколько реально стоит proposal/verify/commit/reject на один kept token. Где GPU ждёт CPU и PCIe.
> 2. Expert residency: у нас ~12 GiB VRAM и 17 GiB backbone с MTP. Удерживай dense weights и MTP на GPU, остальное оптимально распределяй между resident expert cache, CPU AVX2 и PCIe. Измеряй реальный hit rate, не только количество slots. Исследуй pinned ring, immutable role views, grouped miss execution и перекрытие CPU/GPU.
> 3. PLE: отдельный shard 10.73 GiB. Сравни существующий PleReader SSD/direct I/O и mmap с ограниченным hot cache. Не пинь всю таблицу в RAM. Измеряй реальные faults, latency, memory pressure и cold/warm prefill.
> 4. Prefill: реальные GDN/HC GEMM shapes, native MMQ, FP32 tiled QSA, grouped experts, устранение weight gather, rocBLAS tuning под gfx1031 и текущую версию SDK. RDNA2 не имеет WMMA, не переносить WMMA kernels.
> 5. Runtime/toolchain: используй рабочий локальный ROCm. Исследуй 10.2 отдельно при доказанном профите, не блокируй запуск модели миграцией SDK. Результаты другого агента забирай после его коммитов.
> 6. AgentOps: warm append, cache restore, короткие tool returns, exact full-prefix reuse, vision. Ускоряем реальную работу OpenCode, а не только синтетический TG.
>
> Во время планирования ТЕБЕ нужно проводить низкоуровневое профилирование, писать временные скрипты и бенчмарки, искать утечки и проверять гипотезы на реальных весах. Итерируйся, углубляйся в bottlenecks, читай ISA и critical path.
>
> Начни с 4K/32K, затем 64K/128K/198K. Измерь отдельно PP, TG, MTP accepted/offered, kept tokens/window, p50/p90, TTFT и время до корректного результата. На длинном контексте следи за фактическим RAM/VRAM budget, не обещай 1M просто потому, что модель его поддерживает.
>
> Проверь корректность относительно reference llama.cpp на том же GGUF и serial target своего движка. MTP reject/rollback, causal alignment, GDN state, QSA selection, EOS, STOP, SAVE/RESTORE, tool returns, edited prefix. Не требуй искусственного совпадения FP32 битов между разными backend там, где различается порядок вычислений, но локализуй численные расхождения и не скрывай их.
>
> После рабочего baseline сформируй план ускорения по реально измеренным утечкам.
>
> **План — GPS навигатор, а не рельсы.** Работаем длинными автономными циклами: профилирование → гипотеза → временный прототип → измерение → анализ → следующий эксперимент.
>
> При детерминированном E2E профите делай коммит и пуш, интегрируй проверенные изменения в main, не конфликтуя с агентом 780M. После существенного профита перепрофилируй новый baseline, bottleneck мог переместиться.
>
> При неудаче меняй направление, а не пытайся любой ценой доказать первоначальную гипотезу.
>
> Цифры для ориентира, не искусственные acceptance gates: W1 30–45 t/s, MTP 45–65 t/s, prefill 450–850 t/s. Уточняй потолок после первых реальных traces.
>
> Делай копию плана и моей подсказки в цель. Документ с целью — глина, её можно мять как угодно по ходу работы. В эту глину пиши удачи и неудачи, полезное выноси в ledger.
>
> Используй сабагента general для независимого ревью. Не разводи бюрократию, основной результат — рабочий быстрый Qwen4 с MTP и vision в RedStrata.
>
> используй @general (максимум одновремено только два)
>
> прогресс в цель документируй и коммит пуш делать, так же ledger.md актуализировать

Follow-up:

> ssh ключи используй и клонируй (~/.ssh/gl - для гитхаба, ssh origin)
>
> продолжить
>
> в конце работ важно что бы правки оказались в main ветке, репо RedStrata

Latest scope override (supersedes the previous external reference instructions):

> выкинуть нахуй из scope, использвании llama.cpp
>
> немедленно и актуализация планов и продолжай

## Follow-up: KV storage and engram I/O

> Вноси правки в план работ
>
> KV должен в Q8_0 работать (int8)
>
> а engram, читать с диска, в ОЗУ его полностью не загружать
>
> и продолжить

## Follow-up: Qwen4 thinking sampling

> зафиксируй эти параметры для квена 4
>
> продолжить

The attached table specifies Thinking Mode: `temperature=1.0`, `top_p=0.95`, `top_k=20`,
`min_p=0.0`, `presence_penalty=0.0` (off), `repetition_penalty=1.0` (off).

## Follow-up: Phoenix production cutover

> меняй там inklin 2 mini на новый квен в проде потом и шо бы контекст был такой же как и текущего inkling 2 mini и vision был так же с MTP
>
> это в план работ вноси

> прод это systemd status --user strata

Existing unit: `systemctl --user status strata`. Read-only preflight resolved the Inkling config to a
200,000-token context. Switch only after Qwen4 is qualified at that capacity with working vision and native MTP.

## Follow-up: production reasoning effort

> какой effort у квена? надо high зафиксировать по дефолту в проде

Set the Qwen4 production run config's top-level `"reasoning_effort": "high"`. The original Qwen4 template
already falls back to `high`; production must select it explicitly, not `xhigh`. Explicit client choices still win.
