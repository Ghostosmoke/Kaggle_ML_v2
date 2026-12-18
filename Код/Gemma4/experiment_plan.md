# План экспериментов к статье «Utility-Aware Repository Graphs for Local Coding Agents»

> **Важно:** дедлайн Gemma 4 Developer Agent Paper Track (12 ноября 2026, 23:59 UTC) уже прошёл. Этот план нужен, чтобы (а) получить реальные результаты для следующего цикла/другого воркшопа, (б) не отправлять статью с выдуманными цифрами. Для максимального балла по критерию *Verifiability* нужны воспроизводимые артефакты, а не только красивая идея.

---

## 0. Цель и критерий успеха

**Исследовательский вопрос:** можно ли небольшим открытым coding-агентом на consumer hardware повысить долю решённых issue за счёт обучения *тому, какие части репозитория показывать агенту*, а не за счёт увеличения контекста или модели?

**Гипотеза H1:** issue-обусловленный выбор подграфа репозитория по counterfactual utility повышает resolve rate по сравнению с BM25/dense/static-graph retrieval при том же токенном бюджете.

**Гипотеза H2:** выигрыш сохраняется на репозиториях, не встречавшихся при обучении retriever'а.

**Критерий успеха (минимум для сильной статьи):**

- +8–10 п.п. resolve rate над лучшим baseline при том же бюджете, **или**
- тот же resolve rate при ≥2× меньшем числе входных токенов/шагов, **или**
- статистически значимый выигрыш на unseen repos при 3 сидах.

Если выигрыша нет — это всё ещё может быть хорошая analysis-paper: отрицательный результат с качественным разбором причин лучше, чем подогнанные цифры. Но для призового места нужен положительный и воспроизводимый эффект.

---

## 1. Ветки по ресурсам: decision gate в первый день

Вы не знаете, какие будут ресурсы — это нормально. Сначала измерьте, потом выбирайте ветку. Не начинайте с обучения политики.

| Ветка | Железо | Что реально сделать | Сила статьи |
|---|---|---|---|
| **T0. Ноутбук / CPU** | 16 GB RAM, без GPU | 50–100 issue, инференс малой Gemma через llama.cpp, только retrieval + prompting, без обучения | Средняя: хорошая постановка и анализ, но мало экспериментов |
| **T1. Одна consumer GPU** | 12–24 GB VRAM | Gemma 4 в 4-bit, retriever 10–15M параметров, LoRA r=8–16, SWE-bench Lite | Сильная: основной сценарий статьи |
| **T2. Сервер** | 40–80 GB VRAM или несколько GPU | SWE-bench Verified, 3–5 сидов, полный LoRA, больше ablations | Максимальная: конкурентоспособный пакет |

**Практический gate:**

1. Запустите `nvidia-smi` (или аналог), зафиксируйте VRAM.
2. Загрузите выбранный Gemma-чекпоинт в 4-bit и измерьте: помещается ли контекст 4k/8k, сколько токенов/с на генерации.
3. Прогоните 5 issue из SWE-bench Lite end-to-end. Если агент вообще не генерирует валидные патчи — берите модель крупнее или упрощайте задачу до file-level retrieval.
4. Зафиксируйте ветку в `experiments/decision.md`: железо, модель, контекст, дата, версии библиотек.

> Для статьи честно напишите, какая ветка использовалась. «Мы работали в T1» — это нормально и даже выигрышно: это ровно тот сценарий, который важен конкурсу.

---

## 2. Данные и splits

### 2.1 Основной датасет

- **SWE-bench Lite** (300 issue) — основной dev/test набор. Быстрый, публичный, с официальным harness.
- **SWE-bench Verified** (500 issue) — финальная проверка, если хватает ресурсов.
- **Данные соревнования** — использовать, если доступны графы/эмбеддинги/репозитории; иначе публичные бенчмарки полностью легитимны.
- **SWE-Gym** — опционально как источник успешных траекторий для обучения retriever'а. Проверьте лицензию и отсутствие пересечения с тестовыми репозиториями.

### 2.2 Split by repository, не by issue

Это критично для H2.

- Соберите список репозиториев в Lite.
- Разделите репозитории на `train_repos` / `dev_repos` / `test_repos` примерно 50/20/30.
- Все issue из одного репозитория попадают только в один split.
- Retriever обучается только на `train_repos`; гиперпараметры выбираются на `dev_repos`; финальные цифры — на `test_repos`.
- Для обучения политики (LoRA) используйте только `train_repos`.

### 2.3 Контроль контаминации

- Удалите из train issue тексты, которые дословно совпадают с test issue или содержат gold patch.
- Проверьте, что base commit тестового issue не входит в train-историю.
- Зафиксируйте версию датасета и хеши.

### 2.4 Размеры для разных веток

| Ветка | Train issues | Dev | Test | Seeds |
|---|---:|---:|---:|---:|
| T0 | 0 (zero-shot) | 30 | 50–100 | 1 |
| T1 | 100–150 | 50 | 150 (Lite test) | 3 |
| T2 | 200–300 | 100 | 300 Lite + 500 Verified | 3–5 |

---

## 3. Экспериментальные условия

Обозначим условия кодами — они пойдут в таблицы статьи.

| Код | Условие | Что проверяет |
|---|---|---|
| **E0** | Raw: issue + дерево файлов, без retrieval | нижняя граница |
| **E1** | BM25 top-k файлов | классический retrieval |
| **E2** | Dense kNN по эмбеддингам файлов | сильный неструктурный baseline |
| **E3** | Static graph: наш граф, выбор по degree/lexical score | вклад структуры без обучения |
| **E4** | URG: retriever, обученный на counterfactual labels | главный метод |
| **E5** | URG + LoRA политики | вклад адаптации политики |
| **E6** | URG + random utility | контроль, что дело не в объёме контекста |

Все условия используют **одинаковый токенный бюджет** \(B\), одинаковый лимит шагов и одинаковый test harness. Иначе сравнение нечестное.

### 3.1 Бюджеты

- \(B \in \{2k, 4k, 8k\}\) токенов на наблюдение.
- Основной бюджет — 4k; 2k и 8k — ablations.
- Лимит шагов агента: 30; лимит edits: 4; тесты: targeted после edit, полный suite в конце.

### 3.2 Что именно видит агент

Для честности зафиксируйте шаблон наблюдения:

```text
[ISSUE]
...
[CURRENT PLAN]
...
[SUBGRAPH]
FILE path/to/file.py (score=0.82)
  class Foo:
    def bar(self, x): ...
  calls -> path/to/other.py::baz
...
[LAST TOOL OUTPUT]
...
```

Один и тот же шаблон для E0–E6; меняется только содержимое `[SUBGRAPH]`.

---

## 4. Метрики

### 4.1 Основные

- **Resolve rate** — доля issue, где патч проходит тесты (официальный harness). Главная метрика.
- **Patch apply rate** — доля патчей, которые вообще применились.
- **Turns to first valid patch** — сколько шагов до первого проходящего патча.
- **Input tokens per issue** — среднее и медиана.
- **Wall-clock per issue** и **peak VRAM** — на вашем железе.

### 4.2 Диагностические (для анализа, не для хвастовства)

- **File-level recall@k** и **hunk-level recall@k**: попал ли gold-файл/ханк в выбранный подграф.
- **MRR** для ранжирования файлов.
- **AUC counterfactual utility model**: насколько хорошо retriever предсказывает метку удаления.
- **Failure taxonomy**: wrong file, wrong edit, test regression, tool misuse, context overflow, parse error.

### 4.3 Статистика

- 95% bootstrap CI (10 000 ресемплов) по issue.
- McNemar test для парных сравнений resolve/not resolve.
- 3 сида для обучения; report mean ± std.
- Поправка Holm–Bonferroni на множественные ablations.
- Не сравнивайте доли без CI: на 300 issue разница в 3 п.п. может быть шумом.

---

## 5. Поэтапный план (6 недель)

### Phase 0 — feasibility (дни 1–2)

**Задачи:**

- Выбрать Gemma-чекпоинт и квантизацию.
- Поднять SWE-bench harness на 5 issue.
- Измерить VRAM, скорость, стоимость одного rollout.
- Заполнить `experiments/decision.md`.

**Выход:** работающий end-to-end прогон 5 issue + решение по ветке T0/T1/T2.

**Go/no-go:** если harness не воспроизводится, дальше нет смысла.

---

### Phase 1 — graph builder и baselines (дни 3–9)

**Задачи:**

1. Построить граф для всех репозиториев:
   - узлы: file, class, function, test, config;
   - рёбра: contains, imports, calls, inherits, tested_by;
   - атрибуты: path, signature, summary, git recency.
2. Реализовать E0–E3.
3. Прогнать на dev split.
4. Замерить recall@k и resolve rate.

**Выход:** таблица «baseline vs static graph» на dev; код graph builder.

**Go/no-go:** если static graph не лучше BM25 даже на recall, упростите граф (меньше типов рёбер) или проверьте качество парсинга.

---

### Phase 2 — counterfactual labels (дни 10–16)

**Задачи:**

1. Собрать успешные траектории на `train_repos` (E3 или полный граф).
2. Для каждого issue выбрать 5–10 наблюдавшихся узлов.
3. Для каждого узла сделать deletion-rollout:
   - удалить узел и инцидентные рёбра;
   - продолжить с того же префикса;
   - зафиксировать, проходит ли патч тесты.
4. Сохранить метки в JSONL: `issue_id, node_id, label, prefix_hash, seed`.
5. Обучить retriever \(f_\theta\) с pairwise ranking loss.

**Оценка объёма:** 100 issue × 8 узлов × 2 rollout = 1600 дополнительных rollout. Кэшируйте префиксы, иначе это займёт всё время.

**Выход:** обученный retriever + AUC на dev + примеры, где counterfactual ranking расходится с lexical.

**Go/no-go:** AUC < 0.6 — сигнал слабый; попробуйте больше признаков (git recency, test links) или больше траекторий.

---

### Phase 3 — основной эксперимент (дни 17–25)

**Задачи:**

1. Прогнать E4 (URG) и E6 (random utility) на test split, 3 сида.
2. Прогнать E0–E3 на том же split.
3. Собрать метрики, CI, McNemar.
4. Сделать ablations:
   - без counterfactual labels (lexical labels);
   - без edge expansion;
   - \(B \in \{2k, 4k, 8k\}\);
   - без graph features;
   - retriever small vs base.

**Выход:** главная таблица статьи + ablation table + 2–3 качественных примера.

**Go/no-go:** если URG не лучше E3, проверьте: не переобучается ли retriever на train repos; не слишком ли шумные метки; не съедает ли бюджет edge expansion.

---

### Phase 4 — LoRA и unseen repos (дни 26–32)

**Задачи:**

1. LoRA на успешных траекториях `train_repos` (r=8–16, только attention/MLP projection).
2. E5 на test split.
3. Отдельный отчёт по unseen repos: `test_repos` не должны пересекаться с train.
4. Замерзить compute: GPU-min/issue, peak VRAM, tokens.

**Выход:** таблица E0–E6 + compute-efficiency plot.

**Go/no-go:** если LoRA даёт <1 п.п., честно оставьте её как optional и не перегружайте статью.

---

### Phase 5 — финализация (дни 33–42)

**Задачи:**

1. 3–5 сидов для главных условий.
2. Failure taxonomy на 50 ошибках.
3. Подготовить публичный notebook и репозиторий.
4. Заполнить все `[FILL]` в статье.
5. Проверить word count ≤ 3000.
6. Финальная вычитка на Clarity.

**Выход:** статья + код + логи + чеклист воспроизводимости.

---

## 6. Гиперпараметры (стартовые значения)

| Параметр | Значение | Комментарий |
|---|---|---|
| Base policy | Gemma 4 instruct, 4-bit | точный чекпоинт зафиксировать |
| Context | 4k (основной), 8k (ablation) | если влезает в VRAM |
| Max turns | 30 | одинаково для всех |
| Max edits | 4 | |
| Retriever | 4 слоя, hidden 256, 8 heads | ~10–15M параметров |
| Retriever max len | 512 токенов | issue + node summary |
| Ranking loss | pairwise margin 0.2 | hard negatives |
| Retriever LR | 1e-4 | AdamW, warmup 5% |
| Retriever epochs | 10–20 | early stop по dev AUC |
| LoRA rank | 8–16 | alpha = 2×rank |
| LoRA LR | 1e-4 – 2e-4 | cosine schedule |
| LoRA epochs | 1–3 | early stop по dev resolve |
| Batch | 1 + grad accumulation 8 | под VRAM |
| Seeds | 3 | 42, 43, 44 |
| Bootstrap | 10 000 | по issue |

Все значения — стартовые; финальные фиксируются в `experiments/config.yaml`.

---

## 7. Реализация: структура и ключевые куски

### 7.1 Структура репозитория

```text
urg/
  graph_builder/
    parse_repo.py
    schema.py
  retriever/
    dataset.py
    model.py
    train.py
  agent/
    loop.py
    prompts/
  labels/
    counterfactual.py
  eval/
    run_swebench.py
    metrics.py
    bootstrap.py
  configs/
    base.yaml
    lora.yaml
  experiments/
    decision.md
    logs/
  paper/
    main.tex
    figures/
```

### 7.2 Псевдокод counterfactual labels

```python
for issue in train_issues:
    obs = build_observation(issue, full_graph)
    traj = run_agent(issue, obs, policy)
    if not traj.success:
        continue
    for node in sample(traj.observed_nodes, k=8):
        cf_obs = delete_node(obs, node)
        cf_traj = run_agent(issue, cf_obs, policy, prefix=traj.prefix)
        label = 1 if cf_traj.success else 0
        write_jsonl(issue.id, node.id, label, seed)
```

### 7.3 Что логировать на каждый rollout

```json
{
  "issue_id": "...",
  "condition": "E4",
  "seed": 42,
  "budget": 4096,
  "resolved": false,
  "patch_applied": true,
  "turns": 17,
  "input_tokens": 38210,
  "output_tokens": 2140,
  "wall_clock_s": 412,
  "peak_vram_gb": 18.2,
  "selected_nodes": ["..."],
  "failure_type": "wrong_file",
  "git_commit": "..."
}
```

Без таких логов вы не сможете заполнить таблицы и проверить воспроизводимость.

---

## 8. Таблицы, которые должны появиться в статье

| Таблица | Содержание | Откуда берётся |
|---|---|---|
| T1 | Main results E0–E6: resolve, turns, tokens, GPU-min | Phase 3–4 |
| T2 | Ablations: labels, edges, budget, features | Phase 3 |
| T3 | Unseen-repo generalization | Phase 3–4 |
| T4 | Retrieval quality: recall@k, MRR, AUC | Phase 2–3 |
| T5 | Failure taxonomy | Phase 5 |
| Figure 1 | Схема графа и agent loop | рисуется один раз |
| Figure 2 | Resolve vs token budget | Phase 3 |
| Figure 3 | Качественный пример подграфа | Phase 3 |

**Правило:** каждая цифра в статье должна иметь `run_id` в логах. Это прямо закрывает критерий Verifiability.

---

## 9. Риски и что делать

| Риск | Признак | Митигация |
|---|---|---|
| Harness нестабилен | разные результаты на одном issue | фиксировать Docker images, seed, commit; перезапускать 3 раза |
| Модель слишком слабая | resolve < 3–5% | взять модель крупнее или перейти на file-level retrieval |
| Метки шумные | AUC ~0.5 | больше траекторий, сглаживание, убрать пограничные узлы |
| Retriever переобучился | dev ↑, test ↓ | split by repo, early stop, weight decay |
| Counterfactual rollouts дорогие | > 1 дня | sample 5 узлов, cache prefix, batch inference |
| Контаминация | подозрительно высокий score | проверить пересечения issue/патчей/коммитов |
| Нет выигрыша | URG ≈ E3 | честно оформить как analysis paper, усилить failure-анализ |

---

## 10. Минимальный и максимальный пакет

### Минимум для достойной подачи

- SWE-bench Lite, 150–300 issue.
- E0–E4 + E6.
- 3 сида для E4.
- Ablations: labels, edges, budget.
- Публичный код и логи.
- 1 качественный пример.

### Максимум для призового уровня

- Lite + Verified + (если доступно) данные соревнования.
- E0–E6, 5 сидов.
- Unseen-repo split.
- Compute-efficiency анализ.
- Failure taxonomy на 100 ошибках.
- Публичный notebook + воспроизводимый репозиторий + приложение с гиперпараметрами.
- Ясный ответ на вопрос «почему это generalizable за пределами бенчмарка».

---

## 11. Чеклист перед отправкой

- [ ] Все `[FILL]` заменены реальными числами.
- [ ] Word count ≤ 3000.
- [ ] Указан точный Gemma-чекпоинт и лицензия.
- [ ] Указаны seeds, версии библиотек, железо.
- [ ] Есть CI и статистические тесты.
- [ ] Есть baseline при одинаковом бюджете.
- [ ] Есть unseen-repo эксперимент.
- [ ] Код и данные публичны или будут публичны после дедлайна.
- [ ] Нет утверждений, не подтверждённых логами.
- [ ] Статья вычитана на Clarity.

---

## 12. Что делать прямо сейчас

1. Запустить Phase 0 и заполнить `experiments/decision.md`.
2. Выбрать ветку T0/T1/T2 по фактическому VRAM.
3. Собрать graph builder и прогнать E0–E3 на 30 dev issue.
4. Только после этого браться за counterfactual labels.

Если пришлёте фактические результаты Phase 0–1 (VRAM, модель, 5–30 issue, baseline resolve), я обновлю статью: подставлю реальные цифры, перепишу abstract/results и приведу таблицы в соответствие с логами.
