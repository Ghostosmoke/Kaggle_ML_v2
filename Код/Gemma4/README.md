# Submission: Utility-Aware Repository Graphs (pilot)

Эта папка собрана как безопасный пакет для сдачи преподавателю: небольшая, но **своя** экспериментальная часть с реальными результатами и воспроизводимым кодом.

## Что внутри

```text
submission/
  README.md                     — этот файл
  EXPLANATION_FOR_TEACHER_RU.md — пояснительная записка: что сделано, чего не хватило, варианты сдачи
  paper_ru.md                   — русская статья (основной текст)
  paper_ru.pdf                  — PDF русской статьи (8 страниц)
  paper_en_draft.md             — английский черновик
  paper_en_draft.pdf            — PDF английского черновика (помечен DRAFT)
  EXPLANATION_FOR_TEACHER_RU.pdf — PDF пояснительной записки (5 страниц)
  experiment_plan.md            — план полного эксперимента (следующий этап)
  colab_real_pilot.ipynb        — готовый ноутбук для Google Colab (весь пилот)
  evidence/                     — исполненные ноутбуки Colab (CPU и T4)
    URG_cpu_11_12.ipynb
    URG_gpu_11_12.ipynb
  urg_min/                      — мини sanity-check (3 issue)
    mini_experiment.py
    colab_urg_min.ipynb
    README_RU.md
    requirements.txt
    results/*.csv               — результаты мини-эксперимента и HF smoke-test
  real_experiment/              — реальный retrieval-пилот на SWE-bench Lite
    download_data.py
    run_retrieval.py
    train_reranker.py
    REPORT_RU.md
    results/*.csv               — реальные результаты пилота
```

Папки с клонированными репозиториями и скачанными данными (`real_experiment/data/`, `real_experiment/repos/`) намеренно не включены: они большие и пересоздаются скриптами.

## Что было реально запущено

### 1. Мини sanity-check

- Синтетический репозиторий с 3 issue (checkout discount, tax rounding, cart quantity).
- Проверяет, что retrieval и evaluation-loop работают.
- Запуск: `python urg_min/mini_experiment.py --stage all`

Результат:

| Метод | R@1 | R@3 | R@5 | MRR |
|---|---:|---:|---:|---:|
| BM25 | 0.33 | 1.00 | 1.00 | 0.67 |
| Graph (эвристика) | 1.00 | 1.00 | 1.00 | 1.00 |

`none` — 0/3 resolved, `oracle` — 3/3 resolved.

### 2. Реальный retrieval-пилот на SWE-bench Lite

- 24 issue из 5 репозиториев: `mwaskom/seaborn` (4), `pallets/flask` (3), `psf/requests` (6), `pydata/xarray` (5), `pylint-dev/pylint` (6).
- Репозитории клонировались на `base_commit`, gold-файлы извлекались из патча.
- Методы: BM25, static graph, graph+propagation, supervised reranker (leave-one-repository-out).
- Запуск:

```bash
python real_experiment/download_data.py
python real_experiment/run_retrieval.py --all-small
python real_experiment/train_reranker.py
```

Результат (95% bootstrap CI):

| Метод | Hit@1 | Hit@5 | Hit@10 | MRR |
|---|---:|---:|---:|---:|
| BM25 | 0.250 [0.083, 0.417] | 0.542 [0.333, 0.709] | 0.750 [0.583, 0.917] | 0.389 [0.243, 0.545] |
| Static graph | 0.042 [0.000, 0.125] | 0.500 [0.292, 0.667] | 0.750 [0.583, 0.917] | 0.231 [0.148, 0.328] |
| Graph + propagation | 0.083 [0.000, 0.208] | 0.250 [0.083, 0.417] | 0.542 [0.333, 0.709] | 0.185 [0.092, 0.306] |
| Reranker (без graph-признаков) | 0.167 [0.042, 0.333] | 0.750 [0.583, 0.917] | 0.833 [0.667, 0.958] | 0.375 [0.253, 0.502] |
| Reranker (с graph-признаками) | 0.167 [0.042, 0.333] | 0.417 [0.208, 0.625] | 0.708 [0.542, 0.875] | 0.307 [0.188, 0.452] |

### 3. HF-агент smoke-test на T4

- Модель: `Qwen/Qwen2.5-Coder-1.5B-Instruct`, greedy (`do_sample=False`), `max_new_tokens=600`.
- Выбор файла — graph top-1; модель генерирует исправленный файл, затем запускаются unit-тесты.
- Окружение: Google Colab, Tesla T4 15 GB, CUDA 13.0, Python 3.13.18.
- Результат: `hf` — **3/3 resolved**. Артефакт: `urg_min/results/agent_hf_graph.csv`.
- Ограничение: 3 синтетических issue, без Docker и официального resolve rate. Это проверка harness, а не качество на реальных репозиториях.

### 4. Независимое воспроизведение в Colab

- CPU runtime: метрики совпали с локальными.
- T4 runtime: retrieval-метрики снова совпали.
- Исполненные ноутбуки: `evidence/URG_cpu_11_12.ipynb`, `evidence/URG_gpu_11_12.ipynb`.

## Главный вывод

BM25 оказался сильным baseline. Наивная графовая эвристика на реальных issue ухудшила результат, а supervised reranker улучшил Hit@5/10, но не Hit@1; доверительные интервалы пересекаются из-за малого размера выборки (24 issue). Это честный отрицательный/уточняющий результат: «просто добавить граф» недостаточно, нужен обучаемый сигнал полезности (counterfactual utility), как предлагается в URG.

Агентный smoke-test с Qwen2.5-Coder-1.5B (3/3 на трёх синтетических issue) подтверждает, что harness работает end-to-end с настоящей моделью, но не меняет этот вывод: он не проверяет URG и не даёт официального resolve rate.

## Ограничения (важно)

- Не запускались Gemma-агент, counterfactual-метки и официальный SWE-bench Docker resolve-rate; агентная часть проверена только smoke-test'ом на Qwen2.5-Coder-1.5B (3 синтетических issue).
- Основной пилот — retrieval, 24 issue, 5 Python-репозиториев.
- Таблица resolve rate в статье сознательно не заполнена выдуманными числами.
- Полный эксперимент требует GPU (Colab T4/L4 / Kaggle GPU / сервер) и описан в `experiment_plan.md`.

## Google Colab: как дополнить результаты

Файл `colab_real_pilot.ipynb` — самодостаточный ноутбук: он записывает все скрипты в runtime, поэтому загружать нужно **только сам `.ipynb`**, ничего больше.

1. Открыть <https://colab.research.google.com> → **Upload** → выбрать `submission/colab_real_pilot.ipynb`.
2. `Runtime` → `Change runtime type` → **CPU** (для retrieval-пилота этого достаточно). GPU `T4` нужен только для опционального HF-агента.
3. `Runtime` → **Run all**.
4. В конце ноутбука выполнить ячейку экспорта: она собирает `urg_results.zip` и скачивает его. Ноутбук с output сохраняется через `File → Download → Download .ipynb`.

> **Смена runtime CPU → T4 перезапускает среду и очищает `/content`.** Скрипты и результаты предыдущего запуска исчезают. Перед HF-ячейкой выполните заново ячейку `%%writefile mini_experiment.py` (раздел 1), затем включите `RUN_HF = True`. Ноутбук проверяет наличие скрипта и выдаёт понятную ошибку вместо загадочного `exit status 2`.

Что даёт Colab:

- независимый повторный запуск мини-эксперимента и реального retrieval-пилота на чистой машине;
- CSV и output, которые можно приложить к сдаче как подтверждение воспроизводимости;
- опциональную проверку HF-агента на GPU (по умолчанию выключена).

Ноутбук проверен локально: JSON валиден, а код внутри ячеек `%%writefile` побайтово совпадает с скриптами, которые уже дали результаты выше. Полный Gemma-агент и counterfactual-обучение в ноутбук не входят: для них нужен доступ к checkpoint и больше GPU-времени, чем даёт бесплатный Colab.

## Как быстро проверить

Самая быстрая проверка (без GPU, без скачивания SWE-bench):

```bash
cd urg_min
python mini_experiment.py --stage all
```

Ожидаемый результат: BM25/graph таблица + `none` failed + `oracle` resolved.

## Окружение, где запускалось

- Windows 10
- Intel Pentium 6405U, 2C/4T, 8.4 GB RAM
- No CUDA GPU
- Python 3.12.6
- PyTorch 2.15.0+cpu (для HF-режима не использовался)
- scikit-learn/pandas/numpy установлены
- Git + Docker доступны

## Что смотреть преподавателю

1. `paper_ru.pdf` — основной текст для чтения (или `paper_ru.md` как исходник).
2. `EXPLANATION_FOR_TEACHER_RU.pdf` — краткое объяснение статуса и ограничений (если нужно обсудить несданную часть).
3. `urg_min/results/` и `real_experiment/results/` — CSV с реальными результатами.
4. `real_experiment/REPORT_RU.md` — краткий отчёт о запуске.
5. Код в `urg_min/` и `real_experiment/` — воспроизводимость.
6. `colab_real_pilot.ipynb` — повторный запуск всего пилота в Colab на чистой машине; HF-блок выключен по умолчанию.
