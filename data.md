# Поток данных в SalesPlanner

Документ описывает, что происходит с данными от входного файла до финальных артефактов в базовом контуре планирования и в ML-контуре. Источники истины: `planner.py`, `workflow.py`, `storage.py`, `validators.py`, `baseline.py`, `seasonality.py`, `disaggregate.py`, `ml/*.py`, `src/*.py`, `configs/horizons.yaml`, `configs/model.yaml`.

## 1. Общая карта

```mermaid
flowchart TD
    A["Вход: CSV / XLSX / Parquet<br/>sales_fact.csv или cleaned_fact.parquet"] --> B["Чтение и нормализация<br/>storage.read_fact / read_ml_fact"]
    B --> C{"Контур"}

    C -->|Базовый| D["ingest<br/>data/sales_fact.json"]
    D --> E["baseline<br/>data/baseline.json"]
    E --> F["season<br/>data/seasonal_indices.json"]
    F --> G["forecast<br/>data/forecast_6w.json + data/versions/v*.json"]
    G --> H["disaggregate<br/>data/plan_3w.json"]
    H --> I["validate<br/>data/validation_report.json"]
    G --> J["export<br/>data/exports/<version>.xlsx"]

    C -->|ML| K["ml-features / ml-train<br/>point-in-time признаки"]
    K --> L["data/features/* + data/models/<run_id>/*"]
    L --> M["ml-audit / ml-evaluate / ml-ets"]
    M --> N["data/audits/*, data/evaluations/*"]
    L --> O["ml-predict"]
    O --> P["data/forecasts/<run_id>/forecast_6w.parquet"]
    P --> Q["reconciliation_check.json + registry.sqlite + manifest"]
    Q --> R["ml-export / report / dashboard"]
    R --> S["data/exports/ml_<run_id>.xlsx<br/>data/reports/*.html|*.md<br/>dashboard.html"]
```

## 2. Входные данные и правила чтения

### 2.1. Поддерживаемые форматы

| Формат | Как читается | Особенности |
|---|---|---|
| CSV | `pandas.read_csv` через `read_fact_csv` | Кодировка перебирается: `utf-8-sig`, `cp1251`; разделитель перебирается: `, ; tab |`; режим `skip_bad_lines=True`; пустые строки и полностью пустые колонки удаляются |
| XLSX/XLSM | `pandas.read_excel` через `read_fact_xlsx` | Лист по умолчанию первый; можно указать имя или номер (1 = первый); пустые строки/колонки удаляются |
| Parquet | `pandas.read_parquet` | Используется в ML-контуре и для чтения артефактов; локально через `pyarrow` |

### 2.2. Нормализация заголовков и значений

| Шаг | Что делает | Код/конфиг |
|---|---|---|
| Нормализация заголовка | Убирает BOM, неразрывные пробелы, zero-width space, схлопывает пробелы | `storage._normalize_header` |
| Канонизация имён | Приводит алиасы к каноническим колонкам | `configs/horizons.yaml -> column_aliases`, `metric_aliases` |
| Даты | ISO `YYYY-MM-DD` парсится как ISO; остальные форматы парсятся с `dayfirst=True` | `storage.datetime_series` |
| Числа | Убирает пробелы/`%`, меняет `,` на `.`, `−` на `-`; пустое/`-` -> `0`; нечисловое -> `NaN` | `storage.numeric_series` |
| Проверка обязательных колонок | Для базового чтения нужны канонические колонки, кроме optional | `storage.required_columns`, `missing_columns` |

### 2.3. Канонический контракт входа (базовый факт)

| Каноническая колонка | Роль | Обязательность |
|---|---|---|
| `Клиент` | ключ сущности/уровень прогноза | обязательна |
| `Номенклатура` | ключ сущности/SKU | обязательна |
| `Адрес доставки` | ключ сущности/точка доставки | обязательна |
| `Дата` | календарный день | обязательна |
| `Отгружено шт` | метрика/target `units` | обязательна (для units) |
| `Сумма без НДС` | метрика/target `amount` | обязательна (для amount) |
| `Отгружено кг` | target `kg` в ML | обязательна (для kg) |
| `Вид операции (промо)` | признак промо; исключается из baseline при `--exclude-promo` | используется, если есть |
| `Супер Категория`, `Категория`, `Группа`, `Торговая марка`, `Канал продаж`, `ФорматТТ`, `Область` | атрибуты иерархии/сегментов/признаков | используются при наличии |
| `Остаточный срок годности %`, `Доля согласованного возврата, руб. с НДС`, `Недогруз, шт` | post-hoc поля | опциональны, только с аудитом |
| `Доля возврата` | устаревшее/опциональное поле | optional по конфигу |

## 3. Базовый контур данных

```mermaid
flowchart LR
    I["CSV/XLSX"] --> R["read_fact()<br/>нормализация колонок/типов"]
    R --> J1["sales_fact.json"]
    J1 --> B["baseline.build_baseline()"]
    B --> J2["baseline.json"]
    J2 --> S["seasonality.calculate_seasonality()"]
    S --> J3["seasonal_indices.json"]
    J2 --> F["build_forecast_6w()"]
    J3 --> F
    F --> J4["forecast_6w.json"]
    F --> V["versions/v*.json"]
    J4 --> D["disaggregate_3w()"]
    D --> J5["plan_3w.json"]
    J1 --> VAL["validate_data()"]
    J2 --> VAL
    J4 --> VAL
    VAL --> JR["validation_report.json"]
    V --> X["export_version()"]
    X --> XLSX["exports/<version>.xlsx"]
```

### 3.1. Стадии базового контура

| Стадия | Вход | Преобразование | Выход | Проверки/ограничения |
|---|---|---|---|---|
| `ingest` | Путь к CSV/XLSX | Чтение, нормализация заголовков, парсинг дат/чисел | `data/sales_fact.json` (metadata + records) | Нет обязательных бизнес-проверок, но файл должен читаться; абсолютный путь разрешён только на чтение |
| `baseline` | `sales_fact.json` | Фильтр по окну `--weeks`; опционально исключает промо (`Вид операции (промо)` непустое); агрегирует по выбранному уровню и месяцу | `data/baseline.json` | Метрика только `units`/`amount` (`metric_aliases`); окно недель валидируется |
| `season` | `baseline.json` | Группирует по месяцу `YYYY-MM`, считает коэффициент `avg(metric)/overall_avg` | `data/seasonal_indices.json` | Для пустого baseline возвращает пустые индексы; нулевой overall_avg даёт индекс 1.0 |
| `forecast` | `baseline.json` + `seasonal_indices.json` | Берёт 6-недельный базовый объём, делит на неделю, применяет сезонный индекс, формирует версию плана | `data/forecast_6w.json`, `data/versions/<version>.json` | Только горизонт `6w` реализован; версия получает `version_id`, `created_at`, `horizon`, `level`, `status=draft` |
| `disaggregate` | `forecast_6w.json` | Делит 6 недель на 3 двухнедельных интервала; `proportional` масштабирует или даёт uniform при нуле; `uniform` делит поровну | `data/plan_3w.json` | Проверяет `from=6w`, `to=3w`; контролирует расхождение суммы; предупреждает о больших корректировках |
| `validate` | `sales_fact.json`, опционально `baseline/forecast/plan` | Проверяет дубли, разрывы > 7 дней, отрицательные значения, иерархические/суммовые расхождения | `data/validation_report.json` + таблица в stdout | Дубли: `(Клиент, Номенклатура, Адрес доставки, Дата)`; разрывы считаются только для рядов с объёмом > 0 |
| `export` | `data/versions/<version>.json` | Формирует XLSX из версии | `data/exports/<version>.xlsx` | Версия должна существовать; формат по умолчанию `xlsx` |

### 3.2. Версии и статусы

| Объект | Поля | Где хранится |
|---|---|---|
| Версия плана | `version_id`, `created_at` (ISO 8601), `horizon`, `level`, `status`, `config`, `rows` | `data/versions/<id>.json` |
| Статус по умолчанию | `draft` | `configs/horizons.yaml -> version.default_status` |
| Разрешённые статусы | `draft`, `approved` | `configs/horizons.yaml -> version.statuses` |

## 4. ML-контур данных

```mermaid
flowchart TD
    A["Источник: CSV/XLSX/Parquet"] --> B["run_ingest / read_ml_fact<br/>normalize + parse dates/numbers"]
    B --> C["cleaned_fact.parquet<br/>excluded_rows.parquet<br/>ingest_log.json"]
    C --> D["prepare_panel()<br/>сущность×день, zero-fill, attrs"]
    D --> E["build_features()<br/>лаги/rolling/календарь/иерархия/промо/post-hoc"]
    E --> F["features.parquet<br/>feature_schema.json<br/>feature_registry.json"]

    F --> G["train_run()<br/>rolling-origin folds + LightGBM + tuning"]
    G --> H["models/<run_id>/model.txt<br/>metadata.json, folds.json, params.json,<br/>feature_registry.json, features.parquet,<br/>fold_predictions.parquet"]
    H --> I["register_run(status=trained)"]

    H --> J["ml-ets / ml-evaluate / ml-audit"]
    J --> K["evaluations/*.json<br/>audits/*_leakage.json"]

    H --> L["predict_run()"]
    K -. критический FAIL блокирует .-> L
    L --> M["forecast_6w.parquet<br/>summary_6w.json<br/>reconciliation_check.json"]
    M --> N["register_run(status=completed)<br/>manifest, latest pointers"]

    N --> O["ml-export"]
    O --> P["exports/ml_<run_id>.xlsx"]
    N --> Q["report/dashboard"]
    Q --> R["reports/<run_id>.html|md<br/>reports/dashboard.html"]
```

### 4.1. Подготовка факта для ML

| Шаг | Вход | Что происходит | Выход |
|---|---|---|---|
| Чтение | `--input` или `data.input` из `configs/model.yaml` | `read_ml_fact()` читает CSV/XLSX/Parquet, нормализует колонки, парсит дату и target | DataFrame в памяти |
| Разбор дат/target | колонки даты и метрики | Дата приводится через `datetime_series`; target (`units/kg/amount`) приводится через `numeric_series`, `NaN -> 0` | валидированный факт |
| Фильтр среза | `as_of` | Оставляются строки `Дата <= as_of`; если `as_of` не задан, берётся из конфига или авто-логика вызывающего кода | факт на срез |
| Исключения ingest | строки факта | Сервисные строки, тестовые шаблоны, дубли по ключу+дате, пустые/некорректные строки по правилам ingest | `cleaned_fact.parquet`, `excluded_rows.parquet`, `ingest_log.json` |

Примечание: `ml-features` и `ml-train` строят признаки из очищенного/нормализованного факта через общий ML-путь. `ml-train` регистрирует запуск после сохранения артефактов.

### 4.2. Построение панели и признаков

```mermaid
flowchart LR
    A["Очищенный факт"] --> B["Фильтр: Дата <= as_of"]
    B --> C["Агрегация по grain<br/>Клиент×Номенклатура×Адрес доставки×Дата"]
    C --> D["Плотная панель<br/>все дни от min_date до as_of<br/>для каждой сущности"]
    D --> E["Заполнение пропусков<br/>target=0, promo=0,<br/>категориальные attrs=ffill/bfill"]
    E --> F["Признаки"]
    F --> F0["ID сущностей: features.entity_ids<br/>Клиент/Номенклатура как категории"]
    F --> F1["Лаги target: 7,14,21,28,35,42 (P3: 1..12 недель)"]
    F --> F2["Rolling по прошлым значениям:<br/>mean/median/std на 7,14,28,56 (P3: 4..26)"]
    F --> F3["Календарь: день недели, месяц,<br/>неделя года, выходной, праздник РФ"]
    F --> F4["Иерархия: group/category/brand means<br/>по прошлым дням"]
    F --> F5["Промо: бинарный признак"]
    F --> F6["Post-hoc: shelf_life/return/shortfall/unit_price<br/>только с audit-предупреждением"]
    F --> F7["P3 spike (опционально):<br/>key_max/key_q90/key_nz_count по прошлым неделям"]
```

| Группа признаков | Пример/правило | Защита от утечки |
|---|---|---|
| Идентификаторы | `Клиент`, `Номенклатура`, `Адрес доставки`, `Дата`, `y` | `y` — фактический target, не используется как вход модели |
| ID сущностей для модели | `features.entity_ids`, например `Клиент` и `Номенклатура` (P3) | Известны до прогноза; передаются как категориальные, без target encoding |
| Лаги | `lag_7 ... lag_42`; в P3 — недельные лаги `1..12` | Берутся только из прошлых периодов (`shift`) |
| Rolling | mean/median/std на окнах 7/14/28/56; в P3 — на 4/8/12/26 недель | Считаются по прошлым строкам группы, без текущего дня |
| P3 spike (выключен) | `key_max`, `key_q90`, `key_nz_count` по прошлым неделям | `shift(1)`; на текущих данных устойчивого выигрыша не дали |
| Календарь | день недели, день месяца, месяц, неделя, выходной, праздник РФ | Известен на момент прогноза |
| Иерархические средние | средние по категории/группе/бренду и т.п. | Агрегаты строятся по прошлым данным, не по будущему |
| Промо | бинарный признак наличия промо | Промо-строки в ML сохраняются (в отличие от baseline) |
| Post-hoc | срок годности, возврат, недогруз, цена | Доступны после отгрузки; аудит помечает как риск/warning или блокирует по правилам |
| Глобальные агрегаты | не используются | Явно запрещено `no_global_aggregates: true` |

### 4.3. Обучение и валидация

| Параметр | Значение по умолчанию | Смысл |
|---|---:|---|
| `scheme` | `rolling_origin` | expanding train + фиксированное тестовое окно |
| `min_train_weeks` | 52 | минимум истории для обучения |
| `test_window_weeks` | 1 | длина теста одного фолда |
| `n_folds` | 4 | число backtest-фолдов |
| `step_weeks` | 1 | сдвиг между фолдами |
| `embargo_days` | 7 | запрет на «подглядывание» рядом с границей train/test |
| `censoring_days` | 7 | последние 7 дней перед срезом не используются как обучающий target |
| `model.candidate` | `lightgbm` | основной кандидат |
| `data.frequency` | `D`; в P3 — `W` | шаг панели: день или неделя |
| `model.params.objective` | L2 по умолчанию; в P3 — `regression_l1` | L1 устойчивее к редким крупным всплескам |
| `features.entity_ids` | `[]` в дневной модели; в P3 — `["Клиент", "Номенклатура"]` | ID как категориальные признаки |
| `features.spike.enabled` | `false` | экспериментальные spike-признаки P3 |
| `seed` | 42 | воспроизводимость |
| `metric` | `units` | целевая колонка по умолчанию |

```mermaid
flowchart LR
    A["Панель признаков до as_of"] --> B["Отсечь цензурированные последние 7 дней из target-обучения"]
    B --> C["Сформировать 4 rolling-origin фолда"]
    C --> D["Для каждого фолда:<br/>train до cutoff, embargo, test 1 неделя"]
    D --> E["Обучить LightGBM<br/>(опционально малый grid tuning)"]
    E --> F["Предсказания по фолдам<br/>fold_predictions.parquet"]
    F --> G["Метрики WAPE/MASE/MAE/RMSE/coverage"]
    G --> H["Сохранить модель и metadata"]
```

### 4.4. Аудит утечек

| Проверка | Что ловит | Результат |
|---|---|---|
| `point-in-time` | признаки, использующие будущие данные/неверную доступность | warning/critical по правилам |
| `group-overlap` | пересечение `(сущность, дата)` между train и test, нарушение embargo | critical |
| `post-hoc` | признаки, известные только после отгрузки | warning; для приёмки может требоваться подтверждение |
| `near-duplicate` | подозрительно одинаковые записи/утечки через дубли | warning/critical по реализации |
| `target` | target или запрещённые поля в признаках | critical |

Эффект: критический аудит завершает `ml-audit` с кодом `1`; в полном flow критический аудит блокирует downstream (прогноз/приёмку).

### 4.5. Прогноз, согласование, экспорт

| Шаг | Вход | Что происходит | Выход |
|---|---|---|---|
| `ml-predict` | модель, metadata, очищенный факт, `as_of`, `horizon`, `level` | Строит будущую панель/признаки от среза, рекурсивно прогнозирует 6 недель (по дням), считает интервалы 80% | `data/forecasts/<run_id>/forecast_6w.parquet`, `summary_6w.json`, `forecast_6w_metadata.json` |
| Reconciliation | прогноз по иерархии | Сверяет согласование уровней (top-down proportional), считает max deviation | `reconciliation_check.json` |
| Регистрация | артефакты запуска | Записывает запуск в `registry.sqlite`, manifest, latest pointers | `data/registry.sqlite`, `data/manifests/<run_id>.json`, `data/models/latest.json`, `data/forecasts/latest.json` |
| `ml-export` | модель+оценка+прогноз+конфиг | Собирает Excel с листами прогноза, метрик, фолдов, аудита, ограничений | `data/exports/ml_<run_id>.xlsx` |
| Report/dashboard | registry + артефакты | Формирует Markdown/HTML и dashboard context | `data/reports/<run_id>.md/.html`, `data/reports/dashboard.html` |

### 4.6. Иерархический P3

Экспериментальный режим включается только через
`configs/model_hierarchical.yaml`:

- `data.frequency: W` — панель `Клиент × Номенклатура`, адрес заменяется на
  `Все`;
- `features.entity_ids: ["Клиент", "Номенклатура"]` — ID как категориальные
  признаки;
- `model.params.objective: regression_l1`, tuning отключён;
- недельный прогноз на 6 шагов развёртывается по дням и адресам, сохраняя
  недельный итог;
- `features.spike.enabled: false` — экспериментальные spike-признаки не дали
  устойчивого выигрыша.

Контрольный run `bc29a81e2205`: недельный WAPE `0.456`, недельный
агрегированный WAPE `0.335`, дневной агрегированный WAPE `0.393`, смещение
`-17.9%`; приёмка `FAIL`, потому что порог `0.35` на уровне
`клиент × SKU × неделя` не достигнут. P3 не заменяет дневную модель по
умолчанию и работает только при `forecast.promo_scenario: none`.

## 5. Артефакты и жизненный цикл

### 5.1. Основные файлы

| Путь | Содержимое | Кто пишет |
|---|---|---|
| `data/sales_fact.json` | нормализованный факт базового контура | `planner.py ingest` / `run_ingest` |
| `data/baseline.json` | базовая линия | `run_baseline` |
| `data/seasonal_indices.json` | сезонные коэффициенты | `run_season` |
| `data/forecast_6w.json` | последний прогноз 6 недель | `run_forecast` |
| `data/plan_3w.json` | дезагрегация 3 недель | `run_disaggregate` |
| `data/validation_report.json` | отчёт проверок качества | `run_validate` |
| `data/versions/*.json` | версии плана | `run_forecast` / storage |
| `data/cleaned_fact.parquet` | очищенный факт для ML | ML ingest |
| `data/excluded_rows.parquet` | исключённые строки и причины | ML ingest |
| `data/ingest_log.json` | лог ingest/фильтрации | ML ingest |
| `data/features/features.parquet` | матрица признаков | ML features |
| `data/features/feature_schema.json` | схема признаков | ML features |
| `data/features/feature_registry.json` | реестр признаков/доступности | ML features |
| `data/models/<run_id>/*` | модель, метаданные, фолды, важность, registry признаков | ML train |
| `data/audits/<run_id>_leakage.json` | аудит утечек | ML audit |
| `data/evaluations/<run_id>.json` | оценка LightGBM | ML evaluate |
| `data/evaluations/<run_id>_ets.json` | ETS-бенчмарк | ML ETS |
| `data/forecasts/<run_id>/forecast_6w.parquet` | финальный прогноз | ML predict |
| `data/forecasts/<run_id>/reconciliation_check.json` | проверка согласования | ML predict/reconcile |
| `data/registry.sqlite` | реестр запусков/артефактов/метрик/решений | registry |
| `data/manifests/<run_id>.json` | манифест запуска и хеши | registry/report flow |
| `data/reports/dashboard.html` | автономный HTML-дашборд | report/dashboard export |

### 5.2. Статусы ML-запуска

```mermaid
stateDiagram-v2
    [*] --> trained: ml-train сохранил артефакты\nи register_run(status=trained)
    trained --> trained: ml-ets/ml-evaluate/ml-audit\nобновляют артефакты/метрики
    trained --> completed: ml-predict сохранил прогноз\nи register_run(status=completed)
    trained --> blocked: критический audit/приёмка\n(в flow/процессе приёмки)
    completed --> completed: ml-export/report/dashboard\nчитают артефакты без смены статуса
```

### 5.3. Что считается «источником истины» на каждом шаге

| Вопрос | Источник истины |
|---|---|
| Какие колонки и алиасы допустимы | `configs/horizons.yaml` |
| Какие параметры ML, горизонт, фолды, метрики, пути | `configs/model.yaml`; P3 — `configs/model_hierarchical.yaml` |
| Какой входной файл использовался | metadata артефакта (`ingest_log.json`, `metadata.json`, manifest) |
| Какой запуск актуален | `data/models/latest.json`, `data/forecasts/latest.json`, `data/registry.sqlite` |
| Можно ли доверять прогнозу | `audit`, `evaluation`, `reconciliation_check`, `acceptance`/limitations в отчёте |
| Можно ли использовать sampled-прогноз | нет: sampled помечается `[ИЛЛЮСТРАТИВНО]` и не является управленческим планом |

## 6. Контроль качества данных

```mermaid
flowchart TD
    A["Сырые данные"] --> B["Техническая проверка<br/>формат, кодировка, заголовки, типы"]
    B --> C["Бизнес-проверка<br/>дубли, разрывы, отрицательные, иерархия, суммы"]
    C --> D["ML-проверка<br/>point-in-time, overlap, post-hoc, target leakage"]
    D --> E{"Критично?"}
    E -- "Да" --> F["Ошибка/блокировка downstream"]
    E -- "Нет" --> G["Артефакты + предупреждения + статус"]
```

| Уровень | Примеры | Поведение |
|---|---|---|
| Технический | не найден файл, битый JSON/YAML, неизвестная метрика, отсутствуют колонки | исключение `ValueError`/понятная ошибка CLI/GUI |
| Качество факта | дубли, разрывы > 7 дней, отрицательные значения | отчёт валидации, предупреждения |
| Согласованность | суммы baseline/forecast/plan, иерархия | предупреждение/статус FAIL в отчёте |
| ML-безопасность | утечки, пересечение train/test, post-hoc | критический FAIL блокирует доверие/flow; warning требует явного учёта |
| Дашборд/отчёт | отсутствует прогноз/метрики/манифест | UI показывает `[НЕ ПРОВЕРЕНО]`/причину, а не выдумывает данные |

## 7. Практический след данных (пример)

```mermaid
sequenceDiagram
    participant U as Пользователь
    participant CLI as planner.py / workflow.py
    participant FS as data/*
    participant REG as registry.sqlite

    U->>CLI: ingest/baseline/season/forecast/validate/export
    CLI->>FS: sales_fact.json, baseline.json, seasonal_indices.json, forecast_6w.json, versions/v*.json
    CLI->>FS: validation_report.json, exports/<version>.xlsx

    U->>CLI: ml-train --as-of 2023-12-04
    CLI->>FS: features + models/<run_id>/*
    CLI->>REG: run status=trained

    U->>CLI: ml-audit/ml-evaluate/ml-ets
    CLI->>FS: audits/*, evaluations/*

    U->>CLI: ml-predict --as-of 2023-12-04 --horizon 6w
    CLI->>FS: forecasts/<run_id>/forecast_6w.parquet + summary + reconciliation
    CLI->>REG: run status=completed, manifest/latest

    U->>CLI: ml-export / dashboard / report
    CLI->>FS: exports/ml_<run_id>.xlsx, reports/dashboard.html
```

Этот поток гарантирует, что каждый следующий шаг опирается на сохранённые локальные артефакты, а не на скрытое состояние процесса.
