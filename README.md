# Планировщик продаж

Локальное приложение для подготовки базовой линии продаж, статистического
прогноза на 6 недель и дезагрегированного плана на 3 недели. Работает через
командную строку и графический интерфейс, не использует сеть, платные API
и телеметрию. ML-контур (LightGBM) читает Parquet, строит point-in-time
признаки, rolling-origin валидацию, аудит утечек и прогноз на 6 недель.
Экспериментальный P3-контур строит недельную панель `Клиент × Номенклатура`
и развёртывает её по дням и адресам доставки.

Входной факт — CSV (UTF-8, UTF-8 BOM, Windows-1251; разделители `,`, `;`,
табуляция, `|`) или XLSX с выбором листа через `--sheet`. Все расчётные
константы и пороги находятся в `configs/horizons.yaml`, а не в коде.

Подробное руководство: [USER_GUIDE.md](USER_GUIDE.md).
Установка и сборка под Windows: [WINDOWS_GUIDE.md](WINDOWS_GUIDE.md).

## Содержание

- [Что делает приложение](#что-делает-приложение)
- [Архитектура](#архитектура)
- [Быстрый старт из исходников](#быстрый-старт-из-исходников)
- [Дашборды и отчёты](#дашборды-и-отчёты)
- [Входные данные](#входные-данные)
- [Основные команды](#основные-команды)
- [Результаты и конфигурация](#результаты-и-конфигурация)
- [Тесты](#тесты)
- [Сборка под Windows](#сборка-под-windows)
- [Ограничения и допущения](#ограничения-и-допущения)

## Что делает приложение

| Этап | Команда | Результат |
|---|---|---|
| Чтение факта | `ingest` | нормализованный `data/sales_fact.json` |
| Базовая линия | `baseline` | агрегация до дня по клиенту, SKU и адресу доставки |
| Сезонность | `season` | недельные индексы по истории |
| Прогноз | `forecast` | версия плана `6w` или `3w` |
| Дезагрегация | `disaggregate` | разбиение `6w` на два интервала по `3w` |
| Проверка качества | `validate` | таблица проверок и `validation_report.json` |
| ML-признаки | `ml-features` | Parquet point-in-time признаков и реестр |
| ML-обучение | `ml-train` | LightGBM-модель, fold-прогнозы, метаданные и запись реестра `trained` |
| ML P3 (эксперимент) | `ml-train --config configs/model_hierarchical.yaml` | недельная панель `Клиент × Номенклатура`, затем развёртка по дням и адресам |
| ML-ETS | `ml-ets` | полный ETS-бенчмарк на фолдах, `data/evaluations/<run_id>_ets.json` |
| ML-оценка | `ml-evaluate` | WAPE/MASE/MAE/RMSE, bootstrap, `segment_metrics.json` и `metric_choice.md` |
| Месячный KPI | `ml-monthly-backtest` | `портфель × месяц`, mean-of-fold и pooled WAPE < 5%, отчёт `monthly_aggregate_monthly.json` |
| ML-выбор метрики | `ml-metric-choice` | сравнение WAPE запусков `units` и `kg` по одному grain |
| ML-прогноз | `ml-predict` | `data/forecasts/<run_id>/forecast_6w.parquet` и запись реестра `completed` |
| ML-аудит | `ml-audit` | отчёт об утечках и post-hoc признаках |
| ML-экспорт | `ml-export` | XLSX с обучением, прогнозом и листом `Прогноз fact` |
| ML-дашборд | `dashboard` | выбор `run_id`, HTML и открытие в браузере |
| Prefect flow | `python -m src.flow` | локальный `ml_demo`: полный ML-цикл, реестр, отчёт и dashboard |
| Экспорт | `export` | XLSX выбранной версии плана |
| GUI | `gui` | окно с теми же операциями |
| Tkinter-дашборд | кнопка `Дашборд` | светлая тема, 7 вкладок, обзор с графиками и разбором причин высокого WAPE при открытии, переключение `run_id` списком `Запуск`, поиск/сортировка и Canvas-графики |
| Streamlit | `streamlit run src/dashboard.py` | локальная интерактивная панель с выбором `run_id` в сайдбаре |
| Автономный HTML | `python3 -m src.report --static-dashboard` | `data/reports/dashboard.html` с inline Plotly, без сети |

Реализованы только горизонты `3w` и `6w`. Горизонты `15w`, `18m`, `5y`
объявлены в конфиге для будущего расширения, но не поддерживаются.

## Архитектура

Приложение построено как тонкий CLI/GUI поверх общих оркестраторов и доменных
модулей. Расчёты не дублируются между интерфейсами: `planner.py` и `gui.py`
вызывают функции `workflow.py`, а те — модули `ml/` и `src/`. Все записи идут
через `storage.py`; изменяемые данные находятся в `data/` (из исходников)
или в `%LOCALAPPDATA%\SalesPlanner\data` (в Windows-сборке).

```mermaid
flowchart LR
    U["Пользователь"] --> CLI["planner.py / CLI"]
    U --> GUI["gui.py / Tkinter"]
    U --> WEB["src/dashboard.py / Streamlit"]
    CLI --> WF["workflow.py"]
    GUI --> WF
    WF --> CLASSIC["baseline.py · seasonality.py · disaggregate.py · validators.py"]
    WF --> ML["ml/ и src/: features · train · evaluate · predict · audit · reconcile"]
    WF --> REPORT["src/report.py"]
    CLASSIC --> ST["storage.py"]
    ML --> ST
    REPORT --> REG[("data/registry.sqlite")]
    REPORT --> ART[("data/reports, data/models, data/forecasts, data/audits")]
    ST --> DATA[("data/ и %LOCALAPPDATA%/SalesPlanner/data")]
    REG --> DASH["Общий контекст дашборда"]
    ART --> DASH
    DASH --> GUI
    DASH --> WEB
    DASH --> HTML["data/reports/dashboard.html"]
```

Поток вызова не зависит от интерфейса:

```mermaid
sequenceDiagram
    autonumber
    actor U as Пользователь
    participant I as CLI / GUI / Streamlit
    participant W as workflow.py
    participant D as Доменный модуль
    participant S as storage.py
    participant A as data/ и registry.sqlite
    U->>I: команда или кнопка
    I->>W: параметры и контекст
    W->>D: расчёт без побочных эффектов
    D-->>W: Result
    W->>S: атомарная запись
    S->>A: JSON / Parquet / SQLite
    W-->>I: Result и путь артефакта
    I-->>U: таблица, лог, отчёт или дашборд
```

Ключевые принципы:

- `planner.py` отвечает только за `argparse`, dispatch, печать и коды возврата.
- `gui.py` — тонкий Tkinter-слой; единственный класс проекта — `gui.App`,
  потому что Tkinter требует окна и `mainloop`.
- `workflow.py` задаёт последовательности команд и контракт `Result`.
- `ml/` и `src/` выполняют расчёты; клинические/бизнес-параметры читаются из
  `configs/horizons.yaml` и `configs/model.yaml`, а не хардкодятся.
- `src/report.py` собирает единый контекст для Markdown/HTML/Streamlit/Tkinter,
  чтобы все представления показывали одинаковые цифры.
- `src/dashboard_view.py` хранит чистые хелперы представления: статусы, фильтры,
  сортировку, подписи запусков (`run_option_label`), полосы покрытия/важности и
  реестровые метрики.
- Runtime не обращается к сети, Prefect Cloud и телеметрии.

## Быстрый старт из исходников

Требования: Python 3.10+, зависимости из `requirements.txt`: `pandas`,
`openpyxl`, `pyarrow`, `PyYAML`, `holidays`, `lightgbm`, `statsmodels`,
`prefect`, `jinja2`, `plotly`, `streamlit`, `pytest` (только для тестов). Для GUI нужен `tkinter` (входит в Python
с python.org; в некоторых Linux-дистрибутивах ставится отдельным пакетом).
Runtime не использует сеть, платные API и телеметрию.

```bash
cd /mnt/c/sales_planner
python3 -m pip install -r requirements.txt
```

Полный цикл на синтетической фикстуре:

```bash
python3 planner.py ingest --input tests/fixtures/sales_fact.csv
python3 planner.py baseline --weeks 52 --exclude-promo
python3 planner.py season --method ratio --period weekly
python3 planner.py forecast --horizon 6w --level sku,client
python3 planner.py disaggregate --from 6w --to 3w --method proportional
python3 planner.py validate --check hierarchy,sums
python3 planner.py export --format xlsx --version v1
```

ML-цикл (нужен файл с историей не менее 52 недель после прогрева лагов):

```bash
python3 planner.py ml-features --input data/cleaned_fact.parquet --as-of 2026-06-01
python3 planner.py ml-train --config configs/model.yaml --seed 42 --as-of 2026-06-01
python3 planner.py ml-ets --run-id <run_id>
python3 planner.py ml-audit
python3 planner.py ml-evaluate --segments client,category,region
python3 planner.py ml-predict --horizon 6w --level sku,client,delivery_point --as-of 2026-06-01
python3 planner.py ml-export --horizon 6w
```

Экспериментальный P3-контур запускается тем же CLI с отдельным конфигом:

```bash
python3 planner.py ml-train --config configs/model_hierarchical.yaml --seed 42 --as-of 2023-11-21
python3 planner.py ml-predict --run-id <run_id> --horizon 6w \
  --level sku,client,delivery_point --config configs/model_hierarchical.yaml --as-of 2023-11-21
python3 planner.py ml-evaluate --run-id <run_id> --segments client,category,region \
  --config configs/model_hierarchical.yaml
```

P3 использует `features.entity_ids: ["Клиент", "Номенклатура"]`,
`regression_l1` и недельные лаги. На контрольном прогоне `bc29a81e2205`
недельный WAPE — `0.456`, недельный агрегированный WAPE — `0.335`,
дневной агрегированный WAPE — `0.393`; приёмка `FAIL`, потому что порог
`0.35` на уровне `клиент × SKU × неделя` не достигнут. P3 не заменяет
дневную модель по умолчанию. Подробности — в
[USER_GUIDE.md](USER_GUIDE.md#167-иерархический-недельный-прогноз-p3).

Prefect-flow объединяет ML-цикл, аудит утечек, согласование, отчёт и dashboard:

```bash
python3 -m src.flow --src data/cleaned_fact.parquet --as-of auto
# опционально: локальный cron/deployment
python3 -m src.flow --src data/cleaned_fact.parquet --cron "0 6 * * *"
```

Flow работает локально (SQLite в `data/prefect/`, без Prefect Cloud и
телеметрии). Кэш стадий — `data/flow_cache/`, отчёты — `data/reports/`
(JSON, Markdown и self-contained HTML с inline Plotly), dashboard —
`data/dashboard.json` и `data/dashboard.md`. При `FAIL` аудита forecast
не создаётся.

Реестр запусков — `data/registry.sqlite` (таблицы `runs`, `artifacts`,
`metrics`, `decisions`), манифест — `data/manifests/<run_id>.json` с SHA-256
входа, очищенного факта, конфига, кода и окружения (`pip freeze`).
`data/models/latest.json` и `data/forecasts/latest.json` обновляются атомарно
вместе с указателем на манифест. Отсутствие манифеста делает приёмку `FAIL`;
обученная модель без прогноза остаётся `PENDING`.

```mermaid
stateDiagram-v2
    [*] --> RUNNING: команда или flow
    RUNNING --> FAILED: ошибка данных или аудита
    RUNNING --> PENDING: модель обучена, прогноза ещё нет
    PENDING --> PASS: прогноз, оценка и манифест готовы
    RUNNING --> PASS: полный цикл без промежуточной остановки
    FAILED --> [*]
    PASS --> [*]
```

Приёмка — это проверка артефактов, а не повторный расчёт:

```mermaid
flowchart TD
    A["Запуск в registry.sqlite"] --> B{"Манифест существует?"}
    B -- нет --> F["FAIL: отсутствует манифест"]
    B -- да --> C{"Есть модель и прогноз?"}
    C -- нет --> P["PENDING: цикл не завершён"]
    C -- да --> D{"Критический аудит PASS?"}
    D -- нет --> F
    D -- да --> E{"Метрики в допусках acceptance?"}
    E -- нет --> F
    E -- да --> G["PASS: отчёт и дашборд доступны"]
```

Отчёт можно пересобрать без повторного обучения и прогноза:

```bash
python3 -m src.report --run-id <run_id>
# по умолчанию берётся latest_model, запись в data/reports/
```

Отчёт, Streamlit-панель, автономный HTML и нативный Tkinter-дашборд описаны
в разделе [Дашборды и отчёты](#дашборды-и-отчёты). Отчёт можно пересобрать без
повторного обучения:

```mermaid
flowchart LR
    R[("registry.sqlite")] --> C["build_dashboard_context"]
    F[("forecasts + evaluations + audits + manifests")] --> C
    C --> MD["Markdown-отчёт"]
    C --> HTML["HTML-отчёт"]
    C --> TK["Tkinter-дашборд"]
    C --> ST["Streamlit"]
    C --> SJ["dashboard.json / dashboard.md"]
```

Порядок обязателен: каждая следующая команда читает результат предыдущей.
Ни один этап не пересчитывает данные «на лету»: он читает последний
зафиксированный артефакт.

```mermaid
flowchart TB
    A["CSV / XLSX"] --> B["ingest"]
    B --> C["data/sales_fact.json"]
    C --> D["baseline"]
    D --> E["data/baseline.json"]
    E --> F["season"]
    F --> G["data/seasonal_indices.json"]
    G --> H["forecast"]
    H --> I["data/forecast_6w.json + data/versions/vN.json"]
    I --> J["disaggregate"]
    J --> K["data/plan_3w.json"]
    K --> L["validate"]
    L --> M["data/validation_report.json"]
    M --> N["export"]
    N --> O["data/exports/vN.xlsx"]
```

```text
входной CSV/XLSX → data/sales_fact.json
   → data/baseline.json
   → data/seasonal_indices.json
   → data/forecast_6w.json + data/versions/vN.json
   → data/plan_3w.json
   → data/validation_report.json
   → data/exports/vN.xlsx

CSV/XLSX/Parquet
   → data/features/features.parquet
   → data/models/<run_id>/model.txt
   → data/audits/<run_id>_leakage.json
   → data/evaluations/<run_id>.json
   → data/forecasts/<run_id>/forecast_6w.parquet
```

ML-цикл с гейтами качества:

```mermaid
flowchart LR
    A["CSV / XLSX / Parquet"] --> B["ml-features"]
    B --> C["features.parquet + feature registry"]
    C --> D["ml-train"]
    D --> E["model + metadata + fold predictions"]
    E --> ETS["ml-ets: полный ETS-бенчмарк на фолдах"]
    ETS --> L
    E --> F["ml-audit: point-in-time, overlap, post-hoc"]
    E --> G["ml-evaluate: WAPE, MASE, bootstrap, segments"]
    F --> H{"Критический аудит?"}
    G --> H
    H -->|FAIL| X["Прогноз не создаётся — причина в отчёте"]
    H -->|PASS| I["ml-predict"]
    I --> J["forecast_6w.parquet"]
    J --> K["ml-export"]
    J --> L["registry + manifest"]
    L --> M["report + dashboard"]
```

Тот же цикл доступен в GUI:

```bash
python3 planner.py gui
```

Кнопка «Полный цикл» выполняет все этапы; отдельные кнопки запускают команды
по одной. Блок `ML` содержит восемь кнопок с понятными русскими подписями:
`1. Подготовить данные`, `2. Обучить модель`, `3. Сравнить с ETS`,
`4. Проверить качество`, `5. KPI портфель×месяц`, `6. Сделать прогноз`,
`7. Проверить утечки`, `8. Выгрузить в Excel`. Кнопки работают в фоне,
показывают процент и этап и пишут результат в общий лог. KPI портфель×месяц
считается по факту и не требует `run_id`. В среде без графического
дисплея выводится понятная ошибка и код `1`.

## Дашборды и отчёты

Один и тот же снимок ML-запуска доступен в пяти режимах. Все режимы работают
локально и только читают `data/registry.sqlite` и артефакты `data/`.

| Режим | Запуск | Что показывает | Запись |
|---|---|---|---|
| Tkinter-дашборд | кнопка `Дашборд` в GUI | светлая тема, 7 вкладок, обзор с графиками и разбором причин высокого WAPE, переключение `run_id`, поиск/сортировка, Canvas-графики | только по кнопке `Сгенерировать HTML` |
| Streamlit | `streamlit run src/dashboard.py` | интерактивные страницы, фильтры и выбор `run_id` | нет |
| Автономный HTML | `python3 -m src.report --static-dashboard` | self-contained снимок с inline Plotly, без сети | `data/reports/dashboard.html` |
| CLI-дашборд | `python3 planner.py dashboard [--open]` | авто-выбор зарегистрированного `run_id` | `data/reports/dashboard.html` |
| Markdown/HTML отчёт запуска | `python3 -m src.report --run-id <run_id>` | паспорт запуска, метрики, прогноз, аудит | `data/reports/<run_id>.md/.html` |

Tkinter-дашборд собирает данные без `jinja2`; пакет нужен только для
`Сгенерировать HTML` и Markdown/HTML-отчёта.

### Общий поток данных дашборда

```mermaid
flowchart LR
    R[("data/registry.sqlite<br/>runs · artifacts · metrics · decisions")] --> C["build_dashboard_context"]
    F[("data/forecasts/RUN_ID/forecast_6w.parquet")] --> C
    E[("data/evaluations и data/audits")] --> C
    M[("data/manifests/RUN_ID.json")] --> C
    I[("data/ingest/RUN_ID.json")] --> C
    C --> T["Tkinter: dashboard_sections → ttk.Treeview + Canvas"]
    C --> S["Streamlit: src/dashboard.py"]
    C --> J["Jinja2: dashboard.html.j2"]
    V["dashboard_view: статусы/фильтры/полосы"] --> T
    V --> S
    V --> J
    J --> H["data/reports/dashboard.html"]
```

`build_dashboard_context` — публичная функция `src/report.py`. Она выбирает
явный `run_id` или latest-запуск реестра (latest-модель — только при пустом
реестре), читает артефакты, считает метрики,
сегменты, важность признаков, покрытие интервалов, пост-хок детали, согласование
иерархии и качество данных, а также отдаёт манифест, ограничения, открытые
вопросы и реестровые метрики. Там же `dashboard_view.wape_cause_rows` строит
блок «Почему WAPE высокий» по нулевым фактам, смещению, разбросу фолдов и
проблемным сегментам. Tkinter, Streamlit и HTML не пересчитывают эти
значения независимо.

### Tkinter-дашборд

Кнопка `Дашборд` находится в блоке `ML` главного окна. Открывается отдельное
немодальное окно `ML-дашборд` в светлой теме; повторное нажатие поднимает уже
открытое окно и обновляет данные, а не создаёт второе. Сразу при открытии
выбирается вкладка `Обзор`: вверху — KPI-карточки (статус, WAPE, MASE, число
точек прогноза), затем — блок «Почему WAPE высокий» с диагностикой по нулям,
смещению, фолдам и сегментам, ниже — графики прогноза по датам, недельных
итогов с ETS и WAPE по фолдам. Выводы строятся по артефактам бэктеста и
диагностики; рекомендации по смещению не используют данные после среза.
Графики рисуются на `tk.Canvas`, без Plotly и браузера.

```mermaid
flowchart TB
    G["Главное окно GUI"] --> B["Кнопка Дашборд"]
    B --> W["Toplevel: ML-дашборд"]
    W --> KI["KPI-карточки: статус · WAPE · MASE · точки прогноза"]
    W --> TB["Панель: Обновить · Сгенерировать HTML · Открыть HTML"]
    W --> N["ttk.Notebook"]
    N --> T0["Обзор: прогноз, ETS и WAPE по фолдам"]
    N --> T1["Реестр"]
    N --> T2["Метрики"]
    N --> T3["Прогноз"]
    N --> T4["Аудит"]
    N --> T5["Данные и качество"]
    N --> T6["Манифест"]
```

Вкладки повторяют автономный HTML:

| Вкладка | Разделы |
|---|---|
| `Обзор` | сводка запуска, прогноз по датам с линией и границами 80%, недельные итоги и ETS, WAPE по фолдам — открывается первой |
| `Реестр` | список запусков, паспорт выбранного запуска, проверки приёмки, причины FAIL/PENDING, ограничения и открытые вопросы |
| `Метрики` | средние WAPE/MASE/MAE/RMSE для LightGBM/ETS/naive, фолды, сегменты, топ важности признаков, покрытие интервалов с диаграммой и метрики реестра |
| `Прогноз` | сумма по датам с границами 80% и топ-10 клиентов; при отсутствии файла — явная причина |
| `Аудит` | проверки утечек, post-hoc признаки и ошибки, согласование иерархии с отклонениями, достаточность истории |
| `Данные и качество` | паспорт источника, исключённые строки, доля выборки, хеш исключённых строк |
| `Манифест` | путь и содержимое манифеста, паспортные SHA-256, окружение, артефакты реестра, решения человека |

Кнопки:

- `Обновить` — заново вызывает `workflow.load_dashboard`; `ML-run ID` имеет
  приоритет, пустое поле означает latest-запуск реестра (latest-модель — только
  при пустом реестре). После обновления путь к ранее
  сгенерированному HTML сбрасывается, чтобы `Открыть HTML` не показал старый
  запуск.
- `Сгенерировать HTML` — вызывает `workflow.export_dashboard` и пишет
  `data/reports/dashboard.html`.
- `Открыть HTML` — при необходимости сначала генерирует файл, затем открывает
  его браузером по умолчанию через стандартный `webbrowser`. Сетевой сервер не
  запускается.

Таблицы используют `ttk.Treeview` с вертикальной и горизонтальной прокруткой.
Каждая таблица имеет поле поиска и сортировку по клику на заголовок. На
`tk.Canvas` рисуются прогноз, недельное сравнение с ETS, WAPE по фолдам,
покрытие интервалов и важность признаков — без новых зависимостей. Если данных
нет, показывается `Нет данных`, а причина (например, отсутствующий прогноз)
выводится отдельной строкой. Ошибки загрузки показываются диалогом
`Ошибка дашборда` и не закрывают главное окно.

Поток кнопок дашборда:

```mermaid
sequenceDiagram
    autonumber
    actor U as Пользователь
    participant G as gui.App
    participant W as workflow.py
    participant R as src/report.py
    participant S as data/reports
    U->>G: Дашборд / Обновить
    G->>W: load_dashboard(run_id)
    W->>R: build_dashboard_context
    R-->>W: единый контекст
    W-->>G: sections + summary
    G-->>U: 7 вкладок ttk.Notebook, первая — обзор с графиками
    U->>G: Сгенерировать HTML
    G->>W: export_dashboard(run_id)
    W->>R: generate_static_dashboard
    R->>S: dashboard.html
    S-->>G: путь к файлу
    U->>G: Открыть HTML
    G->>S: webbrowser.open
```

### Streamlit-панель

```bash
streamlit run src/dashboard.py
```

Настройки `.streamlit/config.toml` отключают телеметрию
(`browser.gatherUsageStats=false`), включают headless-режим, адрес
`127.0.0.1` и тему в палитре проекта. Панель использует тот же
`build_dashboard_context`, что Tkinter и HTML. Страницы: реестр запусков,
метрики LightGBM/ETS с фолдами, сегментами, важностью признаков, покрытием и
реестровыми метриками, прогноз 6 недель с фильтрами
Клиент/Номенклатура/Адрес, аудит утечек с post-hoc-деталями и согласованием
иерархии, данные и качество с ограничениями и открытыми вопросами, манифест и
хеши.

### Автономный HTML

```bash
python3 -m src.report --static-dashboard
# по умолчанию latest-запуск реестра, запись в data/reports/dashboard.html
```

HTML не содержит внешних ссылок, CDN и сетевых запросов: стили и `plotly.js`
встроены в один файл. Для генерации нужен Plotly; в снимок входят пять
интерактивных графиков — факт и прогноз с интервалом, WAPE по фолдам, WAPE
по худшим сегментам, топ признаков и покрытие интервалов. Покрытие и
важность признаков дополнительно показываются CSS-полосами, а ограничения,
открытые вопросы, реестровые метрики и манифест входят в тот же снимок.
Его можно передать коллеге вместе с пояснением, что снимок отражает
состояние реестра на момент генерации.

```mermaid
flowchart LR
    A["Tkinter-дашборд"] --> C["Один контекст build_dashboard_context"]
    B["Streamlit"] --> C
    C --> H["Автономный HTML"]
    C --> M["Markdown/HTML отчёт"]
    H --> U["Передача коллеге"]
    M --> U
```

## Входные данные

- Для ML дополнительно поддерживается `.parquet`; CSV и XLSX используют тот же
  канонический контракт. Полные выгрузки и модели в git не коммитятся.
- Канонический контракт — 25 колонок, из них 24 обязательны для чтения.
  `Доля возврата` — необязательная справочная колонка. Порядок колонок не важен,
  дополнительные колонки расчётам не мешают.
- Для XLSX по умолчанию читается первый лист. `--sheet` принимает имя листа или
  номер, где `1` — первый лист. Для CSV параметр `--sheet` недопустим.
- Названия колонок нормализуются: удаляются BOM, невидимые символы, NBSP и
  лишние пробелы по краям. Поддерживаются алиасы выгрузок:
  `Отгружено, шт`, `Отгружено, кг`, `Сумма без НДС, RUR`, `Сумма с НДС, RUR`,
  `Остаточный срок годности, %`, `Недогруз, шт`.
- Числовые метрики: `units` — `Отгружено шт`, `amount` — `Сумма без НДС`.
  Пустые значения и `-` в метрике считаются нулём; допускаются пробелы тысяч,
  запятая как десятичный разделитель и знак `%`.
- Даты принимаются как `ГГГГ-ММ-ДД` или `ДД.ММ.ГГГГ`; некорректные даты
  приводят к ошибке данных.

Полная таблица колонок, правила форматов и типовые ошибки чтения описаны
в [USER_GUIDE.md](USER_GUIDE.md#3-входные-данные-контракт-и-форматы).

## Основные команды

| Команда | Ключевые флаги | Куда пишет |
|---|---|---|
| `ingest` | `--input`, `--sheet` | `data/sales_fact.json` |
| `baseline` | `--weeks`, `--exclude-promo`, `--metric` | `data/baseline.json` |
| `season` | `--method`, `--period` | `data/seasonal_indices.json` |
| `forecast` | `--horizon`, `--level`, `--version` | `data/forecast_<horizon>.json`, `data/versions/` |
| `disaggregate` | `--from`, `--to`, `--method` | `data/plan_3w.json` |
| `validate` | `--check`, `--metric` | `data/validation_report.json` |
| `ml-features` | `--input`, `--as-of`, `--metric` | `data/features/` |
| `ml-train` | `--config`, `--input`, `--as-of`, `--seed`, `--metric` | `data/models/<run_id>/` |
| `ml-ets` | `--run-id`, `--input`, `--config` | `data/evaluations/<run_id>_ets.json` |
| `ml-evaluate` | `--run-id`, `--segments`, `--config` | `data/evaluations/<run_id>.json`, `data/evaluations/segment_metrics.json`, `data/reports/metric_choice.md` |
| `ml-monthly-backtest` | `--config`, `--run-id`, `--threshold` | `data/evaluations/<run_id_or_monthly_aggregate>_monthly.json` |
| `ml-metric-choice` | `--run-id`, `--kg-run-id`, `--config` | `data/reports/metric_choice.md` |
| `ml-predict` | `--run-id`, `--horizon`, `--level`, `--input`, `--as-of`, `--config` | `data/forecasts/<run_id>/` |
| `ml-audit` | `--run-id`, `--check`, `--config` | `data/audits/<run_id>_leakage.json` |
| `ml-export` | `--run-id`, `--horizon`, `--output`, `--max-rows`, `--config` | `data/exports/ml_<run_id>.xlsx` |
| `export` | `--format xlsx`, `--version` | `data/exports/<version>.xlsx` |
| `gui` | — | те же файлы, что и CLI |

Примеры:

```bash
python3 planner.py ingest --input C:/data/sales.xlsx --sheet "Данные"
python3 planner.py baseline --weeks 52 --metric amount --exclude-promo
python3 planner.py forecast --horizon 6w --level sku,client --version promo_v1
python3 planner.py validate --check duplicates,continuity,hierarchy,sums
python3 planner.py export --format xlsx --version promo_v1
python3 planner.py ml-train --input data/cleaned_fact.parquet --seed 42 --as-of 2026-06-01
python3 planner.py ml-ets --run-id <run_id> --input data/cleaned_fact.parquet
python3 planner.py ml-evaluate --run-id <run_id> --segments client,region
python3 planner.py ml-predict --run-id <run_id> --horizon 6w --level sku,client --as-of 2026-06-01
python3 planner.py ml-export --run-id <run_id> --horizon 6w
python3 planner.py dashboard --run-id <run_id> --open
```

`validate` всегда дополнительно проверяет наличие обязательных колонок.
Доступные имена проверок: `hierarchy`, `sums`, `duplicates`, `continuity`,
`nonnegative`.

## Результаты и конфигурация

Все рабочие файлы создаются в `data/`:

```text
data/
    sales_fact.json
    baseline.json
    seasonal_indices.json
    forecast_6w.json
    plan_3w.json
    validation_report.json
    versions/
    exports/
    features/
    models/
    evaluations/
    forecasts/
    audits/
    manifests/
    registry.sqlite
    flow_cache/
    reports/
    prefect/
    reports/dashboard.html
    dashboard.json
    dashboard.md
```

- `ingest`, `baseline`, `season`, `forecast`, `disaggregate` и `validate`
  перезаписывают свой последний результат.
- `forecast` дополнительно создаёт новую версию `v1`, `v2`, … или версию с
  явно заданным именем.
- `export` создаёт XLSX для указанной существующей версии.
- `ml-export` создаёт книгу с листами обучения, ML-прогноза и классического
  плана. Лист `Прогноз fact` повторяет шапку `sales_fact.csv.csv` из 28 колонок;
  поля, которых нет в ML-модели, остаются пустыми.
- `configs/horizons.yaml` — основной клинический/плановый конфиг;
  `configs/model.yaml` — ML-параметры, признаки, фолды, пороги и пути;
  `configs/model_hierarchical.yaml` — экспериментальный P3-контур с недельной
  панелью и развёрткой по дням/адресам. Меняйте параметры в конфигах, а не в коде.

Демонстрационная фикстура намеренно содержит дубль и разрыв более 7 дней,
поэтому `validate` на ней завершается со статусом `fail`. Это корректная работа
проверок, а не сбой приложения.

## Коды возврата

| Код | Значение |
|---|---|
| `0` | команда выполнена, результат сформирован |
| `1` | ошибка данных, файла, листа, версии, GUI или неподдерживаемое значение доменного флага |
| `2` | ошибка разбора аргументов `argparse`: неизвестная команда, отсутствует обязательный флаг, недопустимое значение `choices` |

## Тесты

Основной запуск — стандартный `unittest`; `pytest` не требуется:

```bash
python3 -m unittest discover -s tests -v
```

Ожидаемо: `Ran 183 tests ... OK` (E2E без `ML_E2E=1` пропускается). Все фикстуры
синтетические и находятся в `tests/fixtures/`; ML-тесты используют генератор
`tests/ml_fixtures.py`.

## Сборка под Windows

Сборка выполняется только на нативном Windows: PyInstaller не поддерживает
кросс-компиляцию, поэтому WSL/Linux для неё не подходит.

```bat
rem только exe
build_windows.bat

rem exe + установщик NSIS одной командой
build_all.bat
```

`build_all.bat` собирает `onedir`-пакеты и запускает `makensis`; нужен NSIS
(например, `C:\Program Files (x86)\NSIS\makensis.exe`) и Python 3.10+ с
`tkinter`. Если NSIS уже проверен, можно собрать только установщик:
`build_installer.bat` (или `build_installer.bat skip-build`, чтобы не пересобирать
exe). Ход и ошибки всех сборок пишутся в `build.log`; при ошибке скрипт печатает
последние строки журнала в консоль.

Результат — `onedir`-пакеты и установщик:

```text
dist\SalesPlanner\SalesPlanner.exe          — CLI с консолью
dist\SalesPlannerGUI\SalesPlannerGUI.exe    — GUI без консоли
dist\installer\SalesPlannerSetup.exe        — графический NSIS-установщик
```

Установщик MUI2 с установкой для текущего пользователя: ставит программу в
`%LOCALAPPDATA%\Programs\SalesPlanner`, создаёт ярлыки GUI и CLI, не требует
прав администратора и при удалении сохраняет `%LOCALAPPDATA%\SalesPlanner\data`.
Лицензия установщика — MIT (`LICENSE`).

Конфиг поставляется внутри пакета, а изменяемые данные пишутся в
`%LOCALAPPDATA%\SalesPlanner\data`. Подробности, ярлыки, обновление и
диагностика — в [WINDOWS_GUIDE.md](WINDOWS_GUIDE.md).

```mermaid
flowchart TB
    SRC["Исходники проекта"] --> BUILD["build_windows.bat"]
    BUILD --> CLI["dist/SalesPlanner/SalesPlanner.exe"]
    BUILD --> GUI["dist/SalesPlannerGUI/SalesPlannerGUI.exe"]
    BUILD --> ALL["build_all.bat + NSIS"]
    ALL --> SETUP["dist/installer/SalesPlannerSetup.exe"]
    CLI --> CFG["configs/horizons.yaml внутри пакета"]
    GUI --> CFG
    CLI --> LOCAL["%LOCALAPPDATA%/SalesPlanner/data"]
    GUI --> LOCAL
    LOCAL --> ART["registry.sqlite · отчёты · прогнозы · экспорты"]
```

## Ограничения и допущения

- Сезонность: ratio-to-moving-average с 7-дневным скользящим средним. При
  истории короче 52 недель результат помечается `[НЕДОСТАТОЧНО ДАННЫХ]`,
  а прогноз применяет коэффициент `1.0`.
- Дезагрегация: пропорционально истории по конкретным датам, затем по профилю
  дня недели, при отсутствии истории — равномерно с предупреждением. Сумма
  плана сохраняется с точностью `0,01`.
- Промо-эффект не моделируется в базовой линии: `--exclude-promo` только
  исключает промо-строки. ML использует промо как категориальные признаки.
- ML-прогноз — статистическая оценка, а не утверждённый план. Post-hoc признаки
  (возвраты, недогрузы, срок годности) включаются только с предупреждением
  аудита; их нельзя считать доступными на момент прогноза без плановых значений.
- `ml-export` не evaluates модель автоматически: если `ml-evaluate` не запускался,
  соответствующий лист содержит заглушку. Интервалы и статус находятся на листе
  `Прогноз ML`, а не в fact-формате.
- При оценке панели свыше `max_rows_in_memory` (по умолчанию 2 млн строк)
  сущности сэмплируются целиком с пометкой `[ИЛЛЮСТРАТИВНО]`; это защищает
  память, но снижает точность и запрещает использовать прогноз как план.
- PRS/клинические модули к этому проекту не относятся.
- Горизонты `15w`, `18m`, `5y` не реализованы.
- Приложение не принимает финансовых решений: результат является
  информационной поддержкой планирования.
- Зависимости сверх стандартной библиотеки: `pandas`, `openpyxl`, `pyarrow`,
  `PyYAML`, `holidays`, `lightgbm`, `statsmodels`, `prefect`, `jinja2`, `plotly`,
  `streamlit`;
  `pytest` — для тестов, `pyinstaller` — только при сборке Windows-пакета.
  Runtime работает без сети.
