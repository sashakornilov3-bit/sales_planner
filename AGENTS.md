# AGENTS.md — инструкции проекта «Планировщик продаж»

Версия: 1.3. Настоящий файл имеет приоритет над `docs/python-style.md`.
При противоречии применяется настоящий файл, противоречие фиксируется здесь же.

## 1. Цель проекта

Локальное приложение подготовки базовой линии продаж и плана на горизонте
6 недель с последующей дезагрегацией в 3 недели. Работает через CLI и GUI
на Tkinter; оба интерфейса используют одни и те же функции `workflow.py`.
Замкнутый контур:
`факт отгрузок → базовая линия → сезонность → план → дезагрегация → проверка`.
Дополнительный ML-контур:
`признаки → rolling-origin → LightGBM → оценка → прогноз → аудит утечек`.
Результат — информационная поддержка планирования, а не автоматическое
управление продажами.

Горизонты 15 нед, 18 мес и 5 лет не реализуются; в конфиге объявлен только
интерфейс для их расширения.

## 2. Технологии

- Python 3.10+; `argparse`, `json`, `csv`, `datetime`, `decimal`, `pathlib`,
  `tempfile`, `os`, `unittest`, `tkinter` из стандартной библиотеки.
- Runtime разрешает только бесплатные open-source пакеты из `requirements.txt`:
  `pandas`, `openpyxl`, `pyarrow`, `PyYAML`, `holidays`, `lightgbm`,
  `statsmodels`, `prefect`, `jinja2`, `plotly`, `streamlit`. `pytest` — только тестовый
  инструмент. Другие пакеты добавляются только правкой этого файла и
  `requirements.txt`.
- `configs/horizons.yaml` остаётся JSON-совместимым YAML и читается
  `json.loads`; `configs/model.yaml` — обычный YAML, читается `yaml.safe_load`.
- Промежуточные результаты — JSON и Parquet в `data/` для исходников и в
  `%LOCALAPPDATA%\SalesPlanner\data` для сборки. Parquet используется только
  локально через `pyarrow`.
- `pyinstaller` разрешён только как build-time инструмент для Windows-сборки
  через `build_windows.bat`; в runtime он не используется. Кросс-компиляция
  не поддерживается: `.exe` собирается на Windows.
- Готовые сборки — `onedir` с двумя exe: `SalesPlannerGUI.exe` (GUI без
  консоли) и `SalesPlanner.exe` (CLI с консолью). Конфиг читается из bundle,
  а меняемые данные пишутся в `%LOCALAPPDATA%\SalesPlanner\data`.
- Runtime не использует сеть, открытые контуры, платные API, телеметрию,
  внешние model services и облачное хранилище. Установка open-source пакетов
  из PyPI разрешена только на этапе разработки/сборки.
- Prefect используется только локально: SQLite в `data/prefect/`, без Prefect
  Cloud, telemetry off. Flow `src/flow.py` по умолчанию запускается вручную;
  cron — только через локальный deployment/worker.
- Запрещены `eval`, `exec`, `pickle`, `subprocess(shell=True)`, обход
  лицензий и копирование чужого кода без совместимой лицензии.
- Лицензии зависимостей фиксируются в `THIRD_PARTY_NOTICES.md`; при сборке
  необходимо сохранять copyright/notice-файлы пакетов.

## 3. Структура и данные

- `planner.py` — тонкий CLI; доменная логика в остальных модулях.
- `workflow.py` — общие оркестраторы команд с единым контрактом результата.
- `app_cli.py`, `app_gui.py` — entry-points Windows-сборок; в исходниках
  запуск идёт через `planner.py`.
- `build_cli.spec`, `build_gui.spec`, `build_windows.bat` — описания и скрипт
  сборки `onedir`-пакетов под Windows.
- `gui.py` — тонкий слой Tkinter; один класс `App` обоснован жизненным циклом
  окна и виджетов. Кнопки GUI вызывают только `workflow.py`, не расчётные модули.
  Во вкладке «Автопрогноз» простой режим по умолчанию скрывает технические поля;
  расширенные настройки раскрываются по переключателю.
- `storage.py` — чтение/запись, атомарная замена файлов, версии планов;
  различает ресурсы внутри bundle и каталог данных пользователя.
- `validators.py` — проверки качества данных.
- `baseline.py`, `seasonality.py`, `disaggregate.py` — расчётные модули.
- `src/flow.py` — локальный Prefect 3 flow `ml_demo` (ingest → features →
  lgbm → ets → audit → evaluate → forecast → reconcile → registry → report →
  dashboard); `ets` идёт после LGBM, потому что использует его `run_id`;
  `src/registry.py` — SQLite-реестр запусков и манифестов с хешами;
  `src/report.py` и `src/templates/` — Markdown/HTML-отчёт с inline Plotly;
  `src/dashboard.py` — локальная Streamlit-панель только для чтения;
  `ml/features.py` — point-in-time признаки; `ml/splits.py` — rolling-origin;
  `ml/train.py` — обучение и подбор; `ml/evaluate.py` — метрики и срезы;
  `ml/predict.py` — инференс и иерархия; `ml/hierarchical.py` — недельная
  панель P3 и развёртка по дням/адресам; `ml/leakage_audit.py` — аудит утечек.
- Все технические параметры (число недель, пороги, допуски, колонки,
  иерархии, лаги, окна, модель) берутся из `configs/horizons.yaml`,
  `configs/model.yaml` и `configs/model_hierarchical.yaml`.
- Пути относительные от корня проекта через `Path(__file__).resolve().parent`.

Целевая метрика базовой линии — `Отгружено шт` либо `Сумма без НДС`
(флаг `--metric`). Гранулярность факта: клиент × номенклатура × адрес
доставки × день. Промо-строки (`Вид операции (промо)` не пуст) исключаются
из базовой линии при `--exclude-promo`; ML-модель сохраняет их и использует
категориальные признаки промо (тип, подгруппа, статус, хеш акции, длительность
и дни относительно акции). Если план неизвестен на дату планирования,
`future_fill=0` и строка помечается «прогноз без промо-плана». Целевая
переменная ML — валовая отгрузка; возвраты и
недогрузы не вычитаются. Последние 7 дней перед срезом цензурируются.
Строки с «Недогруз, шт» > 0 помечаются `is_censored`; заказ ≈ отгружено +
недогруз хранится отдельно в `data/lost_sales.parquet`, а `data/censored_report.json`
содержит долю цензуры и вклад в ошибку. Таргет отгрузки не подменяется заказом.
WAPE на нецензурированных строках — только диагностика.
При оценке панели свыше `data.max_rows_in_memory` сущности сэмплируются
целиком (не строки) и результат помечается `[ИЛЛЮСТРАТИВНО]`; такой прогноз
запрещено использовать как управленческий план.
Grain ML-панели зафиксирован в `target.grain` как
`Клиент × Номенклатура × Адрес доставки × Дата`. `Формат ТТ` (РЦ/Розница),
`Канал продаж`, `Область`, `Город`, `Юр.лицо` и `Адрес доставки` — категориальные
признаки; числовые суффиксы адресов не используются как количественные.
`Юр.лицо` исключается, если оно взаимно-однозначно соответствует `Клиент`.
Отдельный WAPE по `Формат ТТ` и `Канал продаж` пишется в
`data/evaluations/segment_metrics.json`; сравнение шт/кг — в
`data/reports/metric_choice.md`.

Экспериментальный P3-контур (`configs/model_hierarchical.yaml`, `ml/hierarchical.py`)
строит недельную панель `Клиент × Номенклатура`, использует `features.entity_ids`
как категориальные признаки, `regression_l1` и развёртку по дням/адресам.
По умолчанию работает при `forecast.promo_scenario: none` (промо-строки
исключаются, совместимо с baseline). При `forecast.promo_scenario: historical`
промо-строки сохраняются в недельной агрегации и обучении; режим не заменяет
дневную модель по умолчанию. Контрольный run `bc29a81e2205` (scenario=none):
недельный WAPE `0.456`, недельный агрегированный WAPE `0.335`, приёмка `FAIL`
из-за порога `0.35` на уровне `клиент × SKU × неделя`; spike-признаки
(`features.spike`) отключены, так как устойчивого выигрыша не дали.

Месячный агрегированный контур (`configs/model_monthly.yaml`, `ml/monthly.py`)
решает отдельную KPI-задачу WAPE < 5% на уровне `портфель × месяц`.
Прогноз строится ETS без тренда с мультипликативной сезонностью (12 месяцев)
по агрегированным месячным итогам; каждый фолд видит только историю до начала
тестового месяца. Приёмка требует одновременно `wape_mean < 0.05` и
`wape_pooled < 0.05`; `категория × месяц` — только диагностика. Неполный
последний календарный месяц в backtest не используется. Результат —
`data/evaluations/monthly_aggregate_monthly.json`. Entity-уровень
`клиент × SKU × неделя` остаётся диагностическим (порог 0.35) и не является
KPI для 5%.

## 4. Команды

```
python planner.py ingest --input data/sales_fact.csv
python planner.py baseline --weeks 52 --exclude-promo
python planner.py season --method ratio --period weekly
python planner.py forecast --horizon 6w --level sku,client
python planner.py disaggregate --from 6w --to 3w --method proportional
python planner.py validate --check hierarchy,sums
python planner.py export --format xlsx --version v1
python planner.py gui
python planner.py ml-features --input data/cleaned_fact.parquet --as-of 2026-06-01
python planner.py ml-train --config configs/model.yaml --seed 42
python planner.py ml-ets --run-id <hash> --config configs/model.yaml
python planner.py ml-evaluate --run-id <hash> --segments client,category,region --config configs/model.yaml
python planner.py ml-bias --run-id <hash> --horizon 6w --segments client,category,region --config configs/model.yaml
python planner.py ml-monthly-backtest --config configs/model_monthly.yaml --threshold 0.05
python planner.py ml-metric-choice --run-id <units_run_id> --kg-run-id <kg_run_id> --config configs/model.yaml
python planner.py ml-predict --run-id <hash> --horizon 6w --level sku,client,delivery_point --config configs/model.yaml
python planner.py ml-audit --run-id <hash> --check point-in-time,group-overlap,post-hoc --config configs/model.yaml
python planner.py ml-export --run-id <hash> --horizon 6w
python planner.py dashboard --run-id <hash> --open
python planner.py ml-train --config configs/model_hierarchical.yaml --seed 42 --as-of 2023-11-21
python planner.py ml-predict --run-id <hash> --horizon 6w --level sku,client,delivery_point --config configs/model_hierarchical.yaml --as-of 2023-11-21
python planner.py ml-evaluate --run-id <hash> --segments client,category,region --config configs/model_hierarchical.yaml
```

`gui` открывает окно с полями параметров, кнопкой «Полный цикл», отдельными
кнопками для каждой команды и вкладкой «Автопрогноз». Простой режим вкладки
показывает только основные поля и кнопку `Получить прогноз` (обучение + прогноз
одним действием через `workflow.run_ml_quick_forecast`), а также `Сохранить в Excel`,
`Проверить план на месяц (<5%)` и `Дашборд`. Расширенные настройки раскрывают
технические поля и отдельные ML-кнопки (`1. Подготовить данные`,
`2. Обучить модель`, `3. Сравнить с ETS`, `4. Проверить качество`,
`5. KPI портфель×месяц`, `6. Сделать прогноз`, `7. Проверить утечки`,
`8. Выгрузить в Excel`). ML-кнопки вызывают только оркестраторы `workflow.run_ml_*`,
выполняются в фоновом потоке с процентом прогресса и блокируют кнопки до
завершения; ошибки дублируются в общий лог. У кнопок есть краткие подсказки
при наведении.
`ml-export` формирует `data/exports/ml_<run_id>.xlsx`; лист
`Прогноз fact` повторяет шапку `sales_fact.csv.csv`, а отсутствующие в ML-прогнозе
колонки оставляет пустыми.
`ml-train` автоматически регистрирует запуск как `trained`, `ml-predict` — как
`completed`; `ml-ets` считает полный ETS-бенчмарк на фолдах, пишет
`data/evaluations/<run_id>_ets.json` и обновляет реестр без смены статуса.
Для иерархических P3-запусков ETS агрегирует факт до недельной панели
`Клиент × Номенклатура` с адресом `"Все"` и требует
`configs/model_hierarchical.yaml`; несовпадение режима run и конфига — ошибка
до расчёта фолдов.
Полный ETS не запускается автоматически и может идти несколько часов;
`ML_ETS_WORKERS` ускоряет расчёт. `ml-export` реестр не меняет. Ручной
`register_run` нужен только для старых или импортированных артефактов.
Запуск без графического дисплея завершается кодом `1` с понятным сообщением,
а не traceback.
`dashboard` без `--run-id` выбирает зарегистрированную latest-модель с
прогнозом, затем свежий запуск реестра; реестр только читается, `--open`
открывает готовый HTML в браузере. В Streamlit и Tkinter-дашборде запуск
переключается списком `Запуск`: Streamlit показывает подпись
`run_id · дата · приёмка`, Tkinter — `run_id` из реестра; выбор перечитывает
контекст, реестр не меняется.

Каждая версия плана содержит `version_id`, `created_at` (ISO 8601),
`horizon`, `level`, `status` (`draft`/`approved`) и хранится в
`data/versions/`. Git-теги не создаются без явного запроса.

Коды завершения: `0` — успех; `1` — ошибка данных, конфигурации, модели или
критическая находка `ml-audit`; `2` — ошибка аргументов.

## 5. Валидация

При ингесте дубли по grain агрегируются сложением числовых метрик; строки
с возвратами (`отрицательная отгрузка`) исключаются из валовой отгрузки.
До исправления агрегация строковых метрик конкатенировала значения
(`"2226" + "1104" -> "22261104"`) и искажала target; cleaned_fact нужно
пересоздавать из исходного XLSX после изменения логики ингеста.

Проверяются: дубли по `(Клиент, Номенклатура, Адрес доставки, Дата)`,
разрывы > 7 дней в рядах с объёмом > 0, иерархические суммы,
неотрицательность метрик. Результат — таблица в stdout и
`data/validation_report.json`. При расхождении сумм выводится предупреждение
с указанием величины расхождения.

## 6. Разработка и тестирование

- Перед созданием или изменением Python-кода прочитать `docs/python-style.md`.
- Входные данные валидируются до расчёта; «тихий» fallback запрещён.
- Тесты: `unittest`, `python -m unittest discover -s tests -v`; запускать
  после каждого изменения. Дополнительно допускается
  `python -m pytest tests/ -v`. Фикстуры — только синтетические,
  в `tests/fixtures/`, без внешних файлов.
- Минимальное покрытие: базовая линия с промо и без, сезонность на 52 неделях,
  дезагрегация с контролем суммы, пустой и повреждённый вход, контракт
  `workflow.py`, форматирование результата GUI и наличие подкоманд `gui`,
  `dashboard`.
- ML: point-in-time признаки, лаги, rolling-origin, embargo, WAPE/MASE,
  нулевые факты, иерархия, схема прогноза, глобальные средние, post-hoc,
  воспроизводимость seed. Минимум 10 тестов ML-модуля.
- Тесты GUI не требуют дисплея: используется `unittest.mock` и чистые функции.
- Ошибки обрабатываются явно; пользователю показывается понятное сообщение,
  а не traceback.
