# Планировщик продаж

Локальное приложение для подготовки базовой линии продаж, статистического
прогноза на 6 недель и дезагрегированного плана на 3 недели. Работает через
командную строку и графический интерфейс, не использует сеть, платные API
и телеметрию. ML-контур (LightGBM) читает Parquet, строит point-in-time
признаки, rolling-origin валидацию, аудит утечек и прогноз на 6 недель.

Входной факт — CSV (UTF-8, UTF-8 BOM, Windows-1251; разделители `,`, `;`,
табуляция, `|`) или XLSX с выбором листа через `--sheet`. Все расчётные
константы и пороги находятся в `configs/horizons.yaml`, а не в коде.

Подробное руководство: [USER_GUIDE.md](USER_GUIDE.md).
Установка и сборка под Windows: [WINDOWS_GUIDE.md](WINDOWS_GUIDE.md).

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
| ML-обучение | `ml-train` | LightGBM-модель, fold-прогнозы и метаданные |
| ML-оценка | `ml-evaluate` | WAPE/MASE/MAE/RMSE, bootstrap и сегменты |
| ML-прогноз | `ml-predict` | `data/forecasts/<run_id>/forecast_6w.parquet` |
| ML-аудит | `ml-audit` | отчёт об утечках и post-hoc признаках |
| Экспорт | `export` | XLSX выбранной версии плана |
| GUI | `gui` | окно с теми же операциями |

Реализованы только горизонты `3w` и `6w`. Горизонты `15w`, `18m`, `5y`
объявлены в конфиге для будущего расширения, но не поддерживаются.

## Быстрый старт из исходников

Требования: Python 3.10+, зависимости из `requirements.txt`: `pandas`,
`openpyxl`, `pyarrow`, `PyYAML`, `holidays`, `lightgbm`, `statsmodels`,
`pytest` (только для тестов). Для GUI нужен `tkinter` (входит в Python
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
python3 planner.py ml-features --input data/cleaned_fact.parquet
python3 planner.py ml-train --config configs/model.yaml --seed 42
python3 planner.py ml-audit
python3 planner.py ml-evaluate --segments client,category,region
python3 planner.py ml-predict --horizon 6w --level sku,client,delivery_point
```

Порядок обязателен: каждая следующая команда читает результат предыдущей.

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

Тот же цикл доступен в GUI:

```bash
python3 planner.py gui
```

Кнопка «Полный цикл» выполняет все этапы; отдельные кнопки запускают команды
по одной. Блок `ML` содержит отдельные кнопки `ML-признаки`, `ML-обучение`,
`ML-аудит`, `ML-оценка`, `ML-прогноз`; они работают синхронно и пишут результат
в общий лог. В среде без графического дисплея выводится понятная ошибка и код `1`.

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
| `ml-train` | `--config`, `--input`, `--seed`, `--metric` | `data/models/<run_id>/` |
| `ml-evaluate` | `--run-id`, `--segments`, `--config` | `data/evaluations/<run_id>.json` |
| `ml-predict` | `--run-id`, `--horizon`, `--level`, `--input`, `--config` | `data/forecasts/<run_id>/` |
| `ml-audit` | `--run-id`, `--check`, `--config` | `data/audits/<run_id>_leakage.json` |
| `export` | `--format xlsx`, `--version` | `data/exports/<version>.xlsx` |
| `gui` | — | те же файлы, что и CLI |

Примеры:

```bash
python3 planner.py ingest --input C:/data/sales.xlsx --sheet "Данные"
python3 planner.py baseline --weeks 52 --metric amount --exclude-promo
python3 planner.py forecast --horizon 6w --level sku,client --version promo_v1
python3 planner.py validate --check duplicates,continuity,hierarchy,sums
python3 planner.py export --format xlsx --version promo_v1
python3 planner.py ml-train --input data/cleaned_fact.parquet --seed 42
python3 planner.py ml-evaluate --run-id <run_id> --segments client,region
python3 planner.py ml-predict --run-id <run_id> --horizon 6w --level sku,client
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
```

- `ingest`, `baseline`, `season`, `forecast`, `disaggregate` и `validate`
  перезаписывают свой последний результат.
- `forecast` дополнительно создаёт новую версию `v1`, `v2`, … или версию с
  явно заданным именем.
- `export` создаёт XLSX для указанной существующей версии.
- `configs/horizons.yaml` — основной клинический/плановый конфиг;
  `configs/model.yaml` — ML-параметры, признаки, фолды, пороги и пути.
  Меняйте параметры в конфигах, а не в коде.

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

Ожидаемо: `Ran 68 tests ... OK`. Все фикстуры синтетические и находятся в
`tests/fixtures/`; ML-тесты используют генератор `tests/ml_fixtures.py`.

## Сборка под Windows

Сборка выполняется только на нативном Windows: PyInstaller не поддерживает
кросс-компиляцию, поэтому WSL/Linux для неё не подходит.

```bat
build_windows.bat
```

Результат — `onedir`-пакеты:

```text
dist\SalesPlanner\SalesPlanner.exe       — CLI с консолью
dist\SalesPlannerGUI\SalesPlannerGUI.exe — GUI без консоли
```

Конфиг поставляется внутри пакета, а изменяемые данные пишутся в
`%LOCALAPPDATA%\SalesPlanner\data`. Подробности, ярлыки, обновление и
диагностика — в [WINDOWS_GUIDE.md](WINDOWS_GUIDE.md).

## Ограничения и допущения

- Сезонность: ratio-to-moving-average с 7-дневным скользящим средним. При
  истории короче 52 недель результат помечается `[НЕДОСТАТОЧНО ДАННЫХ]`,
  а прогноз применяет коэффициент `1.0`.
- Дезагрегация: пропорционально истории по конкретным датам, затем по профилю
  дня недели, при отсутствии истории — равномерно с предупреждением. Сумма
  плана сохраняется с точностью `0,01`.
- Промо-эффект не моделируется в базовой линии: `--exclude-promo` только
  исключает промо-строки. ML использует промо как бинарный признак.
- ML-прогноз — статистическая оценка, а не утверждённый план. Post-hoc признаки
  (возвраты, недогрузы, срок годности) включаются только с предупреждением
  аудита; их нельзя считать доступными на момент прогноза без плановых значений.
- При оценке панели свыше `max_rows_in_memory` (по умолчанию 2 млн строк)
  сущности сэмплируются целиком с пометкой `[ИЛЛЮСТРАТИВНО]`; это защищает
  память, но снижает точность и запрещает использовать прогноз как план.
- PRS/клинические модули к этому проекту не относятся.
- Горизонты `15w`, `18m`, `5y` не реализованы.
- Приложение не принимает финансовых решений: результат является
  информационной поддержкой планирования.
- Зависимости сверх стандартной библиотеки: `pandas`, `openpyxl`, `pyarrow`,
  `PyYAML`, `holidays`, `lightgbm`, `statsmodels`; `pytest` — для тестов,
  `pyinstaller` — только при сборке Windows-пакета. Runtime работает без сети.
