# ML-срезы `as_of` и продолжение запуска

Документ описывает:

- как продолжить текущий запуск ML-flow для `Данные для теста_4.xlsx`;
- как в проекте устроены point-in-time срезы `as_of`;
- какие команды использовать для обучения, прогноза и проверки;
- как читать артефакты и диагностировать незавершённый запуск.

Клинические и бизнес-правила проекта остаются в `AGENTS.md`; этот файл —
практическая инструкция по ML-срезу.

---

## 1. Текущий запуск

Для среза `2024-01-02` создан отдельный конфиг:

```text
configs/model_asof_2024-01-02.yaml
```

Ключевые значения:

```yaml
data:
  input: "Данные для теста_4.xlsx"
  as_of: "2024-01-02"
  metric: units
  max_rows_in_memory: 4000000
```

Полный запуск:

```bash
cd /mnt/c/sales_planner

python3 -m src.flow \
  --src "Данные для теста_4.xlsx" \
  --as-of 2024-01-02 \
  --config configs/model_asof_2024-01-02.yaml \
  --seed 42 \
  --metric units
```

Фоновый запуск и его журнал:

```text
PID-файл: /tmp/sales_planner_flow_2024-01-02.pid
Лог:      /tmp/sales_planner_flow_2024-01-02.log
```

Процесс уже завершился по таймауту ETS; PID-файл оставлен для истории.
Проверить, жив ли процесс:

```bash
pid=$(cat /tmp/sales_planner_flow_2024-01-02.pid)
ps -p "$pid" -o pid,etime,%cpu,%mem,rss,vsz,cmd
```

Смотреть лог:

```bash
tail -f /tmp/sales_planner_flow_2024-01-02.log
```

Если PID-файл потерян:

```bash
pgrep -af "src.flow.*model_asof_2024-01-02"
```

На момент последней проверки завершены:

- ingest: прочитано `217 549` строк, оставлено `215 486`, исключено `2 063`
  (возвраты и дубли);
- features: `as_of=2024-01-02`, `1 333 741` строка признаков, `34` признака;
- training: модель `76fb98e986ab`, `as_of=2024-01-02`, сэмплирование `1.0`
  (`illustrative=false`), 4 фолда, target до `2023-12-26`;
- ETS: **не завершён**. Задача `ets` была остановлена Prefect по таймауту
  `7200` секунд (2 часа), поэтому полный flow не дошёл до audit/forecast/
  report/dashboard;
- вручную через `ml-predict` построен рекурсивный прогноз:
  `data/forecasts/76fb98e986ab/forecast_6w.parquet`, `114 618` строк,
  даты `2024-01-03 .. 2024-02-13`, сэмплирование `1.0`.

Этот ручной прогноз — черновик: он не прошёл полный audit/reconcile-контур
и не обновил `data/forecasts/latest.json`. Для полноценного отчёта нужен
повторный запуск ETS с увеличенным таймаутом или отдельная оптимизация ETS.

`ERROR prefect.events...` в логе — шум остановленного локального event-loop
Prefect. Он не означает падение flow; ориентируйтесь на код завершения,
наличие артефактов и строку итогового JSON.

---

## 2. Что делать после завершения или падения

### 2.1. Если процесс завершился успешно

Проверить итоговые артефакты:

```bash
cat data/models/latest.json
cat data/forecasts/latest.json
ls -lt data/models | head
ls -lt data/forecasts | head
```

Найти `run_id`:

```bash
run_id=$(python3 -c "import json; print(json.load(open('data/models/latest.json'))['run_id'])")
echo "$run_id"
```

Проверить срез в метаданных:

```bash
python3 - <<'PY'
import json
run_id = json.load(open('data/models/latest.json'))['run_id']
meta = json.load(open(f'data/models/{run_id}/metadata.json'))
print('run_id:', run_id)
print('as_of:', meta['as_of'])
print('sampling:', meta.get('sampling'))
print('folds:', meta.get('folds'))
PY
```

Проверить прогноз:

```bash
python3 - <<'PY'
import json
import pandas as pd

run_id = json.load(open('data/models/latest.json'))['run_id']
path = f'data/forecasts/{run_id}/forecast_6w.parquet'
frame = pd.read_parquet(path)
print('rows:', len(frame))
print('min date:', frame['Дата'].min())
print('max date:', frame['Дата'].max())
PY
```

Ожидаемо для `as_of=2024-01-02`:

- `metadata.as_of == "2024-01-02"`;
- обучение использует target до `2023-12-26`;
- первый день прогноза — `2024-01-03`;
- последний день 6-недельного прогноза — `2024-02-13`.

### 2.2. Если процесс упал до обучения

Повторно запустить полный flow той же командой. Завершённые ingest/features
переиспользуются из `data/flow_cache/`, если совпадают вход, конфиг, `as_of`,
метрика и seed:

```bash
python3 -m src.flow \
  --src "Данные для теста_4.xlsx" \
  --as-of 2024-01-02 \
  --config configs/model_asof_2024-01-02.yaml \
  --seed 42 \
  --metric units
```

Не запускайте два полных flow одновременно: они пишут одни и те же
`data/cleaned_fact.parquet`, `data/features/`, `data/models/` и реестр.

### 2.3. Если обучение завершилось, а аудит/оценка/прогноз — нет

Можно добрать оставшиеся стадии вручную. Сначала определить последний
`run_id`:

```bash
run_id=$(ls -td data/models/*/ | head -1 | xargs basename)
echo "$run_id"
```

Затем выполнить недостающие шаги:

```bash
python3 planner.py ml-ets \
  --run-id "$run_id" \
  --input data/cleaned_fact.parquet \
  --config configs/model_asof_2024-01-02.yaml

python3 planner.py ml-audit \
  --run-id "$run_id" \
  --check point-in-time,group-overlap,post-hoc \
  --config configs/model_asof_2024-01-02.yaml

python3 planner.py ml-evaluate \
  --run-id "$run_id" \
  --config configs/model_asof_2024-01-02.yaml

python3 planner.py ml-predict \
  --run-id "$run_id" \
  --horizon 6w \
  --level sku,client,delivery_point \
  --input data/cleaned_fact.parquet \
  --config configs/model_asof_2024-01-02.yaml

python3 planner.py ml-export \
  --run-id "$run_id" \
  --horizon 6w \
  --config configs/model_asof_2024-01-02.yaml
```

Для обновления дашборда после ручных стадий предпочтителен повторный полный
flow: именно он выполняет report/registry/dashboard-этапы.

`as_of` можно не дублировать в конфиге: `ml-train` и
`ml-predict` принимают `--as-of`, а GUI передаёт поле `ML-срез (as-of)` в
`ML-признаки`, `ML-обучение` и `ML-прогноз`. `ML-ETS` берёт дату среза из
метаданных обученной модели. Отдельный конфиг всё равно полезен для
воспроизводимого полного
flow и для хранения среза рядом с остальными параметрами.

### 2.4. Если не хватает памяти

Текущий конфиг использует `max_rows_in_memory: 4000000`, чтобы не включить
сэмплирование сущностей. Оценка панели по всему диапазону:

```text
3 446 сущностей × 1 094 дня = 3 769 924 строки
```

Если памяти недостаточно:

- уменьшите `data.max_rows_in_memory` до `2000000`;
- запуск выполнится с сэмплированием примерно `0.531`;
- статус станет `[ИЛЛЮСТРАТИВНО]`, такой прогноз нельзя использовать как
  управленческий план.

Не меняйте `configs/model.yaml`; правьте только отдельный конфиг среза.

### 2.5. ETS — самый долгий этап

`src.flow` после LightGBM обязательно считает ETS-бенчмарк: 4 фолда и
финальный 6-недельный прогноз по каждой серии. На большой панели это
существенно дольше обучения LightGBM.

По умолчанию ETS считает один процесс. Для ускорения задайте число
процессов до запуска flow:

```bash
ML_ETS_WORKERS=8 python3 -m src.flow \
  --src "Данные для теста_4.xlsx" \
  --as-of 2024-01-02 \
  --config configs/model_asof_2024-01-02.yaml \
  --seed 42 \
  --metric units
```

`ML_ETS_WORKERS` не влияет на результат, только на скорость. Разумно ставить
его не больше числа ядер (`nproc`).

На этом файле ETS не уложился в стандартный таймаут задачи `ets` —
`7200` секунд (2 часа) даже с `ML_ETS_WORKERS=8`. Если ETS обязателен,
увеличьте `TIMEOUTS["ets"]` в `src/flow.py` (например, до `14400`) и
перезапустите flow; ingest/features/LightGBM возьмутся из кэша, но ETS
начнётся заново.

Если прервать flow во время ETS, промежуточные результаты ETS не сохраняются:
при повторном запуске ETS начнётся заново. LightGBM, ingest и features при
этом переиспользуются из `data/flow_cache/`. Поэтому ETS лучше не прерывать.

Чтобы не перезапускать весь flow, ETS можно посчитать отдельно по уже
обученной модели:

```bash
ML_ETS_WORKERS=8 python3 planner.py ml-ets \
  --run-id "$run_id" \
  --input data/cleaned_fact.parquet \
  --config configs/model_asof_2024-01-02.yaml
```

Команда пишет `data/evaluations/<run_id>_ets.json` и добавляет артефакт в
реестр, не меняя статус запуска. Для проверки прогноза без ожидания ETS можно
вручную выполнить `ml-audit` и `ml-predict` по разделу 2.3. Итоговый
report/dashboard после ручных шагов обновляйте через `src.report` или
`planner.py dashboard`.

### 2.6. Аудит post-hoc может блокировать downstream

`src.forecast.run_forecast` перед прогнозом вызывает `src.audit.run_audit`
и `assert_downstream_allowed`. Если post-hoc признаки не подтверждены
письменно (файл подтверждений отсутствует), `run_audit` возвращает `FAIL`,
и downstream-прогноз блокируется.

Команда `planner.py ml-audit` — это отдельная проверка `ml.leakage_audit`;
она пишет отчёт со статусом `warning` и **не снимает** блокировку
`src.audit`. Для полного forecast нужны либо письменные подтверждения
post-hoc признаков, либо осознанное изменение конфигурации аудита.
Не отключайте аудит «на время», если прогноз предполагается использовать
для управленческих решений.

---

## 3. Что такое `as_of`

`as_of` — это **последняя дата наблюдённой истории**, а не первый день
прогноза.

Основные правила:

```text
training_cutoff = as_of - censoring_days
forecast_start  = as_of + 1 день
forecast_end    = forecast_start + 42 - 1 день   # горизонт 6 недель
```

Для текущего конфига:

```text
as_of             = 2024-01-02
censoring_days    = 7
training_cutoff   = 2023-12-26
forecast_start    = 2024-01-03
forecast_end      = 2024-02-13
```

### 3.1. Временная шкала среза

```mermaid
flowchart LR
    A["Источник<br/>2022-01-02 .. 2024-12-30"] --> B["as_of = 2024-01-02<br/>панель и признаки не позже среза"]
    B --> C["Цензурирование 7 дней<br/>2023-12-27 .. 2024-01-02"]
    C --> D["Обучение target<br/>не позже 2023-12-26"]
    D --> E["Прогноз 6 недель<br/>2024-01-03 .. 2024-02-13"]
```

### 3.2. Логика выбора даты

```mermaid
flowchart TD
    A["Нужен срез"] --> B{"--as-of передан?"}
    B -- "да" --> D["as_of = --as-of"]
    B -- "нет" --> C{"data.as_of задан?"}
    C -- "да" --> D
    C -- "нет" --> K["ml-features: ошибка<br/>train/predict: as_of = max(Дата)"]
    D --> E{"as_of <= max(Дата)?"}
    K --> E
    E -- "нет" --> F["Ошибка: дата среза позже последней даты данных"]
    E -- "да" --> G["cutoff = as_of - censoring_days"]
    G --> H["Признаки строятся только по прошлым датам"]
    G --> I["Target для обучения: дата <= cutoff"]
    I --> J["Прогноз начинается с as_of + 1 день"]
```

### 3.3. Что именно обрезается

- В `prepare_panel` панель строится только до `as_of`.
- В `prepare_training_data` дополнительно отбрасывается последние
  `censoring_days` дней: target после `as_of - censoring_days` не участвует
  в обучении.
- Лаги и rolling-признаки используют только прошлые значения.
- Строки после `as_of` могут физически оставаться в `cleaned_fact.parquet`,
  но в признаки, обучение и прогноз не попадают.
- `cleaned_fact.parquet` не обрезается физически: срез является логическим.
  Если нужен физически урезанный файл, это отдельная задача — подготовить
  входной файл или изменить ingest.

---

## 4. Полный ML-контур

```mermaid
flowchart TD
    A["XLSX / Parquet"] --> B["ingest<br/>очистка, дубли, возвраты"]
    B --> C["cleaned_fact.parquet"]
    C --> D["features<br/>лаги, rolling, календарь, промо"]
    D --> E["rolling-origin<br/>52 недели, 4 фолда, embargo 7 дней"]
    E --> F["LightGBM<br/>tuning по фолдам"]
    F --> G["ETS-бенчмарк<br/>4 фолда + 6 недель"]
    G --> H["audit<br/>point-in-time, group-overlap, post-hoc"]
    H --> I["evaluate<br/>WAPE, MASE, MAE, RMSE"]
    I --> J["predict<br/>6 недель, 42 дня"]
    J --> K["reconcile<br/>top-down"]
    K --> L["registry + report + dashboard"]
```

Ключевые ограничения:

- минимальное обучение — 52 недели;
- 4 фолда по 1 неделе;
- embargo между train и test — 7 дней;
- максимальный лаг — 42 дня;
- rolling-окно — до 56 дней;
- горизонт — 6 недель (42 дня);
- последние 7 дней перед `as_of` не участвуют в обучении.

---

## 5. Примеры срезов

| Сценарий | `data.as_of` | Target для обучения до | Первый день прогноза | Последний день 6 недель |
|---|---:|---:|---:|---:|
| Текущий запуск: история по 02.01.2024 | `2024-01-02` | `2023-12-26` | `2024-01-03` | `2024-02-13` |
| Нужен прогноз, начинающийся 02.01.2024 | `2024-01-01` | `2023-12-25` | `2024-01-02` | `2024-02-11` |
| Нужен прогноз, начинающийся 05.12.2023 | `2023-12-04` | `2023-11-27` | `2023-12-05` | `2024-01-15` |
| Использовать все данные файла (`auto`) | `2024-12-30` | `2024-12-23` | `2024-12-31` | `2025-02-10` |

Важно: если нужен прогноз **на** `2024-01-02`, ставьте `as_of=2024-01-01`.
Для прогноза с `05.12.2023` полная последовательность GUI и CLI добавлена
в [USER_GUIDE.md](../USER_GUIDE.md#пример-прогноз-начинающийся-05122023).
Если нужен прогноз **после** `2024-01-02`, ставьте `as_of=2024-01-02`.

### 5.1. Пример: `as_of=2024-01-02`

```yaml
data:
  as_of: "2024-01-02"
```

```text
Строк в файле:                 217 549
Строк не позже среза:          140 474
Будущих строк игнорируется:     77 075
Сущностей:                       3 446
Дней в панели до среза:            731
Оценка панели до среза:      2 519 026
Оценка limit_entities:       3 769 924  # считается по всему диапазону
```

### 5.2. Пример: `as_of=2024-01-01`

Используйте, если первый день прогноза должен быть `2024-01-02`:

```yaml
data:
  as_of: "2024-01-01"
```

### 5.3. Пример: `auto`

Если `data.as_of: null` и `--as-of` не передан, обучение и прогноз берут
последнюю дату источника:

```yaml
data:
  as_of: null
```

Для этого файла это `2024-12-30`.

### 5.4. Пример ошибки

Если указать дату позже последней даты данных:

```yaml
data:
  as_of: "2025-01-01"
```

Будет ошибка:

```text
Дата среза 2025-01-01 позже последней даты данных 2024-12-30
```

---

## 6. Где задаётся `as_of` в разных командах

| Команда | Источник `as_of` | Что делает |
|---|---|---|
| `ml-features --as-of YYYY-MM-DD` | аргумент CLI | Строит признаки строго до даты |
| `ml-train --as-of YYYY-MM-DD` | аргумент CLI или `data.as_of` | Обучает модель на срезе; аргумент переопределяет конфиг |
| `ml-predict --as-of YYYY-MM-DD` | аргумент CLI или `data.as_of` | Строит прогноз; аргумент переопределяет конфиг |
| GUI `ML-признаки` | поле `ML-срез (as-of)` | Строит признаки строго до даты |
| GUI `ML-обучение` / `ML-прогноз` | поле `ML-срез (as-of)` | Передаётся в соответствующую команду; пустое поле означает конфиг/максимальную дату |
| `python -m src.flow --as-of` | аргумент flow | Передаётся в ingest/features; train/predict берут `data.as_of` из конфига |

Практическое правило: **для единого среза задавайте `as_of` в конфиге или
передавайте `--as-of` в `ml-features`/`ml-train`/`ml-predict`**. Пустой
`as_of` в train/predict означает `data.as_of` из конфига, а если и там
`null` — максимальную дату входных данных.

---

## 7. Конфиг среза и сэмплирование

Оценка размера панели в `limit_entities` считается по полному диапазону дат
источника, а не по `as_of`:

```text
estimated_panel_rows = число_сущностей × дней_в_полном_диапазоне
```

Для этого файла:

```text
3 446 × 1 094 = 3 769 924
```

Поэтому:

- `max_rows_in_memory: 4000000` — сэмплирование не включается;
- `max_rows_in_memory: 2000000` — fraction ≈ `0.531`, около `1 828`
  сущностей, статус `[ИЛЛЮСТРАТИВНО]`.

Если нужно уменьшить память без потери всех сущностей, можно отдельной
задачей изменить `limit_entities`, чтобы оценка учитывала `as_of`.
Сейчас это не сделано: конфиг среза только задаёт дату и лимит.

---

## 8. Чек-лист продолжения

1. Проверить, жив ли flow:
   ```bash
   ps -p "$(cat /tmp/sales_planner_flow_2024-01-02.pid)" -o pid,etime,%cpu,%mem,rss,cmd
   ```
2. Проверить, что ingest и features относятся к нужному срезу:
   ```bash
   cat data/ingest_log.json
   cat data/features/metadata.json
   ```
3. Дождаться `data/models/<run_id>/metadata.json`.
4. Проверить `as_of`, `sampling`, `folds` в метаданных модели.
5. Проверить прогноз: даты `2024-01-03 .. 2024-02-13`.
6. Проверить `data/forecasts/latest.json` и `data/models/latest.json`.
7. Проверить дашборд: `data/dashboard.json` и `data/reports/dashboard.html`.
   В Tkinter- и Streamlit-дашборде нужный запуск выбирается списком `Запуск`.
8. При необходимости выполнить `ml-ets`, `ml-audit`, `ml-evaluate`,
   `ml-predict`, `ml-export` вручную.
9. После изменений кода или конфигов запустить:
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## 9. Артефакты запуска

| Путь | Назначение |
|---|---|
| `data/ingest_log.json` | `as_of`, счётчики строк, исключения, история |
| `data/cleaned_fact.parquet` | Очищенный факт; может содержать будущие строки |
| `data/excluded_rows.parquet` | Исключённые возвраты/дубли/служебные строки |
| `data/features/metadata.json` | `as_of`, число строк и признаков |
| `data/features/features.parquet` | Построенные point-in-time признаки |
| `data/models/<run_id>/metadata.json` | `as_of`, sampling, folds, параметры |
| `data/models/<run_id>/model.txt` | Обученная LightGBM-модель |
| `data/models/latest.json` | Последний зарегистрированный запуск |
| `data/audits/<run_id>.json` | Результат аудита утечек |
| `data/evaluations/<run_id>.json` | Метрики по фолдам и сегментам |
| `data/forecasts/<run_id>/forecast_6w.parquet` | Итоговый прогноз |
| `data/forecasts/latest.json` | Последний прогноз |
| `data/registry.sqlite` | Реестр запусков и манифестов |
| `data/dashboard.json` | Данные дашборда |
| `data/reports/dashboard.html` | Автономный HTML-снимок |

---

## 10. Быстрые команды

```bash
# Проверить фон
pid=$(cat /tmp/sales_planner_flow_2024-01-02.pid)
ps -p "$pid" -o pid,etime,%cpu,%mem,rss,cmd

# Смотреть лог
tail -f /tmp/sales_planner_flow_2024-01-02.log

# Повторить/продолжить полный запуск
python3 -m src.flow \
  --src "Данные для теста_4.xlsx" \
  --as-of 2024-01-02 \
  --config configs/model_asof_2024-01-02.yaml \
  --seed 42 \
  --metric units

# Проверить конфиг
python3 - <<'PY'
from storage import load_yaml_config
from ml.features import parse_as_of
cfg = load_yaml_config('configs/model_asof_2024-01-02.yaml')
print(cfg['data']['input'])
print(parse_as_of(cfg['data']['as_of']).date())
print(cfg['data']['max_rows_in_memory'])
PY

# Тесты
python -m unittest discover -s tests -v
```
