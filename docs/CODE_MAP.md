# Карта кода планировщика продаж

Документ описывает фактическую карту реализованных этапов и функций по состоянию
кода. Это описание существующего решения, а не план переписывания: файлы кода и
`configs/model.yaml` при подготовке карты не изменялись.

Источники:

- `planner.py`, `configs/model.yaml`;
- связанные модули проекта: `workflow.py`, `storage.py`, `baseline.py`,
  `seasonality.py`, `disaggregate.py`, `validators.py`, `gui.py`, `ml/*.py`;
- `clean_fact.py`, `run_clean.py`, `DEMO_ML.md` — в каталоге проекта отсутствуют;
  прочитаны внешние копии (`/mnt/c/Users/planer/` и другие);

Ограничения подготовки: сетевые вызовы не добавлялись, синтетические данные в
артефакт не включались.

## Статус этапов

| Этап | Статус | Исполняемый путь | Ограничение |
|---|---|---|---|
| `ingest` | Реализовано | `planner.handle_ingest` → `workflow.run_ingest` → `storage.read_fact` | CSV/TXT/XLSX/XLSM/Parquet; очистка и валидация вынесены в другие этапы |
| `baseline` | Реализовано | `planner.handle_baseline` → `workflow.run_baseline` → `baseline.build_baseline` | Уровень «клиент × SKU × адрес доставки × день»; `weeks` влияет только на предупреждение |
| `season` | Реализовано | `planner.handle_season` → `workflow.run_season` → `seasonality.compute_indices` | Только `ratio` и `weekly`; короткая история помечается как недостаточная |
| `forecast` | Частично | `planner.handle_forecast` → `workflow.run_forecast` → `seasonality.build_forecast` | Реализованы `3w` и `6w`; `15w`, `18m`, `5y` не рассчитываются |
| `disaggregate` | Частично | `planner.handle_disaggregate` → `workflow.run_disaggregate` → `disaggregate.disaggregate` | Фактически `6w → 3w`; результат по клиенту и SKU, без адреса доставки и дневных строк |
| `validate` | Реализовано | `planner.handle_validate` → `workflow.run_validate` → `validators.build_validation_report` | `--check` проверяет только имена; отчёт всегда содержит все проверки |
| `export` (классический) | Реализовано | `planner.handle_export` → `workflow.run_export` → `storage.write_excel` | Только `xlsx`, только существующая версия плана |
| `ml-features` | Реализовано | `planner.handle_ml_features` → `workflow.run_ml_features` → `src.features.run_features` → `ml.features` | Артефакты не являются входом `ml-train`; пишется `features_schema.json` |
| `ets-benchmark` | Реализовано | `planner.handle_ml_ets` → `workflow.run_ml_ets` → `src.ets.run_ets` | Использует фолды LightGBM и пишет `data/evaluations/<run_id>_ets.json`; полный расчёт может идти несколько часов |
| `lgbm-train-evaluate` | Реализовано | `src.lgbm.run_lgbm` | Без CLI; вызывает `ml.train.train_run` и `ml.evaluate.evaluate_run`, добавляет `params.json` |
| `leakage-audit` | Реализовано | `src.audit.run_audit` | Три проверки PASS/FAIL; post-hoc без письменного подтверждения → `EXCLUDED_PENDING_AUDIT`, downstream блокируется |
| `forecast-reconcile` | Реализовано | `src.forecast.run_forecast` → `src.reconcile.reconcile_forecast` | 42 дня, draft, 80% интервал по OOF-остаткам, top-down допуск 0.005 |
| `registry` | Реализовано | `src.registry` | SQLite `data/registry.sqlite` (`runs`, `artifacts`, `metrics`, `decisions`), манифест `data/manifests/<run_id>.json`, атомарные latest-указатели, приёмка `PASS`/`PENDING`/`FAIL` |
| `report` | Реализовано | `src.report` → `src/templates/` | Markdown и self-contained HTML: паспорт, хеши, история, метрики фолдов и сегментов, аудит, покрытие, reconciliation, acceptance, исключения, ограничения и inline Plotly без CDN |
| `prefect-flow` | Реализовано | `src.flow.ml_demo` | Локальный Prefect 3 flow: CLI/ручной запуск, опциональный cron, файловый кэш, audit-gate, реестр, отчёт и dashboard |
| `ml-train` | Реализовано | `planner.handle_ml_train` → `workflow.run_ml_train` → `ml.train.train_run` | Зависит от `lightgbm`/`pyarrow`; читает исходный факт заново; `--as-of` переопределяет `data.as_of` до `run_id` |
| `ml-hierarchical` (P3) | Эксперимент | `ml.train.train_run` с `configs/model_hierarchical.yaml` → `ml.hierarchical` | Недельная панель `Клиент × Номенклатура`; WAPE `0.456` на run `bc29a81e2205`, приёмка `FAIL` из-за порога `0.35`; не заменяет дневную модель |
| `ml-ets` | Реализовано | `planner.handle_ml_ets` → `workflow.run_ml_ets` → `src.ets.run_ets` | Отдельный тяжёлый шаг; артефакт `_ets.json` включается в реестр/манифест |
| `ml-evaluate` | Реализовано | `planner.handle_ml_evaluate` → `workflow.run_ml_evaluate` → `ml.evaluate.evaluate_run` | Метрики и срезы считаются; пишет `segment_metrics.json` и `metric_choice.md`; `acceptance` не применяется как гейт |
| `ml-metric-choice` | Реализовано | `planner.handle_ml_metric_choice` → `workflow.run_ml_metric_choice` → `ml.evaluate.write_metric_choice_from_runs` | Сравнивает WAPE уже оценённых запусков `units` и `kg`; обучение не запускает |
| `ml-predict` | Реализовано | `planner.handle_ml_predict` → `workflow.run_ml_predict` → `ml.predict.predict_run` | Прогноз — черновик; `--as-of` задаёт единый срез, расхождение с датой обучения попадает в warnings |
| `ml-audit` | Частично | `planner.handle_ml_audit` → `workflow.run_ml_audit` → `ml.leakage_audit.audit_run` | Эвристические проверки; внутренние tuning-фолды не аудируются |
| `ml-export` | Реализовано | `planner.handle_ml_export` → `workflow.run_ml_export` → `ml.export.export_run` | Не запускает обучение/оценку/аудит; GUI не передаёт `--max-rows` |
| `gui` | Реализовано | `planner.handle_gui` → `gui.launch` → `gui.App` | CLI-команды и ML-команды вызывают одни и те же оркестраторы |
| `clean_fact` / `run_clean` | Вне CLI | внешние `clean_fact.py`, `run_clean.py` | Готовят `data/cleaned_fact.parquet`, но не подключены к `planner.py` |

## Этап → файл → функция → переиспользовать/обернуть

| Этап | Файл | Функция | Переиспользовать/обернуть |
|---|---|---|---|
| CLI | `planner.py:23` | `build_parser` | Переиспользовать как единый реестр подкоманд; новые команды добавлять здесь |
| CLI | `planner.py:118` | `print_table`, `print_result` | Обернуть вместе с `gui.format_result`, чтобы убрать два независимых обхода результата |
| `ingest` | `planner.py:141` | `handle_ingest` | Тонкий слой CLI; расчёт не дублируется |
| `ingest` | `workflow.py:50` | `run_ingest` | Переиспользовать как оркестратор из CLI и GUI |
| `ingest` (ML-факт) | `src/ingest.py:229` | `run_ingest` | Обёртка `clean_fact.py`/`run_clean.py`: только локальные XLSX/Parquet, fail-fast гейт истории, SHA-256 входов и выходов |
| `ingest` | `storage.py:312` | `read_fact` | Переиспользовать; уже используется классическим и ML-контуром |
| `ingest` | `storage.py:173`, `storage.py:179`, `storage.py:248`, `storage.py:299` | `_normalize_header`, `normalize_columns`, `_read_delimited`, `_read_excel` | Переиспользовать внутри `read_fact`, не вызывать напрямую из доменных модулей |
| `baseline` | `planner.py:146` | `handle_baseline` | Тонкий слой CLI |
| `baseline` | `workflow.py:66` | `run_baseline` | Переиспользовать как оркестратор |
| `baseline` | `baseline.py:12` | `build_baseline` | Переиспользовать как доменную функцию |
| `baseline` | `storage.py:151`, `storage.py:194`, `storage.py:206` | `resolve_metric`, `numeric_series`, `datetime_series` | Переиспользовать вместо локального разбора чисел/дат |
| `season` | `planner.py:151` | `handle_season` | Тонкий слой CLI |
| `season` | `workflow.py:91` | `run_season` | Переиспользовать как оркестратор; проверка `method/period` уже централизована |
| `season` | `seasonality.py:11` | `compute_indices` | Переиспользовать для расчёта индексов |
| `season` | `seasonality.py:81` | `apply_indices` | Переиспользовать; уже вызывается `build_forecast` |
| `forecast` | `planner.py:156` | `handle_forecast` | Тонкий слой CLI |
| `forecast` | `workflow.py:107` | `run_forecast` | Переиспользовать как оркестратор |
| `forecast` | `seasonality.py:99` | `build_forecast` | Переиспользовать как доменную функцию |
| `forecast` | `storage.py:456`, `storage.py:463` | `next_version_id`, `save_version` | Переиспользовать для версионирования |
| `disaggregate` | `planner.py:161` | `handle_disaggregate` | Тонкий слой CLI |
| `disaggregate` | `workflow.py:141` | `run_disaggregate` | Переиспользовать как оркестратор |
| `disaggregate` | `disaggregate.py:53` | `disaggregate` | Переиспользовать как доменную функцию |
| `disaggregate` | `disaggregate.py:11`, `disaggregate.py:26`, `disaggregate.py:42` | `select_group_rows`, `weekday_profile`, `date_values` | Переиспользовать внутри `disaggregate`; не выносить без необходимости |
| `validate` | `planner.py:166` | `handle_validate` | Тонкий слой CLI |
| `validate` | `workflow.py:171` | `run_validate` | Переиспользовать как оркестратор |
| `validate` | `validators.py:149` | `build_validation_report` | Переиспользовать; при необходимости обернуть, чтобы уважать список `--check` |
| `validate` | `validators.py:25`, `validators.py:36`, `validators.py:54`, `validators.py:86`, `validators.py:112`, `validators.py:124` | `check_required_columns`, `find_duplicates`, `find_time_gaps`, `check_hierarchy`, `check_nonnegative`, `check_plan_sums` | Переиспользовать как отдельные проверки |
| `export` | `planner.py:171` | `handle_export` | Тонкий слой CLI |
| `export` | `workflow.py:200` | `run_export` | Переиспользовать как оркестратор |
| `export` | `storage.py:485` | `write_excel` | Классический путь; при объединении обернуть вместе с `write_excel_book` |
| `полный цикл` | `workflow.py:363` | `run_full_cycle` | Переиспользовать только из GUI; отдельной CLI-команды нет |
| GUI | `gui.py` | `App._run_command`, `App._run_ml_command`, `App._run_full_cycle`, `App._open_dashboard`, `App._sync_dashboard_run_selector`, `dashboard_sections` | Тонкий слой над `workflow.py`; восемь пронумерованных ML-кнопок с подсказками, нативный дашборд в `Toplevel` со светлой темой, семью вкладками (первая — обзор с графиками и разбором причин высокого WAPE), KPI-карточками, списком `Запуск` для переключения `run_id`, поиском/сортировкой и `tk.Canvas`-графиками |
| `ml-features` | `planner.py:177` | `handle_ml_features` | Тонкий слой CLI; расчёт делегирован в `workflow.run_ml_features` |
| `ml-features` | `workflow.py:212` | `run_ml_features` | Переиспользовать как ML-оркестратор; источник и `metric` берутся из конфигурации при отсутствии флагов |
| `ml-features` | `src/features.py:157` | `run_features` | Публичная обёртка: point-in-time признаки и `features_schema.json`; без сэмплирования |
| `ml-features` | `ml/features.py:960` | `feature_dataset_run` | Standalone-диагностика; не использовать в CLI-пути из-за `limit_entities` и отсутствия схемы |
| `ml-features` | `ml/features.py:46`, `ml/features.py:148`, `ml/features.py:552`, `ml/features.py:770`, `ml/features.py:799` | `read_ml_fact`, `prepare_panel`, `build_features`, `prepare_training_data`, `make_feature_matrix` | Переиспользовать в `ml-train`, `ml-predict` и `src.features`; `build_features` регистрирует `features.entity_ids` и опциональные P3 spike-признаки |
| `ml-features` | `ml/features.py:855` | `extend_future_panel` | Переиспользовать для будущей панели прогноза; `limit_entities` оставить только в standalone-диагностике |
| `ml-hierarchical` | `ml/hierarchical.py:69`, `ml/hierarchical.py:220` | `aggregate_weekly_frame`, `disaggregate_forecast` | Только для `configs/model_hierarchical.yaml`: недельная агрегация `Клиент × Номенклатура`, доли адресов/дней и развёртка 42 дней |
| `ets-benchmark` | `workflow.py`, `src/ets.py` | `run_ml_ets`, `run_ets`, `_prepare_source` | Бенчмарк/fallback: недельная агрегация, ETSModel по сериям, метрики на фолдах LightGBM; для иерархических run факт агрегируется до адреса `"Все"`, несовпадение конфига — ошибка до фолдов |
| `lgbm-train-evaluate` | `src/lgbm.py` | `run_lgbm` | Единый прогон: grid из конфига, rolling-origin, метрики и bootstrap, `params.json` |
| `leakage-audit` | `src/audit.py` | `run_audit`, `assert_downstream_allowed` | Файл подтверждений: `data/audits/<run_id>_post_hoc_confirmation.json`; отчёт: `data/audits/<run_id>_leakage.json` |
| `forecast-reconcile` | `src/forecast.py`, `src/reconcile.py` | `run_forecast`, `reconcile_forecast` | `forecast_6w.parquet`, `reconciliation_check.json`, статус `draft`; `post_hoc.require_audit=true` включает жёсткий audit-gate |
| `registry` | `src/registry.py` | `register_run`, `add_artifact`, `add_metric`, `add_decision`, `update_latest`, `check_acceptance` | Манифест с хешами входа/конфига/кода/окружения; `FAIL` без манифеста; `PENDING` для обученной модели без прогноза |
| `report` | `src/report.py`, `src/templates/report.md.j2`, `src/templates/report.html.j2` | `generate_report` | `data/reports/<run_id>.md` и `.html`; inline `plotly.js`, пометки `[НЕ ПРОВЕРЕНО]`/`[ИЛЛЮСТРАТИВНО]`, без внешних запросов |
| `dashboard` | `src/dashboard.py`, `src/dashboard_data.py`, `src/dashboard_view.py`, `src/templates/dashboard.html.j2`, `src/report.py` | Streamlit-страницы, `build_dashboard_context`, `generate_static_dashboard`, `workflow.load_dashboard`, `workflow.export_dashboard`, чистые хелперы `dashboard_view` (`wape_cause_rows`) | Общий контекст для Streamlit, автономного HTML и Tkinter-GUI; блок «Почему WAPE высокий» строится один раз в `build_dashboard_context`; выбор `run_id` в сайдбаре Streamlit (подпись `run_option_label`) и списке `Запуск` Tkinter; `streamlit run src/dashboard.py` на `127.0.0.1`; HTML fallback `python -m src.report --static-dashboard` → `data/reports/dashboard.html` |
| `prefect-flow` | `src/flow.py` | `ml_demo`, `ingest_task`, `features_task`, `lgbm_train_task`, `ets_task`, `audit_task`, `evaluate_task`, `forecast_task`, `reconcile_task`, `registry_fix_task`, `report_task`, `dashboard_refresh_task` | Запуск `python -m src.flow --src <файл>`; кэш `data/flow_cache/`, реестр `data/registry.sqlite`, отчёты `data/reports/`, dashboard `data/dashboard.json` |
| `ml-train` | `planner.py` | `handle_ml_train` | Делегирует в `workflow.run_ml_train`; `--as-of` |
| `ml-train` | `workflow.py` | `run_ml_train` | Переиспользовать как ML-оркестратор |
| `ml-train` | `ml/train.py:270` | `train_run` | Публичная точка входа; `as_of` применяется до хеша/`run_id` |
| `ml-train` | `ml/splits.py:35`, `ml/splits.py:127`, `ml/splits.py:108` | `rolling_origin_folds`, `inner_tuning_folds`, `select_fold` | Переиспользовать для нарезки фолдов; обернуть общую проверку пересечений |
| `ml-ets` | `planner.py` | `handle_ml_ets` | Делегирует в `workflow.run_ml_ets`; `--run-id`, `--input`, `--config` |
| `ml-ets` | `workflow.py` | `run_ml_ets` | Тяжёлый ML-оркестратор; регистрирует `_ets.json` в реестре |
| `ml-ets` | `src/ets.py` | `run_ets` | Прогресс по фолдам; полный ETS-бенчмарк и прогноз |
| `ml-evaluate` | `planner.py` | `handle_ml_evaluate` | Делегирует в `workflow.run_ml_evaluate` |
| `ml-evaluate` | `workflow.py` | `run_ml_evaluate` | Переиспользовать как ML-оркестратор |
| `ml-evaluate` | `ml/evaluate.py:224` | `evaluate_run` | Переиспользовать как публичную точку входа этапа |
| `ml-evaluate` | `ml/evaluate.py:33`, `ml/evaluate.py:42`, `ml/evaluate.py:48`, `ml/evaluate.py:54`, `ml/evaluate.py:66` | `wape`, `mae`, `rmse`, `mase`, `interval_coverage` | Переиспользовать в обучении вместо прямого расчёта метрик |
| `ml-evaluate` | `ml/evaluate.py` | `_segment_summary`, `_kg_comparison`, `_write_metric_choice` | Сегментный WAPE, сравнение шт/кг и артефакты |
| `ml-monthly-backtest` | `planner.py`, `workflow.py`, `ml/monthly.py` | `handle_ml_monthly_backtest`, `run_ml_monthly_backtest`, `run_monthly_backtest` | KPI `портфель × месяц` на агрегированном факте; оба WAPE < 5%, `категория × месяц` — диагностика; реестр не меняется |
| `ml-metric-choice` | `planner.py`, `workflow.py`, `ml/evaluate.py` | `handle_ml_metric_choice`, `run_ml_metric_choice`, `write_metric_choice_from_runs` | Сравнение двух оценённых запусков без переобучения |
| `ml-predict` | `planner.py` | `handle_ml_predict` | Делегирует в `workflow.run_ml_predict`; `--as-of` |
| `ml-predict` | `workflow.py` | `run_ml_predict` | Переиспользовать как ML-оркестратор |
| `ml-predict` | `ml/predict.py:184` | `predict_run` | Публичная точка входа; предупреждает о расхождении с датой обучения |
| `ml-predict` | `ml/ensemble.py` | `select_weight`, `read_ets_forecast`, `blend_forecast` | Ансамбль ETS и LightGBM по недельным строкам после контроля суммы |
| `ml-predict` | `ml/predict.py:47`, `ml/predict.py:149`, `ml/predict.py:126` | `parse_horizon_days`, `_future_one_day`, `_convert_primary` | Переиспользовать внутри `predict_run`; обернуть вместе с `ml.export._horizon_token` |
| `ml-audit` | `planner.py` | `handle_ml_audit` | Делегирует в `workflow.run_ml_audit` |
| `ml-audit` | `workflow.py` | `run_ml_audit` | Переиспользовать как ML-оркестратор |
| `ml-audit` | `ml/leakage_audit.py:154` | `audit_run` | Переиспользовать как публичную точку входа этапа |
| `ml-audit` | `ml/leakage_audit.py:46`, `ml/leakage_audit.py:69`, `ml/leakage_audit.py:95`, `ml/leakage_audit.py:117` | `_point_in_time`, `_target_leakage`, `_group_overlap`, `_post_hoc` | Переиспользовать как проверки; пока не вынесены в общий аудитный helpers-слой |
| `ml-export` | `planner.py` | `handle_ml_export` | Делегирует в `workflow.run_ml_export` |
| `ml-export` | `workflow.py` | `run_ml_export` | Переиспользовать как ML-оркестратор |
| `ml-export` | `ml/export.py:445` | `export_run` | Переиспользовать как публичную точку входа этапа |
| `ml-export` | `ml/export.py:139`, `ml/export.py:153`, `ml/export.py:173` | `_blank_fact_frame`, `_fact_frame_from_ml`, `_fact_frame_from_classic` | Обернуть в один fact-format helper с общим `fact_header` |
| `ml-export` | `storage.py:496` | `write_excel_book` | Переиспользовать для атомарной записи XLSX |
| данные | `storage.py:81`, `storage.py:116` | `load_config`, `load_yaml_config` | Переиспользовать; при необходимости обернуть общую проверку файла и секций |
| данные | `storage.py:370`, `storage.py:385`, `storage.py:404`, `storage.py:415`, `storage.py:434` | `read_json`, `write_text_atomic`, `read_parquet`, `write_parquet_atomic`, `write_json_atomic` | Переиспользовать вместо локальных read/write в ML-модулях |
| чистка факта (вне CLI) | внешний `clean_fact.py:28`, `clean_fact.py:35`, `clean_fact.py:69`, `clean_fact.py:80`, `clean_fact.py:85`, `clean_fact.py:90` | `load_fact`, `mark_exclusions`, `clean_fact`, `baseline_subset`, `ml_subset`, `calc_under_total` | Переиспользовать как исходную логику, если появится команда очистки; обернуть в `workflow` и `storage` |
| чистка факта (вне CLI) | внешний `run_clean.py:17`, `run_clean.py:28`, `run_clean.py:41`, `run_clean.py:51` | `ensure_xlsx`, `xlsx_to_csv_stream`, `save_table`, `main` | Обернуть как standalone-утилиту; не смешивать с CLI-командами планировщика |

## Уже переиспользуемые функции

| Функция | Где определена | Кто вызывает |
|---|---|---|
| `read_fact` | `storage.py:312` | `workflow.run_ingest`, `ml.features.read_ml_fact` |
| `resolve_metric` | `storage.py:151` | `baseline.build_baseline`, `validators.metric_values`, `ml.export` |
| `numeric_series`, `datetime_series` | `storage.py:194`, `storage.py:206` | `baseline.build_baseline`, `validators`, `ml.features.read_ml_fact` |
| `write_json_atomic` | `storage.py:434` | все `workflow.run_*`, `storage.save_version`, ML-этапы |
| `read_json`, `read_parquet` | `storage.py:370`, `storage.py:404` | ML-оценка, прогноз, аудит, экспорт |
| `write_parquet_atomic`, `write_text_atomic` | `storage.py:415`, `storage.py:385` | `ml.features`, `ml.train`, `ml.predict` |
| `resolve_writable` | `storage.py:63` | `ml.train.train_run`, `ml.predict.predict_run`, `ml.export.export_run` |
| `next_version_id`, `save_version`, `load_version` | `storage.py:456`, `storage.py:463`, `storage.py:476` | `workflow.run_forecast`, `workflow.run_export` |
| `apply_indices` | `seasonality.py:81` | `seasonality.build_forecast` |
| `make_result`, `parameter` | `workflow.py:26`, `workflow.py:44` | все `workflow.run_*`, `workflow.run_full_cycle` |
| `load_config`, `load_yaml_config` | `storage.py:81`, `storage.py:116` | CLI, GUI и все ML-модули |
| `read_ml_fact`, `prepare_panel`, `build_features`, `prepare_training_data`, `make_feature_matrix` | `ml/features.py:46`, `ml/features.py:148`, `ml/features.py:552`, `ml/features.py:770`, `ml/features.py:799` | `feature_dataset_run`, `train_run`, `predict_run` |
| `limit_entities`, `extend_future_panel`, `category_levels`, `parse_as_of` | `ml/features.py:315`, `ml/features.py:855`, `ml/features.py:823`, `ml/features.py:30` | `ml-features`, `ml-train`, `ml-predict` |
| `resolve_grain`, `_one_to_one`, `_store_format_group` | `ml/features.py` | `build_features`; grain,categorical context, dedup `Юр.лицо` |
| `is_hierarchical`, `hierarchical_settings`, `aggregate_weekly_frame`, `disaggregate_forecast` | `ml/hierarchical.py:18`, `ml/hierarchical.py:13`, `ml/hierarchical.py:69`, `ml/hierarchical.py:220` | `ml.train`, `ml.predict` |
| `rolling_origin_folds`, `inner_tuning_folds`, `select_fold` | `ml/splits.py:35`, `ml/splits.py:127`, `ml/splits.py:108` | `ml.train`, `ml.leakage_audit` |
| `rolling_origin_monthly_folds`, `_full_months`, `_monthly_series` | `ml/splits.py`, `ml/monthly.py` | `ml.monthly`; месячный KPI считается только по полным календарным месяцам |
| `wape`, `mae` | `ml/evaluate.py:33`, `ml/evaluate.py:42` | `ml.train`, `ml.evaluate` |

## Где есть дублирование

| Область | Дублирование | Рекомендуемая обёртка |
|---|---|---|
| Конфиг | `storage.load_config` и `storage.load_yaml_config` повторяют проверку файла и обязательных секций | Общий helper проверки пути/секций |
| Атомарная запись | `mkstemp + os.replace` повторён в `write_text_atomic`, `write_parquet_atomic`, `write_json_atomic`, `write_excel_book` | Один низкоуровневый atomic-write helper |
| Экспорт | `workflow.run_export` использует `storage.write_excel`, ML — `storage.write_excel_book` | Единый вход экспорта XLSX |
| Даты | Канонический `storage.datetime_series` есть, но `seasonality` и `disaggregate` вызывают `pd.to_datetime` напрямую | Использовать `datetime_series` |
| Числа | `storage.numeric_series` есть, но `seasonality` и `disaggregate` повторно делают `astype(float)` | Использовать `numeric_series` с единой политикой `NaN` |
| Колонки | `storage.missing_columns` и `validators.check_required_columns` дублируют перебор `required_columns` | Общий helper для отсутствующих колонок |
| Метрика | `storage.resolve_metric`, `ml.features.resolve_metric_column`, `ml.export._metric_header` — три маппинга | Централизованный resolver метрики и заголовка |
| Пути планов | `workflow.run_forecast`/`run_disaggregate` строят имена файлов вручную, `validators.check_plan_sums` читает фиксированные пути из конфига | Общий helper путей forecast/plan |
| Валидация | `--check` ограничивает только имена, но `build_validation_report` всегда выполняет все проверки | Передавать `requested` в отчёт или явно документировать поведение |
| ML run_id | `_resolve_run_id` продублирован в `evaluate.py:213`, `predict.py:63`, `leakage_audit.py:23`, `export.py:65` | Общий resolver в `ml/artifacts.py` |
| Experiments | `_load_experiments` продублирован в `train.py:259` и `evaluate.py:360` | Общий reader `experiments.json` |
| Сэмплирование | `ml.features.limit_entities` и `ml.train._stratified_sample` применяются последовательно | Один вход ограничения/выборки |
| `as_of` | Проверка «дата среза позже данных» есть в `features.prepare_panel`, `train_run`, `predict_run`; GUI передаёт одну дату во все ML-команды | Общий validator `as_of` и отображение расхождения с обучением |
| Censoring | Флаг `censored` создаётся в `prepare_panel`, но обучение фильтрует по дате/лагам отдельно | Использовать колонку `censored` как единый источник |
| Метрики | `evaluate._metric_set` не используется в `train_run`, где `wape`/`mae` считаются напрямую | Переиспользовать `_metric_set` |
| Aliases | `evaluate.SEGMENT_ALIASES`/`normalize_segments` и `predict.LEVEL_ALIASES`/`_normalize_levels` почти одинаковы | Общий alias-normalizer |
| Горизонт | `predict.parse_horizon_days` принимает `6w/42d/int`, `ml.export._horizon_token` — только `Nw` | Общий parser horizon |
| Fact-format | `_fact_frame_from_ml` и `_fact_frame_from_classic` отдельно строят одну и ту же шапку | Общий fact-frame builder |
| Артефакты | Каждый ML-модуль вручную собирает пути `models/<run_id>`, `evaluations`, `audits`, `forecasts` | Общий helper путей run/artifact |

## Частично реализованное и нереализованное

- `ml-features` сохраняет `features.parquet`, `feature_registry.json` и
  `features_schema.json`, но `ml-train` не читает их: он заново читает исходный
  факт и строит признаки.
- `model.yaml` задаёт `acceptance`, но ML-код не применяет пороги приёмки.
  `reconciliation` теперь применяется в `src.reconcile` (`top_down_proportional`,
  допуск `hierarchy_tolerance`).
- `src.forecast.run_forecast` при `features.post_hoc.require_audit=true`
  читает `data/audits/<run_id>_leakage.json` (или запускает аудит) и вызывает
  `assert_downstream_allowed`: `FAIL` блокирует прогноз.
- Часть ключей `model.yaml` не используется в коде: `target.column`,
  `target.source_column`, `target.aggregation`,
  `model.include_promo`, `features.promo.known_at_planning`,
  `post_hoc.require_audit`, `metrics.primary/secondary`,
  `paths.latest_forecast`, `model.candidate`.
  `forecast.interval_level`, `forecast.residual_quantiles` и
  `forecast.history_window_days` используются `src.forecast`.
  `features.forbidden` и `features.no_global_aggregates` уже проверяются
  `src.features`, `paths.features_schema` используется для схемы.
- `ml-audit` проверяет утечки эвристически: `_target_leakage` в основном ищет
  строковые совпадения, `_point_in_time` доверяет реестру, внутренние
  tuning-фолды не аудируются.
- `ml-export` подставляет заглушки, если `ml-evaluate` или `ml-audit` не
  выполнялись; автоматического пересчёта нет.
- `run_clean.py` создаёт `cleaned_fact.parquet` и `excluded_rows`, но не является
  подкомандой `planner.py`; каталог проекта ожидает этот файл как вход ML.
- `DEMO_ML.md` описывает ML-цикл без `ml-export`; как источник для карты он
  использован только для сверки статусов, а не как описание текущего CLI.
