# Validation Parity Report (Stage 02)

## Scope
Проверка текущего кода на дефекты fixed-origin/backtest parity из master prompt. Полный refactor recursive->direct не выполнялся.

## Проверенные дефекты

### 1. Features до split / future leakage
- [ФАКТ] `train_run` строит features один раз (`build_features`) на панели, затем режет на folds (`rolling_origin_folds`/`select_fold`).
- [ФАКТ] В `ml/features.py` lag/rolling считаются через `_grouped_shift` и rolling по сдвинутому значению (`shift(1)` перед rolling) — point-in-time на уровне строки.
- [ФАКТ] Мутационный тест: при замене target после cutoff прошлые feature-строки не изменились (`changed_cells_in_past_features=0`, past_rows=30, future_rows=4). Тест: `tests/test_validation_parity.py`.
- [ИНТЕРПРЕТАЦИЯ] Это ослабляет заявленный дефект “lag/rolling validation rows depend on future window facts” для текущей реализации признаков; риск остаётся для глобальных/профильных агрегатов.

### 2. Promo profile
- [ФАКТ] `_historical_promo_profile` использовал `max_date` известной панели (`known[DATE].max()`).
- [ФАКТ] Минимальная правка: добавлен `reference_date` (default None для совместимости) в `_historical_promo_profile`/`add_promo_profile`; вызовы передают `as_of`/cutoff/max-date панели явно. Это делает reference явным и предотвращает использование known-строк позже reference_date.
- [ОГРАНИЧЕНИЕ] Профиль всё ещё глобальный на окно истории (не per-row/per-origin simulation), но ограничен reference_date.

### 3. Recursive forecast
- [ФАКТ] `ml/predict.py` формирует прогноз рекурсивно: цикл по будущим периодам, `_future_one_day(...)`, запись предсказания в рабочую панель.
- [ОГРАНИЧЕНИЕ] Это соответствует master prompt (существующий механизм). Direct model не реализована (Stage 04).

### 4. Hurdle parity
- [ФАКТ] Hurdle применяется в predict при наличии `model_hurdle.txt`.
- [ФАКТ] В train CV hurdle применяется только при `model.hurdle.apply_in_cv=true` (локальный патч). Default=false.
- [ОГРАНИЧЕНИЕ] Для старых/дефолтных hurdle-конфигов CV может не отражать predict-postprocess. Нужен включённый `apply_in_cv` и тест.

### 5. Reproducibility / sanity
- [ФАКТ] Полный unit suite (ранее в сессии): 262 OK, 1 skipped.
- [ФАКТ] `tests/test_validation_parity.py`: 2 OK (future-target mutation sanity + deterministic predict parity sanity).
- [ФАКТ] `tests/test_features.py`: 21 OK после правки promo-profile reference_date.

## Gate 02 статус
- PASS (практический, с ограничением): point-in-time mutation sanity + deterministic predict sanity + green tests; promo-profile ограничен reference_date.
- PASS (код): добавлен `validation.fixed_origin_simulation` (default off) в `ml/train.py` — рекурсивная fold-симуляция (предыдущие test-недели получают прогноз, не факт) для single-model и separate_models+none (включая routing 3-bucket) путей.
- HOLD: simulation-path не покрывает все ветки (separate gross/return, promo!=none, некоторые комбинации); не выполнен полный пересчёт baseline/candidate с `fixed_origin_simulation=true` (дорого); нет parity-теста “fold-sim == predict” end-to-end на реальном run.
- NOT_MEASURED: влияние fixed_origin_simulation на pooled WAPE (не запускался тяжёлый rerun).

## Изменения
- `ml/features.py`: `reference_date` для promo-profile.
- `ml/train.py`: fixed-origin simulation scaffold/helper + wiring (single-model, separate_models+none, routing).
- `tests/test_validation_parity.py`: 2 теста.

## Минимальные следующие изменения (если разрешено)
1. Вынести общий step-forecast path для train-fold simulation и predict (без второго алгоритма).
2. Сделать promo_profile reference_date параметром (as_of/cutoff).
3. Добавить тест parity “same history/model/config => same predictions” и future-mutation на predict path.
4. Пересчитать baseline на том же контракте.
