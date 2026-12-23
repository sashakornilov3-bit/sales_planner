# FINAL REPORT (Sales Planner WAPE improvement program)

## 1. Какая версия/данные проверена
- Repo HEAD: `63dea4938753abb7cc952698be9d38ef8d691951` (локальный checkout), рабочее дерево dirty (незакоммиченные изменения/артефакты).
- Python 3.14.6; pandas 3.1.1; lightgbm 4.7.0; statsmodels 0.15.0; pyarrow 26.0.1.
- Данные (локально): `data/cleaned_fact.parquet`; подтверждающий файл: `Данные для теста.xlsx` (2022-04-01…2023-11-21). Внешний OOT-файл вне workspace не предоставлен.
- Недоступно: независимый внешний OOT-файл/период вне указанных данных; полный fixed-origin parity rerun всех веток.

## 2. Найденные дефекты и исправленные файлы
- [ФАКТ] `ml/features.py`: promo-profile использовал `max_date` известной панели; исправлено на явный `reference_date` (`as_of`/cutoff). Минимальный фикс.
- [ФАКТ] `ml/train.py`: добавлен scaffold `validation.fixed_origin_simulation` (default off) для рекурсивной fold-симуляции (simple + separate_models+none + routing). Полная parity всех веток не закрыта.
- [ФАКТ] `ml/train.py`: добавлены экспериментальные scaffold’ы M01 (`direct_horizon`) и M02 (`per_horizon_models`); не полная origin->lead реализация.
- [ФАКТ] `tests/test_validation_parity.py`: добавлены 2 теста (future-target mutation sanity, deterministic predict sanity).
- [ОГРАНИЧЕНИЕ] Ранее существовавшие dirty changes (GUI/config/docs/reports/scripts) не откатывались.

## 3. Схема честного backtest и тестовые доказательства
- Схема: rolling-origin, 4 folds, horizon 1..6 недель, P3 client×SKU×week, as_of фиксирован.
- Тесты: 27 таргетных OK (`test_validation_parity`, `test_features`, `test_ml_train_window`); полный suite ранее 262 OK / 1 skipped.
- Feature mutation sanity: past features не меняются при мутации future target после cutoff (0 changed cells).
- [ФАКТ] Fixed-origin simulation (recursive lag substitution) запущена на baseline test-file: run `e81f8f09c545` (config `exp_baseline_sim_testfile.yaml`) pooled WAPE **0.521212** vs old-eval baseline `0a7232891906` **0.489214** (та же панель). Это подтверждает, что старая fold-оценка была оптимистичной.
- Оставшийся риск: simulation покрывает simple + separate_models+none + routing; не покрывает все ветки (gross/return, promo!=none).

## 4. Baseline и эксперименты (все реальные)

| Версия | Данные/панель | Pooled WAPE | BIAS | ΔWAPE к baseline | Статус |
|---|---|---:|---:|---:|---|
| 523 reference | cleaned_fact, 2024-12-30, 9587, Σ|y| 22,244,399 | 0.623893 | -0.358962 | 0.000 п.п. | REFERENCE |
| 2915e9d5511e 3-bucket | тот же срез | 0.615488 | -0.354437 | -0.840 п.п. | MEASURED, CI crosses 0 |
| 84145b97611a F01 | тот же срез | 0.612822 | -0.352078 | -1.107 п.п. | MEASURED, CI crosses 0 |
| 5af83cd90b52 hurdle CV | тот же срез | 0.624568 | -0.376022 | +0.068 п.п. | NO GAIN |
| 312d6d37cd50 F03a | 9211 rows (другая панель) | 0.656016 | -0.404293 | +3.212 п.п. | NOT COMPARABLE |
| 0a7232891906 baseline testfile | Данные для теста, 2023-11-21, 7936, Σ|y| 15,231,584 | 0.489214 | -0.179366 | 0.000 п.п. | BASELINE (test file) |
| fd90932e0d3c F01 testfile | тот же срез | 0.512805 | -0.157606 | +2.359 п.п. (хуже) | NO_GO confirmation |
| 86426c51039d M01 testfile | тот же срез | 0.489214 | -0.179366 | 0.000 п.п. | NO GAIN |
| c8e6af1879bb M02 testfile | тот же срез | 0.489214 | -0.179366 | 0.000 п.п. | NO GAIN |
| e81f8f09c545 baseline sim (testfile) | тот же срез | 0.521212 | -0.149018 | +3.200 п.п. vs old-eval baseline | MEASURED (fixed-origin sim) |

## 5. Что изменилось в WAPE/BIAS; неопределённость
- На основном срезе F01 дал лучший pooled WAPE (-1.107 п.п. vs 523), но bootstrap 95% CI пересекает 0 ([-0.023645, 0.001917], share_better 95.32%).
- На тестовом файле F01 ухудшил WAPE на +2.359 п.п. относительно baseline.
- M01/M02 scaffold не дали изменения (идентично baseline).
- Подтверждённого устойчивого улучшения нет.

## 6. Оставшиеся ограничения
- Полный fixed-origin parity (общий train-fold simulation==predict для всех веток) не закрыт.
- M01/M02 не реализованы как полноценные origin->lead direct models.
- Только один подтверждающий тестовый файл/срез; нет внешнего OOT.
- Разрывы истории 2022→2024 присутствуют (warning пайплайна).
- Спрос vs отгрузка/промо-план/возвраты — ограничения данных сохраняются.

## 7. Рекомендация
- **Решение:** NO_GO для переключения default/production на F01/2915/M01/M02. HOLD для production switch.
- **Оставить кандидатом для исследования:** baseline `configs/model_hierarchical.yaml` (подтверждён на тестовом файле). F01 — только исследовательский.
- **Следующий короткий эксперимент:** если нужен реальный M01/M02, сначала реализовать origin->lead обучающий датасет и parity test, затем один прогон на `Данные для теста.xlsx` (as_of 2023-11-21) против baseline.

## 8. Артефакты и воспроизведение
- Отчёты: `reports/master_prompt_audit/SOURCE_BASELINE_AUDIT.md`, `validation_parity_report.md`, `feature_analysis.md`, `feature_experiments.csv`, `model_experiments.csv`, `candidate_comparison.md`, `QA_REPORT.md`, `FINAL_REPORT.md`, `EXPERIMENT_LEDGER.csv`, `SHA256SUMS.txt`.
- Bootstrap: `reports/master_prompt_audit/bootstrap_84145_vs_523.json`, `reports/master_prompt_audit/bootstrap_84145_vs_2915.json`.
- Runs (локально): `data/models/523fd779c764/`, `2915e9d5511e/`, `84145b97611a/`, `312d6d37cd50/`, `0a7232891906/`, `fd90932e0d3c/`, `86426c51039d/`, `c8e6af1879bb/`.

Команды воспроизведения (реальные):
```bash
python -m py_compile ml/features.py ml/train.py
python -m unittest tests.test_validation_parity tests.test_features tests.test_ml_train_window -v

# baseline на тестовом файле
python planner.py ml-train --config configs/model_hierarchical.yaml --seed 42 --as-of 2023-11-21 --input "Данные для теста.xlsx"
python planner.py ml-evaluate --run-id <run_id> --segments client,category,region --config configs/model_hierarchical.yaml

# F01 кандидат
python planner.py ml-train --config configs/exp_f01_intermittency.yaml --seed 42 --as-of 2023-11-21 --input "Данные для теста.xlsx"

# M01/M02 scaffold
python planner.py ml-train --config configs/exp_m01_direct_horizon.yaml --seed 42 --as-of 2023-11-21 --input "Данные для теста.xlsx"
python planner.py ml-train --config configs/exp_m02_per_horizon.yaml --seed 42 --as-of 2023-11-21 --input "Данные для теста.xlsx"
```
