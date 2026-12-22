# Config/metric hygiene — 523fd779c764

## 1) Ensemble serve skew (устранено в конфиге)
- **Было:** `configs/model_hierarchical.yaml` имел `forecast.ensemble.enabled=true, weight_mode=validation`. При прогнозе run 523fd779c764 ETS-отчёт отсутствовал (`data/evaluations/523fd779c764_ets.json`), поэтому прогноз был выполнен с ручным override (`ensemble.enabled=false`) — это operational serve skew.
- **Сделано:** в `configs/model_hierarchical.yaml` зафиксировано `forecast.ensemble.enabled=false` (weight_mode сохранён, но ансамбль выключен). Прогноз теперь воспроизводится без ручного override.
- **Метрики пересняты:** `python -m ... run_ml_evaluate(config_path='configs/model_hierarchical.yaml', run_id='523fd779c764')` выполнен после фикса. Оценка (fold WAPE/MASE) считается по LGBM fold predictions и не зависит от ETS ensemble; метрики соответствуют сконфигурированному пайплайну.
- **Ограничение:** ETS/ensemble A/B не посчитан (нет ETS отчёта). Это зафиксировано, не скрыто.

## 2) Персистенция флага цензуры
- **Было:** `features.parquet` и `fold_predictions.parquet` не содержали `is_censored` (в коде было поле `censored`, но не сохранялось как явный контрактный флаг в fold_predictions).
- **Сделано (код):** `ml/features.py` теперь пишет `is_censored` (bool) вместе с `censored`; `ml/train.py` сохраняет `is_censored`/`censored` в `fold_predictions.parquet`.
- **Сделано (артефакты 523fd779c764):** backfill `is_censored` в `data/models/523fd779c764/features.parquet` и `fold_predictions.parquet` детерминированно по правилу `Дата > (as_of - censoring_days)`, as_of=2024-12-30, censoring_days=7. Пересчёт модели не выполнялся.
- **Вклад 7-дневной цензуры:** 0.0 п.п. (0/9587 строк валидации попадают в censored tail; validation window заканчивается 2024-12-03). См. `reports/523fd779c764/censoring_persistence.json`.

## 3) Сверка сумм вкладов / определение pooled WAPE
- **Каноническое определение (primary):** `POOLED_WAPE = Σ|y_true_nonpromo − y_pred_nonpromo_raw| / Σ|y_true_nonpromo| * 100` по всем строкам fold_predictions (все фолды вместе). Знаменатель = `Σ|y|`.
- **Каноническое значение 523fd779c764:** **62.389258%** (BIAS -35.8962%, Σ|y|=22,325,098, Σ|e|=13,878,895.0). См. `reports/523fd779c764/pooled_metrics_fixed.json`.
- **Secondary:** unweighted mean fold WAPE = 62.3239% (не primary).
- **Расхождение 62.39 vs 62.27:** 62.39% — корректный pooled WAPE (артефакты). 62.27% — ошибка ручной записи в чате (опечатка/транскрипция), не расхождение знаменателя. В `run_comparability.md`/`pooled_metrics.json` зафиксировано корректное 62.3893%.
- **Identity:** WAPE = nonzero_component_pp + dust_component_pp (residual 0) — подтверждено.

## DoD
- Метрики воспроизводимы из сконфигурированного пайплайна без ручных override (ensemble отключён в конфиге; оценка переснята).
- Флаг цензуры персистится в коде и backfilled в артефактах run; вклад цензуры пересчитан (0.0 п.п.).
- Определение pooled WAPE зафиксировано; расхождение 62.39/62.27 объяснено (chat typo, не denominator).
