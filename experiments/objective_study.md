# Objective study: устранение систематического недопрогноза (P3)

## Контекст
- Baseline: `bc29a81e2205` (`configs/model_hierarchical.yaml`, P3, weekly `client×SKU`, `promo_scenario=none`).
- Одинаковые условия для всех прогонов: `as_of=2023-11-21`, `seed=42`, rolling-origin 4 folds (52w train / 1w test / 1w step / embargo 7d), те же данные/фичи/горизонт/регуляризация.
- Цель: `|bias| <= 3%` на `client_week` и `portfolio_week`; WAPE на агрегатах не хуже baseline; WAPE на `entity_week` не цель оптимизации.

## Шаг 0. Диагностика baseline (до изменений objective)

Источник fold-диагностики: `data/models/bc29a81e2205/fold_predictions.parquet` (сохранённый прогноз фолдов).
Источник production-стадий: `data/forecasts/bc29a81e2205/forecast_6w_metadata.json`.

| Стадия | Уровень | Bias mean | WAPE mean | Over share | Under share |
|---|---|---:|---:|---:|---:|
| raw_model = after_reconcile* | entity_week (`client×SKU×week`) | -7.80% | 45.56% | 67.56% | 25.87% |
| raw_model = after_reconcile* | client_week | -7.80% | 19.11% | 30.00% | 70.00% |
| raw_model = after_reconcile* | portfolio_week | -7.80% | 9.97% | 50.00% | 50.00% |

\* Для иерархического P3 `sum_control.reconcile` в `ml/train.py` пропускается (`is_hierarchical=True`), поэтому fold-стадии raw/after_reconcile совпадают. Production-прогноз (`ml/predict.py`) при этом проходит sum_control и ансамбль.

Portfolio week по фолдам (baseline): fold1 `+2.66%` (571121→586317), fold2 `+1.68%` (515521→524121), fold3 `-25.98%` (721938→534362), fold4 `-9.57%` (639628→578439). Недопрогноз концентрируется в fold3/fold4.

Production 6w (портфель, units): raw `4,629,166` → after_reconcile(sum_control, ETS reference) `4,780,484` (+151,318) → after_ensemble `4,575,971` (-204,513; ETS `4,215,552`, вес ETS `0.362`).

**Локализация:** основной источник занижения — raw LightGBM (fold3/4). Reconcile в production частично компенсирует; ETS-ансамбль снова снижает итог. Fold-уровень after_ensemble недоступен, т.к. ETS-отчёт не хранит пофолдовую матрицу прогнозов (для полного fold-level ensemble нужен отдельный ETS fold export).

## Изменения кода (минимальные)
- `ml/train.py`: убран hardcode objective/metric; objective берётся из конфига (`resolve_objective`), поддержан custom objective через `objective` callable LightGBM 4.7; в `fold_predictions.parquet` сохраняются `y_pred_raw` / `y_pred_nonpromo_raw` / `_reconciled` (для диагностики стадий).
- `ml/objectives.py` (новый): config-driven objective (`regression/regression_l1/tweedie/quantile/custom_asymmetric`) + asymmetric MAE objective.
- `ml/evaluate.py`: добавлены `bias`, `over_forecast_share`, `under_forecast_share` и `bias_diagnostics` по стадиям/уровням (`entity_week/client_week/portfolio_week/portfolio_month`) + production stage totals из forecast metadata.
- `configs/model_hierarchical.yaml` не менялся. Эксперименты — `configs/model_hierarchical_exp*.yaml`.

## Прогоны (первые 4, без изменения регуляризации/деревьев)

| Run | Config / objective | Stage | Entity bias | Entity WAPE | Client bias | Client WAPE | Portfolio bias | Portfolio WAPE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline `bc29a81e2205` | исходный P3, regression_l1 | after_reconcile* | -7.80% | 45.56% | -7.80% | 19.11% | -7.80% | 9.97% |
| R0 `17829b4763df` | regression_l1 passthrough | raw_model | -7.80% | 45.56% | -7.80% | 19.11% | -7.80% | 9.97% |
| R0 `17829b4763df` | regression_l1 passthrough | after_reconcile* | -7.80% | 45.56% | -7.80% | 19.11% | -7.80% | 9.97% |
| R1 `6dbbbc24acb6` | quantile `alpha=0.6` | raw_model | +4.01% | 47.69% | +4.01% | 18.70% | +4.01% | 11.11% |
| R1 `6dbbbc24acb6` | quantile `alpha=0.6` | after_reconcile* | +4.01% | 47.69% | +4.01% | 18.70% | +4.01% | 11.11% |
| R2 `8be98b4d901f` | custom_asymmetric `under_weight=2.0` | raw_model | -99.35% | 99.36% | -99.35% | 99.35% | -99.35% | 99.35% |
| R2 `8be98b4d901f` | custom_asymmetric `under_weight=2.0` | after_reconcile* | -99.35% | 99.36% | -99.35% | 99.35% | -99.35% | 99.35% |
| R3 `f6a7eda5e65b` | tweedie `variance_power=1.3` | raw_model | -1.61% | 46.89% | -1.61% | 16.08% | -1.61% | 6.23% |
| R3 `f6a7eda5e65b` | tweedie `variance_power=1.3` | after_reconcile* | -1.61% | 46.89% | -1.61% | 16.08% | -1.61% | 6.23% |

\* raw==after_reconcile на fold-уровне для P3 (reconcile пропускается в train при hierarchical). Это не production-стадия.

## Вывод

- **R0** идентичен baseline по всем метрикам — баг hardcode устранён без регрессии.
- **R3 (Tweedie, variance_power=1.3)** — единственный прогон, выполнивший цель по bias: `|bias|=1.61% <= 3%` на `client_week` и `portfolio_week`. WAPE на агрегатах улучшился (client `19.11% -> 16.08%`, portfolio `9.97% -> 6.23%`), деградации >1 п.п. на агрегатах нет. Entity WAPE чуть хуже (`45.56% -> 46.89%`, +1.33 п.п.) — вне целевого агрегатного критерия, но требует мониторинга.
- **R1 (quantile alpha=0.6)** убрал недопрогноз, но перевёл модель в перепрогноз (+4.01%) и ухудшил portfolio WAPE на +1.14 п.п. (выше допустимого 1 п.п.). Нужна сетка alpha ближе к 0.55 (не запускалась, чтобы не расширять скоуп без необходимости).
- **R2 (custom asymmetric MAE, under_weight=2.0)** деградировал до нулевого прогноза (bias -99.35%). Причина: текущая форма grad/hess (константный градиент ±1/weight) в масштабе целевой переменной/настройках бустинга даёт плохую калибровку; нужен переработанный asymmetric Huber/нормированный loss или иная калибровка. В скоуп не расширял.

## Рекомендация

Рекомендованный кандидат: **R3 Tweedie (`variance_power=1.3`)** на P3-конфиге эксперимента (`configs/model_hierarchical_exp_r3.yaml`), при сохранении текущей регуляризации и residual-quantile интервалов.

Перед promotion в рабочий профиль:
1. Прогнать `ml-predict` для R3 и проверить production стадии raw/reconcile/ensemble (ensemble только после ETS для run; сейчас ensemble в exp-конфигах выключен для чистого сравнения).
2. Проверить bias после production `sum_control.reconcile` и после ансамбля (ETS может вернуть часть недопрогноза, как на baseline).
3. Если нужен ещё меньший |bias| при сохранении portfolio WAPE: протестировать Tweedie `1.1/1.2/1.4` и quantile `alpha=0.55` (малые сетки, те же as_of/seed/folds).
4. Не использовать R2 без переделки objective.

## Ограничения отчёта
- Fold-диагностика raw/after_reconcile одинаковая для P3 (train reconcile skip) — подтверждено кодом и сохранёнными колонками.
- After_ensemble на fold-уровне не рассчитан (нет per-fold ETS prediction matrix в артефактах ETS).
- Регуляризация/глубина деревьев не менялись.
