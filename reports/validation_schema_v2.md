# Validation schema v2 — horizon 1..6 недель

**schema_id:** `validation_schema_v2_horizon_weeks_1_6` (active)  
**Заменяет:** v1 (`test_window_weeks=1`, horizon=1 неделя) — все прежние цифры (включая run 94046e52179a) помечены как **несравнимые** с v2.

## Настройка
- `test_window_weeks=6`, `horizon_weeks=[1..6]`
- `horizon_week` = относительная неделя от начала test-окна fold (1..N), day-based.
- `rolling_origin`, gap=1 week, step=1 week, n_folds=4, embargo=7 days, min_train=52 weeks.
- Новый `schema_id` обязателен (зафиксирован в `configs/model_hierarchical.yaml` и `reports/validation_schema_v2.json`).

## Базовые линии (run 5605b4cdab3c, as_of=2024-11-18, seed=42, config hierarchical)

Метрики по неделям горизонта (WAPE/BIAS/fill_rate). Источник: `reports/metrics_by_horizon_week.csv`.

| horizon_week | model | WAPE | BIAS | fill_rate % | sum_actual | sum_pred |
|---:|---|---:|---:|---:|---:|---:|
| 1 | lgbm | 0.5607 | -0.1685 | 83.15 | 2,421,119 | 2,013,081 |
| 1 | naive_last_week | 0.8200 | +0.0352 | 100.00 | 2,421,119 | 2,506,391 |
| 1 | seasonal_median_entity_week | 1.1780 | +0.1039 | 100.00 | 2,421,119 | 2,672,628 |
| 2 | lgbm | 0.5723 | -0.2379 | 76.21 | 2,587,785 | 1,972,268 |
| 2 | naive_last_week | 0.9018 | -0.0315 | 96.85 | 2,587,785 | 2,506,391 |
| 2 | seasonal_median_entity_week | 1.1770 | +0.0369 | 100.00 | 2,587,785 | 2,683,358 |
| 3 | lgbm | 0.5914 | -0.2153 | 78.47 | 2,563,628 | 2,011,693 |
| 3 | naive_last_week | 0.9397 | -0.0223 | 97.77 | 2,563,628 | 2,506,391 |
| 3 | seasonal_median_entity_week | 1.1902 | +0.0472 | 100.00 | 2,563,628 | 2,684,554 |
| 4 | lgbm | 0.5610 | -0.2062 | 79.38 | 2,529,184 | 2,007,733 |
| 4 | naive_last_week | 0.9502 | -0.0090 | 99.10 | 2,529,184 | 2,506,391 |
| 4 | seasonal_median_entity_week | 1.1861 | +0.0505 | 100.00 | 2,529,184 | 2,656,782 |
| 5 | lgbm | 0.5477 | -0.2141 | 78.59 | 2,568,942 | 2,018,948 |
| 5 | naive_last_week | 0.8853 | -0.0243 | 97.57 | 2,568,942 | 2,506,391 |
| 5 | seasonal_median_entity_week | 1.1547 | -0.0040 | 99.60 | 2,568,942 | 2,558,716 |
| 6 | lgbm | 0.5650 | -0.2334 | 76.66 | 2,670,873 | 2,047,380 |
| 6 | naive_last_week | 0.8560 | -0.0616 | 93.84 | 2,670,873 | 2,506,391 |
| 6 | seasonal_median_entity_week | 1.1065 | -0.0036 | 99.64 | 2,670,873 | 2,661,288 |
| ALL_1_6 | lgbm | 0.5664 | -0.2132 | 78.68 | 15,341,531 | 12,071,103 |
| ALL_1_6 | naive_last_week | 0.8925 | -0.0198 | 98.02 | 15,341,531 | 15,038,346 |
| ALL_1_6 | seasonal_median_entity_week | 1.1649 | +0.0375 | 100.00 | 15,341,531 | 15,917,326 |

## Ограничения / примечания
- **ETS entity-level по неделям горизонта не рассчитан** (дорого по времени); в train-логе есть только aggregate ETS по фолдам (top-level). Для полного ETS baseline нужен отдельный `ml-ets` прогон на v2-run.
- `naive_last_week` = последнее наблюдаемое значение entity в train (no leakage). `seasonal_median_entity_week` = медиана entity×ISO-week по train (no leakage).
- `fill_rate = min(1, Σŷ/Σy)*100%` (coverage proxy, не сервисная метрика).
- **Продуктовый 6-недельный план не заявляется качественным без этих метрик.** v1-метрики (1 неделя) не являются доказательством качества на 6-недельном горизонте.
