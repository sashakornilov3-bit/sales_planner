# Pooled seasonality ablation (v2, horizon 1..6) — 5605b4cdab3c

> Конвенция: `ΔWAPE_pp = WAPE_new − WAPE_base` (отрицательное = улучшение). Horizon 1..6, schema v2.

## 1) Диагностика weekofyear_cat (почему нулевой эффект)

| Проверка | Значение |
|---|---|
| declared categorical_feature | yes |
| dtype train/test | category / category (aligned) |
| name match | weekofyear_cat (добавлен) ; weekofyear (numeric) уже был в базе |
| gain_mean (4 folds) | 0.0 |
| splits_sum (4 folds) | 0 |
| ΔWAPE new-base (ALL_1_6) | 0.000188 п.п. |
| 95% CI | [-0.009850, 0.011176] |

**Вердикт: NOT CONSUMED.** gain=0, splits=0 во всех фолдах. Признак не использован деревьями (дублирует существующий `weekofyear` numeric). Околонулевой эффект/CI — следствие отсутствия потребления, не доказательство бесполезности календарной сезонности.

## 2) Покрытие lag_52 / yoy_ratio (по фолдам и неделям горизонта)

| column | horizon_week | non_null_share_mean |
|---|---:|---:|
| lag_52 | 1 | 0.8313 |
| lag_52 | 2 | 0.8325 |
| lag_52 | 3 | 0.8342 |
| lag_52 | 4 | 0.8359 |
| lag_52 | 5 | 0.8371 |
| lag_52 | 6 | 0.8399 |
| yoy_ratio | 1 | 0.5406 |
| yoy_ratio | 2 | 0.5363 |
| yoy_ratio | 3 | 0.5318 |
| yoy_ratio | 4 | 0.5317 |
| yoy_ratio | 5 | 0.5303 |
| yoy_ratio | 6 | 0.5312 |

- `lag_52`: 83.1–84.0% non-null (**>=50%**, тест не маломощный по покрытию).
- `yoy_ratio`: 53.0–54.1% non-null (**borderline >50%**, мощность ограничена; рычаг не закрывать только по этому тесту).

## 3) Абляция (one-by-one, pooled, train-only, smoothing to global prior m=20)

| Ablation | WAPE base % | WAPE new % | ΔWAPE pp (new-base) | 95% CI | CI excl 0 |
|---|---:|---:|---:|---:|:---:|
| +weekofyear_cat | 56.2570 | 56.2570 | 0.0002 | [-0.0098, 0.0112] | no |
| +lag_52 | 56.2570 | 56.6834 | 0.4226 | [-0.0605, 0.9190] | no |
| +yoy_ratio | 56.2570 | 56.6902 | 0.4279 | [-0.0616, 0.8731] | no |
| +cat_iso_week_median | 56.2570 | 56.2570 | 0.0002 | [-0.0098, 0.0112] | no |
| +cat_iso_week_mean | 56.2570 | 56.2570 | 0.0002 | [-0.0098, 0.0112] | no |
| +grp_iso_week_median | 56.2570 | 56.2570 | 0.0002 | [-0.0098, 0.0112] | no |
| +cat_horizon_week_median (past-folds map) | 56.2570 | 56.2570 | 0.0002 | [-0.0098, 0.0112] | no |

## 4) Consumption (gain/splits)

| ablation | feature | gain_mean | splits_sum | verdict |
|---|---|---:|---:|---|
| +cat_iso_week_mean | cat_iso_week_mean | 0.00 | 0 | NOT_CONSUMED |
| +cat_iso_week_median | cat_iso_week_median | 0.00 | 0 | NOT_CONSUMED |
| +grp_iso_week_median | grp_iso_week_median | 0.00 | 0 | NOT_CONSUMED |
| +lag_52 | lag_52 | 8251.07 | 1964 | CONSUMED |
| +weekofyear_cat | weekofyear_cat | 0.00 | 0 | NOT_CONSUMED |
| +yoy_ratio | yoy_ratio | 10208.19 | 2653 | CONSUMED |
| +cat_horizon_week_median | cat_horizon_week_median | 0.00 | 0 | NOT_CONSUMED (fold 1) |
| +cat_horizon_week_median | cat_horizon_week_median | 0.00 | 0 | NOT_CONSUMED (fold 2) |
| +cat_horizon_week_median | cat_horizon_week_median | 0.00 | 0 | NOT_CONSUMED (fold 3) |
| +cat_horizon_week_median | cat_horizon_week_median | 0.00 | 0 | NOT_CONSUMED (fold 4) |

## 5) Вывод (раздельно entity vs pooled)

- **Entity-level сезонность (предыдущий отчёт):** entity×ISO-week median как признак/маршрут — не дал выигрыша; raw feature ухудшал WAPE. lag_52/yoy_ratio потреблялись (gain>0) но не улучшили WAPE (CI включает 0).
- **Pooled уровень (этот отчёт):** категория×ISO-week median/mean, группа×ISO-week median, категория×неделя-горизонта (past-folds mapping) — **NOT CONSUMED** (gain=0, splits=0), эффекта нет.
- **weekofyear_cat:** NOT CONSUMED (дубль numeric weekofyear).
- **lag_52:** CONSUMED, покрытие 83-84% (достаточно), но ΔWAPE +0.42 п.п. (хуже), CI включает 0 — не улучшает.
- **yoy_ratio:** CONSUMED, покрытие 53-54% (borderline) — тест маломощный; ΔWAPE +0.43 п.п., CI включает 0; рычаг не закрывать только по этому тесту.
- **DoD:** вывод о сезонности сделан раздельно для entity- и pool-уровня. Рычаг сезонности **не закрыт**: pooled признаки не были корректно потреблены (gain/splits=0), yoy_ratio — маломощный по покрытию.
