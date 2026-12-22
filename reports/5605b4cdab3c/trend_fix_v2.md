# Trend/drift fix v2 — 5605b4cdab3c (horizon 1..6)

> **Schema:** validation_schema_v2_horizon_weeks_1_6 (test_window_weeks=6, horizon 1..6).
> **v1 numbers are v1-only and incomparable:** previous drift-fix (run 94046e52179a, test_window_weeks=1) is marked v1-only; do not compare directly.
> **Конвенция:** `ΔWAPE_pp = WAPE_new − WAPE_base` (отрицательное = улучшение).

## Setup
- Same v2 folds/features as 5605b4cdab3c (4 folds, 6-week test windows, horizon 1..6). No model artifact overwrite.
- Variants: `stored_lgbm` (original), `retrain_control` (same L1 retrain), `detrend_linear` (y / linear trend factor by train weekly totals), `detrend_ets_level1` (y / ETS(add,damped) trend factor).
- Target: F/A по фолдам 0.95..1.05; отдельно эффект на неделях 4..6.

## By fold (F/A, BIAS, WAPE)

| fold | model | F/A | BIAS % | WAPE % | in [0.95,1.05] |
|---:|---|---:|---:|---:|:---:|
| 1 | stored_lgbm | 0.8056 | -19.4408 | 56.1447 | no |
| 1 | retrain_control | 0.8009 | -19.9073 | 55.9248 | no |
| 1 | detrend_linear | 0.8244 | -17.5556 | 56.6025 | no |
| 1 | detrend_ets_level1 | 0.8688 | -13.1195 | 57.8021 | no |
| 2 | stored_lgbm | 0.8007 | -19.9275 | 56.9481 | no |
| 2 | retrain_control | 0.7824 | -21.7619 | 55.8648 | no |
| 2 | detrend_linear | 0.8145 | -18.5493 | 56.3227 | no |
| 2 | detrend_ets_level1 | 0.8365 | -16.3462 | 57.0054 | no |
| 3 | stored_lgbm | 0.7890 | -21.0975 | 57.1866 | no |
| 3 | retrain_control | 0.7849 | -21.5108 | 56.5223 | no |
| 3 | detrend_linear | 0.8012 | -19.8824 | 57.2660 | no |
| 3 | detrend_ets_level1 | 0.7695 | -23.0526 | 57.0540 | no |
| 4 | stored_lgbm | 0.7539 | -24.6103 | 56.3063 | no |
| 4 | retrain_control | 0.7458 | -25.4220 | 56.7071 | no |
| 4 | detrend_linear | 0.7740 | -22.6000 | 56.3096 | no |
| 4 | detrend_ets_level1 | 0.7624 | -23.7569 | 56.5289 | no |
| ALL | stored_lgbm | 0.7868 | -21.3175 | 56.6429 | no |
| ALL | retrain_control | 0.7780 | -22.1988 | 56.2615 | no |
| ALL | detrend_linear | 0.8031 | -19.6906 | 56.6211 | no |
| ALL | detrend_ets_level1 | 0.8086 | -19.1439 | 57.0886 | no |

## By horizon week (1..6) and H4_6

| horizon | model | F/A | BIAS % | WAPE % |
|---:|---|---:|---:|---:|
| 1 | stored_lgbm | 0.8315 | -16.8533 | 56.0725 |
| 1 | retrain_control | 0.8211 | -17.8895 | 56.4749 |
| 1 | detrend_linear | 0.8427 | -15.7331 | 55.8574 |
| 1 | detrend_ets_level1 | 0.8607 | -13.9332 | 57.6564 |
| 2 | stored_lgbm | 0.7621 | -23.7855 | 57.2344 |
| 2 | retrain_control | 0.7480 | -25.1976 | 57.8160 |
| 2 | detrend_linear | 0.7687 | -23.1286 | 57.4972 |
| 2 | detrend_ets_level1 | 0.7801 | -21.9939 | 58.3844 |
| 3 | stored_lgbm | 0.7847 | -21.5295 | 59.1431 |
| 3 | retrain_control | 0.7740 | -22.5968 | 58.2074 |
| 3 | detrend_linear | 0.8002 | -19.9808 | 58.5039 |
| 3 | detrend_ets_level1 | 0.8032 | -19.6821 | 58.4261 |
| 4 | stored_lgbm | 0.7938 | -20.6174 | 56.1041 |
| 4 | retrain_control | 0.7952 | -20.4763 | 54.9243 |
| 4 | detrend_linear | 0.8224 | -17.7576 | 55.3474 |
| 4 | detrend_ets_level1 | 0.8243 | -17.5654 | 56.4463 |
| 5 | stored_lgbm | 0.7859 | -21.4093 | 54.7674 |
| 5 | retrain_control | 0.7794 | -22.0592 | 54.1173 |
| 5 | detrend_linear | 0.8100 | -19.0038 | 55.4385 |
| 5 | detrend_ets_level1 | 0.8054 | -19.4571 | 55.3968 |
| 6 | stored_lgbm | 0.7666 | -23.3442 | 56.5010 |
| 6 | retrain_control | 0.7542 | -24.5829 | 56.0230 |
| 6 | detrend_linear | 0.7784 | -22.1598 | 57.0007 |
| 6 | detrend_ets_level1 | 0.7822 | -21.7827 | 56.2698 |
| ALL_1_6 | stored_lgbm | 0.7868 | -21.3175 | 56.6429 |
| ALL_1_6 | retrain_control | 0.7780 | -22.1988 | 56.2615 |
| ALL_1_6 | detrend_linear | 0.8031 | -19.6906 | 56.6211 |
| ALL_1_6 | detrend_ets_level1 | 0.8086 | -19.1439 | 57.0886 |
| H4_6 | stored_lgbm | 0.7818 | -21.8167 | 55.7986 |
| H4_6 | retrain_control | 0.7759 | -22.4115 | 55.0352 |
| H4_6 | detrend_linear | 0.8032 | -19.6831 | 55.9459 |
| H4_6 | detrend_ets_level1 | 0.8036 | -19.6408 | 56.0386 |

## Paired CI (ΔWAPE pp = new-base, negative=improvement; B=1000, seed=42)

| model vs stored | horizon | WAPE base % | WAPE new % | ΔWAPE pp | 95% CI | CI excludes 0 |
|---|---:|---:|---:|---:|---:|:---:|
| detrend_linear | 1 | 56.0725 | 55.8574 | -0.1886 | [-1.1806, 0.7537] | no |
| detrend_linear | 2 | 57.2344 | 57.4972 | 0.2577 | [-0.5512, 1.1353] | no |
| detrend_linear | 3 | 59.1431 | 58.5039 | -0.6362 | [-1.8976, 0.5943] | no |
| detrend_linear | 4 | 56.1041 | 55.3474 | -0.7221 | [-1.9794, 0.5136] | no |
| detrend_linear | 5 | 54.7674 | 55.4385 | 0.6883 | [-0.7459, 2.1772] | no |
| detrend_linear | 6 | 56.5010 | 57.0007 | 0.5010 | [-0.5573, 1.6658] | no |
| detrend_linear | ALL_1_6 | 56.6429 | 56.6211 | -0.0252 | [-0.4561, 0.4576] | no |
| detrend_linear | H4_6 | 55.7986 | 55.9459 | 0.1395 | [-0.5805, 0.8804] | no |
| detrend_ets_level1 | 1 | 56.0725 | 57.6564 | 1.6468 | [-0.3540, 3.6858] | no |
| detrend_ets_level1 | 2 | 57.2344 | 58.3844 | 1.1507 | [-0.2883, 2.6650] | no |
| detrend_ets_level1 | 3 | 59.1431 | 58.4261 | -0.7453 | [-2.1447, 0.6684] | no |
| detrend_ets_level1 | 4 | 56.1041 | 56.4463 | 0.4059 | [-1.2455, 2.1084] | no |
| detrend_ets_level1 | 5 | 54.7674 | 55.3968 | 0.6024 | [-0.7685, 2.0775] | no |
| detrend_ets_level1 | 6 | 56.5010 | 56.2698 | -0.2327 | [-1.5216, 1.0407] | no |
| detrend_ets_level1 | ALL_1_6 | 56.6429 | 57.0886 | 0.4445 | [-0.1939, 1.0744] | no |
| detrend_ets_level1 | H4_6 | 55.7986 | 56.0386 | 0.2485 | [-0.5155, 1.0458] | no |
| retrain_control | 1 | 56.0725 | 56.4749 | 0.4119 | [-0.3779, 1.1790] | no |
| retrain_control | 2 | 57.2344 | 57.8160 | 0.5711 | [-0.4215, 1.5367] | no |
| retrain_control | 3 | 59.1431 | 58.2074 | -0.9632 | [-1.9119, -0.0824] | yes |
| retrain_control | 4 | 56.1041 | 54.9243 | -1.1825 | [-2.2224, -0.1754] | yes |
| retrain_control | 5 | 54.7674 | 54.1173 | -0.6620 | [-2.1080, 0.6659] | no |
| retrain_control | 6 | 56.5010 | 56.0230 | -0.4676 | [-1.6933, 0.8252] | no |
| retrain_control | ALL_1_6 | 56.6429 | 56.2615 | -0.3765 | [-0.7915, 0.0289] | no |
| retrain_control | H4_6 | 55.7986 | 55.0352 | -0.7774 | [-1.4237, -0.0736] | yes |

## DoD / вывод

- F/A по фолдам в 0.95..1.05: **NO** (stored 0.75–0.81; detrend_linear 0.77–0.82; detrend_ets 0.76–0.87).
- Эффект на H4_6 (где дрейф должен быть сильнее): detrend_linear ΔWAPE = +0.140 п.п. (хуже, CI включает 0); detrend_ets ΔWAPE = +0.249 п.п. (хуже). **Нет улучшения.**
- ALL_1_6: detrend_linear -0.025 п.п. (нейтрально, CI включает 0); detrend_ets +0.445 п.п. (хуже).
- Измерено на новой схеме v2 (horizon 1..6): **да**. Прежние drift-fix цифры помечены v1-only/несравнимые.
- Вывод: простой global trend-factor (linear/ETS level 1) не снимает дрейф на v2; F/A остаётся далеко ниже 0.95, особенно при поздних неделях. Нужны другие механизмы (адаптивное окно/веса, level-aware control, признаки режима).
