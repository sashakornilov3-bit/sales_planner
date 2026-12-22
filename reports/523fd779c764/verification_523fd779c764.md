# Verification 523fd779c764

Generated UTC: 2026-12-22T12:38:52+00:00

## Pooled WAPE/BIAS

- recomputed WAPE: 62.389258049874265
- recomputed BIAS: -35.89620403478173
- sum_abs_error: 13878115.49375365
- sum_abs_y: 22244399.0
- pooled_metrics_fixed.json match: WAPE=ПОДТВЕРЖДЕНО, BIAS=ПОДТВЕРЖДЕНО

## Horizon H1..H6

| H | rows | sum_y | WAPE % | BIAS % |
|---:|---:|---:|---:|---:|
| 1 | 1591 | 2978877.000 | 58.812424 | -31.176282 |
| 2 | 1594 | 3406294.000 | 60.819715 | -37.771550 |
| 3 | 1596 | 3838981.000 | 64.785671 | -40.716517 |
| 4 | 1599 | 3812696.000 | 62.627689 | -35.986812 |
| 5 | 1601 | 4008028.000 | 61.765920 | -35.795801 |
| 6 | 1606 | 4199523.000 | 64.387290 | -33.330188 |

## Document claims (MODEL_for_Aleksanr.md)

| ID | Claim | Status | Actual |
|---|---|---|---|
| D1 | Pooled WAPE = 62.389% | ПОДТВЕРЖДЕНО | 62.389258049874265 |
| D2 | Pooled BIAS = -35.896% | ПОДТВЕРЖДЕНО | -35.89620403478173 |
| D3 | WAPE H1..H6 = 58.81,60.82,64.79,62.63,61.77,64.39% | ПОДТВЕРЖДЕНО | [58.81, 60.82, 64.79, 62.63, 61.77, 64.39] |
| D4 | ABC=A contribution ~49.14 п.п. (94.5% массы) | ПРОТИВОРЕЧИТ (масса 94.5% не подтверждается; фактическая share_actual 79.91% / share_error 78.76%) | ABC=A contribution 49.1361 п.п., share_actual 79.9118%, share_error 78.7573% |
| D5 | zero_share 0–30% contribution 46.93 п.п. (69.4% массы) | ПРОТИВОРЕЧИТ (разбиение бакетов и масса не совпадают с артефактом 523; 69.4% не подтверждается) | 0% (no zeros): 25.3395 п.п., share_actual 53.3662%; (0-30%]: 23.7902 п.п., share_actual 33.8462%; combined 49.1297 п.п., share_actual 87.2124% |
| D6 | zero_share 30–60% BIAS -45.4% при 8.3% массы; 60–100% WAPE 169.7% масса 1.5% | ПРОТИВОРЕЧИТ (числа не совпадают с error_contribution_523fd779c764.md) | (30-60%]: BIAS -41.4492%, share_actual 9.0360%, WAPE 98.3492%; (60-100%]: WAPE 116.5594%, share_actual 3.7516%, BIAS -77.4023% |
| D7 | 69.4 + 8.3 + 1.5 = 79.2% массы, 20.8% не распределено | ПРОТИВОРЕЧИТ (в фактическом 523 артефакте сумма бакетов = 100%, нераспределённой массы нет) | zero_share buckets share_actual: 53.3662 + 33.8462 + 9.0360 + 3.7516 = 100.0; contribution_pp: 25.3395 + 23.7902 + 8.8868 + 4.3728 = 62.3893 |
| D8 | panels 9921-1074=8847 vs 9587; 334 difference | ПОДТВЕРЖДЕНО (арифметика панелей подтверждена; но состав отличается: 1048 base-ключей в 458 являются promo) | {'new_rows': 9921, 'new_promo': 1074, 'new_nonpromo': 8847, 'base_rows': 9587, 'both_keys': 9587, 'base_only': 0, 'new_only': 334} |
| D9 | AB delta +39.71 p.p. (ALL_1_6) | ЧАСТИЧНО ПОДТВЕРЖДЕНО (stored delta 39.711295, пересчёт из stored WAPE 39.601216, diff 0.1101 п.п. > 0.05 п.п.) | 39.71129529326197 |

## Mass definition

- from_error_contribution_md: contribution_pp(bucket) = Σ|e|_bucket/Σ|y|_total*100; share_error % = Σ|e|_bucket/Σ|e|_total*100; share_actual % = sum_y_bucket/sum_y_total*100
- from_evaluate_py: evaluate._zero_share_bucket uses >60%, 30-60%, <=30% (3 buckets); current code computes contribution_pp = (Σ|y-yhat|_bucket/Σ|y|_total)*100 and priority by contribution_pp
- md_bucket_labels_observed: ['0% (no zeros)', '(0-30%]', '(30-60%]', '(60-100%]']
- code_bucket_labels_observed: ['<=30%', '30-60%', '>60%']
- status: ЧАСТИЧНО ПОДТВЕРЖДЕНО / РАСХОЖДЕНИЕ: md использует 4 бакета и share_actual% по Σ|y|; текущий evaluate.py использует 3 бакета. Определение 'массы' в MODEL_for_Aleksanr.md неоднозначно (не указано явно: Σ|y| или строки).

## A/B delta recheck

| horizon_week | stored_delta_pp | recalc_delta_pp | abs_diff_pp | classification |
|---:|---:|---:|---:|---|
| 1 | 45.82117650087037 | 46.146994130545366 | 0.3258176296749937 | needs_explanation_gt_0.05pp |
| 2 | 37.512028526672005 | 37.00724812077694 | 0.5047804058950618 | needs_explanation_gt_0.05pp |
| 3 | 32.12204561165541 | 32.0401935805949 | 0.08185203106050665 | needs_explanation_gt_0.05pp |
| 4 | 37.53319676513167 | 37.102704733557374 | 0.43049203157429616 | needs_explanation_gt_0.05pp |
| 5 | 42.37016518885447 | 42.12216725610177 | 0.24799793275270332 | needs_explanation_gt_0.05pp |
| 6 | 44.26722560075406 | 43.836314598718985 | 0.4309110020350744 | needs_explanation_gt_0.05pp |
| ALL_1_6 | 39.71129529326197 | 39.60121611555639 | 0.11007917770557896 | needs_explanation_gt_0.05pp |

## Stop condition

- WAPE panel mismatch: False
- Reason: WAPE/BIAS пересчитаны на той же панели fold_predictions 523 (9587 строк, y_true_nonpromo/y_pred_nonpromo_raw). Числитель/знаменатель одной панели.
- AB warning: AB сравнение 523 vs 458 использует несопоставимые панели/состав promo-строк (см. P3 recheck). Для интерпретации AB это 🔴.
