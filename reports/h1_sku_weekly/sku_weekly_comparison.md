# H1: SKU×week decomposition (reconciled)

> **GATE:** cross-level WAPE (56.90% SKU×week vs 62.389% detail) НЕ публиковать как сравнение одного уровня. Деноминаторы/actuals различаются (+6480, 7 строк).

## 1. Panel reconciliation (blocking)
- keys_match=True no_negative_y=True value_sum_match=False value_sum_diff=6480.0
- cross_level_wape_publish_allowed=False
- reason: Denominators/actuals differ by +6480 (7 rows). Cross-level WAPE must not be published as same-level comparison; use same-panel or same-y_true intersection only.

| Panel | rows | n_series | Σy | Σ|y| | count(y<0) | Σŷ | WAPE | BIAS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_detail_523fd779c764 | 9587 | 404 | 22244399 | 22244399 | 0 | 14259504.15 | 0.623893 | -0.358962 |
| B_sku_week_dafad8731afe | 5533 | 235 | 22250879 | 22250879 | 0 | 14883323.64 | 0.568964 | -0.331113 |
| A_agg_to_sku_week_from_523 | 5533 | 235 | 22244399 | 22244399 | 0 | 14259504.15 | 0.561102 | -0.358962 |

**BIAS decomposition (numeric):**
- BIAS_B_on_B_panel = -0.331113003
- BIAS_B_disagg_on_523_truth (same sum_y_pred preserved) = -0.330918150
- delta = 0.000194853 (formula check 0.000194853)
- Explanation: Same numerator sum_y_pred preserved by disaggregation; denominator and y_true differ. delta_bias = sum_y_pred*(1/sum_abs_y_523 - 1/sum_abs_y_B) - (sum_y_523/sum_abs_y_523 - sum_y_B/sum_abs_y_B).

## 2. Decomposition (same-level only)
### Level SKU×week (523-agg panel, denominator 22,244,399)
| Variant | WAPE | BIAS | MAE | RMSE | MASE(canon, unweighted) | MASE valid rows | relMAE(vs y_baseline) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_posthoc_523agg | 0.561102 | -0.358962 | 2255.81 | 9581.19 | 0.8702050290527993 | 4632 | 0.8485928227262439 |
| C_naive_last | 0.905377 | -0.698314 | 3639.90 | 13595.20 | 1.3469876604403108 | 4632 | 1.3692646391333991 |
| C_seasonal_naive_52w | 0.986959 | -0.565068 | 3967.88 | 14812.10 | 1.591632320169347 | 4632 | 1.4926453851005104 |
| C_ma4 | 0.820835 | -0.667055 | 3300.02 | 12435.79 | 1.2804545171338904 | 4632 | 1.2414055762739935 |
| C_ma8 | 0.817679 | -0.695340 | 3287.33 | 12421.77 | 1.2734837494269147 | 4632 | 1.236632375181496 |
| C_med4 | 0.863635 | -0.768302 | 3472.09 | 13252.62 | 1.3003728689063596 | 4632 | 1.3061353182784488 |
| C_croston_alpha0.1 | 0.940431 | -0.573491 | 3780.83 | 12557.54 | 4.017437692501174 | 4632 | 1.4222788734851102 |
| C_sba_alpha0.1 | 0.940497 | -0.594816 | 3781.09 | 12618.99 | 3.8945946121014456 | 4632 | 1.422377893335615 |
| C_tsb_a0.1_b0.1 | 0.826645 | -0.703068 | 3323.37 | 12429.61 | 1.3299035467895428 | 4632 | 1.2501915953153888 |

### Level SKU×week (B panel, denominator 22,250,879) — NOT same-level as 523-agg
| Variant | WAPE | BIAS | MAE | RMSE | MASE(canon, unweighted) | MASE valid rows | relMAE(vs y_baseline) |
|---|---:|---:|---:|---:|---:|---:|---:|
| B_retrain_sku_week | 0.568964 | -0.331113 | 2288.08 | 9582.80 | 0.8618763623796111 | 4656 | 0.8606229210263606 |
| C_naive_last | 0.674905 | -0.306444 | 2714.12 | 10294.98 | 1.0926684698917035 | 4656 | 1.0208701784554743 |
| C_seasonal_naive_52w | 0.940926 | -0.045999 | 3783.92 | 13791.56 | 1.5642342897031487 | 4656 | 1.423257048974917 |
| C_ma4 | 0.612751 | -0.308156 | 2464.17 | 9034.79 | 1.0386667737540856 | 4656 | 0.9268547508182065 |
| C_ma8 | 0.636361 | -0.317818 | 2559.12 | 9550.60 | 1.041534321199461 | 4656 | 0.9625681940669292 |
| C_med4 | 0.602919 | -0.366138 | 2424.63 | 9264.09 | 1.016150814176243 | 4656 | 0.9119839371582649 |
| C_croston_alpha0.1 | 0.799051 | -0.179340 | 3213.37 | 10214.19 | 4.041117215050024 | 4656 | 1.2086546444724873 |
| C_sba_alpha0.1 | 0.796047 | -0.220373 | 3201.29 | 10281.15 | 3.9100140346863634 | 4656 | 1.2041111181104518 |
| C_tsb_a0.1_b0.1 | 0.658584 | -0.360232 | 2648.49 | 10218.26 | 1.1072149149586734 | 4656 | 0.9961829939176853 |

### Same-y_true intersection (comparable B vs A)
- rows=5526 sum_abs_y=22184381 A_wape=0.560310 B_wape=0.568198 delta_B_minus_A=0.007888

### Bootstrap (cluster=SKU×fold, n=2000, seed=42, percentile 95%)
| Comparison | delta (A-B convention per name) | 95% CI | note |
|---|---:|---:|---|
| pooling_Aagg_minus_detail | -0.062791 | [-0.081919, -0.045899] | Arithmetic pooling effect only; NOT model improvement. |
| learning_B_minus_A_on_same_y_rows | 0.007888 | [0.000422, 0.016684] |  |
| B_minus_MA4_on_B_panel | -0.043786 | [-0.083815, -0.003401] |  |
| A_minus_MA4_on_523agg_panel | -0.259733 | [-0.304009, -0.212319] |  |

## 3. Disaggregation A/B (detail level, vs 523 baseline 0.623893)
Note: ABC proxy from overall 523 truth (not train-only per fold) [ОГРАНИЧЕНИЕ]. Zero-share from 523 features overall. Shares are train-only.

| model | mode | WAPE | BIAS | sum_preserved |
|---|---|---:|---:|---:|
| A_posthoc | static | 0.917812 | -0.358962 | True |
| B_retrain | static | 0.930542 | -0.330918 | True |
| A_posthoc | recency | 0.917812 | -0.358962 | True |
| B_retrain | recency | 0.930542 | -0.330918 | True |
| A_posthoc | seasonal_shrinkage | 0.917812 | -0.358962 | True |
| B_retrain | seasonal_shrinkage | 0.930542 | -0.330918 | True |
| A_posthoc | dense_tail_route | 0.917812 | -0.358962 | True |
| B_retrain | dense_tail_route | 0.930542 | -0.330918 | True |

Segments (static mode):
### A_posthoc static
| segment | value | rows | sum_abs_y | WAPE | BIAS |
|---|---|---:|---:|---:|---:|
| ABC | A | 2016 | 17677223 | 0.939096 | -0.353782 |
| ABC | B | 1584 | 3418659 | 0.820975 | -0.418505 |
| ABC | C | 5987 | 1148517 | 0.878461 | -0.261456 |
| zero_share_4bucket | (0-30%] | 3360 | 14466956 | 0.892671 | -0.344501 |
| zero_share_4bucket | (30-60%] | 1953 | 4138388 | 1.102770 | -0.457440 |
| zero_share_4bucket | 0% (no zeros) | 295 | 2353021 | 0.434292 | -0.299710 |
| zero_share_4bucket | (60-100%] | 3979 | 1286034 | 1.490126 | -0.313153 |
| channel | Сеть национальная | 5542 | 17564587 | 0.873704 | -0.347268 |
| channel | Дистрибьютор | 4045 | 4679812 | 1.083362 | -0.402851 |
### B_retrain static
| segment | value | rows | sum_abs_y | WAPE | BIAS |
|---|---|---:|---:|---:|---:|
| ABC | A | 2016 | 17677223 | 0.946049 | -0.339949 |
| ABC | B | 1584 | 3418659 | 0.851549 | -0.338973 |
| ABC | C | 5987 | 1148517 | 0.927002 | -0.167950 |
| zero_share_4bucket | (0-30%] | 3360 | 14466956 | 0.911402 | -0.312142 |
| zero_share_4bucket | (30-60%] | 1953 | 4138388 | 1.119359 | -0.410195 |
| zero_share_4bucket | 0% (no zeros) | 295 | 2353021 | 0.421023 | -0.293708 |
| zero_share_4bucket | (60-100%] | 3979 | 1286034 | 1.470507 | -0.355112 |
| channel | Сеть национальная | 5542 | 17564587 | 0.887947 | -0.325232 |
| channel | Дистрибьютор | 4045 | 4679812 | 1.090413 | -0.352260 |

## 4. Error tail (top-50)
### A_agg_sku_week
- WAPE=0.561102 MAE=2255.81 RMSE=9581.19 RMSE/MAE=4.247
- top50 share of abs_err=0.3271 share of abs_y=0.1836
- top10 SKU by abs_err:
  - Номенклатура151: abs_err_sum=1671286 share=0.1339
  - Номенклатура12: abs_err_sum=934937 share=0.0749
  - Номенклатура58: abs_err_sum=887441 share=0.0711
  - Номенклатура122: abs_err_sum=660469 share=0.0529
  - Номенклатура97: abs_err_sum=618963 share=0.0496
  - Номенклатура140: abs_err_sum=500678 share=0.0401
  - Номенклатура155: abs_err_sum=406001 share=0.0325
  - Номенклатура33: abs_err_sum=375526 share=0.0301
  - Номенклатура119: abs_err_sum=351379 share=0.0282
  - Номенклатура76: abs_err_sum=279207 share=0.0224
### B_sku_week
- WAPE=0.568964 MAE=2288.08 RMSE=9582.80 RMSE/MAE=4.188
- top50 share of abs_err=0.3206 share of abs_y=0.1824
- top10 SKU by abs_err:
  - Номенклатура151: abs_err_sum=1663142 share=0.1314
  - Номенклатура12: abs_err_sum=952933 share=0.0753
  - Номенклатура58: abs_err_sum=861797 share=0.0681
  - Номенклатура122: abs_err_sum=643772 share=0.0509
  - Номенклатура97: abs_err_sum=591620 share=0.0467
  - Номенклатура140: abs_err_sum=499799 share=0.0395
  - Номенклатура155: abs_err_sum=469708 share=0.0371
  - Номенклатура33: abs_err_sum=387265 share=0.0306
  - Номенклатура119: abs_err_sum=366663 share=0.0290
  - Номенклатура13: abs_err_sum=271761 share=0.0215

## 5. Definitions / notes
- MASE canonical: in-sample MAE of naive lag-1 by train series; zero/invalid scale excluded, count/mass reported. NOT the old y_baseline-relative ratio.
- relMAE_vs_y_baseline = MAE_model/MAE_y_baseline (renamed).
- Seasonal naive m=52w, fallback naive_last (confirmed).
- Croston/SBA/TSB fixed alpha=0.1 beta=0.1 (working assumption; no train tuning in this script) [ОГРАНИЧЕНИЕ].
- No cross-level WAPE comparison published.
- ABC in disaggregation is overall proxy, not train-only per fold [ОГРАНИЧЕНИЕ].