# L1 Baseline Suite — 523fd779c764 (identical rows)

> L1 = baseline-complement lever (NOT regression_l1 objective). Model code/config unchanged.

## Coverage
- rows=9587 dupes_key=0 missing_any_pred=0
- fallback_snaive_count=1530 fallback_no_history_count=83
- seasonal_m=52 (weekly, fallback naive_last) [confirmed]

## Comparison (identical detail rows, 523 panel)
| Rule | WAPE | BIAS | MAE | RMSE | MASE canon (unw) | MASE valid/invalid | ΔWAPE vs model | 95% CI Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| model_y_pred | 0.623893 | -0.358962 | 1447.60 | 7066.24 | 0.9235 | 8370/1217 | +0.000000 |  |
| naive_last | 0.793441 | -0.307077 | 1840.99 | 7901.37 | 1.3161 | 8370/1217 | +0.169548 | [0.131698, 0.215723] |
| seasonal_naive_52w | 1.052981 | -0.061737 | 2443.20 | 10116.50 | 1.8048 | 8370/1217 | +0.429088 | [0.327296, 0.560443] |
| ma4 | 0.734313 | -0.308174 | 1703.80 | 6950.93 | 1.3052 | 8370/1217 | +0.110420 | [0.067974, 0.154869] |
| ma8 | 0.760487 | -0.317490 | 1764.53 | 7163.50 | 1.3368 | 8370/1217 | +0.136594 | [0.097532, 0.182398] |
| med4 | 0.723846 | -0.368582 | 1679.52 | 7120.61 | 1.2990 | 8370/1217 | +0.099953 | [0.058146, 0.143533] |
| med8 | 0.770154 | -0.420882 | 1786.96 | 7724.39 | 1.3092 | 8370/1217 | +0.146262 | [0.108725, 0.187072] |
| croston_0.1 | 0.977888 | -0.126947 | 2268.96 | 7698.03 | 4.8331 | 8370/1217 | +0.353995 | [0.282739, 0.440482] |
| sba_0.1 | 0.968674 | -0.170599 | 2247.58 | 7704.95 | 4.6771 | 8370/1217 | +0.344781 | [0.276752, 0.425793] |
| tsb_0.1_0.1 | 0.788668 | -0.364813 | 1829.92 | 7576.00 | 1.4341 | 8370/1217 | +0.164776 | [0.128212, 0.206251] |

## Notes / caveats
- Point-in-time: history <= fold train_end (from folds.json). Seasonal naive m=52w fallback naive_last.
- Croston/SBA/TSB fixed alpha=0.1 beta=0.1 (working assumption, no train tuning in this script) [ОГРАНИЧЕНИЕ]. MA/Med windows fixed.
- MASE denom = in-sample MAE naive lag-1 by train series; zero/invalid excluded.
- No cross-level comparison; evaluated on identical 523 detail rows.
- Definitions per MODEL_for_Aleksanr.md §1.1: WAPE=Σ|y−ŷ|/Σ|y|*100 (reported as fraction here), BIAS=Σ(ŷ−y)/Σ|y|*100, mass=share of Σ|y|.
- Croston/SBA/TSB estimate mean intermittent demand; WAPE is minimized by conditional median. Their WAPE loss is not a defect (MODEL_for_Aleksanr.md §4/#4).
- No train-tuning of Croston/SBA/TSB/MA windows in this run (fixed params) [ОГРАНИЧЕНИЕ].
- No cross-level comparison.