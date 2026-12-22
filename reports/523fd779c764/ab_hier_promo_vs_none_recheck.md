# Promo A/B recheck (no retrain): 523fd779c764 vs 45810d1cbf19

Generated UTC: 2026-12-22T12:32:38+00:00

## Config keys (factual)

| Run | forecast.promo_scenario | target.return_policy | target.column | model.include_promo | model.promo_mode |
|---|---|---|---|---:|---|
| base | none | exclude_gross | Отгружено шт | True | separate_models |
| new | historical | exclude_gross | Отгружено шт | True | separate_models |

## Panel coverage

- base rows=9587 (promo=0, nonpromo=9587)
- new rows=9921 (promo=1074, nonpromo=8847)
- key intersection: both=9587, base_only=0, new_only=334
- new rows on base keys: total=9587, promo=1048, nonpromo=8539
- new rows not in base keys: total=334, promo=26, nonpromo=308

## Metrics (same target definition = y_true_nonpromo / y_pred_nonpromo_raw)

| Slice | Rows | sum_y | sum_yhat | WAPE % | BIAS % |
|---|---:|---:|---:|---:|---:|
| base_all_rows_nonpromo_target | 9587 | 22244399.000 | 14259504.149 | 62.389258 | -35.896204 |
| new_full_panel_nonpromo_target | 9921 | 22247255.000 | 25047311.164 | 102.595570 | 12.586075 |
| new_same_base_keys_all_rows_nonpromo_target | 9587 | 22244399.000 | 24907663.610 | 101.990474 | 11.972742 |
| new_same_base_keys_nonpromo_rows_only_nonpromo_target | 8539 | 14894181.000 | 8375668.679 | 66.681509 | -43.765497 |
| new_same_base_keys_promo_rows_only_nonpromo_target | 1048 | 7350218.000 | 16531994.931 | 173.539117 | 124.918430 |

## Decomposition guard

- same_key_set_full_match=True
- new_has_extra_keys=True
- new_has_promo_rows_on_base_keys=True
- can_attribute_delta_to_promo_only=False
- reason: No clean A/B: runs differ by forecast.promo_scenario and by panel composition (new has promo rows and 334 extra keys; 1048 base keys are promo in new). Delta mixes panel composition + target/promo handling + model/training effects. Without retrain on identical panel/target it is not interpretable as promo effect.

## A/B delta recheck (stored vs recomputed)

| horizon_week | delta_stored_pp | delta_recalc_pp | abs_diff_pp | classification |
|---:|---:|---:|---:|---|
| 1 | 45.82117650087037 | 46.146994130545366 | 0.3258176296749937 | needs_explanation_gt_0.05pp |
| 2 | 37.512028526672005 | 37.00724812077694 | 0.5047804058950618 | needs_explanation_gt_0.05pp |
| 3 | 32.12204561165541 | 32.0401935805949 | 0.08185203106050665 | needs_explanation_gt_0.05pp |
| 4 | 37.53319676513167 | 37.102704733557374 | 0.43049203157429616 | needs_explanation_gt_0.05pp |
| 5 | 42.37016518885447 | 42.12216725610177 | 0.24799793275270332 | needs_explanation_gt_0.05pp |
| 6 | 44.26722560075406 | 43.836314598718985 | 0.4309110020350744 | needs_explanation_gt_0.05pp |
| ALL_1_6 | 39.71129529326197 | 39.60121611555639 | 0.11007917770557896 | needs_explanation_gt_0.05pp |

## Conclusion

- Offline delta +39.71 p.p. (ALL_1_6, nonpromo target) is NOT attributable to promo effect alone: panel composition differs (promo rows present in new on base keys; extra keys in new).
- BIAS sign change (-35.90% -> +11.97%) indicates target/panel/model regime shift, not a clean promo uplift measurement.
- Clean A/B requires retrain with identical panel keys, identical target definition, same folds, and paired cluster bootstrap CI.
