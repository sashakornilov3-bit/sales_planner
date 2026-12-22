# Train/serve skew audit — 523fd779c764

> Run: 523fd779c764 (Данные для теста.xlsx, model_hierarchical, as_of=2024-12-30).
> WAPE pooled (ALL_1_6) = 62.27%, BIAS = -35.85% (контекст; skew-аудит не меняет модель).

| Проверка | Статус | Численный вклад (п.п. WAPE) | Действие |
|---|---|---:|---|
| promo_flag_in_validation | no_effect_observed | 0.0000 | REQUIRES_RECHECK_ON_PROMO_PANEL |
| ensemble_train_vs_serve | skew_present_but_unmeasured | n/a | RECORDED_DECISION_REQUIRED |
| censoring_7_days | partially_observable | n/a | REQUIRES_RECHECK |
| scaling_clipping | no_effect_observed | 0.0000 | NO_ACTION |
| feature_list_composition | consistent_by_artifact | 0.0000 | NO_ACTION |

## promo_flag_in_validation
- Ожидание: Фактический промо-флаг (известен на дату планирования) в валидации/истории; future_fill=0 применяется только когда промо-план неизвестен на дату планирования.
- Наблюдение: {"promo_scenario": "none", "future_fill": 0, "known_at_planning": true, "promo_rows_in_fold_predictions": 0, "promo_share_rows_pct": 0.0, "promo_plan_label_counts": {"promo_plan_known": 9587}}
- Численный вклад: 0.0 п.п.
- Вердикт: На этой панели промо-строк в валидации нет (is_promo=0 во всех 9587 строках, promo_plan_label=promo_plan_known). Расхождение фактический/обнулённый промо-флаг не влияет на WAPE. Механизм в коде: future_fill=0 применяется только при unknown_plan (known_at_planning=False/отсутствие колонок плана); при known_at_planning=True исторические флаги сохраняются. Требуется перепроверка на панели с промо.

## ensemble_train_vs_serve
- Ожидание: Одинаковый режим ансамбля в оценке и прогнозе, либо явное решение.
- Наблюдение: {"config_ensemble_enabled": true, "config_weight_mode": "validation", "prediction_ensemble_used": "disabled_manually_via_temp_config (ensemble.enabled=False, weight_mode=off) because ETS report missing", "ets_report_present": false, "evaluation_report_present": true}
- Численный вклад: n/a (не измерен)
- Вердикт: Обнаружено расхождение serve-конфига: прогноз выполнен с ensemble off (ручной обход из-за отсутствия ETS-отчёта), тогда как config snapshot имеет ensemble.enabled=true/weight_mode=validation. Численный вклад не измерен (ETS не рассчитан). Для этого run это не train/serve skew модели внутри валидации, а operational skew на шаге прогноза.

## censoring_7_days
- Ожидание: Последние 7 дней цензурируются одинаково при обучении/оценке; прогноз не учит на цензурированном хвосте как на полном факте.
- Наблюдение: {"config_censoring_days": 7, "features_has_censored_column": false, "fold_predictions_have_censored_column": false}
- Численный вклад: n/a (не измерен)
- Вердикт: Параметр censoring_days в snapshot присутствует (7). В сохранённых features/predictions явного флага цензуры нет (колонка не сохранена), поэтому прямой численный вклад в WAPE не подтверждён из артефактов. Риск: хвост может влиять на обучение; для этого run требуется code-level проверка/пересчёт с сохранением флага.

## scaling_clipping
- Ожидание: Клиппинг/масштабирование одинаковы в train/serve.
- Наблюдение: {"sum_control": {"enabled": false, "mode": "reconcile", "method": "ets", "history_weeks": 104, "fallback_window_weeks": 26, "min_history_weeks": 52, "max_ratio": 2.5}, "bias_correction": {"enabled": false, "mode": "global_multiplicative", "source": "validation_folds", "folds": 2, "clip_min": 0.7, "clip_max": 1.3, "min_actual": 1.0}, "note": "sum_control disabled (hierarchical half-state previously fixed). bias_correction disabled."}
- Численный вклад: 0.0 п.п.
- Вердикт: sum_control и bias_correction выключены в config snapshot; отдельного post-hoc clipping/scaling в прогнозе не включено. Численный вклад 0 п.п. при текущих настройках.

## feature_list_composition
- Ожидание: Состав feature_list идентичен train/validation/predict.
- Наблюдение: {"n_features": 49, "categorical_features": ["Клиент", "Номенклатура", "promo_type", "promo_subgroup", "promo_status", "promo_action_hash", "promo_article", "promo_plan_label", "delivery_point", "store_format", "store_format_group", "channel", "region"], "feature_columns": ["lag_1", "lag_2", "lag_3", "lag_4", "lag_6", "lag_8", "lag_12", "roll_mean_4", "roll_median_4", "roll_std_4", "roll_mean_8", "roll_median_8", "roll_std_8", "roll_mean_12", "roll_median_12", "roll_std_12", "roll_mean_26", "roll_median_26", "roll_std_26", "Клиент", "Номенклатура", "dayofweek", "weekofyear", "month", "day", "is_weekend", "is_holiday", "promo_type", "promo_subgroup", "promo_status", "promo_action_hash", "promo_article", "promo_plan_label", "promo_duration_days", "promo_days_since_start", "promo_days_to_end", "promo_is_active", "promo_plan_known", "promo_rate_hist", "promo_share_hist", "posthoc_unit_price", "hier_mean_28_Группа", "hier_mean_28_Категория", "hier_mean_28_Торговая марка", "delivery_point", "store_format", "store_format_group", "channel", "region"]}
- Численный вклад: 0.0 п.п.
- Вердикт: Train/validation используют один сохранённый feature_list (metadata.feature_columns, n=49). Для predict используется run metadata/config того же run. Явного расхождения в артефактах не видно.

## Ключевая проверка (промо в валидации)
В валидации промо-флаг должен быть ФАКТИЧЕСКИМ (известен на дату планирования), а не обнулённым. **На этой панели промо-строк нет (0/9587), поэтому численного дефекта нет (0.0 п.п.).** Кодовый механизм: `known_at_planning=True` по умолчанию и future_fill=0 применяется только при unknown_plan; исторические promo-флаги не обнуляются. **Перепроверка обязательна на панели с промо-фактом.**

## DoD
- Каждое расхождение помечено: no_effect_observed / consistent_by_artifact / partially_observable / skew_present_but_unmeasured.
- Нерешённые пункты требуют записи в registry.decisions и перепроверки (promo-panel, ETS/ensemble serve path, censoring flag persistence).
