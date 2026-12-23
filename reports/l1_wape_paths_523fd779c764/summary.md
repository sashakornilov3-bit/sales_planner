# WAPE paths (no new data) — Данные для теста / cleaned_fact

## Выполнено (код, минимальные диффы)
- `ml/evaluate.py`: zero_share приведён к каноническим 4 бакетам (`0% (no zeros)`, `(0-30%]`, `(30-60%]`, `(60-100%]`) по §1.1 MODEL_for_Aleksanr.md.
- `ml/train.py`: `model.sample_weight.mode` расширен (`time_decay | abs_target | time_decay_abs_target`) для WAPE-proxy весов; дефолт не менялся.
- Новый скрипт `tools/l1_wape_paths_523.py`: no-retrain пути на fold predictions 523 (read-only).

## Не реализовано в коде (ограничение)
- OOF `π̂` feature boosting + Platt/isotonic calibration внутри fold (инвазивно в train loop; риск leakage при неверной реализации). Конфиг/хуки не завершены.
- Автотюнинг `tau` по train/val внутри fold.
- Отдельная dense/tail модель (требует routing+2 модели в train loop).

## Фактические прогоны

### Baseline 523fd779c764 (reference, не тронут)
- Pooled WAPE 0.623893, BIAS -0.358962, rows 9587, sum_abs_y 22,244,399.

### No-retrain paths on 523 predictions (same panel)
- Segmented bias correction (factor from previous folds only, clip [0.5,1.5], by zero_share bucket): WAPE **0.650517** (хуже), delta vs base not beneficial.
- Dense/tail route (tail 60-100% blend 0.5*model+0.5*baseline; mid 0.25 baseline): WAPE **0.647862** (хуже).

### New training run 5c880fd3fb46 (Данные для теста / cleaned_fact, as_of=2024-12-30, 4 folds, same schema)
Config: `configs/exp_hurdle_wape_fast.yaml` (hierarchical client×SKU, regression_l1, n_estimators=200, sample_weight abs_target enabled, hurdle enabled tau=0.35, promo_scenario none).
- Pooled WAPE **0.638592** (хуже baseline на +0.014699)
- BIAS **-0.226115** (лучше baseline на +0.132847 по модулю недобора)
- Rows 9587, sum_abs_y 22,244,399 (сопоставимая панель)
- Hurdle обучен, но fold-метрики WAPE в train считаются без применения hurdle (hurdle применяется в predict) [ОГРАНИЧЕНИЕ].
- Zero_share (4-bucket, new run): 0% no zeros 3.32pp (mass 10.58%), (0-30%] 35.31pp (65.04%), (30-60%] 18.77pp (18.60%), (60-100%] 6.46pp (5.78%). Сумма = 63.859pp.

## Вывод (факт)
- На доступных no-retrain путях и одном быстром retrain-пути улучшения pooled WAPE не получено.
- Сегментная bias-коррекция ухудшила WAPE (согласуется с ранее известным эффектом глобальной коррекции).
- abs_target weighting + hurdle-training (без hurdle в fold-eval) ухудшил WAPE, но уменьшил недобор (BIAS).
- Нужны отдельные OOF-hurdle/calibration/tau эксперименты с корректным fold-применением и guardrail по WAPE.
