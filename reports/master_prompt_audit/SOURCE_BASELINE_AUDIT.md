# SOURCE & BASELINE AUDIT (Stage 01)

## Фактическое состояние checkout
- HEAD: `63dea4938753abb7cc952698be9d38ef8d691951`
- Working tree: dirty (незакоммиченные изменения и untracked файлы присутствуют; не очищалось).
- Python: 3.14.6
- Ключевые пакеты: pandas 3.1.1, lightgbm 4.7.0, statsmodels 0.15.0, pyarrow 26.0.1

## Данные/конфиги (локально)
- Канонический вход: `data/cleaned_fact.parquet` (используется конфигами).
- Исходный тестовый файл в workspace: `Данные для теста.xlsx` (присутствует локально; исходник не изменялся).
- Контрольный конфиг 523: `configs/model_hierarchical.yaml`.
- Экспериментальный BEST WAPE: `configs/exp_best_wape_3bucket.yaml` (локально присутствует).

## Контракт (из кода/конфигов)
- Target: `Отгружено шт` (gross units), `return_policy=exclude_gross`.
- Уровень: client×SKU×week (P3), развёртка до адресов отдельно.
- Horizon: 1..6 недель.
- Promo baseline: `promo_scenario=none`.
- Метрика: pooled WAPE = Σ|y−ŷ|/Σ|y|, BIAS = Σ(ŷ−y)/Σ|y|.

## Baseline / run provenance
- 523fd779c764 (historical reference): pooled WAPE 0.62389258, BIAS -0.35896204, rows 9587, sum_abs_y 22,244,399 (reports/523fd779c764/pooled_metrics_fixed.json).
- 2915e9d5511e (local experiment, dirty-worktree context): pooled WAPE 0.61548805, BIAS -0.35443668, rows 9587, sum_abs_y 22,244,399. Metadata: as_of=2024-12-30, data_hash=7a813c33db340257, config_hash=3daa74b9e58343ce, candidate=lightgbm. Конфиг/артефакты присутствуют локально.
- Bootstrap ΔWAPE (2915e9d5511e-523): -0.0084045, 95% CI [-0.020806, 0.004127], share_better=0.9018, n_boot=10000, clusters=1606 (series_key×fold). CI пересекает 0 => GO_CANDIDATE не подтверждён.

## Подтверждённые дефекты/риски (Stage 02 input)
- [ФАКТ] `ml/predict.py` строит прогноз рекурсивно по будущим периодам (`for day_index in range(periods): ... _future_one_day(...)`).
- [ФАКТ] `ml/features.py` использует `_grouped_shift`/rolling по прошлым строкам (shift перед rolling) — конструкция point-in-time на уровне строки; но признаки строятся на full panel до fold split (`build_features` затем split) — требуется явный parity/мутационный тест.
- [ФАКТ] Hurdle в predict применяется (`hurdle_booster`), в train CV — только при `model.hurdle.apply_in_cv=true` (добавлено локально). В `configs/model_hierarchical_hurdle.yaml` apply_in_cv не задан (default false) => риск несопоставимости CV/predict для hurdle.
- [ОГРАНИЧЕНИЕ] GUI default переключён на BEST WAPE локально (против правила master prompt о production/default без разрешения) — требуется решение владельца.

## Gate 01 статус
- PASS: версия/данные/контракт/baseline provenance зафиксированы.
- HOLD: финальное улучшение не подтверждено (CI пересекает 0; fixed-origin parity не закрыта полностью).
