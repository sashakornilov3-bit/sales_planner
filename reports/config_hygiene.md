> **Схема валидации v1 (test_window_weeks=1, horizon=1 неделя, run 94046e52179a).** Эти цифры НЕСРАВНИМЫ с validation_schema_v2 (horizon 1..6 недель, run 5605b4cdab3c). См. `reports/validation_schema_v2.json` и `reports/metrics_by_horizon_week.csv`.

# Config hygiene (без изменения модели)

## Scope
Референс: run `94046e52179a` (hierarchical weekly, as_of=2024-11-18). Изменения: конфиги/метаданные/регистрация; модель не переобучалась.

## 1) Reconcile / top_down_proportional — полу-состояние убрано

**Проблема (было):**
- `configs/model_hierarchical.yaml` содержал `reconciliation.method: top_down_proportional` (мертвый ключ, код его не читает).
- Одновременно `forecast.sum_control.enabled: true, mode: reconcile` был включён, но `ml/train.py` пропускает reconciliation при `is_hierarchical(config)` (`_reconciled=False` для 1587/1587 строк). При этом `ml/predict.py` sum_control не пропускает по hierarchical-флагу — полу-состояние train/predict.
- Snapshot run `94046e52179a`: `reconciliation.method=top_down_proportional`, `_reconciled=False`.

**Исправление (выбрано безопасное без изменения результатов):**
- Удалён мёртвый блок `reconciliation:` из `configs/model.yaml` и `configs/model_hierarchical.yaml` (код его не использует).
- В `configs/model_hierarchical.yaml` `forecast.sum_control.enabled` переведён в `false` с явной пометкой причины (до end-to-end включения). Это устраняет полу-состояние.
- **Не включали** фактический top_down_proportional в train для hierarchical на этом шаге, потому что это изменило бы fold predictions/метрики baseline; включение возможно только отдельным прогоном с новой приёмкой.

**Что нужно для варианта «включить фактически»:** отдельный run, где train/predict используют одинаковый reconcile-путь, сохраняются `_reconciled=True` и коэффициенты масштабирования по узлам/датам в артефакте, и обновляется baseline/acceptance.

## 2) return_policy — приведено к одному значению

**Проблема (было):**
- `data/models/94046e52179a/config_snapshot.yaml`: `target.return_policy: null`
- `data/models/94046e52179a/metadata.json`: `return_policy: "exclude_gross"`
- Фактические данные прогона: `y_true == y_true_gross == y_true_net == 2,670,873.0`, `y_true_return == 0.0`.

**Исправление:**
- `configs/model.yaml`: `target.return_policy: "exclude_gross"` (authoritative).
- `configs/model_hierarchical.yaml`: `target.return_policy: "exclude_gross"` (authoritative).
- `data/models/94046e52179a/config_snapshot.yaml`: `null -> "exclude_gross"` (приведён к metadata/фактическому поведению).
- `metadata.json` уже был `exclude_gross` (без изменений).

**Авторитетное значение:** `exclude_gross` (валовая отгрузка, возвраты не вычитаются).

## 3) Гиперпараметры — авторитетный источник и resolved-config

**Проблема (было):**
- `configs/model.yaml` (дефолтный daily): `n_estimators=250, learning_rate=0.05, min_child_samples=20, max_depth=6`.
- `configs/model_hierarchical.yaml` / snapshot run 94046e52179a: `n_estimators=600, learning_rate=0.02, min_child_samples=10, max_depth=-1`.
- Это не «конфликт одного запуска», а разные конфиги для разных пайплайнов; риск был в том, что источник параметров не фиксировался как resolved.

**Авторитетный источник (правило):**
1. **Единственный авторитетный источник параметров запуска** — YAML `config_path`, переданный в команду/flow.
2. Для воспроизводимости в каждом run сохраняется **`resolved_config.yaml`** (полный конфиг, реально использованный обучением) рядом с `config_snapshot.yaml`.
3. `metadata.json` должен содержать `resolved_config_path`/`config_snapshot_path` и фактические `params`.
4. `model.yaml` и `model_hierarchical.yaml` — разные именованные конфиги (daily/weekly hierarchical), не взаимозаменяемые без явного выбора.

**Сделано в коде:**
- `ml/train.py`: при обучении пишет `run_dir/resolved_config.yaml` (тот же resolved dict, что и snapshot) и добавляет пути в metadata.
- `src/registry.py`: регистрирует `resolved_config` как артефакт run.

**Для run 94046e52179a (backfill):**
- `data/models/94046e52179a/resolved_config.yaml` создан из snapshot (с исправленным return_policy).
- `reports/resolved_config.yaml` — копия для ревью.

## Артефакты
- `reports/config_hygiene.md`
- `reports/resolved_config.yaml`
- `data/models/94046e52179a/resolved_config.yaml` (backfill)
- код: `ml/train.py`, `src/registry.py` (сохранение resolved_config в будущих run)
