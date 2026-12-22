# Artifact layout (run-scoped, no-overwrite)

## Правило путей
- Run-scoped артефакты: `reports/<run_id>/<name>`, `data/models/<run_id>/...`, `data/evaluations/<run_id>/...`, `data/forecasts/<run_id>/...`.
- Глобальные индексы (latest, dashboard cache) допускаются только как ссылки/указатели; не источник истины.

## Запрет перезаписи
- `src/registry.py:add_artifact(..., overwrite=False)` по умолчанию запрещает перезапись существующей записи `(run_id, kind, path)` при другом `sha256/bytes`.
- Идемпотентная повторная регистрация того же содержимого разрешена (`status=exists`).
- Для новой версии: новый run-scoped путь или `revision=...` (kind становится `kind@revision`).

## SHA256
- `sha256` обязателен в реестре для каждого зарегистрированного артефакта (вычисляется `add_artifact`).
- `src/artifact_layout.py` содержит `sha256_file()` и `ensure_no_overwrite()` для файловых записей.

## Миграция (минимальная, выполненная)
- Run `94046e52179a`: drift-fix realized_gain восстановлен как `reports/94046e52179a/realized_gain_drift_fix.json` и `data/models/94046e52179a/realized_gain_drift_fix.json` (sha256 в реестре).
- Run `5605b4cdab3c`: сезонный ablation realized_gain сохранён как `reports/realized_gain_seasonality_ablation_v2.json` (и зарегистрирован); v2 metrics/schema — run-scoped по run_id в имени/пути.
- Старые плоские отчёты `reports/*` оставлены как исторические ссылки; новые отчёты должны создаваться run-scoped.

## Ограничение
Полная миграция всех существующих writer-ов в коде (evaluate/predict/report/flow) требует отдельного рефакторинга; текущее изменение вводит правило, helper и guard в реестре.
