from __future__ import annotations

"""SQLite-реестр запусков, артефактов, метрик и решений человека."""

import hashlib
import math
import platform
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Iterator

import storage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/model.yaml"
DEFAULT_DB = "data/registry.sqlite"
DEFAULT_MANIFESTS = "data/manifests"
HASH_CHUNK_BYTES = 1024 * 1024
RUN_FIELDS = (
    "run_id",
    "started_at",
    "finished_at",
    "status",
    "src_sha256",
    "cleaned_sha256",
    "config_sha256",
    "env_lock_sha256",
    "code_git_hash",
    "days_available",
    "rows_used",
    "sampled_flag",
    "acceptance_status",
)

SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        status TEXT NOT NULL,
        src_sha256 TEXT,
        cleaned_sha256 TEXT,
        config_sha256 TEXT,
        env_lock_sha256 TEXT,
        code_git_hash TEXT,
        days_available INTEGER,
        rows_used INTEGER,
        sampled_flag INTEGER NOT NULL DEFAULT 0,
        acceptance_status TEXT NOT NULL DEFAULT 'PENDING'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS artifacts (
        run_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        path TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        bytes INTEGER NOT NULL,
        PRIMARY KEY (run_id, kind, path),
        FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL,
        metric TEXT NOT NULL,
        value REAL,
        segment TEXT NOT NULL DEFAULT '',
        fold INTEGER,
        FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL,
        decision TEXT NOT NULL,
        decided_by TEXT NOT NULL,
        decided_at TEXT NOT NULL,
        basis TEXT NOT NULL DEFAULT '',
        FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS metrics_run_idx ON metrics(run_id)",
    "CREATE INDEX IF NOT EXISTS decisions_run_idx ON decisions(run_id)",
)


def _utc_now() -> str:
    """Возвращает текущее UTC-время в ISO 8601 без микросекунд."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    """Считает SHA-256 файла потоком без загрузки в память."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    """Считает SHA-256 текстового значения."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _local_path(value: str | Path | None) -> Path | None:
    """Разрешает локальный путь и возвращает его только для существующего файла."""
    if value in (None, ""):
        return None
    candidate = Path(str(value)).expanduser()
    if not candidate.is_absolute():
        try:
            candidate = storage.resolve_writable(str(value))
        except ValueError:
            return None
    return candidate if candidate.is_file() else None


def _read_optional(relative: str | None) -> dict[str, Any] | None:
    """Читает JSON-словарь, если файл существует; иначе возвращает None."""
    if not relative:
        return None
    try:
        payload = storage.read_json(relative)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _load_paths(config_path: str) -> dict[str, Any]:
    """Читает конфигурацию и возвращает секцию paths."""
    config = storage.load_yaml_config(config_path, required=("paths",))
    return config


def _db_relative(paths: dict[str, Any] | None = None) -> str:
    """Возвращает относительный путь SQLite-реестра."""
    return str((paths or {}).get("registry", DEFAULT_DB))


def _manifests_relative(paths: dict[str, Any] | None = None) -> str:
    """Возвращает относительный каталог манифестов."""
    return str((paths or {}).get("manifests", DEFAULT_MANIFESTS)).rstrip("/")


def manifest_relative(run_id: str, paths: dict[str, Any] | None = None) -> str:
    """Возвращает путь манифеста запуска."""
    return f"{_manifests_relative(paths)}/{run_id}.json"


@contextmanager
def _connect(db_relative: str = DEFAULT_DB) -> Iterator[sqlite3.Connection]:
    """Открывает SQLite-реестр и гарантирует создание схемы."""
    path = storage.resolve_writable(db_relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    try:
        for statement in SCHEMA:
            connection.execute(statement)
        yield connection
        connection.commit()
    finally:
        connection.close()


def _upsert_run(connection: sqlite3.Connection, run_id: str, fields: dict[str, Any]) -> None:
    """Вставляет или обновляет строку runs, сохраняя известные поля."""
    existing = connection.execute(
        "SELECT * FROM runs WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    payload: dict[str, Any] = {name: None for name in RUN_FIELDS}
    payload.update(
        {
            "run_id": run_id,
            "started_at": _utc_now(),
            "status": "running",
            "sampled_flag": 0,
            "acceptance_status": "PENDING",
        }
    )
    if existing is not None:
        payload.update(
            {
                name: existing[name]
                for name in RUN_FIELDS
                if existing[name] is not None
            }
        )
    payload.update(
        {
            name: value
            for name, value in fields.items()
            if name in RUN_FIELDS and value is not None
        }
    )
    payload["sampled_flag"] = int(bool(payload["sampled_flag"]))
    placeholders = ", ".join("?" for _ in RUN_FIELDS)
    updates = ", ".join(f"{name} = excluded.{name}" for name in RUN_FIELDS if name != "run_id")
    connection.execute(
        f"""
        INSERT INTO runs ({", ".join(RUN_FIELDS)})
        VALUES ({placeholders})
        ON CONFLICT(run_id) DO UPDATE SET {updates}
        """,
        tuple(payload[name] for name in RUN_FIELDS),
    )


def _insert_artifact(
    connection: sqlite3.Connection,
    run_id: str,
    kind: str,
    path: str,
    sha256: str,
    size: int,
) -> None:
    """Записывает артефакт в реестр."""
    connection.execute(
        """
        INSERT INTO artifacts (run_id, kind, path, sha256, bytes)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(run_id, kind, path) DO UPDATE SET
            sha256 = excluded.sha256,
            bytes = excluded.bytes
        """,
        (run_id, kind, path, sha256, size),
    )


def get_run(run_id: str, db_relative: str = DEFAULT_DB) -> dict[str, Any] | None:
    """Возвращает строку runs как словарь."""
    with _connect(db_relative) as connection:
        row = connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return dict(row) if row is not None else None


def record_run(run_id: str, db_relative: str = DEFAULT_DB, **fields: Any) -> dict[str, Any]:
    """Создаёт или обновляет запуск в реестре."""
    with _connect(db_relative) as connection:
        _upsert_run(connection, run_id, fields)
    result = get_run(run_id, db_relative)
    if result is None:
        raise ValueError(f"Не удалось записать run_id={run_id}")
    return result


def add_artifact(
    run_id: str,
    kind: str,
    path: str | Path,
    *,
    sha256: str | None = None,
    size: int | None = None,
    db_relative: str = DEFAULT_DB,
    overwrite: bool = False,
    revision: str | None = None,
) -> dict[str, Any]:
    """Регистрирует существующий артефакт и его SHA-256.

    По умолчанию перезапись запрещена: если (run_id, kind, path) уже существует
    с другим sha256/размером, выбрасывается ошибка. Для новой версии укажите
    revision=... (kind станет kind@revision) или новый run-scoped путь.
    Идемпотентная повторная регистрация того же содержимого возвращает status=exists.
    """
    target = _local_path(path)
    if target is None:
        raise ValueError(f"Артефакт не найден: {path}")
    digest = sha256 or _sha256_file(target)
    byte_count = int(size if size is not None else target.stat().st_size)
    kind_eff = f"{kind}@{revision}" if revision else kind
    with _connect(db_relative) as connection:
        _upsert_run(connection, run_id, {})
        existing = connection.execute(
            "SELECT kind, path, sha256, bytes FROM artifacts WHERE run_id = ? AND kind = ? AND path = ?",
            (run_id, kind_eff, str(path)),
        ).fetchone()
        if existing and not overwrite:
            if existing["sha256"] != digest or (existing["bytes"] is not None and byte_count is not None and int(existing["bytes"]) != byte_count):
                raise ValueError(
                    f"Артефакт уже существует и отличается (overwrite запрещён): "
                    f"run={run_id} kind={kind_eff} path={path}. "
                    f"Укажите revision или новый run-scoped путь."
                )
            return {"run_id": run_id, "kind": kind_eff, "path": str(path), "sha256": digest, "bytes": byte_count, "status": "exists"}
        _insert_artifact(connection, run_id, kind_eff, str(path), digest, byte_count)
    return {"run_id": run_id, "kind": kind_eff, "path": str(path), "sha256": digest, "bytes": byte_count}


def add_metric(
    run_id: str,
    metric: str,
    value: float | int | None,
    *,
    segment: str = "",
    fold: int | None = None,
    db_relative: str = DEFAULT_DB,
) -> None:
    """Добавляет метрику запуска."""
    with _connect(db_relative) as connection:
        _upsert_run(connection, run_id, {})
        connection.execute(
            """
            INSERT INTO metrics (run_id, metric, value, segment, fold)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                metric,
                _finite(value),
                segment,
                int(fold) if fold is not None else None,
            ),
        )


def add_decision(
    run_id: str,
    decision: str,
    decided_by: str,
    basis: str,
    *,
    decided_at: str | None = None,
    db_relative: str = DEFAULT_DB,
) -> None:
    """Фиксирует решение человека с автором, временем и основанием."""
    with _connect(db_relative) as connection:
        _upsert_run(connection, run_id, {})
        connection.execute(
            """
            INSERT INTO decisions (run_id, decision, decided_by, decided_at, basis)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, decision, decided_by, decided_at or _utc_now(), basis),
        )


def _artifacts(run_id: str, db_relative: str) -> list[dict[str, Any]]:
    """Возвращает артефакты запуска."""
    with _connect(db_relative) as connection:
        rows = connection.execute(
            "SELECT kind, path, sha256, bytes FROM artifacts WHERE run_id = ? ORDER BY kind, path",
            (run_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _metrics(run_id: str, db_relative: str) -> list[dict[str, Any]]:
    """Возвращает метрики запуска."""
    with _connect(db_relative) as connection:
        rows = connection.execute(
            """
            SELECT metric, value, segment, fold
            FROM metrics WHERE run_id = ?
            ORDER BY metric, segment, fold
            """,
            (run_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _decisions(run_id: str, db_relative: str) -> list[dict[str, Any]]:
    """Возвращает решения человека по запуску."""
    with _connect(db_relative) as connection:
        rows = connection.execute(
            """
            SELECT decision, decided_by, decided_at, basis
            FROM decisions WHERE run_id = ? ORDER BY id
            """,
            (run_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _pip_freeze() -> list[str]:
    """Возвращает детерминированный аналог ``pip freeze`` из текущего окружения."""
    packages: set[str] = set()
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name")
        version = distribution.version
        if name and version:
            packages.add(f"{name}=={version}")
    return sorted(packages, key=str.lower)


def _git_hash() -> str | None:
    """Возвращает commit hash с пометкой dirty либо None вне git-репозитория."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{commit}-dirty" if dirty else commit


def _code_snapshot() -> dict[str, Any]:
    """Фиксирует хеши исполняемого кода для воспроизводимости."""
    paths: list[Path] = []
    for folder in ("src", "ml"):
        paths.extend(sorted((PROJECT_ROOT / folder).glob("*.py")))
    for name in (
        "storage.py",
        "planner.py",
        "workflow.py",
        "gui.py",
        "baseline.py",
        "seasonality.py",
        "disaggregate.py",
        "validators.py",
    ):
        candidate = PROJECT_ROOT / name
        if candidate.is_file():
            paths.append(candidate)
    files = [
        {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "sha256": _sha256_file(path),
        }
        for path in paths
    ]
    digest = _sha256_text(
        "\n".join(f"{item['path']}:{item['sha256']}" for item in files)
    )
    return {"sha256": digest, "files": files, "git": _git_hash()}


def _finite(value: Any) -> float | None:
    """Приводит число к float, отбрасывая NaN и бесконечности."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _evaluation_summary(
    evaluation: dict[str, Any] | None,
    model_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """Извлекает метрики по фолдам и средние значения для реестра."""
    rows: list[dict[str, Any]] = []
    values: dict[str, list[float]] = {}
    coverage_values: list[float] = []
    folds: set[int] = set()
    if evaluation:
        for split in evaluation.get("splits", []):
            fold = split.get("fold")
            if isinstance(fold, int):
                folds.add(fold)
            for name, value in split.get("metrics", {}).items():
                number = _finite(value)
                if number is None:
                    continue
                rows.append(
                    {
                        "metric": str(name),
                        "value": number,
                        "segment": "",
                        "fold": fold if isinstance(fold, int) else None,
                    }
                )
                values.setdefault(str(name), []).append(number)
            coverage = _finite(split.get("coverage"))
            if coverage is not None:
                coverage_values.append(coverage)
                rows.append(
                    {
                        "metric": "coverage",
                        "value": coverage,
                        "segment": "",
                        "fold": fold if isinstance(fold, int) else None,
                    }
                )
    if not rows and model_metadata:
        for item in model_metadata.get("fold_metrics", []):
            fold = item.get("fold")
            if isinstance(fold, int):
                folds.add(fold)
            for name in ("wape", "mase", "mae", "rmse"):
                number = _finite(item.get(name))
                if number is None:
                    continue
                rows.append(
                    {
                        "metric": name,
                        "value": number,
                        "segment": "",
                        "fold": fold if isinstance(fold, int) else None,
                    }
                )
                values.setdefault(name, []).append(number)
    means: dict[str, float] = {}
    for name, items in values.items():
        means[name] = float(sum(items) / len(items))
        rows.append(
            {
                "metric": name,
                "value": means[name],
                "segment": "overall",
                "fold": None,
            }
        )
    coverage = (
        float(sum(coverage_values) / len(coverage_values))
        if coverage_values
        else None
    )
    if coverage is not None:
        rows.append(
            {
                "metric": "coverage",
                "value": coverage,
                "segment": "overall",
                "fold": None,
            }
        )
        means["coverage"] = coverage
    return {"rows": rows, "means": means, "coverage": coverage, "folds": sorted(folds)}


def _artifact_candidates(
    paths: dict[str, Any],
    run_id: str,
    model_metadata: dict[str, Any] | None,
) -> list[tuple[str, str, str | None]]:
    """Формирует список артефактов запуска с известными хешами."""
    models = str(paths.get("models", "data/models"))
    evaluations = str(paths.get("evaluations", "data/evaluations"))
    audits = str(paths.get("audits", "data/audits"))
    forecasts = str(paths.get("forecasts", "data/forecasts"))
    weeks = 6
    candidates: list[tuple[str, str, str | None]] = [
        ("cleaned_fact", str(paths.get("cleaned_fact", "data/cleaned_fact.parquet")), None),
        ("excluded_rows", str(paths.get("excluded_rows", "data/excluded_rows.parquet")), None),
        ("ingest_log", str(paths.get("ingest_log", "data/ingest_log.json")), None),
        ("model", f"{models}/{run_id}/model.txt", None),
        ("model_metadata", f"{models}/{run_id}/metadata.json", None),
        ("params", f"{models}/{run_id}/params.json", None),
        ("folds", f"{models}/{run_id}/folds.json", None),
        ("feature_registry", f"{models}/{run_id}/feature_registry.json", None),
        ("features", f"{models}/{run_id}/features.parquet", None),
        ("fold_predictions", f"{models}/{run_id}/fold_predictions.parquet", None),
        ("feature_importance", f"{models}/{run_id}/feature_importance.csv", None),
        ("config_snapshot", f"{models}/{run_id}/config_snapshot.yaml", None),
        ("resolved_config", f"{models}/{run_id}/resolved_config.yaml", None),
        ("evaluation", f"{evaluations}/{run_id}.json", None),
        ("ets", f"{evaluations}/{run_id}_ets.json", None),
        ("audit", f"{audits}/{run_id}_leakage.json", None),
        ("forecast", f"{forecasts}/{run_id}/forecast_{weeks}w.parquet", None),
        ("forecast_metadata", f"{forecasts}/{run_id}/forecast_{weeks}w_metadata.json", None),
        ("forecast_summary", f"{forecasts}/{run_id}/forecast_{weeks}w_summary.csv", None),
        ("reconciliation", f"{forecasts}/{run_id}/reconciliation_check.json", None),
    ]
    source = (model_metadata or {}).get("data_input")
    if source:
        candidates.insert(0, ("source", str(source), None))
    return candidates


def _write_manifest(
    run_id: str,
    payload: dict[str, Any],
    paths: dict[str, Any],
) -> str:
    """Атомарно записывает манифест запуска."""
    relative = manifest_relative(run_id, paths)
    storage.write_json_atomic(relative, payload)
    return relative


def check_acceptance(
    run_id: str,
    config_path: str = DEFAULT_CONFIG,
    *,
    db_relative: str | None = None,
) -> dict[str, Any]:
    """Проверяет приёмку: без манифеста она всегда FAIL."""
    config = _load_paths(config_path)
    paths = config["paths"]
    database = db_relative or _db_relative(paths)
    run = get_run(run_id, database)
    if run is None:
        return {
            "status": "FAIL",
            "reasons": [f"run {run_id} отсутствует в registry"],
        }
    relative = manifest_relative(run_id, paths)
    if _local_path(relative) is None:
        return {
            "status": "FAIL",
            "reasons": [f"манифест отсутствует: {relative}"],
        }
    reasons: list[str] = []
    audits = str(paths.get("audits", "data/audits"))
    audit = _read_optional(f"{audits}/{run_id}_leakage.json")
    audit_status = str(audit.get("status")) if audit else None
    require_audit = bool(config.get("features", {}).get("post_hoc", {}).get("require_audit", False))
    if audit_status == "FAIL":
        reasons.append("аудит утечек FAIL")
    if run["status"] != "completed":
        if reasons:
            return {"status": "FAIL", "reasons": reasons}
        pending = [f"статус запуска: {run['status']}; прогноз ещё не финализирован"]
        if require_audit and audit_status is None:
            pending.append("аудит утечек ещё не выполнен")
        return {"status": "PENDING", "reasons": pending}
    if require_audit and audit_status is None:
        reasons.append("отчёт аудита утечек отсутствует")
    forecasts = str(paths.get("forecasts", "data/forecasts"))
    forecast_metadata = _read_optional(f"{forecasts}/{run_id}/forecast_6w_metadata.json")
    reconciliation = _read_optional(f"{forecasts}/{run_id}/reconciliation_check.json")
    if forecast_metadata is None:
        reasons.append("метаданные прогноза отсутствуют")
    if not reconciliation or reconciliation.get("status") != "PASS":
        reasons.append("согласование иерархии не PASS")
    if int(run["sampled_flag"]):
        reasons.append("использована иллюстративная выборка")
    model_metadata = _read_optional(
        f"{paths.get('models', 'data/models')}/{run_id}/metadata.json"
    )
    evaluation = _read_optional(
        f"{paths.get('evaluations', 'data/evaluations')}/{run_id}.json"
    )
    summary = _evaluation_summary(evaluation, model_metadata)
    acceptance = config.get("acceptance", {})
    if "wape" not in summary["means"]:
        reasons.append("метрика WAPE отсутствует")
    elif "wape_max" in acceptance and summary["means"]["wape"] > float(acceptance["wape_max"]):
        reasons.append(
            f"WAPE {summary['means']['wape']:.4f} > {float(acceptance['wape_max']):.4f}"
        )
    if "mase" not in summary["means"]:
        reasons.append("метрика MASE отсутствует")
    elif "mase_max" in acceptance and summary["means"]["mase"] > float(acceptance["mase_max"]):
        reasons.append(
            f"MASE {summary['means']['mase']:.4f} > {float(acceptance['mase_max']):.4f}"
        )
    if "coverage_min" in acceptance:
        coverage = summary["coverage"]
        if coverage is None:
            reasons.append("покрытие интервала отсутствует")
        elif coverage < float(acceptance["coverage_min"]):
            reasons.append(
                f"покрытие {coverage:.4f} < {float(acceptance['coverage_min']):.4f}"
            )
    min_folds = int(
        acceptance.get("min_folds", config.get("validation", {}).get("n_folds", 0))
    )
    if min_folds and len(summary["folds"]) < min_folds:
        reasons.append(f"фолдов {len(summary['folds'])} < {min_folds}")
    return {"status": "FAIL" if reasons else "PASS", "reasons": reasons}


def update_latest(
    kind: str,
    run_id: str,
    *,
    extra: dict[str, Any] | None = None,
    paths: dict[str, Any] | None = None,
    manifest: str | None = None,
) -> str:
    """Атомарно обновляет latest-указатель модели или прогноза."""
    key = "latest_model" if kind == "model" else "latest_forecast"
    if key not in (paths or {}):
        raise ValueError(f"В configs/model.yaml отсутствует paths.{key}")
    payload = {
        "run_id": run_id,
        "updated_at": _utc_now(),
        "manifest": manifest or manifest_relative(run_id, paths),
        **(extra or {}),
    }
    storage.write_json_atomic(str(paths[key]), payload)
    return str(paths[key])


def _replace_run_metrics(
    connection: sqlite3.Connection,
    run_id: str,
    rows: Iterable[dict[str, Any]],
) -> None:
    """Заменяет метрики запуска актуальным набором."""
    connection.execute("DELETE FROM metrics WHERE run_id = ?", (run_id,))
    for row in rows:
        value = _finite(row.get("value"))
        connection.execute(
            """
            INSERT INTO metrics (run_id, metric, value, segment, fold)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                str(row["metric"]),
                value,
                str(row.get("segment") or ""),
                int(row["fold"]) if row.get("fold") is not None else None,
            ),
        )


def register_run(
    run_id: str,
    config_path: str = DEFAULT_CONFIG,
    *,
    started_at: str | None = None,
    finished_at: str | None = None,
    status: str | None = None,
    flow_run_id: str | None = None,
    db_relative: str | None = None,
) -> dict[str, Any]:
    """Фиксирует запуск, артефакты, метрики и манифест; обновляет latest.

    Функция идемпотентна: повторный вызов пересобирает манифест по текущим
    артефактам. Отсутствие манифеста при последующей проверке делает приёмку
    ``FAIL``.
    """
    config = _load_paths(config_path)
    paths = config["paths"]
    database = db_relative or _db_relative(paths)
    models = str(paths.get("models", "data/models"))
    model_metadata = _read_optional(f"{models}/{run_id}/metadata.json")
    params = _read_optional(f"{models}/{run_id}/params.json")
    forecasts = str(paths.get("forecasts", "data/forecasts"))
    forecast_metadata = _read_optional(f"{forecasts}/{run_id}/forecast_6w_metadata.json")
    resolved_status = status or (
        "completed" if forecast_metadata else ("trained" if model_metadata else "running")
    )
    resolved_started = (
        started_at
        or (model_metadata or {}).get("created_at")
        or _utc_now()
    )
    resolved_finished = (
        finished_at
        if finished_at is not None
        else (_utc_now() if resolved_status == "completed" else None)
    )
    ingest = _read_optional(str(paths.get("ingest_log", "data/ingest_log.json"))) or {}
    source = (model_metadata or {}).get("data_input")
    src_sha = ingest.get("source_sha256")
    cleaned_sha = ingest.get("cleaned_sha256")
    if not src_sha:
        source_path = _local_path(str(source)) if source else None
        src_sha = _sha256_file(source_path) if source_path else None
    cleaned_path = _local_path(str(paths.get("cleaned_fact", "data/cleaned_fact.parquet")))
    if not cleaned_sha and cleaned_path:
        cleaned_sha = _sha256_file(cleaned_path)
    config_file = storage.resolve_resource(config_path)
    config_sha = _sha256_file(config_file)
    freeze = _pip_freeze()
    environment_sha = _sha256_text("\n".join(freeze))
    code = _code_snapshot()
    history = ingest.get("history", {}) if isinstance(ingest, dict) else {}
    days_available = history.get("available_days")
    if days_available is None:
        days_available = (params or {}).get("history_days")
    rows_used = (
        (params or {}).get("training_rows")
        or (model_metadata or {}).get("training_rows")
    )
    sampling = (model_metadata or {}).get("sampling", {}) or (params or {}).get("sampling", {})
    sampled_flag = bool(
        (params or {}).get("sampling_flag")
        or (isinstance(sampling, dict) and sampling.get("illustrative"))
    )
    run_fields = {
        "started_at": resolved_started,
        "finished_at": resolved_finished,
        "status": resolved_status,
        "src_sha256": src_sha,
        "cleaned_sha256": cleaned_sha,
        "config_sha256": config_sha,
        "env_lock_sha256": environment_sha,
        "code_git_hash": code["git"],
        "days_available": int(days_available) if days_available is not None else None,
        "rows_used": int(rows_used) if rows_used is not None else None,
        "sampled_flag": int(sampled_flag),
        "acceptance_status": "PENDING",
    }
    artifacts: list[dict[str, Any]] = []
    known_hashes = {
        "source": src_sha,
        "cleaned_fact": cleaned_sha,
        "excluded_rows": ingest.get("excluded_sha256"),
    }
    with _connect(database) as connection:
        _upsert_run(connection, run_id, run_fields)
        for kind, path, known in _artifact_candidates(paths, run_id, model_metadata):
            target = _local_path(path)
            if target is None:
                continue
            digest = known or known_hashes.get(kind) or _sha256_file(target)
            size = int(target.stat().st_size)
            _insert_artifact(connection, run_id, kind, path, digest, size)
            artifacts.append(
                {"kind": kind, "path": path, "sha256": digest, "bytes": size}
            )
        evaluation = _read_optional(
            f"{paths.get('evaluations', 'data/evaluations')}/{run_id}.json"
        )
        summary = _evaluation_summary(evaluation, model_metadata)
        _replace_run_metrics(connection, run_id, summary["rows"])
    manifest_payload = {
        "schema_version": 1,
        "run_id": run_id,
        "flow_run_id": flow_run_id,
        "started_at": resolved_started,
        "finished_at": resolved_finished,
        "status": resolved_status,
        "hashes": {
            "src_sha256": src_sha,
            "cleaned_sha256": cleaned_sha,
            "config_sha256": config_sha,
            "env_lock_sha256": environment_sha,
            "code_git_hash": code["git"],
            "code_sha256": code["sha256"],
        },
        "source": source,
        "python": sys.version,
        "platform": platform.platform(),
        "pip_freeze": freeze,
        "code_files": code["files"],
        "artifacts": artifacts,
        "metrics": summary["rows"],
        "decisions": _decisions(run_id, database),
        "acceptance_status": "PENDING",
        "promotion_status": (model_metadata or {}).get("promotion_status", "UNVERIFIED"),
        "acceptance_reasons": [],
        "created_at": _utc_now(),
    }
    manifest_path = _write_manifest(run_id, manifest_payload, paths)
    acceptance = check_acceptance(run_id, config_path, db_relative=database)
    with _connect(database) as connection:
        _upsert_run(
            connection,
            run_id,
            {"acceptance_status": acceptance["status"]},
        )
    manifest_payload["acceptance_status"] = acceptance["status"]
    manifest_payload["acceptance_reasons"] = acceptance["reasons"]
    _write_manifest(run_id, manifest_payload, paths)
    latest: dict[str, str] = {}
    candidate_on_hold = (model_metadata or {}).get("promotion_status") == "HOLD"
    if not candidate_on_hold and _local_path(f"{models}/{run_id}/model.txt"):
        latest["model"] = update_latest(
            "model",
            run_id,
            extra={"model": f"{models}/{run_id}/model.txt"},
            paths=paths,
            manifest=manifest_path,
        )
    if not candidate_on_hold and _local_path(f"{forecasts}/{run_id}/forecast_6w.parquet"):
        latest["forecast"] = update_latest(
            "forecast",
            run_id,
            extra={"forecast": f"{forecasts}/{run_id}/forecast_6w.parquet"},
            paths=paths,
            manifest=manifest_path,
        )
    return {
        "run_id": run_id,
        "flow_run_id": flow_run_id,
        "status": resolved_status,
        "manifest": manifest_path,
        "registry": database,
        "acceptance_status": acceptance["status"],
        "acceptance_reasons": acceptance["reasons"],
        "latest": latest,
        "hashes": manifest_payload["hashes"],
        "pip_freeze": len(freeze),
        "artifacts": len(artifacts),
        "metrics": len(summary["rows"]),
    }
