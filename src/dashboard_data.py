from __future__ import annotations

"""Только чтение реестра запусков для Streamlit и статического dashboard."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import storage

DEFAULT_CONFIG = "configs/model.yaml"
DEFAULT_DB = "data/registry.sqlite"
RUN_COLUMNS = (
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


def _database(paths: dict[str, Any] | None = None) -> Path:
    """Возвращает путь SQLite-реестра без создания файла."""
    relative = str((paths or {}).get("registry", DEFAULT_DB))
    return storage.resolve_writable(relative)


def _connect_readonly(path: Path) -> sqlite3.Connection:
    """Открывает SQLite строго на чтение; отсутствие файла не создаёт."""
    if not path.is_file():
        raise ValueError(f"Реестр не найден: {path}")
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    return connection


def read_runs(paths: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Читает все запуски реестра, новые сверху."""
    path = _database(paths)
    if not path.is_file():
        return []
    columns = ", ".join(RUN_COLUMNS)
    try:
        with closing(_connect_readonly(path)) as connection:
            rows = connection.execute(
                f"""
                SELECT {columns} FROM runs
                ORDER BY COALESCE(finished_at, started_at) DESC, run_id DESC
                """
            ).fetchall()
    except sqlite3.Error as exc:
        raise ValueError(f"Не удалось прочитать реестр {path}: {exc}") from exc
    return [dict(row) for row in rows]


def read_children(
    run_id: str,
    paths: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Читает артефакты, метрики и решения выбранного запуска."""
    path = _database(paths)
    if not path.is_file():
        return {"artifacts": [], "metrics": [], "decisions": []}
    try:
        with closing(_connect_readonly(path)) as connection:
            artifacts = connection.execute(
                """
                SELECT kind, path, sha256, bytes FROM artifacts
                WHERE run_id = ? ORDER BY kind, path
                """,
                (run_id,),
            ).fetchall()
            metrics = connection.execute(
                """
                SELECT metric, value, segment, fold FROM metrics
                WHERE run_id = ? ORDER BY metric, segment, fold
                """,
                (run_id,),
            ).fetchall()
            decisions = connection.execute(
                """
                SELECT decision, decided_by, decided_at, basis FROM decisions
                WHERE run_id = ? ORDER BY id
                """,
                (run_id,),
            ).fetchall()
    except sqlite3.Error as exc:
        raise ValueError(f"Не удалось прочитать реестр {path}: {exc}") from exc
    return {
        "artifacts": [dict(row) for row in artifacts],
        "metrics": [dict(row) for row in metrics],
        "decisions": [dict(row) for row in decisions],
    }


def resolve_run(
    runs: list[dict[str, Any]],
    run_id: str | None = None,
) -> str | None:
    """Выбирает явный запуск или самый свежий из реестра.

    Args:
        runs: строки реестра запусков.
        run_id: явный идентификатор; пустое значение означает latest-запуск.

    Returns:
        Идентификатор выбранного запуска или ``None`` для пустого реестра.

    Raises:
        ValueError: явный ``run_id`` отсутствует в реестре.
    """
    available = {str(row.get("run_id")) for row in runs}
    if run_id:
        if run_id not in available:
            raise ValueError(
                f"Запуск {run_id} отсутствует в реестре. "
                "Выполните полный ML-цикл или flow, либо очистите ML-run ID."
            )
        return run_id
    if runs:
        return str(runs[0].get("run_id"))
    return None
