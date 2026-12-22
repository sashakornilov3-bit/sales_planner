from __future__ import annotations

"""Единая раскладка артефактов (run-scoped, без перезаписи)."""

import hashlib
from pathlib import Path

from storage import resolve_writable


def run_scoped_path(kind_dir: str, run_id: str, name: str) -> Path:
    """Возвращает run-scoped путь вида <kind_dir>/<run_id>/<name>."""
    safe_run = str(run_id).strip()
    safe_name = Path(str(name)).name
    if not safe_run:
        raise ValueError("run_id обязателен для run-scoped артефакта")
    if not safe_name:
        raise ValueError("Имя артефакта обязательно")
    return Path(kind_dir) / safe_run / safe_name


def sha256_file(path: str | Path) -> str:
    target = resolve_writable(str(path))
    h = hashlib.sha256()
    with target.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_no_overwrite(path: str | Path, *, content_sha256: str | None = None) -> Path:
    """Запрещает перезапись существующего артефакта другим содержимым."""
    target = resolve_writable(str(path))
    if not target.exists():
        return target
    if content_sha256 is None:
        raise ValueError(f"Артефакт уже существует (overwrite запрещён): {path}")
    existing = sha256_file(target)
    if existing != content_sha256:
        raise ValueError(
            f"Артефакт уже существует с другим sha256 (overwrite запрещён): {path}"
        )
    return target
