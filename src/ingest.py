from __future__ import annotations

"""Очистка реальных выгрузок отгрузок и контроль достаточности истории."""

import hashlib
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

import storage

HASH_CHUNK_BYTES = 1024 * 1024
ALLOWED_SUFFIXES = {".xlsx", ".parquet"}


def _hash_file(path: Path) -> str:
    """Возвращает SHA-256 локального файла потоковым чтением."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _parse_as_of(value: str | date) -> pd.Timestamp:
    """Преобразует дату среза в полуночную временную метку."""
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Некорректная дата среза as_of: {value}") from exc
    if pd.isna(stamp):
        raise ValueError(f"Некорректная дата среза as_of: {value}")
    return stamp.normalize()


def _load_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    """Читает конфигурации модели и колонок без изменения файлов."""
    model = storage.load_yaml_config(
        "configs/model.yaml", required=("data", "target", "validation", "paths")
    )
    horizons = storage.load_config("configs/horizons.yaml")
    paths = model["paths"]
    absent = [
        key
        for key in ("cleaned_fact", "excluded_rows", "ingest_log")
        if key not in paths
    ]
    if absent:
        raise ValueError(f"В configs/model.yaml отсутствуют пути: {', '.join(absent)}")
    exclusions = model["target"].get("exclusions")
    if not isinstance(exclusions, dict) or "service_markers" not in exclusions or "row_pattern" not in exclusions:
        raise ValueError("В configs/model.yaml отсутствует секция target.exclusions")
    if "note_column" not in model["target"]:
        raise ValueError("В configs/model.yaml отсутствует target.note_column")
    return model, horizons


def _read_source(path_value: str | Path, horizons: dict[str, Any]) -> Path:
    """Проверяет локальный XLSX/Parquet-источник и возвращает его путь."""
    path = storage.resolve_input(str(path_value))
    if not path.is_file():
        raise ValueError(f"Входной файл не найден: {path_value}")
    if path.stat().st_size == 0:
        raise ValueError(f"Входной файл пуст: {path_value}")
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(
            "Поддерживаются только локальные XLSX/Parquet-выгрузки; "
            f"получено: {path.suffix or 'без расширения'}"
        )
    return path


def _text(values: pd.Series) -> pd.Series:
    """Приводит значения к нижнему регистру для сравнения меток."""
    return values.astype("string").fillna("").str.strip().str.lower()


def _reason(mask: pd.Series, reason: str, current: pd.Series) -> pd.Series:
    """Записывает первую причину исключения для каждой строки."""
    return current.mask(mask.fillna(False) & (current == ""), reason)


def _mark_rows(
    frame: pd.DataFrame,
    model: dict[str, Any],
    horizons: dict[str, Any],
    as_of: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Разделяет выгрузку на очищенные и исключённые строки."""
    columns = horizons["columns"]
    exclusions = model["target"]["exclusions"]
    keys = [columns["client"], columns["sku"], columns["delivery_address"]]
    metrics = [columns["qty"], columns["kg"], columns["amount_no_vat"]]
    date_column = columns["date"]
    note_column = str(model["target"]["note_column"])

    result = frame.copy()
    if note_column not in result.columns:
        result[note_column] = ""
    reasons = pd.Series("", index=result.index, dtype="string")

    markers = set(exclusions["service_markers"])
    service = (
        _text(result[columns["client"]]).isin(markers)
        | _text(result[columns["sku"]]).isin(markers)
        | _text(result[date_column].astype(str)).isin(markers)
    )
    reasons = _reason(service, "служебный итог", reasons)

    pattern = str(exclusions["row_pattern"])
    test_rows = _text(result[columns["client"]]).str.contains(pattern, regex=True, na=False) | _text(
        result[note_column]
    ).str.contains(pattern, regex=True, na=False)
    reasons = _reason(test_rows, "тестовая строка", reasons)

    missing = (
        result[keys].isna().any(axis=1)
        | (_text(result[columns["client"]]) == "")
        | (_text(result[columns["sku"]]) == "")
        | (_text(result[columns["delivery_address"]]) == "")
    )
    reasons = _reason(missing, "пропуск ключевого поля", reasons)

    dates = storage.datetime_series(result[date_column])
    reasons = _reason(dates.isna(), "некорректная дата", reasons)
    result[date_column] = dates

    negative = (
        storage.numeric_series(result[columns["qty"]]).fillna(0) < 0
    ) | (storage.numeric_series(result[columns["amount_no_vat"]]).fillna(0) < 0)
    reasons = _reason(negative, "отрицательная отгрузка (возврат)", reasons)

    duplicates = result.duplicated(subset=[date_column, *keys, *metrics], keep="first")
    reasons = _reason(duplicates, "дубль", reasons)

    result["_exclude"] = reasons
    result["_promo"] = _text(result[columns["promo_operation"]]).ne("")
    border = as_of - pd.Timedelta(days=int(model["target"]["censoring_days"]))
    result["_censor"] = result[date_column] > border

    excluded = result[result["_exclude"] != ""].copy()
    clean = result[result["_exclude"] == ""].copy()
    counts = {str(key): int(value) for key, value in excluded["_exclude"].value_counts().to_dict().items()}
    counts.update(
        total_excluded=int(len(excluded)),
        total_kept=int(len(clean)),
        promo_kept_for_ml=int(clean["_promo"].sum()),
        censor_excluded_from_train=int(clean["_censor"].sum()),
    )
    return clean, excluded, counts


def _history_requirements(model: dict[str, Any]) -> dict[str, int]:
    """Возвращает параметры гейта достаточности истории."""
    validation = model["validation"]
    min_train_weeks = int(validation["min_train_weeks"])
    test_window_weeks = int(validation["test_window_weeks"])
    n_folds = int(validation["n_folds"])
    embargo_days = int(validation["embargo_days"])
    min_train_days = min_train_weeks * 7
    test_days = test_window_weeks * 7
    test_days_total = test_days * n_folds
    return {
        "min_train_weeks": min_train_weeks,
        "min_train_days": min_train_days,
        "test_window_weeks": test_window_weeks,
        "test_days": test_days,
        "test_days_total": test_days_total,
        "n_folds": n_folds,
        "embargo_days": embargo_days,
        "required_days": min_train_days + test_days_total + embargo_days,
    }


def _history_facts(
    clean: pd.DataFrame,
    date_column: str,
    as_of: pd.Timestamp,
    requirements: dict[str, int],
) -> dict[str, Any]:
    """Считает доступные дни по нецензурированной очищенной истории."""
    dates = clean.loc[~clean["_censor"], date_column].dropna().dt.normalize()
    if dates.empty:
        start = None
        end = None
        available_days = 0
    else:
        start = dates.min().strftime("%Y-%m-%d")
        end = dates.max().strftime("%Y-%m-%d")
        available_days = int((dates.max() - dates.min()).days) + 1
    required_days = requirements["required_days"]
    return {
        "start": start,
        "end": end,
        "as_of": as_of.strftime("%Y-%m-%d"),
        "available_days": available_days,
        "unique_days": int(dates.nunique()),
        "basis": "calendar_span_after_censoring",
        **requirements,
        "required_days": required_days,
        "deficit": max(0, required_days - available_days),
    }


def _assert_history(history: dict[str, Any]) -> None:
    """Прерывает обработку при нехватке истории с точными числами."""
    if history["available_days"] >= history["required_days"]:
        return
    raise ValueError(
        "[НЕДОСТАТОЧНО ДАННЫХ] "
        f"доступно_дней={history['available_days']}; "
        f"требуется>={history['required_days']} "
        f"(min_train_weeks={history['min_train_weeks']}*7={history['min_train_days']} + "
        f"n_folds={history['n_folds']}*test_window_weeks="
        f"{history['test_window_weeks']}*7={history['test_days_total']} + "
        f"embargo_days={history['embargo_days']}); "
        f"дефицит={history['deficit']} дней. "
        f"История после цензуры: {history['start']}..{history['end']}; "
        f"as_of={history['as_of']}; "
        f"censoring_days={history['censoring_days']}"
    )


def run_ingest(path: str | Path, as_of: str | date) -> dict[str, Any]:
    """Очищает реальную выгрузку и пишет локальные артефакты подготовки данных.

    Args:
        path: абсолютный путь к локальному XLSX- или Parquet-файлу отгрузок.
        as_of: дата среза в формате YYYY-MM-DD или объект даты.

    Returns:
        Словарь со счётчиками, историей, путями и SHA-256 входов и выходов.

    Raises:
        ValueError: недопустимый источник, конфигурация, дата или нехватка истории.
        OSError: локальный файл недоступен для чтения или записи.
    """
    model, horizons = _load_configs()
    stamp = _parse_as_of(as_of)
    source = _read_source(path, horizons)
    source_sha256 = _hash_file(source)
    frame = storage.read_fact(str(source), horizons)
    if frame.empty:
        raise ValueError(f"Выгрузка не содержит строк данных: {source}")

    clean, excluded, counts = _mark_rows(frame, model, horizons, stamp)
    requirements = _history_requirements(model)
    history = _history_facts(clean, horizons["columns"]["date"], stamp, requirements)
    history["censoring_days"] = int(model["target"]["censoring_days"])
    _assert_history(history)

    cleaned_relative = str(model["paths"]["cleaned_fact"])
    excluded_relative = str(model["paths"]["excluded_rows"])
    log_relative = str(model["paths"]["ingest_log"])
    helper_columns = ["_exclude", "_promo", "_censor"]
    cleaned_path = storage.write_parquet_atomic(
        cleaned_relative, clean.drop(columns=helper_columns)
    )
    excluded_path = storage.write_parquet_atomic(excluded_relative, excluded)
    cleaned_sha256 = _hash_file(cleaned_path)
    excluded_sha256 = _hash_file(excluded_path)

    payload: dict[str, Any] = {
        "status": "ok",
        "source": str(source),
        "source_bytes": int(source.stat().st_size),
        "as_of": stamp.strftime("%Y-%m-%d"),
        "rows_read": int(len(frame)),
        "rows_kept": int(len(clean)),
        "rows_excluded": int(len(excluded)),
        "exclusions": counts,
        "history": history,
        "source_sha256": source_sha256,
        "cleaned_sha256": cleaned_sha256,
        "excluded_sha256": excluded_sha256,
        "sha256": {
            "source": source_sha256,
            "cleaned_fact": cleaned_sha256,
            "excluded_rows": excluded_sha256,
        },
        "inputs": [
            {
                "path": str(source),
                "bytes": int(source.stat().st_size),
                "sha256": source_sha256,
            }
        ],
        "outputs": [
            {
                "path": cleaned_relative,
                "rows": int(len(clean)),
                "sha256": cleaned_sha256,
            },
            {
                "path": excluded_relative,
                "rows": int(len(excluded)),
                "sha256": excluded_sha256,
            },
        ],
        "artifacts": [{"path": log_relative}],
    }
    storage.write_json_atomic(log_relative, payload)
    return payload
