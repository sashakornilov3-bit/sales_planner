from __future__ import annotations

"""Очистка реальных выгрузок отгрузок и контроль достаточности истории."""

import hashlib
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

import storage
from src.censored import mark_censored_rows, run_censored_pipeline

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

    metric_columns = [
        columns["qty"],
        columns.get("kg", "Отгружено кг"),
        columns["amount_no_vat"],
    ]
    negative = pd.Series(False, index=result.index)
    for column in metric_columns:
        if column in result.columns:
            negative = negative | (storage.numeric_series(result[column]).fillna(0) < 0)
    return_policy = str(model.get("target", {}).get("return_policy", "exclude_gross")).strip().lower()
    if return_policy not in {"exclude_gross", "net", "separate"}:
        raise ValueError(f"Неизвестная политика возвратов target.return_policy: {return_policy}")
    if return_policy == "exclude_gross":
        reasons = _reason(negative, "отрицательная отгрузка (возврат)", reasons)

    duplicates = result.duplicated(subset=[date_column, *keys, *metrics], keep="first")
    reasons = _reason(duplicates, "дубль", reasons)

    result["_exclude"] = reasons
    result["_is_return"] = negative.fillna(False)
    result["_return_policy"] = return_policy
    result["_promo"] = _text(result[columns["promo_operation"]]).ne("")
    border = as_of - pd.Timedelta(days=int(model["target"]["censoring_days"]))
    result["_censor"] = result[date_column] > border

    excluded = result[result["_exclude"] != ""].copy()
    clean = result[result["_exclude"] == ""].copy()

    counts = {str(key): int(value) for key, value in excluded["_exclude"].value_counts().to_dict().items()}
    duplicate_policy = str(model.get("target", {}).get("duplicate_policy", "aggregate")).strip().lower()
    if duplicate_policy not in {"aggregate", "drop"}:
        raise ValueError(f"Неизвестная политика дублей target.duplicate_policy: {duplicate_policy}")
    counts["duplicate_policy"] = duplicate_policy
    if duplicate_policy == "aggregate" and not clean.empty:
        key = [date_column, *keys]
        metric_cols = [
            columns["qty"],
            columns.get("kg", "Отгружено кг"),
            columns["amount_no_vat"],
            columns.get("amount_vat", "Сумма с НДС"),
        ]
        # Метрики приходят строками; groupby.sum() по строкам конкатенирует
        # значения ("2226" + "1104" -> "22261104") вместо сложения.
        for column in metric_cols:
            if column in clean.columns:
                clean[column] = storage.numeric_series(clean[column]).fillna(0.0)
        agg: dict[str, str] = {}
        helper = {"_exclude", "_promo", "_censor", "_is_return"}
        for column in clean.columns:
            if column in helper or column in key:
                continue
            if column in metric_cols:
                agg[column] = "sum"
            else:
                agg[column] = "first"
        before = len(clean)
        clean = clean.groupby(key, sort=False, dropna=False).agg(agg).reset_index()
        clean["_promo"] = (
            _text(clean[columns["promo_operation"]]).ne("")
            if columns.get("promo_operation") in clean.columns
            else False
        )
        clean["_censor"] = clean[date_column] > border
        clean["_exclude"] = ""
        clean["_is_return"] = False
        counts["rows_before_aggregate"] = int(before)
        counts["rows_after_aggregate"] = int(len(clean))
    counts.update(
        total_excluded=int(len(excluded)),
        total_kept=int(len(clean)),
        returns_rows=int(excluded["_is_return"].sum()) if "_is_return" in excluded else 0,
        promo_kept_for_ml=int(clean["_promo"].sum()) if "_promo" in clean else 0,
        censor_excluded_from_train=int(clean["_censor"].sum()) if "_censor" in clean else 0,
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


def _profile_frame(frame: pd.DataFrame, horizons: dict[str, Any], model: dict[str, Any], as_of: pd.Timestamp) -> dict[str, Any]:
    """Строит профиль сырого файла для контроля качества перед ML."""
    columns = horizons["columns"]
    date_column = columns["date"]
    key = [columns["client"], columns["sku"], columns["delivery_address"], date_column]
    metrics = [columns["qty"], columns.get("kg", "Отгружено кг"), columns["amount_no_vat"]]
    dates = storage.datetime_series(frame[date_column]) if date_column in frame.columns else pd.Series(dtype="datetime64[ns]")
    valid_dates = dates.dropna()
    negative: dict[str, Any] = {}
    for name, col in (("qty", columns["qty"]), ("kg", columns.get("kg", "Отгружено кг")), ("amount", columns["amount_no_vat"])):
        if col in frame.columns:
            values = storage.numeric_series(frame[col]).fillna(0)
            negative[name] = {"column": col, "rows": int((values < 0).sum()), "min": float(values.min()) if len(values) else 0.0}
    gaps: list[dict[str, Any]] = []
    if valid_dates.notna().any() and all(col in frame.columns for col in key):
        tmp = frame.copy()
        tmp[date_column] = dates
        qty = storage.numeric_series(tmp[columns["qty"]]).fillna(0) if columns["qty"] in tmp.columns else pd.Series(0, index=tmp.index)
        positive = tmp.loc[qty > 0, key].copy()
        for series_key, group in positive.dropna(subset=[date_column]).groupby([columns["client"], columns["sku"], columns["delivery_address"]], dropna=False):
            uniq = group[date_column].dropna().sort_values().drop_duplicates()
            diffs = uniq.diff().dt.days.dropna()
            large = diffs[diffs > 7]
            if not large.empty:
                gaps.append({"series": " | ".join(str(x) for x in (series_key if isinstance(series_key, tuple) else (series_key,))), "max_gap_days": int(large.max())})
        gaps = gaps[:20]
    posthoc = {}
    for name, col in (
        ("shelf_life", columns.get("shelf_life")),
        ("return_share", columns.get("return_share")),
        ("shortfall_qty", columns.get("shortfall_qty")),
    ):
        if col and col in frame.columns:
            series = frame[col]
            posthoc[name] = {"column": col, "filled_rows": int(series.notna().sum()), "filled_share": round(float(series.notna().mean()), 6)}
    distributions: dict[str, Any] = {}
    for name, col in (
        ("promo_type", columns.get("promo_type")),
        ("promo_status", columns.get("promo_operation")),
        ("store_format", columns.get("store_format")),
        ("channel", columns.get("channel")),
    ):
        if col and col in frame.columns:
            values = frame[col].astype("string").fillna("").str.strip()
            values = values.replace("", "пусто")
            distributions[name] = values.value_counts().head(20).astype(int).to_dict()
    duplicate_rows = int(frame.duplicated(subset=[c for c in key if c in frame.columns]).sum()) if all(c in frame.columns for c in key) else 0
    return {
        "status": "ok",
        "as_of": as_of.strftime("%Y-%m-%d"),
        "rows": int(len(frame)),
        "date_min": valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None,
        "date_max": valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None,
        "date_range": {
            "min": valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None,
            "max": valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None,
        },
        "key_columns": key,
        "negative_rows": negative,
        "duplicate_key_rows": duplicate_rows,
        "gaps_gt_7_days": gaps,
        "post_hoc_fill": posthoc,
        "distributions": distributions,
        "columns_present": [c for c in horizons.get("columns", {}).values() if c in frame.columns],
    }


def run_ingest(
    path: str | Path,
    as_of: str | date,
    *,
    enforce_history: bool = True,
) -> dict[str, Any]:
    """Очищает реальную выгрузку и пишет локальные артефакты подготовки данных.

    Args:
        path: абсолютный путь к локальному XLSX- или Parquet-файлу отгрузок.
        as_of: дата среза в формате YYYY-MM-DD или объект даты.
        enforce_history: проверять ли достаточность истории для rolling-origin.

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
    if enforce_history:
        _assert_history(history)
    else:
        history["warning"] = (
            None
            if history["available_days"] >= history["required_days"]
            else f"[НЕДОСТАТОЧНО ДАННЫХ] дефицит={history['deficit']} дней"
        )

    cleaned_relative = str(model["paths"]["cleaned_fact"])
    excluded_relative = str(model["paths"]["excluded_rows"])
    lost_relative = str(model["paths"].get("lost_sales", "data/lost_sales.parquet"))
    censored_report_relative = str(
        model["paths"].get("censored_report", "data/censored_report.json")
    )
    returns_relative = "data/returns_rows.parquet"
    log_relative = str(model["paths"]["ingest_log"])
    profile_relative = "data/data_profile.json"
    helper_columns = ["_exclude", "_promo", "_censor", "_is_return"]
    cleaned_out = clean.drop(columns=[c for c in helper_columns if c in clean.columns]).copy()
    cleaned_out = mark_censored_rows(
        cleaned_out,
        str(horizons["columns"]["shortfall_qty"]),
        horizons=horizons,
    )
    cleaned_path = storage.write_parquet_atomic(cleaned_relative, cleaned_out)
    excluded_path = storage.write_parquet_atomic(excluded_relative, excluded)
    returns = excluded[excluded["_is_return"] == True].copy() if "_is_return" in excluded.columns else excluded.head(0).copy()  # noqa: E712
    if "is_return" not in returns.columns and "_is_return" in returns.columns:
        returns["is_return"] = returns["_is_return"].astype(bool)
    returns_path = storage.write_parquet_atomic(returns_relative, returns)
    cleaned_sha256 = _hash_file(cleaned_path)
    excluded_sha256 = _hash_file(excluded_path)
    profile = _profile_frame(frame, horizons, model, stamp)
    profile.update(
        {
            "source": str(source),
            "source_sha256": source_sha256,
            "duplicate_policy": counts.get("duplicate_policy", "aggregate"),
            "negative_share": {
                name: round(inner["rows"] / max(int(len(frame)), 1), 6)
                for name, inner in (profile.get("negative_rows") or {}).items()
            },
            "return_rows": int(len(returns)),
            "excluded_rows": int(len(excluded)),
            "kept_rows": int(len(clean)),
        }
    )
    profile_path = storage.write_json_atomic(profile_relative, profile)

    censored = run_censored_pipeline(
        cleaned_fact_path=cleaned_relative,
        horizons_path="configs/horizons.yaml",
        output_lost_sales=lost_relative,
        output_report=censored_report_relative,
    )
    lost_sha256 = _hash_file(storage.resolve_writable(lost_relative))
    censored_report_sha256 = _hash_file(
        storage.resolve_writable(censored_report_relative)
    )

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
            "returns_rows": _hash_file(returns_path),
            "lost_sales": lost_sha256,
            "censored_report": censored_report_sha256,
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
            {
                "path": returns_relative,
                "rows": int(len(returns)),
                "sha256": _hash_file(returns_path),
            },
            {
                "path": profile_relative,
                "sha256": _hash_file(profile_path),
            },
            {
                "path": lost_relative,
                "rows": int(censored.get("rows_total", 0)),
                "sha256": lost_sha256,
            },
            {
                "path": censored_report_relative,
                "sha256": censored_report_sha256,
            },
        ],
        "artifacts": [
            {"path": log_relative},
            {"path": profile_relative},
            {"path": returns_relative},
            {"path": lost_relative},
            {"path": censored_report_relative},
        ],
        "profile": profile,
        "censored": censored,
    }
    storage.write_json_atomic(log_relative, payload)
    return payload


def prepare_fact(path: str | Path, as_of: str | date | None = "auto") -> dict[str, Any]:
    """Очищает факт перед ML и возвращает путь cleaned_fact.

    Для сырых XLSX/Parquet выполняется ingest; возвраты остаются в
    `data/excluded_rows.parquet` с `is_return=True` и причиной исключения.
    """
    model, horizons = _load_configs()
    source = storage.resolve_input(str(path))
    if not source.is_file():
        raise ValueError(f"Входной файл не найден: {path}")
    cleaned_default = storage.resolve_writable(str(model["paths"].get("cleaned_fact", "data/cleaned_fact.parquet")))
    source_resolved = source.resolve()
    if source.suffix.lower() == ".parquet" and source_resolved == cleaned_default.resolve():
        stamp = _parse_as_of(as_of) if as_of not in (None, "", "auto") else None
        return {
            "status": "ok",
            "source": str(source),
            "as_of": stamp.strftime("%Y-%m-%d") if stamp is not None else None,
            "cleaned_fact": str(source),
            "rows_kept": None,
            "rows_excluded": None,
            "exclusions": {},
            "skipped": True,
        }
    if source.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(
            "Поддерживаются только локальные XLSX/Parquet-выгрузки; "
            f"получено: {source.suffix or 'без расширения'}"
        )
    frame = storage.read_fact(str(source), horizons)
    if as_of in (None, "", "auto"):
        date_column = horizons["columns"]["date"]
        dates = storage.datetime_series(frame[date_column]).dropna() if date_column in frame.columns else pd.Series(dtype="datetime64[ns]")
        if dates.empty:
            raise ValueError("Не удалось определить as_of=auto: в файле нет корректных дат")
        stamp = dates.max().normalize()
    else:
        stamp = _parse_as_of(as_of)
    payload = run_ingest(source, stamp.date().isoformat(), enforce_history=False)
    payload["cleaned_fact"] = str(storage.resolve_writable(str(model["paths"]["cleaned_fact"])))
    return payload
