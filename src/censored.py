from __future__ import annotations

"""Маркировка недогрузов (цензура спроса) и диагностика потерь продаж."""

from typing import Any

import numpy as np
import pandas as pd

from storage import (
    datetime_series,
    load_config,
    numeric_series,
    read_parquet,
    resolve_writable,
    write_json_atomic,
    write_parquet_atomic,
)


def _safe_float(value: Any) -> float:
    number = float(value)
    return number if np.isfinite(number) else float("nan")


def _resolve_column(
    frame: pd.DataFrame,
    requested: str,
    horizons: dict[str, Any] | None = None,
) -> str:
    """Находит колонку с учётом алиасов из конфигурации горизонтов."""
    candidates: list[str] = []
    if requested:
        candidates.append(str(requested))
    aliases = (horizons or {}).get("column_aliases", {})
    if requested in aliases:
        candidates.extend(str(name) for name in aliases[requested])
    for canonical, names in aliases.items():
        if requested == canonical or requested in names:
            candidates.append(str(canonical))
            candidates.extend(str(name) for name in names)
    seen: set[str] = set()
    for name in candidates:
        if name in frame.columns and name not in seen:
            return name
    raise ValueError(
        f"В данных нет колонки {requested!r}; доступны: "
        f"{', '.join(map(str, frame.columns[:20]))}"
    )


def mark_censored_rows(
    frame: pd.DataFrame,
    shortfall_column: str,
    *,
    horizons: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Помечает строки с недогрузом как цензурированные без изменения таргета.

    Args:
        frame: исходный факт.
        shortfall_column: каноническая колонка недогруза из конфигурации.
        horizons: конфигурация горизонтов с алиасами колонок.

    Returns:
        Копия факта с колонками ``shortfall_qty`` и ``is_censored``.
    """
    result = frame.copy()
    column = _resolve_column(result, shortfall_column, horizons)
    shortfall = numeric_series(result[column]).fillna(0.0)
    result["shortfall_qty"] = shortfall.astype(float)
    result["is_censored"] = shortfall > 0
    return result


def build_lost_sales_frame(
    frame: pd.DataFrame,
    *,
    qty_column: str,
    shortfall_column: str,
    date_column: str,
    horizons: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Формирует артефакт lost_sales: заказ ≈ отгружено + недогруз.

    Args:
        frame: исходный факт.
        qty_column: каноническая колонка отгруженного количества.
        shortfall_column: каноническая колонка недогруза.
        date_column: каноническая колонка даты.
        horizons: конфигурация горизонтов с алиасами колонок.

    Returns:
        Копия факта с диагностическими колонками; исходный таргет не меняется.

    Raises:
        ValueError: одна из обязательных колонок отсутствует.
    """
    work = mark_censored_rows(frame, shortfall_column, horizons=horizons)
    qty = _resolve_column(work, qty_column, horizons)
    date = _resolve_column(work, date_column, horizons)
    shipped = numeric_series(work[qty]).fillna(0.0)
    shortfall = numeric_series(work["shortfall_qty"]).fillna(0.0).clip(lower=0.0)
    work["shipped_qty"] = shipped.astype(float)
    work["shortfall_qty"] = shortfall.astype(float)
    work["order_qty_proxy"] = (shipped + shortfall).astype(float)
    work["lost_sales_qty"] = shortfall.astype(float)
    work[date] = datetime_series(work[date])
    return work


def _series(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)


def _wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = float(np.abs(actual).sum())
    if denominator == 0 or not len(actual):
        return float("nan")
    return float(np.abs(actual - predicted).sum() / denominator)


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    if not len(actual):
        return float("nan")
    return float(np.mean(np.abs(actual - predicted)))


def _subset_metrics(part: pd.DataFrame, actual_col: str, pred_col: str) -> dict[str, Any]:
    actual = _series(part[actual_col])
    predicted = _series(part[pred_col])
    return {
        "rows": int(len(part)),
        "wape": _safe_float(_wape(actual, predicted)),
        "mae": _safe_float(_mae(actual, predicted)),
        "actual_sum": _safe_float(float(np.sum(actual))),
        "pred_sum": _safe_float(float(np.sum(predicted))),
    }


def build_censored_report(
    lost_sales: pd.DataFrame,
    *,
    prediction_frame: pd.DataFrame | None = None,
    actual_col: str = "shipped_qty",
    pred_col: str = "y_pred",
) -> dict[str, Any]:
    """Считает долю цензурированных строк и вклад в ошибку прогноза.

    Args:
        lost_sales: артефакт с колонками ``is_censored`` и ``shipped_qty``.
        prediction_frame: прогноз фолдов с колонками факта, предсказания и флагами цензуры.
        actual_col: колонка факта отгрузки в прогнозе.
        pred_col: колонка предсказания в прогнозе.

    Returns:
        Отчёт с долей цензуры и диагностикой WAPE по подмножествам.
    """
    total = int(len(lost_sales))
    censored_mask = (
        lost_sales.get("is_censored", pd.Series(False, index=lost_sales.index))
        .fillna(False)
        .astype(bool)
    )
    censored_rows = int(censored_mask.sum())
    shipped = _series(lost_sales.get("shipped_qty", pd.Series(dtype=float)))
    shortfall = _series(lost_sales.get("shortfall_qty", pd.Series(dtype=float)))
    order_proxy = _series(lost_sales.get("order_qty_proxy", pd.Series(dtype=float)))
    report: dict[str, Any] = {
        "status": "ok",
        "rows_total": total,
        "rows_censored": censored_rows,
        "censored_share_rows": _safe_float(censored_rows / total) if total else 0.0,
        "shipped_qty_sum": _safe_float(float(np.sum(shipped))),
        "shortfall_qty_sum": _safe_float(float(np.sum(shortfall))),
        "order_qty_proxy_sum": _safe_float(float(np.sum(order_proxy))),
        "censored_share_qty": _safe_float(
            float(np.sum(shortfall) / max(float(np.sum(order_proxy)), 1e-9))
        ),
        "target_policy": "shipment_target_unchanged",
        "wape_denominator": "abs_sum_actual",
        "note": "Целевая переменная отгрузки не заменяется заказом; lost_sales — отдельный артефакт.",
        "diagnostics": {},
    }

    if prediction_frame is None or prediction_frame.empty:
        return report
    predictions = prediction_frame.copy()
    actual_name = actual_col if actual_col in predictions.columns else (
        "y_true" if "y_true" in predictions.columns else actual_col
    )
    pred_name = pred_col if pred_col in predictions.columns else (
        "y_pred" if "y_pred" in predictions.columns else pred_col
    )
    if actual_name not in predictions.columns or pred_name not in predictions.columns:
        report["diagnostics"] = {
            "status": "missing_prediction_columns",
            "actual_col": actual_name,
            "pred_col": pred_name,
        }
        return report
    if "is_censored" not in predictions.columns:
        if "shortfall_qty" in predictions.columns:
            flags = numeric_series(predictions["shortfall_qty"]).fillna(0.0) > 0
            predictions["is_censored"] = flags
        else:
            report["diagnostics"] = {"status": "missing_censoring_flags"}
            return report
    mask = predictions["is_censored"].fillna(False).astype(bool)
    actual_all = _series(predictions[actual_name])
    pred_all = _series(predictions[pred_name])
    error_all = np.abs(actual_all - pred_all)
    error_censored = float(np.sum(error_all[mask.to_numpy(dtype=bool)]))
    total_error = float(np.sum(error_all))
    report["diagnostics"] = {
        "status": "ok",
        "rows_with_predictions": int(len(predictions)),
        "censored_rows_with_predictions": int(mask.sum()),
        "overall": _subset_metrics(predictions, actual_name, pred_name),
        "uncensored_subset": _subset_metrics(predictions.loc[~mask], actual_name, pred_name),
        "censored_subset": _subset_metrics(predictions.loc[mask], actual_name, pred_name),
        "censored_abs_error_share": (
            _safe_float(error_censored / total_error) if total_error > 0 else float("nan")
        ),
        "actual_col": actual_name,
        "pred_col": pred_name,
    }
    return report


def attach_censoring_flags(
    predictions: pd.DataFrame,
    lost_sales: pd.DataFrame,
    keys: list[str],
    date_column: str,
) -> pd.DataFrame:
    """Присоединяет флаг недогруза к прогнозу по сущности и дате.

    Args:
        predictions: прогноз фолдов.
        lost_sales: артефакт с флагами цензуры.
        keys: ключи сущности из конфигурации валидации.
        date_column: каноническая колонка даты.

    Returns:
        Прогноз с колонками ``is_censored`` и ``shortfall_qty``.

    Raises:
        ValueError: в одном из фреймов нет ключей соединения.
    """
    join_keys = [*keys, date_column]
    missing = [
        name
        for name in join_keys
        if name not in predictions.columns or name not in lost_sales.columns
    ]
    if missing:
        raise ValueError(
            "Нет колонок для сопоставления цензуры с прогнозом: "
            f"{', '.join(missing)}"
        )
    extra_columns = [
        name
        for name in ("is_censored", "shortfall_qty", "lost_sales_qty")
        if name in lost_sales.columns
    ]
    extra = lost_sales[[*join_keys, *extra_columns]].drop_duplicates(join_keys)
    work = predictions.drop(
        columns=[name for name in extra_columns if name in predictions.columns]
    ).merge(extra, on=join_keys, how="left")
    if "is_censored" not in work.columns:
        if "shortfall_qty" in work.columns:
            work["is_censored"] = numeric_series(work["shortfall_qty"]).fillna(0.0) > 0
        else:
            work["is_censored"] = False
    work["is_censored"] = work["is_censored"].fillna(False).astype(bool)
    if "shortfall_qty" in work.columns:
        work["shortfall_qty"] = numeric_series(work["shortfall_qty"]).fillna(0.0)
    return work


def refresh_censored_report(
    prediction_frame: pd.DataFrame,
    *,
    lost_sales_path: str,
    report_path: str,
    actual_col: str,
    pred_col: str,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Обновляет censored_report.json после оценки прогноза.

    Args:
        prediction_frame: прогноз с флагами цензуры.
        lost_sales_path: относительный путь артефакта lost_sales.parquet.
        report_path: относительный путь отчёта.
        actual_col: колонка факта отгрузки.
        pred_col: колонка предсказания.
        run_id: идентификатор запуска для отчёта.

    Returns:
        Записанный отчёт с диагностикой по нецензурированным строкам.
    """
    lost_sales = read_parquet(lost_sales_path)
    report = build_censored_report(
        lost_sales,
        prediction_frame=prediction_frame,
        actual_col=actual_col,
        pred_col=pred_col,
    )
    if run_id:
        report["run_id"] = run_id
    report["artifacts"] = {
        "lost_sales": str(resolve_writable(lost_sales_path)),
        "censored_report": str(resolve_writable(report_path)),
    }
    written = write_json_atomic(report_path, report)
    report["artifacts"]["censored_report"] = str(written)
    return report


def run_censored_pipeline(
    *,
    cleaned_fact_path: str = "data/cleaned_fact.parquet",
    horizons_path: str = "configs/horizons.yaml",
    output_lost_sales: str = "data/lost_sales.parquet",
    output_report: str = "data/censored_report.json",
    prediction_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Строит lost_sales.parquet и censored_report.json.

    Args:
        cleaned_fact_path: относительный путь очищенного факта.
        horizons_path: путь конфигурации горизонтов.
        output_lost_sales: относительный путь артефакта lost_sales.parquet.
        output_report: относительный путь отчёта.
        prediction_frame: необязательный прогноз для диагностики ошибки.

    Returns:
        Отчёт с путями записанных артефактов.
    """
    horizons = load_config(horizons_path)
    columns = horizons["columns"]
    frame = read_parquet(cleaned_fact_path)
    lost_sales = build_lost_sales_frame(
        frame,
        qty_column=str(columns["qty"]),
        shortfall_column=str(columns["shortfall_qty"]),
        date_column=str(columns["date"]),
        horizons=horizons,
    )
    report = build_censored_report(lost_sales, prediction_frame=prediction_frame)
    lost_path = write_parquet_atomic(output_lost_sales, lost_sales)
    report["artifacts"] = {
        "lost_sales": str(lost_path),
        "censored_report": str(resolve_writable(output_report)),
    }
    report_path = write_json_atomic(output_report, report)
    report["artifacts"]["censored_report"] = str(report_path)
    return report
