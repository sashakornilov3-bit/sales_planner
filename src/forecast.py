from __future__ import annotations

"""Дневной ML-прогноз на 6 недель, интервалы и top-down согласование."""

import math
from typing import Any

import numpy as np
import pandas as pd

from ml.features import (
    DATE,
    ENTITY_KEYS,
    limit_entities,
    parse_as_of,
    prepare_panel,
    read_ml_fact,
)
from ml.predict import predict_run
from src.audit import assert_downstream_allowed, run_audit
from src.reconcile import reconcile_forecast
from src.registry import register_run
from storage import (
    load_config,
    load_yaml_config,
    read_json,
    read_parquet,
    write_json_atomic,
    write_parquet_atomic,
    write_text_atomic,
)

DEFAULT_WEEKS = 6
DEFAULT_HISTORY_DAYS = 120
DEFAULT_QUANTILES = (0.10, 0.90)


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    """Берёт явный run_id или последнюю обученную модель."""
    if run_id:
        return run_id
    latest = read_json(str(paths["latest_model"]))
    value = latest.get("run_id") if isinstance(latest, dict) else None
    if not value:
        raise ValueError("В latest_model.json нет run_id")
    return str(value)


def _audit_gate(
    run_id: str,
    config: dict[str, Any],
    config_path: str,
) -> dict[str, Any] | None:
    """Проверяет аудит утечек перед downstream-прогнозом.

    Raises:
        AuditBlockedError: отчёт существует и содержит FAIL.
    """
    post_hoc = config.get("features", {}).get("post_hoc", {})
    if not bool(post_hoc.get("require_audit", False)):
        return None
    paths = config["paths"]
    report_path = f"{paths['audits']}/{run_id}_leakage.json"
    try:
        report = read_json(report_path)
    except ValueError:
        report = run_audit(run_id, config_path=config_path)
    assert_downstream_allowed(report)
    return report


def _residual_intervals(
    run_id: str,
    paths: dict[str, Any],
    as_of: pd.Timestamp,
    config: dict[str, Any],
) -> tuple[float, float, dict[str, Any]]:
    """Считает квантили остатков OOF за окно истории."""
    forecast_config = config.get("forecast", {})
    window = int(forecast_config.get("history_window_days", DEFAULT_HISTORY_DAYS))
    quantiles = list(forecast_config.get("residual_quantiles", DEFAULT_QUANTILES))
    low_q, high_q = float(quantiles[0]), float(quantiles[-1])
    if low_q > high_q:
        low_q, high_q = high_q, low_q
    path = f"{paths['models']}/{run_id}/fold_predictions.parquet"
    used = "fold_predictions"
    rows = 0
    residuals = np.array([], dtype=float)
    try:
        predictions = read_parquet(path)
        dates = pd.to_datetime(predictions.get(DATE), errors="coerce")
        mask = (
            dates.notna()
            & (dates <= as_of)
            & (dates > as_of - pd.Timedelta(days=window))
        )
        actual = pd.to_numeric(predictions.loc[mask, "y_true"], errors="coerce")
        predicted = pd.to_numeric(predictions.loc[mask, "y_pred"], errors="coerce")
        residuals = (actual - predicted).dropna().to_numpy(dtype=float)
        rows = int(len(residuals))
    except (ValueError, KeyError):
        residuals = np.array([], dtype=float)
    if rows >= 5:
        low, high = np.nanquantile(residuals, [low_q, high_q])
    else:
        try:
            metadata = read_json(f"{paths['models']}/{run_id}/metadata.json")
            fallback = metadata.get("interval_residuals", [-1.0, 1.0])
            low, high = float(fallback[0]), float(fallback[-1])
            used = "metadata.interval_residuals"
        except (ValueError, TypeError, IndexError):
            low, high = -1.0, 1.0
            used = "fallback"
    return float(low), float(high), {
        "window_days": window,
        "quantiles": [low_q, high_q],
        "residual_rows": rows,
        "source": used,
    }


def _recompute_intervals(
    frame: pd.DataFrame,
    low: float,
    high: float,
) -> pd.DataFrame:
    """Пересчитывает 80% интервал по квантилям остатков."""
    result = frame.copy()
    if "Прогноз шт" not in result:
        return result
    primary = pd.to_numeric(result["Прогноз шт"], errors="coerce").fillna(0.0)
    lower = np.clip(primary.to_numpy(dtype=float) + low, 0, None)
    upper = np.clip(primary.to_numpy(dtype=float) + high, 0, None)
    result["Нижняя граница 80%"] = np.minimum(lower, upper)
    result["Верхняя граница 80%"] = np.maximum(lower, upper)
    return result


def _history_panel(
    run_id: str,
    paths: dict[str, Any],
    config: dict[str, Any],
    metric: str,
    as_of: pd.Timestamp,
    input_path: str | None,
) -> pd.DataFrame:
    """Читает факт и оставляет окно истории для top-down долей."""
    metadata = read_json(f"{paths['models']}/{run_id}/metadata.json")
    source = input_path or str(metadata.get("data_input") or config["data"]["input"])
    horizons = load_config()
    frame = read_ml_fact(source, horizons, config, metric)
    frame, _ = limit_entities(
        frame,
        config,
        int(metadata.get("seed", config.get("model", {}).get("seed", 42))),
    )
    panel = prepare_panel(frame, horizons, config, metric, as_of)
    window = int(
        config.get("forecast", {}).get("history_window_days", DEFAULT_HISTORY_DAYS)
    )
    return panel[
        (panel[DATE] > as_of - pd.Timedelta(days=window))
        & (panel[DATE] <= as_of)
    ].copy()


def run_forecast(
    run_id: str | None = None,
    config_path: str = "configs/model.yaml",
    input_path: str | None = None,
    parent_level: str | None = None,
    flow_run_id: str | None = None,
) -> dict[str, Any]:
    """Строит дневной прогноз, пересчитывает интервал и согласует иерархию.

    Args:
        run_id: идентификатор модели; по умолчанию последняя.
        config_path: конфигурация модели и прогноза.
        input_path: необязательный путь к факту.
        parent_level: родительский уровень для top-down; по умолчанию Категория.
        flow_run_id: необязательный идентификатор запуска Prefect для манифеста.

    Returns:
        Сводка с путями Parquet и ``reconciliation_check.json``.

    Raises:
        ValueError: неверный горизонт, шаг или отсутствующие артефакты.
    """
    config = load_yaml_config(
        config_path,
        required=(
            "data",
            "forecast",
            "horizon",
            "paths",
            "target",
            "features",
            "reconciliation",
        ),
    )
    horizon = config.get("horizon", {})
    weeks = int(horizon.get("weeks", DEFAULT_WEEKS))
    step = str(horizon.get("step", "day")).lower()
    if weeks != DEFAULT_WEEKS:
        raise ValueError(f"Требуется горизонт 6 недель, получено {weeks}")
    if step != "day":
        raise ValueError(f"Требуется дневной шаг прогноза, получено {step}")
    paths = config["paths"]
    selected = _resolve_run_id(run_id, paths)
    audit_report = _audit_gate(selected, config, config_path)
    predicted = predict_run(
        selected,
        horizon=f"{weeks}w",
        level=list(ENTITY_KEYS),
        config_path=config_path,
        input_path=input_path,
    )
    output = predicted["forecast"].copy()
    if output.empty:
        raise ValueError("ML-прогноз пуст")
    as_of = parse_as_of(predicted["metadata"]["as_of"])
    low, high, interval_meta = _residual_intervals(selected, paths, as_of, config)
    output = _recompute_intervals(output, low, high)
    status = str(config.get("forecast", {}).get("status", "draft"))
    output["Статус"] = status
    history = _history_panel(selected, paths, config, predicted["metadata"].get("metric", "units"), as_of, input_path)
    reconciled, reconciliation = reconcile_forecast(
        output,
        history,
        config,
        selected,
        parent_level=parent_level,
    )
    reconciled["Статус"] = status
    relative = f"{paths['forecasts']}/{selected}/forecast_{weeks}w.parquet"
    write_parquet_atomic(relative, reconciled)
    reconciliation_relative = f"{paths['forecasts']}/{selected}/reconciliation_check.json"
    write_json_atomic(reconciliation_relative, reconciliation)
    summary = (
        reconciled.assign(_week=((reconciled[DATE] - as_of).dt.days + 6) // 7)
        .groupby("_week", dropna=False)[
            ["Прогноз шт", "Прогноз кг", "Прогноз сумма без НДС"]
        ]
        .sum()
        .reset_index()
        .rename(columns={"_week": "Неделя"})
    )
    summary["Неделя"] = summary["Неделя"].astype(int)
    write_text_atomic(
        f"{paths['forecasts']}/{selected}/forecast_{weeks}w_summary.csv",
        summary.to_csv(index=False),
    )
    clipped = {
        name: count
        for name, count in reconciliation.get("negative_values_clipped", {}).items()
        if count
    }
    warnings = []
    if clipped:
        warnings.append(
            "Отрицательные значения обрезаны до 0: "
            + ", ".join(f"{name}={count}" for name, count in clipped.items())
        )
    if interval_meta["residual_rows"] < 5:
        warnings.append(
            "Недостаточно OOF-остатков для квантилей; использован резервный интервал"
        )
    if reconciliation["status"] != "PASS":
        warnings.append("Согласование иерархии не прошло допуск")
    metadata = {
        "run_id": selected,
        "as_of": as_of.strftime("%Y-%m-%d"),
        "horizon_weeks": weeks,
        "horizon_days": weeks * 7,
        "step": step,
        "history_window_days": interval_meta["window_days"],
        "interval_level": float(config.get("forecast", {}).get("interval_level", 0.80)),
        "residual_quantiles": interval_meta["quantiles"],
        "residual_rows": interval_meta["residual_rows"],
        "interval_source": interval_meta["source"],
        "rows": int(len(reconciled)),
        "status": status,
        "audit_status": audit_report["status"] if audit_report else "NOT_REQUIRED",
        "audit_report": (
            f"{paths['audits']}/{selected}_leakage.json" if audit_report else None
        ),
        "file": relative,
        "reconciliation_check": reconciliation_relative,
        "reconciliation_status": reconciliation["status"],
        "negative_values_clipped": clipped,
        "warnings": list(predicted.get("warnings", [])) + warnings,
    }
    write_json_atomic(
        f"{paths['forecasts']}/{selected}/forecast_{weeks}w_metadata.json",
        metadata,
    )
    registry = register_run(
        selected,
        config_path=config_path,
        status="completed",
        flow_run_id=flow_run_id,
    )
    return {
        "title": "ML-прогноз draft",
        "rows": summary.round(3).to_dict(orient="records"),
        "output": relative,
        "warnings": metadata["warnings"],
        "forecast": reconciled,
        "metadata": metadata,
        "reconciliation": reconciliation,
        "registry": registry,
    }
